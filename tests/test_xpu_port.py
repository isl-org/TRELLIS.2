import math
import pytest
import torch
import torch.nn.functional as F

from trellis2.utils.device_utils import (
    resolve_device,
    is_xpu_available,
    synchronize_accelerator,
    empty_accelerator_cache,
    manual_seed_all,
    default_attn_backend,
    default_sparse_conv_backend,
)


def _dev():
    return resolve_device()


def test_device_utils():
    dev = _dev()
    if is_xpu_available():
        assert dev.type == "xpu"
        assert default_attn_backend() == "sdpa"
        assert default_sparse_conv_backend() == "open3d"
    synchronize_accelerator(dev)
    empty_accelerator_cache(dev)
    manual_seed_all(42)


def test_dense_sdpa_parity():
    from trellis2.modules.attention import scaled_dot_product_attention
    from trellis2.modules.attention.full_attn import _naive_sdpa

    dev = _dev()
    torch.manual_seed(0)
    qkv = torch.randn(2, 64, 3, 4, 32, device=dev, dtype=torch.float32)
    out = scaled_dot_product_attention(qkv)
    q, k, v = qkv.unbind(dim=2)
    ref = _naive_sdpa(q.cpu(), k.cpu(), v.cpu())
    assert torch.allclose(out.cpu(), ref, atol=1e-4, rtol=1e-4)


def test_sparse_full_sdpa_parity():
    from trellis2.modules.sparse import VarLenTensor
    from trellis2.modules.sparse.attention import sparse_scaled_dot_product_attention

    dev = _dev()
    torch.manual_seed(1)
    # Batch size 2 with different sequence lengths: 17 and 29
    feats = torch.randn(17 + 29, 3, 4, 32, device=dev, dtype=torch.float32)
    layout = [slice(0, 17), slice(17, 46)]
    qkv = VarLenTensor(feats=feats, layout=layout)
    out = sparse_scaled_dot_product_attention(qkv)

    # Reference per batch item on CPU
    refs = []
    for sl in layout:
        q, k, v = feats[sl].cpu().unbind(dim=1)  # [L, H, C]
        r = F.scaled_dot_product_attention(
            q.unsqueeze(0).permute(0, 2, 1, 3),
            k.unsqueeze(0).permute(0, 2, 1, 3),
            v.unsqueeze(0).permute(0, 2, 1, 3),
        ).permute(0, 2, 1, 3).squeeze(0)
        refs.append(r)
    ref = torch.cat(refs, dim=0)
    assert torch.allclose(out.feats.cpu(), ref, atol=1e-4, rtol=1e-4)


def test_sparse_windowed_sdpa_parity():
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.sparse.attention import (
        sparse_windowed_scaled_dot_product_self_attention,
        sparse_windowed_scaled_dot_product_cross_attention,
    )

    dev = _dev()
    torch.manual_seed(2)
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 5, 5, 5],
            [0, 6, 5, 5],
            [0, 5, 6, 5],
            [0, 5, 5, 6],
        ],
        dtype=torch.int32,
        device=dev,
    )
    qkv_feats = torch.randn(coords.shape[0], 3, 4, 16, device=dev, dtype=torch.float32)
    st = SparseTensor(feats=qkv_feats, coords=coords)
    out = sparse_windowed_scaled_dot_product_self_attention(st, window_size=4, shift_window=(0, 0, 0))

    # Window 0 has indices 0,1,2; window 1 has indices 3,4,5,6
    for idxs in ([0, 1, 2], [3, 4, 5, 6]):
        q, k, v = qkv_feats[idxs].cpu().unbind(dim=1)
        ref = F.scaled_dot_product_attention(
            q.unsqueeze(0).permute(0, 2, 1, 3),
            k.unsqueeze(0).permute(0, 2, 1, 3),
            v.unsqueeze(0).permute(0, 2, 1, 3),
        ).permute(0, 2, 1, 3).squeeze(0)
        assert torch.allclose(out.feats[idxs].cpu(), ref, atol=1e-4, rtol=1e-4)

    # Cross attention smoke + parity
    q_st = SparseTensor(feats=qkv_feats[:, 0], coords=coords)
    kv_st = SparseTensor(feats=qkv_feats[:, 1:], coords=coords)
    out_cross = sparse_windowed_scaled_dot_product_cross_attention(q_st, kv_st, q_window_size=4, kv_window_size=4)
    assert torch.allclose(out_cross.feats.cpu(), out.feats.cpu(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_open3d_sparse_conv3d_matches_dense_conv3d(dtype):
    from trellis2.modules.sparse import SparseTensor, SparseConv3d

    dev = _dev()
    torch.manual_seed(3)
    B, D, H, W = 1, 6, 6, 6
    Ci, Co = 8, 12
    # Populate a sparse subset of voxels
    coords_list = []
    for x in range(1, 5):
        for y in range(1, 5):
            for z in range(1, 5):
                if (x + y + z) % 2 == 0:
                    coords_list.append([0, x, y, z])
    coords = torch.tensor(coords_list, dtype=torch.int32, device=dev)
    feats = torch.randn(coords.shape[0], Ci, device=dev, dtype=dtype)

    conv = SparseConv3d(Ci, Co, kernel_size=3, bias=True).to(device=dev, dtype=dtype)
    st = SparseTensor(feats=feats, coords=coords)
    out_sp = conv(st)

    # Dense reference with F.conv3d (weight layout: conv.weight is [Co, Kd, Kh, Kw, Ci])
    dense = torch.zeros(B, Ci, D, H, W, dtype=torch.float32)
    for i, (_, x, y, z) in enumerate(coords_list):
        dense[0, :, x, y, z] = feats[i].cpu().float()
    w_dense = conv.weight.detach().cpu().float().permute(0, 4, 1, 2, 3).contiguous()
    b_dense = conv.bias.detach().cpu().float()
    out_dense = F.conv3d(dense, w_dense, b_dense, padding=1)
    ref_feats = torch.stack([out_dense[0, :, x, y, z] for _, x, y, z in coords_list], dim=0)

    tol = 1e-3 if dtype == torch.float32 else 2e-2
    assert out_sp.feats.dtype == dtype
    assert out_sp.feats.device == dev
    assert torch.allclose(out_sp.feats.cpu().float(), ref_feats, atol=tol, rtol=tol)


def test_flexible_dual_grid_to_mesh_and_grid_sample_and_to_glb():
    import o_voxel
    from trellis2.utils.open3d_utils import open3d_grid_sample_3d

    dev = _dev()
    # Create a 4x4x4 filled voxel block with intersected edges on the boundary -> closed cube mesh
    grid_size = 8
    xs, ys, zs = torch.meshgrid(
        torch.arange(2, 6, dtype=torch.int32, device=dev),
        torch.arange(2, 6, dtype=torch.int32, device=dev),
        torch.arange(2, 6, dtype=torch.int32, device=dev),
        indexing="ij",
    )
    coords = torch.stack([xs, ys, zs], dim=-1).reshape(-1, 3)
    N = coords.shape[0]
    dual_verts = torch.full((N, 3), 0.5, dtype=torch.float32, device=dev)
    intersected = torch.zeros((N, 3), dtype=torch.bool, device=dev)
    # Mark boundary faces along x/y/z
    intersected[:, 0] = (coords[:, 0] == 2) | (coords[:, 0] == 5)
    intersected[:, 1] = (coords[:, 1] == 2) | (coords[:, 1] == 5)
    intersected[:, 2] = (coords[:, 2] == 2) | (coords[:, 2] == 5)

    verts, faces = o_voxel.convert.flexible_dual_grid_to_mesh(
        coords,
        dual_verts,
        intersected,
        split_weight=None,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        grid_size=grid_size,
        train=False,
    )
    assert verts.device == dev and faces.device == dev
    assert verts.shape[0] == N and faces.shape[0] > 0
    assert torch.isfinite(verts).all()

    # Test open3d_grid_sample_3d exact value at voxel centers
    attrs = torch.rand(N, 6, dtype=torch.float32, device=dev)
    coords_4d = torch.cat([torch.zeros((N, 1), dtype=torch.int32, device=dev), coords], dim=-1)
    query_centers = (coords.float() + 0.5).unsqueeze(0)  # [1, N, 3]
    sampled = open3d_grid_sample_3d(
        attrs, coords_4d, torch.Size([1, 6, grid_size, grid_size, grid_size]), query_centers, mode="trilinear"
    )[0]
    assert torch.allclose(sampled.cpu(), attrs.cpu(), atol=1e-5)

    # Test o_voxel.postprocess.to_glb on a clean sphere mesh
    import open3d as o3d
    sph = o3d.t.geometry.TriangleMesh.create_sphere(radius=0.25, resolution=10)
    box_v = torch.from_numpy(sph.vertex.positions.numpy()).float().to(dev)
    box_f = torch.from_numpy(sph.triangle.indices.numpy()).int().to(dev)
    layout = {
        "base_color": slice(0, 3),
        "metallic": slice(3, 4),
        "roughness": slice(4, 5),
        "alpha": slice(5, 6),
    }
    glb = o_voxel.postprocess.to_glb(
        vertices=box_v,
        faces=box_f,
        attr_volume=attrs,
        coords=coords,
        attr_layout=layout,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        grid_size=grid_size,
        decimation_target=1000,
        texture_size=256,
        remesh=False,
        verbose=False,
    )
    assert len(glb.vertices) > 0 and len(glb.faces) > 0
    assert glb.visual.uv is not None
    assert glb.visual.material.baseColorTexture is not None
