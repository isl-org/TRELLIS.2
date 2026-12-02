from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import open3d as o3d


def _o3d_device_from_torch(device: torch.device) -> o3d.core.Device:
    if device.type == "xpu":
        idx = device.index if device.index is not None else 0
        if o3d.core.sycl.is_available():
            return o3d.core.Device("SYCL", idx)
    if device.type == "cuda" and o3d.core.cuda.is_available():
        idx = device.index if device.index is not None else 0
        return o3d.core.Device("CUDA", idx)
    return o3d.core.Device("CPU", 0)


def torch_to_o3d(tensor: torch.Tensor, o3d_device: Optional[o3d.core.Device] = None) -> o3d.core.Tensor:
    """Convert a PyTorch tensor to an Open3D core.Tensor."""
    t = tensor.detach().contiguous()
    target_dev = o3d_device or _o3d_device_from_torch(t.device)
    if t.device.type == "cpu":
        o3d_t = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(t))
        return o3d_t.to(target_dev) if o3d_t.device != target_dev else o3d_t
    # PyTorch XPU and Open3D SYCL use distinct SYCL contexts/queues; transfer via host for safety.
    if t.device.type == "xpu" or target_dev.get_type() == o3d.core.Device.DeviceType.SYCL:
        o3d_t = o3d.core.Tensor.from_numpy(np.ascontiguousarray(t.cpu().numpy()))
        return o3d_t.to(target_dev)
    try:
        o3d_t = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(t))
        return o3d_t.to(target_dev) if o3d_t.device != target_dev else o3d_t
    except Exception:
        o3d_t = o3d.core.Tensor.from_numpy(np.ascontiguousarray(t.cpu().numpy()))
        return o3d_t.to(target_dev)


def o3d_to_torch(tensor: o3d.core.Tensor, device: torch.device) -> torch.Tensor:
    """Convert an Open3D core.Tensor to a PyTorch tensor on `device`."""
    t = tensor.contiguous()
    if t.device.get_type() == o3d.core.Device.DeviceType.CPU:
        out = torch.utils.dlpack.from_dlpack(t.to_dlpack())
        return out.to(device) if out.device != device else out
    # PyTorch XPU and Open3D SYCL use distinct SYCL contexts/queues; transfer via host for safety.
    if t.device.get_type() == o3d.core.Device.DeviceType.SYCL or device.type == "xpu":
        return torch.from_numpy(t.cpu().numpy().copy()).to(device)
    try:
        out = torch.utils.dlpack.from_dlpack(t.to_dlpack())
        return out.to(device) if out.device != device else out
    except Exception:
        return torch.from_numpy(t.cpu().numpy().copy()).to(device)


def pack_coords_4d_int64(coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, 4] integer (b, x, y, z) coords into int64 keys + validity mask (non-negative & < 65536)."""
    c = coords.to(torch.int64)
    valid = (c >= 0).all(dim=-1) & (c < 65536).all(dim=-1)
    c_safe = c.clamp(0, 65535)
    keys = (c_safe[:, 0] << 48) | (c_safe[:, 1] << 32) | (c_safe[:, 2] << 16) | c_safe[:, 3]
    return keys, valid


class Open3DSparseHashMap:
    """Open3D SYCL/CPU HashMap mapping 4D integer (b, x, y, z) voxel coords to int32 indices."""

    def __init__(self, coords: torch.Tensor, capacity_factor: float = 2.0):
        self.torch_device = coords.device
        self.o3d_device = _o3d_device_from_torch(coords.device)
        n = coords.shape[0]
        capacity = max(16, int(n * capacity_factor))
        self.hashmap = o3d.core.HashMap(
            capacity,
            key_dtype=o3d.core.int64,
            key_element_shape=(1,),
            value_dtype=o3d.core.int32,
            value_element_shape=(1,),
            device=self.o3d_device,
        )
        if n > 0:
            keys, _ = pack_coords_4d_int64(coords)
            vals = torch.arange(n, dtype=torch.int32, device=coords.device)
            o3d_keys = torch_to_o3d(keys, self.o3d_device).reshape((-1, 1))
            o3d_vals = torch_to_o3d(vals, self.o3d_device).reshape((-1, 1))
            self.hashmap.insert(o3d_keys, o3d_vals)

    def lookup(self, query_coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (indices: int32 [M], found: bool [M]). Missing entries have index -1."""
        m = query_coords.shape[0]
        if m == 0:
            return (
                torch.empty((0,), dtype=torch.int32, device=self.torch_device),
                torch.empty((0,), dtype=torch.bool, device=self.torch_device),
            )
        keys, in_bounds = pack_coords_4d_int64(query_coords)
        o3d_keys = torch_to_o3d(keys, self.o3d_device).reshape((-1, 1))
        buf_indices, masks = self.hashmap.find(o3d_keys)
        if self.torch_device.type == "xpu":
            # Bind .cpu() tensors to locals before .numpy() to prevent temporary-view UAF
            bi_cpu = buf_indices.cpu()
            masks_cpu = masks.cpu()
            bi_np = bi_cpu.numpy().reshape(-1).copy()
            in_bounds_cpu = in_bounds.cpu()
            found_np = masks_cpu.numpy().reshape(-1).astype(bool) & in_bounds_cpu.numpy()
            indices_np = np.full((m,), -1, dtype=np.int32)
            if found_np.any():
                if not hasattr(self, "_val_table_np"):
                    vt_cpu = self.hashmap.value_tensor().cpu()
                    self._val_table_np = vt_cpu.numpy().reshape(-1).copy()
                indices_np[found_np] = self._val_table_np[bi_np[found_np]].astype(np.int32)
            return (
                torch.from_numpy(indices_np).to(self.torch_device),
                torch.from_numpy(found_np).to(self.torch_device),
            )
        buf_indices_t = o3d_to_torch(buf_indices, self.torch_device).long()
        found = o3d_to_torch(masks, self.torch_device).bool() & in_bounds
        indices = torch.full((m,), -1, dtype=torch.int32, device=self.torch_device)
        if found.any():
            val_table = o3d_to_torch(self.hashmap.value_tensor(), self.torch_device).reshape(-1)
            indices[found] = val_table[buf_indices_t[found]].to(torch.int32)
        return indices, found


@torch.no_grad()
def open3d_grid_sample_3d(
    feats: torch.Tensor,
    coords: torch.Tensor,
    shape: torch.Size,
    grid: torch.Tensor,
    mode: str = "trilinear",
) -> torch.Tensor:
    """
    Sparse 3D grid sampling drop-in replacement for flex_gemm.ops.grid_sample.grid_sample_3d
    backed by Open3D SYCL HashMap.

    Args:
        feats: (N, C) sparse voxel features
        coords: (N, 4) int32 (b, x, y, z) voxel coordinates
        shape: torch.Size([B, C, D, H, W])
        grid: (B, L, 3) float32 query coordinates in voxel units
        mode: 'trilinear' or 'nearest'
    Returns:
        (B, L, C) sampled features
    """
    B, L, _ = grid.shape
    C = feats.shape[1]
    device = feats.device
    dtype = feats.dtype

    hmap = Open3DSparseHashMap(coords)
    batch_ids = torch.arange(B, dtype=torch.int32, device=device).view(B, 1, 1).expand(B, L, 1).reshape(-1, 1)

    if mode == "nearest":
        from .device_utils import safe_nonzero
        q_xyz = torch.floor(grid).to(torch.int32).reshape(-1, 3)
        q_4d = torch.cat([batch_ids, q_xyz], dim=-1)
        idx, found = hmap.lookup(q_4d)
        out = torch.zeros((B * L, C), dtype=dtype, device=device)
        f_idx = safe_nonzero(found, as_tuple=False).reshape(-1)
        if f_idx.numel() > 0:
            out[f_idx] = feats[idx[f_idx].long()]
        return out.view(B, L, C)

    if mode != "trilinear":
        raise ValueError(f"Unsupported grid_sample_3d mode: {mode}")

    # Voxel centers are at integer coord + 0.5
    p = grid.reshape(-1, 3).float() - 0.5
    lo = torch.floor(p)
    d1 = p - lo
    d0 = 1.0 - d1
    lo_i = lo.to(torch.int32)

    offsets = torch.tensor(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=torch.int32,
        device=device,
    )
    weights = torch.stack(
        [
            d0[:, 0] * d0[:, 1] * d0[:, 2],
            d0[:, 0] * d0[:, 1] * d1[:, 2],
            d0[:, 0] * d1[:, 1] * d0[:, 2],
            d0[:, 0] * d1[:, 1] * d1[:, 2],
            d1[:, 0] * d0[:, 1] * d0[:, 2],
            d1[:, 0] * d0[:, 1] * d1[:, 2],
            d1[:, 0] * d1[:, 1] * d0[:, 2],
            d1[:, 0] * d1[:, 1] * d1[:, 2],
        ],
        dim=1,
    )  # [BL, 8]

    # Chunked corner lookups to keep peak memory bounded for 4096^2 texture bakes
    M = B * L
    out_acc = torch.zeros((M, C), dtype=torch.float32, device=device)
    w_acc = torch.zeros((M, 1), dtype=torch.float32, device=device)
    feats_f32 = feats.float()

    from .device_utils import safe_nonzero
    chunk_size = 524288
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        b_c = batch_ids[start:end]          # [K, 1]
        lo_c = lo_i[start:end]              # [K, 3]
        w_c = weights[start:end]            # [K, 8]
        for corner in range(8):
            q_xyz = lo_c + offsets[corner]
            q_4d = torch.cat([b_c, q_xyz], dim=-1)
            idx, found = hmap.lookup(q_4d)
            f_idx = safe_nonzero(found, as_tuple=False).reshape(-1)
            if f_idx.numel() > 0:
                wc = w_c[f_idx, corner : corner + 1]
                out_acc[start:end][f_idx] += feats_f32[idx[f_idx].long()] * wc
                w_acc[start:end][f_idx] += wc

    valid = w_acc > 1e-8
    out_acc = torch.where(valid, out_acc / w_acc.clamp_min(1e-8), out_acc)
    return out_acc.to(dtype).view(B, L, C)


def torch_mesh_to_o3d_t(vertices: torch.Tensor, faces: torch.Tensor, device: str = "CPU:0") -> o3d.t.geometry.TriangleMesh:
    dev = o3d.core.Device(device)
    v_np = np.ascontiguousarray(vertices.detach().cpu().numpy(), dtype=np.float32)
    f_np = np.ascontiguousarray(faces.detach().cpu().numpy(), dtype=np.int64)
    mesh = o3d.t.geometry.TriangleMesh(dev)
    mesh.vertex.positions = o3d.core.Tensor(v_np, dtype=o3d.core.float32, device=dev)
    mesh.triangle.indices = o3d.core.Tensor(f_np, dtype=o3d.core.int64, device=dev)
    return mesh


def o3d_t_mesh_to_torch(
    mesh: o3d.t.geometry.TriangleMesh,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    v = torch.from_numpy(mesh.vertex.positions.cpu().numpy().copy()).float().to(device)
    f = torch.from_numpy(mesh.triangle.indices.cpu().numpy().copy()).int().to(device)
    return v, f


def open3d_fill_holes(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    max_hole_perimeter: float = 3e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = vertices.device
    src_mesh = torch_mesh_to_o3d_t(vertices, faces, "CPU:0")
    # Open3D hole_size is approximate radius; perimeter / (2*pi) -> use perimeter/2 as safe upper radius
    hole_radius = max(float(max_hole_perimeter) * 0.5, 1e-4)
    # Keep src_mesh alive until clone() to avoid Open3D 0.20 fill_holes buffer aliasing UAF
    filled = src_mesh.fill_holes(hole_size=hole_radius).clone()
    return o3d_t_mesh_to_torch(filled, device)


def open3d_remove_faces(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    face_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = vertices.device
    keep_mask = (~face_mask.bool()).detach().cpu().numpy()
    mesh = torch_mesh_to_o3d_t(vertices, faces, "CPU:0")
    mesh = mesh.select_faces_by_mask(o3d.core.Tensor(keep_mask, dtype=o3d.core.bool))
    mesh.remove_unreferenced_vertices()
    return o3d_t_mesh_to_torch(mesh, device)


def open3d_simplify(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    target: int = 1000000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_faces = faces.shape[0]
    if num_faces <= target:
        return vertices, faces
    device = vertices.device
    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices.detach().cpu().numpy().astype(np.float64)),
        o3d.utility.Vector3iVector(faces.detach().cpu().numpy().astype(np.int32)),
    )
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.remove_duplicated_triangles()
    m.remove_non_manifold_edges()
    m = m.simplify_quadric_decimation(target_number_of_triangles=int(target))
    v_out = torch.from_numpy(np.ascontiguousarray(np.asarray(m.vertices), dtype=np.float32)).to(device)
    f_out = torch.from_numpy(np.ascontiguousarray(np.asarray(m.triangles), dtype=np.int32)).to(device)
    return v_out, f_out
