from typing import *
from tqdm import tqdm
import numpy as np
import torch
import cv2
from PIL import Image
import trimesh
import trimesh.visual
try:
    from flex_gemm.ops.grid_sample import grid_sample_3d
except ImportError:
    grid_sample_3d = None
try:
    import nvdiffrast.torch as dr
except ImportError:
    dr = None
try:
    import cumesh
except ImportError:
    cumesh = None


def _unify_face_orientations_bfs(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """BFS consistent winding over manifold edges + outward orientation via signed volume.
    Works on arbitrary open/non-orientable meshes where Open3D orient_triangles() fails.
    """
    from collections import deque
    F = len(faces)
    if F == 0:
        return faces
    faces = faces.copy()
    all_e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    f_ids = np.tile(np.arange(F, dtype=np.int32), 3)
    dir_s = np.where(all_e[:, 0] < all_e[:, 1], 1, -1).astype(np.int8)
    lo = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    hi = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = (lo << 32) | hi
    order = np.argsort(keys)
    keys_s, f_s, d_s = keys[order], f_ids[order], dir_s[order]

    diff = np.empty(len(keys_s) + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = keys_s[1:] != keys_s[:-1]
    starts = np.nonzero(diff)[0]
    counts = starts[1:] - starts[:-1]
    m2 = starts[:-1][counts == 2]
    fa, fb = f_s[m2], f_s[m2 + 1]
    same_dir = (d_s[m2] == d_s[m2 + 1])

    adj = [[] for _ in range(F)]
    for a, b, fl in zip(fa.tolist(), fb.tolist(), same_dir.tolist()):
        adj[a].append((b, fl))
        adj[b].append((a, fl))

    visited = np.zeros(F, dtype=bool)
    flip = np.zeros(F, dtype=bool)
    for start in range(F):
        if visited[start]:
            continue
        comp = [start]
        visited[start] = True
        q = deque([start])
        while q:
            u = q.popleft()
            fu = flip[u]
            for w, need_diff in adj[u]:
                if not visited[w]:
                    visited[w] = True
                    flip[w] = fu ^ need_diff
                    q.append(w)
                    comp.append(w)
        c_idx = np.array(comp, dtype=np.int32)
        cf = faces[c_idx].copy()
        cf_fl = flip[c_idx]
        cf[cf_fl, 1], cf[cf_fl, 2] = cf[cf_fl, 2].copy(), cf[cf_fl, 1].copy()
        v0, v1, v2 = vertices[cf[:, 0]], vertices[cf[:, 1]], vertices[cf[:, 2]]
        vol6 = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))
        if vol6 < 0:
            flip[c_idx] = ~flip[c_idx]

    faces[flip, 1], faces[flip, 2] = faces[flip, 2].copy(), faces[flip, 1].copy()
    return faces


def _clean_legacy_mesh(m_leg, dedup_verts: bool = False) -> None:
    """Repair topology and prune tiny disconnected fragments on an Open3D legacy TriangleMesh."""
    if dedup_verts:
        m_leg.remove_duplicated_vertices()
    m_leg.remove_degenerate_triangles()
    m_leg.remove_duplicated_triangles()
    m_leg.remove_non_manifold_edges()
    if len(m_leg.triangles) > 0:
        tri_clusters, cluster_n_tris, _ = m_leg.cluster_connected_triangles()
        tri_clusters_np = np.asarray(tri_clusters)
        cluster_n_tris_np = np.asarray(cluster_n_tris)
        min_tris = max(4, int(1e-5 * len(m_leg.triangles)))
        remove_mask = cluster_n_tris_np[tri_clusters_np] < min_tris
        if remove_mask.any() and not remove_mask.all():
            m_leg.remove_triangles_by_mask(remove_mask)
    m_leg.remove_unreferenced_vertices()


def _split_uv_seams(vertices_np, faces_np, normals_np, triangle_uvs_np):
    """Expand per-triangle UVs [F, 3, 2] into indexed (vertices, faces, normals, uvs) for trimesh."""
    F = faces_np.shape[0]
    flat_vidx = faces_np.reshape(-1)
    flat_uv = triangle_uvs_np.reshape(-1, 2)
    # Deduplicate (vertex_idx, quantized_uv) pairs so shared non-seam vertices stay welded
    uv_q = np.round(flat_uv * 1e5).astype(np.int64)
    keys = np.stack([flat_vidx.astype(np.int64), uv_q[:, 0], uv_q[:, 1]], axis=1)
    _, first_idx, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    orig_v = flat_vidx[first_idx]
    out_v = vertices_np[orig_v]
    out_n = normals_np[orig_v]
    out_uv = flat_uv[first_idx]
    out_f = inv_idx.reshape(F, 3).astype(np.int32)
    return out_v, out_f, out_n, out_uv


def _to_glb_open3d(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    aabb: torch.Tensor,
    voxel_size: torch.Tensor,
    grid_size: torch.Tensor,
    decimation_target: int,
    texture_size: int,
    remesh: bool,
    remesh_band: float,
    remesh_project: float,
    verbose: bool,
    use_tqdm: bool,
):
    import open3d as o3d
    from trellis2.utils.open3d_utils import (
        open3d_grid_sample_3d,
        torch_mesh_to_o3d_t,
    )

    device = coords.device
    if use_tqdm:
        pbar = tqdm(total=6, desc="Extracting GLB (Open3D)")
    if verbose:
        print(f"[Open3D] Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces")

    # 1. Initial mesh & hole filling (keep src_mesh alive across fill_holes -> clone to avoid Open3D 0.20 UAF)
    src_mesh = torch_mesh_to_o3d_t(vertices, faces, "CPU:0")
    t_mesh = src_mesh.fill_holes(hole_size=0.015).clone()
    del src_mesh
    orig_v_o3d = t_mesh.vertex.positions.clone()
    orig_f_o3d = t_mesh.triangle.indices.clone()
    if verbose:
        print(f"[Open3D] After filling holes: {orig_v_o3d.shape[0]} vertices, {orig_f_o3d.shape[0]} faces")
    if use_tqdm:
        pbar.update(1)

    # 2. Build Embree BVH (RaycastingScene) on original mesh
    if use_tqdm:
        pbar.set_description("Building BVH")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(orig_v_o3d, orig_f_o3d.to(o3d.core.uint32))
    if use_tqdm:
        pbar.update(1)

    # 3. Clean & simplify (or remesh)
    if use_tqdm:
        pbar.set_description("Cleaning mesh")
    num_faces = int(t_mesh.triangle.indices.shape[0])
    if remesh:
        # Narrow-band / Flying Edges isosurface remeshing via Open3D
        # Cap grid resolution for host memory safety if very large
        res = min(int(grid_size.max().item()), 256)
        aabb_np = aabb.detach().cpu().numpy()
        lo, hi = aabb_np[0], aabb_np[1]
        lin = [np.linspace(lo[d], hi[d], res, dtype=np.float32) for d in range(3)]
        gz, gy, gx = np.meshgrid(lin[2], lin[1], lin[0], indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1)  # [D, H, W, 3]
        sdf = scene.compute_signed_distance(o3d.core.Tensor(pts, dtype=o3d.core.float32))
        iso = o3d.t.geometry.TriangleMesh.create_isosurfaces(sdf, [0.0])
        if iso.vertex.positions.shape[0] > 0 and iso.triangle.indices.shape[0] > 0:
            # Map voxel index coords back to AABB world coords
            scale = (hi - lo) / float(res - 1)
            iso_v = iso.vertex.positions.numpy() * scale[None, :] + lo[None, :]
            t_mesh = o3d.t.geometry.TriangleMesh(o3d.core.Device("CPU:0"))
            t_mesh.vertex.positions = o3d.core.Tensor(iso_v.astype(np.float32))
            t_mesh.triangle.indices = iso.triangle.indices.to(o3d.core.int32)
            num_faces = int(t_mesh.triangle.indices.shape[0])

    # Clean topology + Garland-Heckbert QEM simplification via Open3D legacy TriangleMesh
    # (preserves fine geometry & manifoldness far better than VTK quadric decimation + trimesh.split)
    m_leg = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(t_mesh.vertex.positions.numpy().astype(np.float64)),
        o3d.utility.Vector3iVector(t_mesh.triangle.indices.numpy().astype(np.int32)),
    )
    _clean_legacy_mesh(m_leg, dedup_verts=True)

    if len(m_leg.triangles) > decimation_target:
        m_leg = m_leg.simplify_quadric_decimation(
            target_number_of_triangles=int(decimation_target),
            maximum_error=1e-4,
            boundary_weight=10.0,
        )
        _clean_legacy_mesh(m_leg, dedup_verts=False)

    v_clean_pre = np.ascontiguousarray(np.asarray(m_leg.vertices), dtype=np.float32)
    f_clean_pre = np.ascontiguousarray(np.asarray(m_leg.triangles), dtype=np.int32)
    # Unify face orientations via BFS + signed volume (handles open/non-orientable meshes too)
    f_clean_pre = _unify_face_orientations_bfs(v_clean_pre, f_clean_pre)

    t_mesh_clean = o3d.t.geometry.TriangleMesh(o3d.core.Device("CPU:0"))
    t_mesh_clean.vertex.positions = o3d.core.Tensor(v_clean_pre)
    t_mesh_clean.triangle.indices = o3d.core.Tensor(f_clean_pre.astype(np.int64))
    t_mesh = t_mesh_clean.fill_holes(hole_size=0.015).clone()
    del t_mesh_clean
    t_mesh.remove_unreferenced_vertices()
    if verbose:
        print(f"[Open3D] After cleanup: {t_mesh.vertex.positions.shape[0]} vertices, {t_mesh.triangle.indices.shape[0]} faces")
    if use_tqdm:
        pbar.update(1)

    # 4. UV Parameterization (prefer xatlas for arbitrary non-manifold generated meshes; fallback to Open3D UVAtlas)
    if use_tqdm:
        pbar.set_description("Parameterizing new mesh")
    t_mesh.compute_vertex_normals()
    v_clean = t_mesh.vertex.positions.numpy().copy()
    f_clean = t_mesh.triangle.indices.numpy().copy()
    n_clean = t_mesh.vertex.normals.numpy().copy()
    try:
        import math
        from concurrent.futures import ThreadPoolExecutor
        import xatlas

        v_f32 = np.ascontiguousarray(v_clean, dtype=np.float32)
        f_i32 = np.ascontiguousarray(f_clean, dtype=np.int32)
        # Partition large meshes (>50K faces) via Open3D pca_partition and run xatlas in parallel
        # to avoid xatlas's super-linear slowdown on 300K-1M face meshes.
        target_chunk_faces = 50000
        if len(f_i32) > target_chunk_faces:
            n_parts_req = max(2, (len(f_i32) + target_chunk_faces - 1) // target_chunk_faces)
            n_parts = t_mesh.pca_partition(max(1, (len(v_f32) - 1) // max(1, n_parts_req - 1)))
            pids = t_mesh.triangle.partition_ids.numpy()

            def _unwrap_part(p):
                sub_f = f_i32[pids == p]
                if len(sub_f) == 0:
                    return None
                uniq_v, inv_f = np.unique(sub_f, return_inverse=True)
                sub_v = np.ascontiguousarray(v_f32[uniq_v], dtype=np.float32)
                sub_f_local = np.ascontiguousarray(inv_f.reshape(-1, 3), dtype=np.uint32)
                vm, xf, xuv = xatlas.parametrize(sub_v, sub_f_local)
                return uniq_v[vm], xf.astype(np.int32), xuv.astype(np.float32)

            with ThreadPoolExecutor(max_workers=min(n_parts, 8)) as ex:
                parts = [r for r in ex.map(_unwrap_part, range(n_parts)) if r is not None]

            k_parts = len(parts)
            cols = int(math.ceil(math.sqrt(k_parts)))
            rows = int(math.ceil(k_parts / cols))
            pad = 2.0 / float(texture_size)
            tile_w = 1.0 / cols
            tile_h = 1.0 / rows
            v_list, n_list, f_list, uv_list = [], [], [], []
            v_offset = 0
            for idx_p, (orig_vi, pf, puv) in enumerate(parts):
                r_i, c_i = divmod(idx_p, cols)
                u_min, u_max = c_i * tile_w + pad, (c_i + 1) * tile_w - pad
                v_min, v_max = r_i * tile_h + pad, (r_i + 1) * tile_h - pad
                scaled_uv = np.empty_like(puv)
                scaled_uv[:, 0] = u_min + np.clip(puv[:, 0], 0.0, 1.0) * max(1e-6, u_max - u_min)
                scaled_uv[:, 1] = v_min + np.clip(puv[:, 1], 0.0, 1.0) * max(1e-6, v_max - v_min)
                v_list.append(v_clean[orig_vi].astype(np.float32))
                n_list.append(n_clean[orig_vi].astype(np.float32))
                f_list.append((pf + v_offset).astype(np.int32))
                uv_list.append(scaled_uv.astype(np.float32))
                v_offset += len(orig_vi)
            vertices_np = np.concatenate(v_list, axis=0)
            normals_np = np.concatenate(n_list, axis=0)
            faces_np = np.concatenate(f_list, axis=0)
            uvs_np = np.concatenate(uv_list, axis=0)
        else:
            vmapping, x_faces, x_uvs = xatlas.parametrize(
                v_f32,
                np.ascontiguousarray(f_clean, dtype=np.uint32),
            )
            vertices_np = v_clean[vmapping].astype(np.float32)
            normals_np = n_clean[vmapping].astype(np.float32)
            faces_np = x_faces.astype(np.int32)
            uvs_np = x_uvs.astype(np.float32)
        tri_uvs = np.ascontiguousarray(uvs_np[faces_np], dtype=np.float32)  # [F, 3, 2]
        t_mesh = o3d.t.geometry.TriangleMesh(o3d.core.Device("CPU:0"))
        t_mesh.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(vertices_np, dtype=np.float32))
        t_mesh.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(faces_np, dtype=np.int64))
        t_mesh.triangle.texture_uvs = o3d.core.Tensor(tri_uvs, dtype=o3d.core.float32)
    except ImportError:
        t_mesh.compute_uvatlas(
            size=texture_size,
            gutter=2.0,
            max_stretch=1.0 / 6.0,
            parallel_partitions=1,
            nthreads=1,
        )
        v_raw = t_mesh.vertex.positions.numpy().copy()
        f_raw = t_mesh.triangle.indices.numpy().copy()
        n_raw = t_mesh.vertex.normals.numpy().copy()
        tri_uvs = t_mesh.triangle.texture_uvs.numpy().copy()
        vertices_np, faces_np, normals_np, uvs_np = _split_uv_seams(v_raw, f_raw, n_raw, tri_uvs)
    if use_tqdm:
        pbar.update(1)

    # 5. Texture Baking (UV rasterization + BVH projection + SYCL HashMap grid_sample_3d)
    if use_tqdm:
        pbar.set_description("Sampling attributes")
    baked = t_mesh.bake_vertex_attr_textures(
        size=texture_size,
        vertex_attr={"positions"},
        margin=0.0,
        fill=float("nan"),
        update_material=False,
    )
    pos_tex = baked["positions"].numpy().copy()  # [H, W, 3] float32
    mask_np = ~np.isnan(pos_tex[..., 0])
    valid_pos_np = np.ascontiguousarray(pos_tex[mask_np], dtype=np.float32)

    if valid_pos_np.shape[0] > 0:
        closest = scene.compute_closest_points(o3d.core.Tensor(valid_pos_np, dtype=o3d.core.float32))
        proj_pos_np = closest["points"].numpy().copy()
        valid_pos_t = torch.from_numpy(proj_pos_np).to(device=device, dtype=torch.float32)
        sampled = open3d_grid_sample_3d(
            attr_volume,
            torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
            shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),
            grid=((valid_pos_t - aabb[0]) / voxel_size).reshape(1, -1, 3),
            mode="trilinear",
        )[0]
        attrs_np = np.zeros((texture_size, texture_size, attr_volume.shape[1]), dtype=np.float32)
        attrs_np[mask_np] = sampled.detach().cpu().float().numpy()
    else:
        attrs_np = np.zeros((texture_size, texture_size, attr_volume.shape[1]), dtype=np.float32)
    if use_tqdm:
        pbar.update(1)

    # 6. Texture Post-Processing & Material Construction
    if use_tqdm:
        pbar.set_description("Finalizing mesh")
    base_color = np.clip(attrs_np[..., attr_layout["base_color"]] * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs_np[..., attr_layout["metallic"]] * 255, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs_np[..., attr_layout["roughness"]] * 255, 0, 255).astype(np.uint8)
    alpha = np.clip(attrs_np[..., attr_layout["alpha"]] * 255, 0, 255).astype(np.uint8)
    alpha_mode = "OPAQUE"

    mask_inv = (~mask_np).astype(np.uint8)
    base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = cv2.inpaint(alpha, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode=alpha_mode,
        doubleSided=True if not remesh else False,
    )

    # Swap Y and Z axes, invert Y (common conversion for GLB compatibility)
    vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2].copy(), -vertices_np[:, 1].copy()
    normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2].copy(), -normals_np[:, 1].copy()
    # Ensure strictly unit-length finite normals for Khronos glTF 2.0 validation (ACCESSOR_VECTOR3_NON_UNIT)
    normals_np = np.nan_to_num(normals_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_len = np.linalg.norm(normals_np, axis=1, keepdims=True)
    bad_n = (n_len[:, 0] < 1e-6)
    normals_np = np.where(bad_n[:, None], np.array([[0.0, 0.0, 1.0]], dtype=np.float32), normals_np / np.maximum(n_len, 1e-6))
    # NOTE: Open3D bake_vertex_attr_textures bakes v=1 at row 0 (top) and v=0 at row H-1 (bottom),
    # which already matches trimesh's OpenGL UV convention (trimesh flips V automatically on GLB export).
    # Do NOT flip uvs_np[:, 1] here (unlike the nvdiffrast CUDA path which rasterizes v=0 at row 0).
    uvs_np = np.nan_to_num(uvs_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    textured_mesh = trimesh.Trimesh(
        vertices=vertices_np,
        faces=faces_np,
        vertex_normals=normals_np,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material),
    )
    if use_tqdm:
        pbar.update(1)
        pbar.close()
    return textured_mesh


def to_glb(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    decimation_target: int = 1000000,
    texture_size: int = 2048,
    remesh: bool = False,
    remesh_band: float = 1,
    remesh_project: float = 0.9,
    mesh_cluster_threshold_cone_half_angle_rad=np.radians(90.0),
    mesh_cluster_refine_iterations=0,
    mesh_cluster_global_iterations=1,
    mesh_cluster_smooth_strength=1,
    verbose: bool = False,
    use_tqdm: bool = False,
):
    """
    Convert an extracted mesh to a GLB file.
    Performs cleaning, optional remeshing, UV unwrapping, and texture baking from a volume.
    
    Args:
        vertices: (N, 3) tensor of vertex positions
        faces: (M, 3) tensor of vertex indices
        attr_volume: (L, C) features of a sprase tensor for attribute interpolation
        coords: (L, 3) tensor of coordinates for each voxel
        attr_layout: dictionary of slice objects for each attribute
        aabb: (2, 3) tensor of minimum and maximum coordinates of the volume
        voxel_size: (3,) tensor of size of each voxel
        grid_size: (3,) tensor of number of voxels in each dimension
        decimation_target: target number of vertices for mesh simplification
        texture_size: size of the texture for baking
        remesh: whether to perform remeshing
        remesh_band: size of the remeshing band
        remesh_project: projection factor for remeshing
        mesh_cluster_threshold_cone_half_angle_rad: threshold for cone-based clustering in uv unwrapping
        mesh_cluster_refine_iterations: number of iterations for refining clusters in uv unwrapping
        mesh_cluster_global_iterations: number of global iterations for clustering in uv unwrapping
        mesh_cluster_smooth_strength: strength of smoothing for clustering in uv unwrapping
        verbose: whether to print verbose messages
        use_tqdm: whether to use tqdm to display progress bar
    """
    # --- Input Normalization (AABB, Voxel Size, Grid Size) ---
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
    assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
    assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
    assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    # Calculate grid dimensions based on AABB and voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    
    # Assertions for dimensions
    assert isinstance(voxel_size, torch.Tensor)
    assert voxel_size.dim() == 1 and voxel_size.size(0) == 3
    assert isinstance(grid_size, torch.Tensor)
    assert grid_size.dim() == 1 and grid_size.size(0) == 3
    
    # Dispatch non-CUDA (XPU / CPU) or missing CUDA-extension environments to Open3D backend
    if vertices.device.type != 'cuda' or cumesh is None or dr is None or grid_sample_3d is None:
        return _to_glb_open3d(
            vertices=vertices,
            faces=faces,
            attr_volume=attr_volume,
            coords=coords,
            attr_layout=attr_layout,
            aabb=aabb,
            voxel_size=voxel_size,
            grid_size=grid_size,
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=remesh,
            remesh_band=remesh_band,
            remesh_project=remesh_project,
            verbose=verbose,
            use_tqdm=use_tqdm,
        )

    if use_tqdm:
        pbar = tqdm(total=6, desc="Extracting GLB")
    if verbose:
        print(f"Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces")

    # Move data to GPU
    vertices = vertices.cuda()
    faces = faces.cuda()
    
    # Initialize CUDA mesh handler
    mesh = cumesh.CuMesh()
    mesh.init(vertices, faces)
    
    # --- Initial Mesh Cleaning ---
    # Fills holes as much as we can before processing
    mesh.fill_holes(max_hole_perimeter=3e-2)
    if verbose:
        print(f"After filling holes: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
    vertices, faces = mesh.read()
    if use_tqdm:
        pbar.update(1)
        
    # Build BVH for the current mesh to guide remeshing
    if use_tqdm:
        pbar.set_description("Building BVH")
    if verbose:
        print(f"Building BVH for current mesh...", end='', flush=True)
    bvh = cumesh.cuBVH(vertices, faces)
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
        
    if use_tqdm:
        pbar.set_description("Cleaning mesh")
    if verbose:
        print("Cleaning mesh...")
    
    # --- Branch 1: Standard Pipeline (Simplification & Cleaning) ---
    if not remesh:
        # Step 1: Aggressive simplification (3x target)
        mesh.simplify(decimation_target * 3, verbose=verbose)
        if verbose:
            print(f"After inital simplification: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        
        # Step 2: Clean up topology (duplicates, non-manifolds, isolated parts)
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After initial cleanup: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
            
        # Step 3: Final simplification to target count
        mesh.simplify(decimation_target, verbose=verbose)
        if verbose:
            print(f"After final simplification: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        
        # Step 4: Final Cleanup loop
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After final cleanup: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
            
        # Step 5: Unify face orientations
        mesh.unify_face_orientations()
    
    # --- Branch 2: Remeshing Pipeline ---
    else:
        center = aabb.mean(dim=0)
        scale = (aabb[1] - aabb[0]).max().item()
        resolution = grid_size.max().item()
        
        # Perform Dual Contouring remeshing (rebuilds topology)
        mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
            vertices, faces,
            center = center,
            scale = (resolution + 3 * remesh_band) / resolution * scale,
            resolution = resolution,
            band = remesh_band,
            project_back = remesh_project, # Snaps vertices back to original surface
            verbose = verbose,
            bvh = bvh,
        ))
        if verbose:
            print(f"After remeshing: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        
        # Simplify and clean the remeshed result (similar logic to above)
        mesh.simplify(decimation_target, verbose=verbose)
        if verbose:
            print(f"After simplifying: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
    
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
        
    
    # --- UV Parameterization ---
    if use_tqdm:
        pbar.set_description("Parameterizing new mesh")
    if verbose:
        print("Parameterizing new mesh...")
    
    out_vertices, out_faces, out_uvs, out_vmaps = mesh.uv_unwrap(
        compute_charts_kwargs={
            "threshold_cone_half_angle_rad": mesh_cluster_threshold_cone_half_angle_rad,
            "refine_iterations": mesh_cluster_refine_iterations,
            "global_iterations": mesh_cluster_global_iterations,
            "smooth_strength": mesh_cluster_smooth_strength,
        },
        return_vmaps=True,
        verbose=verbose,
    )
    out_vertices = out_vertices.cuda()
    out_faces = out_faces.cuda()
    out_uvs = out_uvs.cuda()
    out_vmaps = out_vmaps.cuda()
    mesh.compute_vertex_normals()
    out_normals = mesh.read_vertex_normals()[out_vmaps]
    
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
    
    # --- Texture Baking (Attribute Sampling) ---
    if use_tqdm:
        pbar.set_description("Sampling attributes")
    if verbose:
        print("Sampling attributes...", end='', flush=True)
        
    # Setup differentiable rasterizer context
    ctx = dr.RasterizeCudaContext()
    # Prepare UV coordinates for rasterization (rendering in UV space)
    uvs_rast = torch.cat([out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])], dim=-1).unsqueeze(0)
    rast = torch.zeros((1, texture_size, texture_size, 4), device='cuda', dtype=torch.float32)
    
    # Rasterize in chunks to save memory
    for i in range(0, out_faces.shape[0], 100000):
        rast_chunk, _ = dr.rasterize(
            ctx, uvs_rast, out_faces[i:i+100000],
            resolution=[texture_size, texture_size],
        )
        mask_chunk = rast_chunk[..., 3:4] > 0
        rast_chunk[..., 3:4] += i # Store face ID in alpha channel
        rast = torch.where(mask_chunk, rast_chunk, rast)
    
    # Mask of valid pixels in texture
    mask = rast[0, ..., 3] > 0
    
    # Interpolate 3D positions in UV space (finding 3D coord for every texel)
    pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]
    valid_pos = pos[mask]
    
    # Map these positions back to the *original* high-res mesh to get accurate attributes
    # This corrects geometric errors introduced by simplification/remeshing
    _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)
    orig_tri_verts = vertices[faces[face_id.long()]] # (N_new, 3, 3)
    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)
    
    # Trilinear sampling from the attribute volume (Color, Material props)
    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device='cuda')
    attrs[mask] = grid_sample_3d(
        attr_volume,
        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),
        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3),
        mode='trilinear',
    )
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
    
    # --- Texture Post-Processing & Material Construction ---
    if use_tqdm:
        pbar.set_description("Finalizing mesh")
    if verbose:
        print("Finalizing mesh...", end='', flush=True)
    
    mask = mask.cpu().numpy()
    
    # Extract channels based on layout (BaseColor, Metallic, Roughness, Alpha)
    base_color = np.clip(attrs[..., attr_layout['base_color']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs[..., attr_layout['metallic']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs[..., attr_layout['roughness']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha = np.clip(attrs[..., attr_layout['alpha']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha_mode = 'OPAQUE'
    
    # Inpainting: fill gaps (dilation) to prevent black seams at UV boundaries
    mask_inv = (~mask).astype(np.uint8)
    base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = cv2.inpaint(alpha, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    
    # Create PBR material
    # Standard PBR packs Metallic and Roughness into Blue and Green channels
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode=alpha_mode,
        doubleSided=True if not remesh else False,
    )
    
    # --- Coordinate System Conversion & Final Object ---
    vertices_np = out_vertices.cpu().numpy()
    faces_np = out_faces.cpu().numpy()
    uvs_np = out_uvs.cpu().numpy()
    normals_np = out_normals.cpu().numpy()
    
    # Swap Y and Z axes, invert Y (common conversion for GLB compatibility)
    vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
    normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
    uvs_np[:, 1] = 1 - uvs_np[:, 1] # Flip UV V-coordinate
    
    textured_mesh = trimesh.Trimesh(
        vertices=vertices_np,
        faces=faces_np,
        vertex_normals=normals_np,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material)
    )
    
    if use_tqdm:
        pbar.update(1)
        pbar.close()
    if verbose:
        print("Done")
    
    return textured_mesh