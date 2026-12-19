"""O-Voxel mesh post-processing and GLB export (dual-backend: CUDA CuMesh + Open3D).

`to_glb()` automatically dispatches between:
  1. CUDA backend (`cumesh` + `nvdiffrast` + `flex_gemm`) when `vertices.device.type == 'cuda'`
     and all CUDA extensions are available.
  2. Open3D backend (`_to_glb_open3d`, `SYCL:0` / `CUDA:0` / `CPU:0`, controlled by
     `TRELLIS_MESH_DEVICE=auto|sycl|cuda|cpu`) on XPU, CPU, or when CUDA extensions are absent.

Open3D `_to_glb_open3d` Algorithm Workflow & Parameter Values (`remesh=False`):
  1. Initial Hole Fill (CPU VTK):
     - `fill_holes(hole_size=0.015)` (bounding-sphere radius `0.015` -> diameter `0.03`).
  2. Reference BVH (CPU Embree):
     - `RaycastingScene` on the pre-decimation mesh + unit face normals `orig_fn`.
  3. Two-Stage Parallel QEM Decimation & Cleanup (device-resident on `mesh_dev`):
     - Pre-QEM `repair_non_manifold_edges()` is intentionally omitted (matching `CuMesh`).
     - Stage 1 (if `F > 3 * decimation_target`):
       `simplify_quadric_decimation(3 * decimation_target, maximum_error=1.0,
       boundary_weight=10.0, lambda_edge_length=0.0, lambda_skinny=1e-6)` ->
       clean (`remove_duplicated_triangles`, `repair_non_manifold_edges`,
       `remove_small_connected_components(min_area=1e-6)`) -> `fill_holes(0.015)` -> clean.
     - Stage 2 (if `F > decimation_target`):
       `simplify_quadric_decimation(decimation_target, maximum_error=1.0,
       boundary_weight=10.0, lambda_edge_length=0.0, lambda_skinny=1e-6)` -> clean.
     - Final `fill_holes(0.015)` -> clean -> `orient_triangles(ref_fn)` (signed parity
       Union-Find + closed-shell volume + Embree closest-point ref normals for open shells) ->
       `remove_unreferenced_vertices()`.
  4. Semantic UV Parameterization:
     - `compute_charts(threshold_cone_half_angle_rad=pi/2, refine_iterations=0,
       global_iterations=1, smooth_strength=1.0)` -> `compute_uvatlas(size=texture_size,
       gutter=2.0, max_stretch=1/6, parallel_partitions=TRELLIS_UV_MAX_PARTS[12])`
       with `xatlas.parametrize` fallback.
     - `compute_vertex_normals(normalized=True, crease_angle_deg=35.0)` after UV unwrap,
       followed by `_split_uv_seams()`.
  5. Texture Baking & Export:
     - `bake_vertex_attr_textures` -> Embree `compute_closest_points` -> `open3d_grid_sample_3d`
       (`trilinear`) -> `cv2.inpaint` (`TELEA`, radius 3 albedo / 1 PBR) -> Y-up `trimesh` GLB.

CUDA `to_glb` Workflow (`remesh=False`):
  - `CuMesh::fill_holes(max_hole_perimeter=3e-2)` -> `cuBVH` -> `simplify(3*target)` ->
    cleanup (`remove_duplicate_faces`, `repair_non_manifold_edges`,
    `remove_small_connected_components(1e-5)`, `fill_holes(3e-2)`) -> `simplify(target)` ->
    cleanup -> `unify_face_orientations()` -> `uv_unwrap(compute_charts + xatlas)` ->
    `dr.rasterize` + `bvh.unsigned_distance` + `grid_sample_3d` -> `cv2.inpaint` -> GLB.
"""
import os
import time
from typing import *
from tqdm import tqdm
import numpy as np
import torch
import cv2
from PIL import Image
import trimesh
import trimesh.visual

LAST_TO_GLB_TIMINGS: Dict[str, float] = {}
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
    mesh_cluster_threshold_cone_half_angle_rad: float = np.radians(90.0),
    mesh_cluster_refine_iterations: int = 0,
    mesh_cluster_global_iterations: int = 1,
    mesh_cluster_smooth_strength: float = 1.0,
):
    import open3d as o3d
    from trellis2.utils.open3d_utils import (
        open3d_grid_sample_3d,
        torch_mesh_to_o3d_t,
    )

    device = coords.device
    cpu_dev = o3d.core.Device("CPU:0")
    mesh_dev_env = os.environ.get("TRELLIS_MESH_DEVICE", "").strip().lower()
    if mesh_dev_env in ("cpu", "cpu:0"):
        mesh_dev = cpu_dev
    elif mesh_dev_env in ("sycl", "sycl:0"):
        mesh_dev = o3d.core.Device("SYCL:0")
    elif device.type == "xpu":
        try:
            mesh_dev = o3d.core.Device("SYCL:0")
        except Exception:
            mesh_dev = cpu_dev
    else:
        mesh_dev = cpu_dev

    prof_enabled = os.environ.get("TRELLIS_PROFILE_TO_GLB", "0") == "1"
    timings = {}
    _t0 = time.perf_counter()

    def _mark(name: str):
        nonlocal _t0
        if prof_enabled:
            now = time.perf_counter()
            timings[name] = now - _t0
            _t0 = now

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
    _mark("1_init_fill_holes")
    if verbose:
        print(f"[Open3D] After filling holes: {orig_v_o3d.shape[0]} vertices, {orig_f_o3d.shape[0]} faces")
    if use_tqdm:
        pbar.update(1)

    # 2. Build Embree BVH (RaycastingScene) on original mesh
    if use_tqdm:
        pbar.set_description("Building BVH")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(orig_v_o3d, orig_f_o3d.to(o3d.core.uint32))
    _mark("2_build_bvh")
    if use_tqdm:
        pbar.update(1)

    # 3. Clean & simplify (CuMesh call order: no pre-QEM repair_non_manifold_edges!)
    if use_tqdm:
        pbar.set_description("Cleaning mesh")
    if remesh:
        res = min(int(grid_size.max().item()), 256)
        aabb_np = aabb.detach().cpu().numpy()
        lo, hi = aabb_np[0], aabb_np[1]
        lin = [np.linspace(lo[d], hi[d], res, dtype=np.float32) for d in range(3)]
        gz, gy, gx = np.meshgrid(lin[2], lin[1], lin[0], indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1)
        sdf = scene.compute_signed_distance(o3d.core.Tensor(pts, dtype=o3d.core.float32))
        iso = o3d.t.geometry.TriangleMesh.create_isosurfaces(sdf, [0.0])
        if iso.vertex.positions.shape[0] > 0 and iso.triangle.indices.shape[0] > 0:
            scale = (hi - lo) / float(res - 1)
            iso_v = iso.vertex.positions.numpy() * scale[None, :] + lo[None, :]
            t_mesh = o3d.t.geometry.TriangleMesh(cpu_dev)
            t_mesh.vertex.positions = o3d.core.Tensor(iso_v.astype(np.float32))
            t_mesh.triangle.indices = iso.triangle.indices.to(o3d.core.int32)
        _mark("3_remesh")

    orig_v_np = orig_v_o3d.numpy()
    orig_f_np = orig_f_o3d.numpy()
    _cr0 = np.cross(
        orig_v_np[orig_f_np[:, 1]] - orig_v_np[orig_f_np[:, 0]],
        orig_v_np[orig_f_np[:, 2]] - orig_v_np[orig_f_np[:, 0]],
    ).astype(np.float32)
    orig_fn = _cr0 / np.maximum(np.linalg.norm(_cr0, axis=1, keepdims=True), 1e-12)

    if mesh_dev != cpu_dev:
        t_mesh = t_mesh.to(mesh_dev)

    def _clean_tensor_mesh(tm):
        tm.remove_duplicated_triangles()
        tm.repair_non_manifold_edges()
        tm.remove_small_connected_components(1e-6, 0, True)

    def _fill_holes_tensor(tm, hole_size: float = 0.015):
        if int(tm.triangle.indices.shape[0]) == 0:
            return tm
        tm_cpu = tm if tm.device == cpu_dev else tm.to(cpu_dev)
        filled = tm_cpu.fill_holes(hole_size=hole_size).clone()
        return filled if mesh_dev == cpu_dev else filled.to(mesh_dev)

    if int(t_mesh.triangle.indices.shape[0]) > decimation_target * 3:
        t_mesh = t_mesh.simplify_quadric_decimation(
            int(decimation_target * 3),
            maximum_error=1.0,
            boundary_weight=10.0,
            lambda_edge_length=0.0,
            lambda_skinny=1e-6,
            max_passes=256,
        )
        _clean_tensor_mesh(t_mesh)
        t_mesh = _fill_holes_tensor(t_mesh, 0.015)
        _clean_tensor_mesh(t_mesh)
    _mark("4a_qem_3x")

    if int(t_mesh.triangle.indices.shape[0]) > decimation_target:
        t_mesh = t_mesh.simplify_quadric_decimation(
            int(decimation_target),
            maximum_error=1.0,
            boundary_weight=10.0,
            lambda_edge_length=0.0,
            lambda_skinny=1e-6,
            max_passes=256,
        )
        _clean_tensor_mesh(t_mesh)
    _mark("4b_qem_1x")

    t_mesh = _fill_holes_tensor(t_mesh, 0.015)
    _clean_tensor_mesh(t_mesh)
    _mark("4c_post_fill_clean")

    # Unify face orientations LAST via native parallel signed Union-Find + BVH ref normals
    v_cur_np = (t_mesh.vertex.positions if t_mesh.device == cpu_dev else t_mesh.vertex.positions.to(cpu_dev)).numpy()
    f_cur_np = (t_mesh.triangle.indices if t_mesh.device == cpu_dev else t_mesh.triangle.indices.to(cpu_dev)).numpy()
    if len(f_cur_np) > 0:
        centroids = ((v_cur_np[f_cur_np[:, 0]] + v_cur_np[f_cur_np[:, 1]] + v_cur_np[f_cur_np[:, 2]]) / 3.0).astype(np.float32)
        ans = scene.compute_closest_points(o3d.core.Tensor(centroids, dtype=o3d.core.float32))
        pids = np.clip(ans["primitive_ids"].numpy(), 0, max(0, len(orig_fn) - 1))
        ref_fn_t = o3d.core.Tensor(np.ascontiguousarray(orig_fn[pids], dtype=np.float32), dtype=o3d.core.float32, device=mesh_dev)
        t_mesh.orient_triangles(ref_fn_t)
    t_mesh.remove_unreferenced_vertices()
    _mark("4d_orient")

    if verbose:
        print(f"[Open3D] After cleanup: {t_mesh.vertex.positions.shape[0]} vertices, {t_mesh.triangle.indices.shape[0]} faces")
    if use_tqdm:
        pbar.update(1)

    # 4. UV Parameterization (ComputeCharts + ComputeUVAtlas global pack, with xatlas fallback)
    if use_tqdm:
        pbar.set_description("Parameterizing new mesh")
    t_mesh.compute_charts(
        threshold_cone_half_angle_rad=float(mesh_cluster_threshold_cone_half_angle_rad),
        refine_iterations=int(mesh_cluster_refine_iterations),
        global_iterations=int(mesh_cluster_global_iterations),
        smooth_strength=float(mesh_cluster_smooth_strength),
    )
    t_mesh_cpu = t_mesh if t_mesh.device == cpu_dev else t_mesh.to(cpu_dev)

    max_parts = int(os.environ.get("TRELLIS_UV_MAX_PARTS", "12"))
    try:
        t_mesh_cpu.compute_uvatlas(
            size=texture_size,
            gutter=2.0,
            max_stretch=1.0 / 6.0,
            parallel_partitions=max_parts,
            nthreads=0,
        )
        t_mesh_cpu.compute_vertex_normals(True, 35.0)
        v_raw = t_mesh_cpu.vertex.positions.numpy().copy()
        f_raw = t_mesh_cpu.triangle.indices.numpy().copy()
        n_raw = t_mesh_cpu.vertex.normals.numpy().copy()
        tri_uvs = t_mesh_cpu.triangle.texture_uvs.numpy().copy()
        vertices_np, faces_np, normals_np, uvs_np = _split_uv_seams(v_raw, f_raw, n_raw, tri_uvs)
    except Exception:
        import xatlas
        t_mesh_cpu.compute_vertex_normals(True, 35.0)
        v_clean = t_mesh_cpu.vertex.positions.numpy().copy()
        f_clean = t_mesh_cpu.triangle.indices.numpy().copy()
        n_clean = t_mesh_cpu.vertex.normals.numpy().copy()
        vmapping, x_faces, x_uvs = xatlas.parametrize(
            np.ascontiguousarray(v_clean, dtype=np.float32),
            np.ascontiguousarray(f_clean, dtype=np.uint32),
        )
        vertices_np = v_clean[vmapping].astype(np.float32)
        normals_np = n_clean[vmapping].astype(np.float32)
        faces_np = x_faces.astype(np.int32)
        uvs_np = x_uvs.astype(np.float32)
        tri_uvs = np.ascontiguousarray(uvs_np[faces_np], dtype=np.float32)
        t_mesh_cpu = o3d.t.geometry.TriangleMesh(cpu_dev)
        t_mesh_cpu.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(vertices_np, dtype=np.float32))
        t_mesh_cpu.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(faces_np, dtype=np.int64))
        t_mesh_cpu.triangle.texture_uvs = o3d.core.Tensor(tri_uvs, dtype=o3d.core.float32)
    t_mesh = t_mesh_cpu
    _mark("5_uv_unwrap")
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
    _mark("6a_bake_positions")

    if valid_pos_np.shape[0] > 0:
        closest = scene.compute_closest_points(o3d.core.Tensor(valid_pos_np, dtype=o3d.core.float32))
        proj_pos_np = closest["points"].numpy().copy()
        _mark("6b_bvh_closest_points")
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
        _mark("6c_grid_sample_3d")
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
    _mark("7a_inpaint")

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
    _mark("7b_material_and_mesh")
    if prof_enabled:
        global LAST_TO_GLB_TIMINGS
        LAST_TO_GLB_TIMINGS = dict(timings)
        total_s = sum(timings.values())
        print("[Open3D to_glb profile]")
        for k, v in timings.items():
            print(f"  {k:24s}: {v:7.3f}s ({100.0 * v / max(total_s, 1e-9):5.1f}%)")
        print(f"  {'TOTAL':24s}: {total_s:7.3f}s")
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
            mesh_cluster_threshold_cone_half_angle_rad=mesh_cluster_threshold_cone_half_angle_rad,
            mesh_cluster_refine_iterations=mesh_cluster_refine_iterations,
            mesh_cluster_global_iterations=mesh_cluster_global_iterations,
            mesh_cluster_smooth_strength=mesh_cluster_smooth_strength,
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