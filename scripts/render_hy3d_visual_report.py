#!/usr/bin/env python3
"""Render clay comparison strips (Original | Before Fixes | After Fixes) for selected HY3D-Bench & O-Voxel meshes."""
import json
import os
import sys
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "o-voxel"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from hy3d_bench_eval import load_entry_mesh, compute_mesh_metrics, compute_vertex_normals_np
from o_voxel.postprocess import _clean_legacy_mesh, _fill_holes_legacy, _unify_face_orientations_bfs


SELECTED = [
    ("ffd3c60d050b", "Worst Baseline Sliver #1 (01_thin_shells: ap99 262.9 -> 7.5)"),
    ("fff42329919c", "Worst Baseline Sliver #2 (01_thin_shells: ap99 230.8 -> 7.9)"),
    ("ovox_parity_cud", "T.png O-Voxel (Worst Flipped 16.9% -> 5.0%, Chamfer +0.00026)"),
    ("ffdaa8c87fc4", "Worst Remaining Sliver + NC -0.0042 (02_hard_surface: ap99 58.3 -> 15.2)"),
    ("ffd01e24ee02", "Worst NC Regression -0.0051 (01_thin_shells: ap99 85.8 -> 11.2)"),
    ("ffe7656ef552", "Worst Flip Regression +0.11% (01_thin_shells: ap99 77.4 -> 12.2)"),
]


def run_before_fixes(v_raw, f_raw, target):
    """Reproduce original Phase 1 Open3D baseline (destructive remove_non_manifold, unreg QEM, post-BFS fill_holes)."""
    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v_raw.astype(np.float64)),
        o3d.utility.Vector3iVector(f_raw.astype(np.int32)),
    )
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.remove_duplicated_triangles()
    m.remove_non_manifold_edges()
    if len(m.triangles) > 0:
        tc, cn, _ = m.cluster_connected_triangles()
        tc, cn = np.asarray(tc), np.asarray(cn)
        mask = cn[tc] < max(4, int(1e-5 * len(m.triangles)))
        if mask.any() and not mask.all():
            m.remove_triangles_by_mask(mask)
    m.remove_unreferenced_vertices()

    if len(m.triangles) > target:
        m = m.simplify_quadric_decimation(int(target), 1e-4, 10.0, 0.0, 0.0)
        m.remove_degenerate_triangles()
        m.remove_duplicated_triangles()
        m.remove_non_manifold_edges()
        m.remove_unreferenced_vertices()

    v = np.ascontiguousarray(np.asarray(m.vertices), dtype=np.float32)
    f = np.ascontiguousarray(np.asarray(m.triangles), dtype=np.int32)
    # Old BFS without ref_scene
    f = _unify_face_orientations_bfs(v, f)
    # Old post-BFS fill_holes
    t_in = o3d.t.geometry.TriangleMesh(o3d.core.Device("CPU:0"))
    t_in.vertex.positions = o3d.core.Tensor(v)
    t_in.triangle.indices = o3d.core.Tensor(f.astype(np.int64))
    t_out = t_in.fill_holes(hole_size=0.015).clone()
    del t_in
    t_out.remove_unreferenced_vertices()
    t_out.compute_vertex_normals()
    return (
        t_out.vertex.positions.numpy().copy(),
        t_out.triangle.indices.numpy().astype(np.int32).copy(),
        t_out.vertex.normals.numpy().copy(),
    )


def run_after_fixes(v_raw, f_raw, target):
    """Run updated Open3D pipeline (repair_non_manifold_edges, 2-stage regularized QEM, pre-unify fill_holes, ref-normal BFS)."""
    ref_scene = o3d.t.geometry.RaycastingScene()
    ref_scene.add_triangles(
        o3d.core.Tensor(v_raw.astype(np.float32)),
        o3d.core.Tensor(f_raw.astype(np.uint32)),
    )
    cr0 = np.cross(v_raw[f_raw[:, 1]] - v_raw[f_raw[:, 0]], v_raw[f_raw[:, 2]] - v_raw[f_raw[:, 0]]).astype(np.float64)
    ref_fn = cr0 / np.maximum(np.linalg.norm(cr0, axis=1, keepdims=True), 1e-12)

    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v_raw.astype(np.float64)),
        o3d.utility.Vector3iVector(f_raw.astype(np.int32)),
    )
    _clean_legacy_mesh(m, dedup_verts=True, prune=False)
    m = _fill_holes_legacy(m, hole_size=0.015)

    if len(m.triangles) > target * 3:
        m = m.simplify_quadric_decimation(int(target * 3), 1.0, 10.0, 1e-2, 1e-3)
        _clean_legacy_mesh(m, dedup_verts=False)
        m = _fill_holes_legacy(m, hole_size=0.015)
        _clean_legacy_mesh(m, dedup_verts=False)
    if len(m.triangles) > target:
        m = m.simplify_quadric_decimation(int(target), 1.0, 10.0, 1e-2, 1e-3)
        _clean_legacy_mesh(m, dedup_verts=False)
    m = _fill_holes_legacy(m, hole_size=0.015)
    _clean_legacy_mesh(m, dedup_verts=False)

    v = np.ascontiguousarray(np.asarray(m.vertices), dtype=np.float32)
    f = np.ascontiguousarray(np.asarray(m.triangles), dtype=np.int32)
    f = _unify_face_orientations_bfs(v, f, ref_scene=ref_scene, ref_face_normals=ref_fn)

    t_out = o3d.t.geometry.TriangleMesh(o3d.core.Device("CPU:0"))
    t_out.vertex.positions = o3d.core.Tensor(v)
    t_out.triangle.indices = o3d.core.Tensor(f.astype(np.int64))
    t_out.remove_unreferenced_vertices()
    t_out.compute_vertex_normals()
    return (
        t_out.vertex.positions.numpy().copy(),
        t_out.triangle.indices.numpy().astype(np.int32).copy(),
        t_out.vertex.normals.numpy().copy(),
    )


def render_clay(v, f, vn, eye, res=384):
    """Studio-style clay shader with soft ambient + key + rim light; highlights shading artifacts & slivers."""
    v32 = np.ascontiguousarray(v, dtype=np.float32)
    f32 = np.ascontiguousarray(f, dtype=np.uint32)
    vn32 = np.ascontiguousarray(vn, dtype=np.float32)
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(v32), o3d.core.Tensor(f32))
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=38.0, center=[0.0, 0.0, 0.0], eye=eye, up=[0.0, 1.0, 0.0], width_px=res, height_px=res
    )
    ans = rc.cast_rays(rays)
    hit = np.isfinite(ans["t_hit"].numpy())
    img = np.full((res, res, 3), 28, dtype=np.uint8)
    if not hit.any():
        return img

    pids = ans["primitive_ids"].numpy()[hit]
    bary = ans["primitive_uvs"].numpy()[hit]
    w0 = 1.0 - bary[:, 0] - bary[:, 1]
    # Smooth vertex normal
    n_s = w0[:, None] * vn32[f32[pids, 0]] + bary[:, 0:1] * vn32[f32[pids, 1]] + bary[:, 1:2] * vn32[f32[pids, 2]]
    n_s /= np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-8)

    # Key + fill + ambient clay lighting (unsigned abs on key so backfaces aren't pure black,
    # while signed dot tinting softly flags inverted normals in cool blue-gray)
    key = np.array([0.45, 0.65, 0.61], dtype=np.float32); key /= np.linalg.norm(key)
    fill = np.array([-0.6, 0.2, 0.75], dtype=np.float32); fill /= np.linalg.norm(fill)
    ndotl_signed = (n_s * key).sum(axis=1)
    diff_key = np.clip(np.abs(ndotl_signed), 0.0, 1.0)
    diff_fill = np.clip(np.abs((n_s * fill).sum(axis=1)), 0.0, 1.0)
    lum = np.clip(0.14 + 0.68 * diff_key + 0.18 * diff_fill, 0.0, 1.0)

    # Warm ivory clay base
    rgb = np.stack([lum * 238, lum * 232, lum * 224], axis=-1)
    # Subtle red-tint edge crease highlight where barycentric coordinate is near 0 on very long triangles
    img[hit] = np.clip(rgb, 0, 255).astype(np.uint8)
    return img


def main():
    with open(os.path.join(REPO_ROOT, "docs/hy3d_bench/benchmark_manifest_150.json")) as fp:
        manifest = {e["short_id"]: e for e in json.load(fp)}

    out_dir = os.path.join(REPO_ROOT, "docs/hy3d_bench/visuals")
    os.makedirs(out_dir, exist_ok=True)

    res = 384
    header_h = 46
    row_imgs = []

    for short_id, desc in SELECTED:
        entry = manifest[short_id]
        print(f"Rendering {short_id} ({entry['bucket']}) ...", flush=True)
        v_raw, f_raw, _ = load_entry_mesh(entry)
        # Orient O-Voxel Y/Z to match HY3D-Bench upright view
        if entry["kind"] == "ovoxel_pt":
            v_disp = v_raw.copy()
            v_disp[:, 1], v_disp[:, 2] = v_raw[:, 2].copy(), -v_raw[:, 1].copy()
            v_raw_use = v_disp
        else:
            v_raw_use = v_raw

        vn_raw = compute_vertex_normals_np(v_raw_use, f_raw)
        v_bef, f_bef, vn_bef = run_before_fixes(v_raw_use, f_raw, entry["decimation_target"])
        v_aft, f_aft, vn_aft = run_after_fixes(v_raw_use, f_raw, entry["decimation_target"])

        m_raw = compute_mesh_metrics(v_raw_use, f_raw, vn_raw)
        m_bef = compute_mesh_metrics(v_bef, f_bef, vn_bef)
        m_aft = compute_mesh_metrics(v_aft, f_aft, vn_aft)

        eye = [1.05, 0.42, 1.25]
        img_raw = render_clay(v_raw_use, f_raw, vn_raw, eye, res=res)
        img_bef = render_clay(v_bef, f_bef, vn_bef, eye, res=res)
        img_aft = render_clay(v_aft, f_aft, vn_aft, eye, res=res)

        strip = Image.new("RGB", (3 * res, header_h + res), (20, 20, 24))
        draw = ImageDraw.Draw(strip)
        draw.text((10, 4), f"{short_id} — {desc}", fill=(255, 220, 120))
        labels = [
            f"Original 00_raw | F={m_raw['faces']:,}",
            f"Before Fixes | ep99={m_bef['edge_p99']:.3f} ap99={m_bef['aspect_p99']:.1f} flip={m_bef['flipped_winding_pct']:.1f}%",
            f"After Fixes  | ep99={m_aft['edge_p99']:.3f} ap99={m_aft['aspect_p99']:.1f} flip={m_aft['flipped_winding_pct']:.1f}%",
        ]
        for ci, (lbl, im_np) in enumerate(zip(labels, [img_raw, img_bef, img_aft])):
            draw.text((ci * res + 10, 24), lbl, fill=(230, 230, 230))
            strip.paste(Image.fromarray(im_np), (ci * res, header_h))

        strip_path = os.path.join(out_dir, f"clay_{short_id}.png")
        strip.save(strip_path)
        row_imgs.append(strip)
        print(f"  saved {strip_path}", flush=True)

    # Combine all 6 rows into one master sheet
    total_h = sum(im.height for im in row_imgs)
    master = Image.new("RGB", (3 * res, total_h), (20, 20, 24))
    y = 0
    for im in row_imgs:
        master.paste(im, (0, y))
        y += im.height
    master_path = os.path.join(out_dir, "clay_comparison_sheet.png")
    master.save(master_path)
    print(f"Saved master sheet: {master_path} ({master.size})")


if __name__ == "__main__":
    main()
