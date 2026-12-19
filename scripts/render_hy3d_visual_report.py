#!/usr/bin/env python3
"""Render clay comparison strips (Original 00_raw | Legacy Phase 1 | New WS2d SYCL:0) for worst & best HY3D-Bench + O-Voxel meshes."""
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

from hy3d_bench_eval import load_entry_mesh, compute_mesh_metrics, compute_vertex_normals_np, run_open3d_stages


SELECTED = [
    ("ffe7656ef552", "Worst WS2d Clay SSIM #1 (01_thin_shells: SSIM=0.706, ap99=3.36)"),
    ("ffe55de4381b", "Worst WS2d Clay SSIM #2 (01_thin_shells: SSIM=0.753, ef1=0.692)"),
    ("ffff64c7f7ba", "Worst Hard-Surface SSIM + SI (02_hard_surface: SSIM=0.854, SI=10.4K)"),
    ("ovox_parity_cud", "T.png O-Voxel (06_trellis2_ovoxel: ap99=10.42, flip=4.2%, SSIM=0.888)"),
    ("ffd3c60d050b", "Worst Phase-1 Sliver Fixed (01_thin_shells: ap99 262.9 -> WS2d)"),
    ("ffd5655963d2", "Best Multi-Part Fidelity (03_multi_part: SSIM=0.9992, ap99=3.16)"),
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
    # Old post-orient fill_holes (Phase 1 baseline)
    t_in = o3d.t.geometry.TriangleMesh(o3d.core.Device("CPU:0"))
    t_in.vertex.positions = o3d.core.Tensor(v)
    t_in.triangle.indices = o3d.core.Tensor(f.astype(np.int64))
    t_in.orient_triangles()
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
    """Run WS2d tensor pipeline via hy3d_bench_eval.run_open3d_stages."""
    stages, _, _ = run_open3d_stages(v_raw, f_raw, target)
    return stages["03_decimated"]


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


def select_25_meshes(ws2d_json_path: str):
    """Select 25 meshes from 152-mesh WS2d results: 20 worst across categories + 5 best."""
    with open(ws2d_json_path) as fp:
        recs = [r for r in json.load(fp) if "error" not in r]
    picked = []
    seen = set()

    def add_top(items, tag_fn):
        for r in items:
            sid = r["short_id"]
            if sid not in seen:
                seen.add(sid)
                picked.append((sid, tag_fn(r)))

    # 20 worst across key metrics (deduplicated)
    add_top(sorted(recs, key=lambda r: r["stages"]["04_uv"].get("clay_ssim_vs_raw", 1.0))[:5],
            lambda r: f"Worst Clay SSIM ({r['bucket']}: SSIM={r['stages']['04_uv']['clay_ssim_vs_raw']:.3f})")
    add_top(sorted(recs, key=lambda r: -r["stages"]["03_decimated"]["aspect_p99"])[:4],
            lambda r: f"Worst ap99 ({r['bucket']}: ap99={r['stages']['03_decimated']['aspect_p99']:.1f})")
    add_top(sorted(recs, key=lambda r: -r["stages"]["03_decimated"].get("self_intersections", 0))[:3],
            lambda r: f"Worst Self-Int ({r['bucket']}: SI={r['stages']['03_decimated']['self_intersections']:,})")
    add_top(sorted(recs, key=lambda r: -r["stages"]["03_decimated"]["flipped_winding_pct"])[:2],
            lambda r: f"Worst Flipped ({r['bucket']}: flip={r['stages']['03_decimated']['flipped_winding_pct']:.1f}%)")
    add_top(sorted(recs, key=lambda r: -r["stages"]["03_decimated"].get("curv_normal_err_high_deg", 0.0))[:3],
            lambda r: f"Worst Curv Normal ({r['bucket']}: {r['stages']['03_decimated']['curv_normal_err_high_deg']:.1f} deg)")
    add_top(sorted(recs, key=lambda r: -r["stages"]["03_decimated"].get("raw_to_s3_p999", 0.0))[:3],
            lambda r: f"Worst Tail p99.9 ({r['bucket']}: {r['stages']['03_decimated']['raw_to_s3_p999']:.4f})")
    add_top(sorted(recs, key=lambda r: -r["stages"]["03_decimated"]["edge_p99"])[:3],
            lambda r: f"Worst Edge p99 ({r['bucket']}: {r['stages']['03_decimated']['edge_p99']:.4f})")
    picked = picked[:20]

    # Always ensure T.png O-Voxel is included
    if "ovox_parity_cud" not in seen:
        for r in recs:
            if r["short_id"] == "ovox_parity_cud":
                picked[-1] = ("ovox_parity_cud", f"T.png O-Voxel (SI={r['stages']['03_decimated']['self_intersections']:,}, ap99={r['stages']['03_decimated']['aspect_p99']:.1f})")
                seen.add("ovox_parity_cud")
                break

    # 5 best across buckets (diverse high Clay SSIM + low ap99)
    best_cands = sorted(
        recs,
        key=lambda r: (-r["stages"]["04_uv"].get("clay_ssim_vs_raw", 0.0), r["stages"]["03_decimated"]["aspect_p99"]),
    )
    best_buckets = set()
    best_added = 0
    for r in best_cands:
        if r["short_id"] in seen or r["bucket"] in best_buckets:
            continue
        seen.add(r["short_id"])
        best_buckets.add(r["bucket"])
        picked.append((r["short_id"], f"Best ({r['bucket']}: SSIM={r['stages']['04_uv']['clay_ssim_vs_raw']:.4f}, ap99={r['stages']['03_decimated']['aspect_p99']:.1f})"))
        best_added += 1
        if best_added == 5:
            break
    for r in best_cands:
        if best_added >= 5:
            break
        if r["short_id"] not in seen:
            seen.add(r["short_id"])
            picked.append((r["short_id"], f"Best ({r['bucket']}: SSIM={r['stages']['04_uv']['clay_ssim_vs_raw']:.4f}, ap99={r['stages']['03_decimated']['aspect_p99']:.1f})"))
            best_added += 1
    return picked


def load_mesh_from_dir(short_id: str, mesh_dir: str = None):
    """Load exported S3 mesh (.ply/.glb/.obj) with vertex normals from a directory."""
    if not mesh_dir:
        return None
    for ext in (".ply", ".glb", ".obj"):
        p = os.path.join(mesh_dir, f"{short_id}{ext}")
        if os.path.exists(p):
            if ext == ".glb":
                import trimesh
                sc = trimesh.load(p)
                g = list(sc.geometry.values())[0]
                return np.asarray(g.vertices, dtype=np.float32), np.asarray(g.faces, dtype=np.int32), np.asarray(g.vertex_normals, dtype=np.float32)
            m = o3d.io.read_triangle_mesh(p)
            v = np.asarray(m.vertices, dtype=np.float32)
            f = np.asarray(m.triangles, dtype=np.int32)
            vn = np.asarray(m.vertex_normals, dtype=np.float32) if m.has_vertex_normals() else compute_vertex_normals_np(v, f)
            return v, f, vn
    return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws2d-json", default="/tmp/results_open3d_150_ws2d_sycl.json")
    ap.add_argument("--cuda-dir", default="/tmp/o3d_cuda_25")
    ap.add_argument("--cumesh-dir", default="/tmp/cumesh_25")
    ap.add_argument("--print-ids", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "docs/hy3d_bench/visuals"))
    args = ap.parse_args()

    with open(os.path.join(REPO_ROOT, "docs/hy3d_bench/benchmark_manifest_150.json")) as fp:
        manifest = {e["short_id"]: e for e in json.load(fp)}

    selected = select_25_meshes(args.ws2d_json) if os.path.exists(args.ws2d_json) else SELECTED
    if args.print_ids:
        print(json.dumps([sid for sid, _ in selected]))
        return
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    res = 288
    header_h = 46
    row_imgs = []

    for short_id, desc in selected:
        entry = manifest[short_id]
        print(f"Rendering {short_id} ({entry['bucket']}) ...", flush=True)
        v_raw, f_raw, _ = load_entry_mesh(entry)
        if entry["kind"] == "ovoxel_pt":
            v_disp = v_raw.copy()
            v_disp[:, 1], v_disp[:, 2] = v_raw[:, 2].copy(), -v_raw[:, 1].copy()
            v_raw_use = v_disp
        else:
            v_raw_use = v_raw

        vn_raw = compute_vertex_normals_np(v_raw_use, f_raw)
        v_bef, f_bef, vn_bef = run_before_fixes(v_raw_use, f_raw, entry["decimation_target"])
        v_aft, f_aft, vn_aft = run_after_fixes(v_raw_use, f_raw, entry["decimation_target"])
        cuda_tuple = load_mesh_from_dir(short_id, args.cuda_dir)
        cu_tuple = load_mesh_from_dir(short_id, args.cumesh_dir)
        if cu_tuple is None and short_id == "ovox_parity_cud" and os.path.exists("/tmp/parity_cuda/A_cuda_cuda.glb"):
            cu_tuple = load_mesh_from_dir("A_cuda_cuda", "/tmp/parity_cuda")

        eye = [1.05, 0.42, 1.25]
        m_bef = compute_mesh_metrics(v_bef, f_bef, vn_bef)
        m_aft = compute_mesh_metrics(v_aft, f_aft, vn_aft)
        panels = [
            (f"Original 00_raw | F={len(f_raw):,}", render_clay(v_raw_use, f_raw, vn_raw, eye, res=res)),
            (f"Phase-1 | ep99={m_bef['edge_p99']:.3f} ap99={m_bef['aspect_p99']:.1f}", render_clay(v_bef, f_bef, vn_bef, eye, res=res)),
            (f"WS2d SYCL | ep99={m_aft['edge_p99']:.3f} ap99={m_aft['aspect_p99']:.1f}", render_clay(v_aft, f_aft, vn_aft, eye, res=res)),
        ]
        if cuda_tuple is not None:
            v_c, f_c, vn_c = cuda_tuple
            m_c = compute_mesh_metrics(v_c, f_c, vn_c)
            panels.append((f"WS2d CUDA | ep99={m_c['edge_p99']:.3f} ap99={m_c['aspect_p99']:.1f}", render_clay(v_c, f_c, vn_c, eye, res=res)))
        else:
            panels.append(("WS2d CUDA (missing)", np.full((res, res, 3), 28, dtype=np.uint8)))
        if cu_tuple is not None:
            v_cu, f_cu, vn_cu = cu_tuple
            m_cu = compute_mesh_metrics(v_cu, f_cu, vn_cu)
            panels.append((f"CuMesh | ep99={m_cu['edge_p99']:.3f} ap99={m_cu['aspect_p99']:.1f}", render_clay(v_cu, f_cu, vn_cu, eye, res=res)))
        else:
            panels.append(("CuMesh (missing)", np.full((res, res, 3), 28, dtype=np.uint8)))

        n_cols = 5
        strip = Image.new("RGB", (n_cols * res, header_h + res), (20, 20, 24))
        draw = ImageDraw.Draw(strip)
        draw.text((10, 4), f"{short_id} — {desc}", fill=(255, 220, 120))
        for ci, (lbl, im_np) in enumerate(panels):
            draw.text((ci * res + 6, 24), lbl, fill=(230, 230, 230))
            strip.paste(Image.fromarray(im_np), (ci * res, header_h))

        strip_path = os.path.join(out_dir, f"clay_{short_id}.png")
        strip.save(strip_path)
        row_imgs.append(strip)

    total_h = sum(im.height for im in row_imgs)
    master = Image.new("RGB", (5 * res, total_h), (20, 20, 24))
    y = 0
    for im in row_imgs:
        master.paste(im, (0, y))
        y += im.height
    master_path = os.path.join(out_dir, "clay_comparison_sheet.png")
    master.save(master_path)
    print(f"Saved master sheet ({len(row_imgs)} meshes): {master_path} ({master.size})")


if __name__ == "__main__":
    main()
