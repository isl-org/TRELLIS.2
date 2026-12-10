"""Quantitative & visual quality comparison for 2x2 CUDA vs XPU TRELLIS.2 ablation.

Variants:
  A: CUDA neural + CUDA to_glb (reference)
  B: XPU neural  + CUDA to_glb (isolates neural port parity)
  C: CUDA neural + Open3D to_glb (isolates Open3D postprocessing parity)
  D: XPU neural  + Open3D to_glb (end-to-end XPU)
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import numpy as np
import torch
import trimesh
import open3d as o3d
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from hy3d_bench_eval import (
    compute_face_curvature_deg,
    compute_mesh_metrics,
    compute_uv_metrics,
    compute_vertex_normals_np,
    compute_view_metrics,
    sample_surface_points_and_normals,
    surface_distance_metrics,
)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def eval_neural_stages(cuda_dir: str, xpu_dir: str) -> dict:
    res = {}
    c_cond = torch.load(os.path.join(cuda_dir, "cond_512.pt"), map_location="cpu", weights_only=False)
    x_cond = torch.load(os.path.join(xpu_dir, "cond_512.pt"), map_location="cpu", weights_only=False)
    diff = (c_cond.float() - x_cond.float()).abs()
    res["cond_512"] = {
        "cos_sim": cos_sim(c_cond, x_cond),
        "mae": float(diff.mean().item()),
        "max_abs": float(diff.max().item()),
    }

    c_zs = torch.load(os.path.join(cuda_dir, "z_s.pt"), map_location="cpu", weights_only=False)
    x_zs = torch.load(os.path.join(xpu_dir, "z_s.pt"), map_location="cpu", weights_only=False)
    diff_z = (c_zs.float() - x_zs.float()).abs()
    res["z_s"] = {
        "cos_sim": cos_sim(c_zs, x_zs),
        "mae": float(diff_z.mean().item()),
        "max_abs": float(diff_z.max().item()),
    }

    c_coords = torch.load(os.path.join(cuda_dir, "coords.pt"), map_location="cpu", weights_only=False).numpy()
    x_coords = torch.load(os.path.join(xpu_dir, "coords.pt"), map_location="cpu", weights_only=False).numpy()
    c_set = {tuple(row.tolist()) for row in c_coords}
    x_set = {tuple(row.tolist()) for row in x_coords}
    inter = c_set & x_set
    union = c_set | x_set
    res["coords"] = {
        "cuda_count": len(c_set),
        "xpu_count": len(x_set),
        "intersection": len(inter),
        "union": len(union),
        "iou": len(inter) / max(1, len(union)),
    }

    for name in ("shape_slat", "tex_slat"):
        cd = torch.load(os.path.join(cuda_dir, f"{name}.pt"), map_location="cpu", weights_only=False)
        xd = torch.load(os.path.join(xpu_dir, f"{name}.pt"), map_location="cpu", weights_only=False)
        c_map = {tuple(r.tolist()): i for i, r in enumerate(cd["coords"].numpy())}
        x_map = {tuple(r.tolist()): i for i, r in enumerate(xd["coords"].numpy())}
        common = sorted(set(c_map.keys()) & set(x_map.keys()))
        cf = cd["feats"][[c_map[k] for k in common]].float()
        xf = xd["feats"][[x_map[k] for k in common]].float()
        d = (cf - xf).abs()
        res[name] = {
            "common_voxels": len(common),
            "cos_sim": cos_sim(cf, xf),
            "mae": float(d.mean().item()),
            "cuda_mean_std": [float(cf.mean().item()), float(cf.std().item())],
            "xpu_mean_std": [float(xf.mean().item()), float(xf.std().item())],
        }

    # Raw mesh surface Chamfer distance (100K sampled points)
    c_raw = torch.load(os.path.join(cuda_dir, "raw_mesh.pt"), map_location="cpu", weights_only=False)
    x_raw = torch.load(os.path.join(xpu_dir, "raw_mesh.pt"), map_location="cpu", weights_only=False)
    pts_c = sample_surface_points(c_raw["vertices"].numpy(), c_raw["faces"].numpy(), 100000, seed=0)
    pts_x = sample_surface_points(x_raw["vertices"].numpy(), x_raw["faces"].numpy(), 100000, seed=1)
    res["raw_mesh"] = {
        "cuda_verts_faces": [int(c_raw["vertices"].shape[0]), int(c_raw["faces"].shape[0])],
        "xpu_verts_faces": [int(x_raw["vertices"].shape[0]), int(x_raw["faces"].shape[0])],
        **chamfer_and_hausdorff(pts_c, pts_x),
    }
    return res


def sample_surface_points(vertices: np.ndarray, faces: np.ndarray, n_pts: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v0 = vertices[faces[:, 0]].astype(np.float64)
    v1 = vertices[faces[:, 1]].astype(np.float64)
    v2 = vertices[faces[:, 2]].astype(np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / np.maximum(areas.sum(), 1e-12)
    tri_idx = rng.choice(len(faces), size=n_pts, p=probs)
    r1 = np.sqrt(rng.random(n_pts))[:, None]
    r2 = rng.random(n_pts)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    return pts.astype(np.float32)


def chamfer_and_hausdorff(pts_a: np.ndarray, pts_b: np.ndarray) -> dict:
    tree_a = cKDTree(pts_a)
    tree_b = cKDTree(pts_b)
    d_ab, _ = tree_b.query(pts_a, workers=-1)
    d_ba, _ = tree_a.query(pts_b, workers=-1)
    return {
        "chamfer_l1_mean": float(0.5 * (d_ab.mean() + d_ba.mean())),
        "chamfer_l2_rms": float(np.sqrt(0.5 * ((d_ab ** 2).mean() + (d_ba ** 2).mean()))),
        "hausdorff_p99": float(max(np.percentile(d_ab, 99), np.percentile(d_ba, 99))),
        "hausdorff_max": float(max(d_ab.max(), d_ba.max())),
    }


def run_gltf_validator(path: str) -> dict:
    """Run Khronos gltf_validator if installed on PATH."""
    exe = shutil.which("gltf_validator") or shutil.which("gltf-validator")
    if not exe:
        return {"status": "not_installed"}
    try:
        proc = subprocess.run([exe, "-o", path], capture_output=True, text=True, timeout=60)
        data = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
        issues = data.get("issues", {})
        return {
            "status": "ok" if issues.get("numErrors", 0) == 0 else "errors",
            "errors": int(issues.get("numErrors", 0)),
            "warnings": int(issues.get("numWarnings", 0)),
            "hints": int(issues.get("numHints", 0)),
        }
    except Exception as e:
        return {"status": f"error: {e}"}


def inspect_glb(path: str, check_self_intersections: bool = False) -> tuple:
    scene = trimesh.load(path)
    g = list(scene.geometry.values())[0]
    v = np.asarray(g.vertices, dtype=np.float32)
    f = np.asarray(g.faces, dtype=np.uint32)
    vn = np.asarray(g.vertex_normals, dtype=np.float32)
    uv = np.asarray(g.visual.uv, dtype=np.float32)
    albedo = np.array(g.visual.material.baseColorTexture)[..., :3]
    mr = np.array(g.visual.material.metallicRoughnessTexture)

    # Welded mesh for topology/manifold checks (GLB splits vertices at UV seams)
    m_weld = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    m_weld.remove_duplicated_vertices()
    v_w = np.asarray(m_weld.vertices, dtype=np.float64)
    f_w = np.asarray(m_weld.triangles, dtype=np.int32)
    mesh_m = compute_mesh_metrics(v_w, f_w, check_self_intersections=check_self_intersections)
    uv_m = compute_uv_metrics(f.astype(np.int32), uv, v_3d=v)

    norms = np.linalg.norm(vn, axis=1)
    non_unit_normals = int(np.sum(np.abs(norms - 1.0) > 1e-4))
    e0 = v[f[:, 1]] - v[f[:, 0]]
    e1 = v[f[:, 2]] - v[f[:, 0]]
    fn = np.cross(e0, e1)
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vdot = (vn[f[:, 0]] * fn_u).sum(axis=1)

    m_t = o3d.t.io.read_triangle_mesh(path)
    o3d_tex = {k: list(t.as_tensor().shape) for k, t in m_t.material.texture_maps.items()} if m_t.material.is_valid() else {}

    stats = {
        "file_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
        "verts": int(len(v)),
        "faces": int(len(f)),
        "welded_verts": int(len(v_w)),
        "components": mesh_m["components"],
        "non_manifold_edges": mesh_m["non_manifold_edges"],
        "non_manifold_vertices": mesh_m["non_manifold_vertices"],
        "boundary_edges": mesh_m["boundary_edges"],
        "self_intersections": mesh_m["self_intersections"],
        "degenerate_faces": mesh_m["degenerate_faces"],
        "non_unit_normals": non_unit_normals,
        "flipped_winding_pct": round(100.0 * float((vdot < 0).mean()), 2),
        "min_angle_p01_deg": mesh_m["min_angle_p01_deg"],
        "min_angle_min_deg": mesh_m["min_angle_min_deg"],
        "edge_p50_p95_p99_max": [mesh_m["edge_p50"], mesh_m["edge_p95"], mesh_m["edge_p99"], mesh_m["edge_max"]],
        "aspect_p50_p95_p99": [mesh_m["aspect_p50"], mesh_m["aspect_p95"], mesh_m["aspect_p99"]],
        "sliver_pct": mesh_m["sliver_pct"],
        "sharp_edge_ratio": mesh_m["sharp_edge_ratio"],
        **uv_m,
        "gltf_validator": run_gltf_validator(path),
        "o3d_loaded_textures": o3d_tex,
    }
    return stats, (v, f, vn, uv, albedo, mr)


def render_raw_mesh_views(v: np.ndarray, f: np.ndarray, eyes, res: int = 512, fov: float = 40.0) -> dict:
    """Render clay & normal maps for untextured high-res raw mesh (00_raw) using the same camera rig."""
    v32 = np.ascontiguousarray(v, dtype=np.float32)
    f32 = np.ascontiguousarray(f, dtype=np.uint32)
    vn = compute_vertex_normals_np(v32, f32.astype(np.int32))
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(v32), o3d.core.Tensor(f32))
    light = np.array([0.4, 0.6, 0.7], dtype=np.float32)
    light /= np.linalg.norm(light)

    out = {"clay": [], "normal": [], "mask": []}
    for eye in eyes:
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            fov_deg=fov, center=[0, 0, 0], eye=eye, up=[0, 1, 0], width_px=res, height_px=res
        )
        ans = rc.cast_rays(rays)
        hit = np.isfinite(ans["t_hit"].numpy())
        pids = ans["primitive_ids"].numpy()[hit]
        bary = ans["primitive_uvs"].numpy()[hit]
        w0 = 1.0 - bary[:, 0] - bary[:, 1]
        n_s = w0[:, None] * vn[f32[pids, 0]] + bary[:, 0:1] * vn[f32[pids, 1]] + bary[:, 1:2] * vn[f32[pids, 2]]
        n_s /= np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-8)

        img_clay = np.zeros((res, res, 3), dtype=np.uint8)
        ndotl = np.clip(np.abs((n_s * light).sum(axis=1)), 0.0, 1.0)
        img_clay[hit] = (ndotl[:, None] * 255).astype(np.uint8)

        img_norm = np.zeros((res, res, 3), dtype=np.uint8)
        img_norm[hit] = (np.clip(n_s * 0.5 + 0.5, 0.0, 1.0) * 255).astype(np.uint8)

        out["clay"].append(img_clay)
        out["normal"].append(img_norm)
        out["mask"].append(hit)
    return out


def render_views(mesh_tuple, eyes, res: int = 512, fov: float = 40.0) -> dict:
    v, f, vn, uv, albedo, mr = mesh_tuple
    H, W = albedo.shape[:2]
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(f))
    light = np.array([0.4, 0.6, 0.7], dtype=np.float32)
    light /= np.linalg.norm(light)

    out = {"albedo": [], "clay": [], "normal": [], "mask": []}
    for eye in eyes:
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            fov_deg=fov, center=[0, 0, 0], eye=eye, up=[0, 1, 0], width_px=res, height_px=res
        )
        ans = rc.cast_rays(rays)
        hit = np.isfinite(ans["t_hit"].numpy())
        pids = ans["primitive_ids"].numpy()[hit]
        bary = ans["primitive_uvs"].numpy()[hit]
        w0 = 1.0 - bary[:, 0] - bary[:, 1]

        # Interpolate UV and sample albedo (trimesh OpenGL UV: v=1 top, v=0 bottom)
        tri_uv = uv[f[pids]]
        hit_uv = w0[:, None] * tri_uv[:, 0] + bary[:, 0:1] * tri_uv[:, 1] + bary[:, 1:2] * tri_uv[:, 2]
        px = np.clip((np.clip(hit_uv[:, 0], 0, 1) * (W - 1)).astype(np.int32), 0, W - 1)
        py = np.clip(((1.0 - np.clip(hit_uv[:, 1], 0, 1)) * (H - 1)).astype(np.int32), 0, H - 1)

        img_albedo = np.zeros((res, res, 3), dtype=np.uint8)
        img_albedo[hit] = albedo[py, px]

        # Smooth vertex normal
        n_s = w0[:, None] * vn[f[pids, 0]] + bary[:, 0:1] * vn[f[pids, 1]] + bary[:, 1:2] * vn[f[pids, 2]]
        n_s /= np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-8)

        img_clay = np.zeros((res, res, 3), dtype=np.uint8)
        ndotl = np.clip(np.abs((n_s * light).sum(axis=1)), 0.0, 1.0)
        img_clay[hit] = (ndotl[:, None] * 255).astype(np.uint8)

        img_norm = np.zeros((res, res, 3), dtype=np.uint8)
        img_norm[hit] = (np.clip(n_s * 0.5 + 0.5, 0.0, 1.0) * 255).astype(np.uint8)

        out["albedo"].append(img_albedo)
        out["clay"].append(img_clay)
        out["normal"].append(img_norm)
        out["mask"].append(hit)
    return out


def image_metrics(imgs_a, imgs_b) -> dict:
    a_f = [a.astype(np.float32) / 255.0 for a in imgs_a]
    b_f = [b.astype(np.float32) / 255.0 for b in imgs_b]
    vm = compute_view_metrics(a_f, b_f)
    maes = [float(np.mean(np.abs(a - b))) for a, b in zip(a_f, b_f)]
    return {
        "psnr_db": vm["psnr"],
        "ssim": vm["ssim"],
        "edge_f1": vm["edge_f1"],
        "mae": round(float(np.mean(maes)), 4),
    }


def make_contact_sheet(renders_by_key, keys, labels, mode: str, view_indices, out_path: str):
    res = renders_by_key[keys[0]][mode][0].shape[0]
    header_h = 36
    cols = len(keys)
    rows = len(view_indices)
    canvas = Image.new("RGB", (cols * res, header_h + rows * res), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for ci, (k, lbl) in enumerate(zip(keys, labels)):
        draw.text((ci * res + 12, 10), lbl, fill=(240, 240, 240))
        for ri, vi in enumerate(view_indices):
            img = Image.fromarray(renders_by_key[k][mode][vi])
            canvas.paste(img, (ci * res, header_h + ri * res))
    canvas.save(out_path)


def eval_glbs_vs_raw(raw_pt: str, glb_map: dict, out_json: str, check_si: bool = False, res: int = 512):
    """Evaluate one or more GLBs directly against the high-res 00_raw O-Voxel mesh (plus pairwise if >=2)."""
    raw_d = torch.load(raw_pt, map_location="cpu", weights_only=False)
    v_raw = raw_d["vertices"].float().numpy()
    f_raw = raw_d["faces"].int().numpy()
    # Apply the same Y-up rotation as to_glb (z -> -y, y -> z) so GLB and raw_mesh align!
    v_raw_yup = np.stack([v_raw[:, 0], v_raw[:, 2], -v_raw[:, 1]], axis=1).astype(np.float32)

    m_raw = compute_mesh_metrics(v_raw_yup, f_raw, check_self_intersections=False)
    curv_raw_faces = compute_face_curvature_deg(v_raw_yup, f_raw)
    pts_raw, fn_raw, curv_raw = sample_surface_points_and_normals(
        v_raw_yup, f_raw, n_pts=100000, seed=0, face_curv=curv_raw_faces
    )

    eyes = []
    for i in range(8):
        ang = 2.0 * np.pi * i / 8.0
        eyes.append([float(1.65 * np.sin(ang)), 0.28, float(1.65 * np.cos(ang))])
    raw_renders = render_raw_mesh_views(v_raw_yup, f_raw, eyes, res=res)

    glb_stats = {}
    vs_raw = {}
    renders = {}
    pts_map = {}
    for label, path in glb_map.items():
        stats, mesh_tuple = inspect_glb(path, check_self_intersections=check_si)
        v_g, f_g = mesh_tuple[0], mesh_tuple[1].astype(np.int32)
        stats["components_delta_vs_raw"] = int(stats["components"] - m_raw["components"])
        stats["sharp_edge_retention_vs_raw"] = (
            round(stats["sharp_edge_ratio"] / m_raw["sharp_edge_ratio"], 3)
            if m_raw["sharp_edge_ratio"] > 1e-4 else 1.0
        )
        glb_stats[label] = stats

        pts_g, fn_g = sample_surface_points_and_normals(v_g, f_g, n_pts=100000, seed=10)
        pts_map[label] = (pts_g, fn_g)
        d_raw = surface_distance_metrics(pts_g, fn_g, pts_raw, fn_raw, curv_b=curv_raw)
        renders[label] = render_views(mesh_tuple, eyes, res=res)
        img_vs_raw = {
            mode: image_metrics(renders[label][mode], raw_renders[mode])
            for mode in ("clay", "normal")
        }
        vs_raw[label] = {"geom": d_raw, "views": img_vs_raw}

    pairwise = {}
    labels = list(glb_map.keys())
    if len(labels) >= 2:
        ref = labels[0]
        for other in labels[1:]:
            pairwise[f"{ref}_vs_{other}"] = {
                "geom": surface_distance_metrics(pts_map[other][0], pts_map[other][1], pts_map[ref][0], pts_map[ref][1]),
                "views": {
                    mode: image_metrics(renders[ref][mode], renders[other][mode])
                    for mode in ("albedo", "clay", "normal")
                },
            }

    out = {
        "raw_mesh": {
            "path": raw_pt,
            "verts": m_raw["verts"],
            "faces": m_raw["faces"],
            "components": m_raw["components"],
            "sharp_edge_ratio": m_raw["sharp_edge_ratio"],
        },
        "glb_stats": glb_stats,
        "vs_raw": vs_raw,
        "pairwise": pairwise,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as fp:
            json.dump(out, fp, indent=2)
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-pt", default=None, help="Path to 00_raw O-Voxel raw_mesh.pt for direct raw-GT eval.")
    ap.add_argument("--glbs", nargs="+", default=None, help="label=path pairs (e.g. A_cumesh=/tmp/parity_cuda/A_cuda_cuda.glb)")
    ap.add_argument("--out-json", default="/tmp/parity_summary.json")
    ap.add_argument("--check-si", action="store_true")
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()

    if args.raw_pt and args.glbs:
        glb_map = {}
        for item in args.glbs:
            k, p = item.split("=", 1)
            glb_map[k] = p
        eval_glbs_vs_raw(args.raw_pt, glb_map, args.out_json, check_si=args.check_si, res=args.res)
        return

    cuda_dir = "/tmp/parity_cuda"
    xpu_dir = "/tmp/parity_xpu"
    out_docs = "/home/ssheorey/code/TRELLIS.2/docs"
    os.makedirs(out_docs, exist_ok=True)

    print("=== 1. Neural Stage-by-Stage Parity ===")
    neural = eval_neural_stages(cuda_dir, xpu_dir)
    print(json.dumps(neural, indent=2))

    glb_paths = {
        "A": os.path.join(cuda_dir, "A_cuda_cuda.glb"),
        "B": os.path.join(cuda_dir, "B_xpu_cuda.glb"),
        "C": os.path.join(xpu_dir, "C_cuda_open3d.glb"),
        "D": os.path.join(xpu_dir, "D_xpu_open3d.glb"),
    }

    print("\n=== 2. GLB Topology, Normals & Open3D Load ===")
    glb_stats = {}
    meshes = {}
    pts = {}
    for k, p in glb_paths.items():
        glb_stats[k], meshes[k] = inspect_glb(p, check_self_intersections=args.check_si)
        pts[k] = sample_surface_points(meshes[k][0], meshes[k][1], 100000, seed=10)
    print(json.dumps(glb_stats, indent=2))

    print("\n=== 3. 3D Surface Chamfer & Hausdorff (vs Reference A) ===")
    geom_cmp = {}
    for pair_name, (k1, k2) in [("A_vs_B_neural", ("A", "B")), ("A_vs_C_postproc", ("A", "C")), ("A_vs_D_end2end", ("A", "D")), ("B_vs_D_postproc_on_xpu", ("B", "D"))]:
        geom_cmp[pair_name] = chamfer_and_hausdorff(pts[k1], pts[k2])
    print(json.dumps(geom_cmp, indent=2))

    # 8 orbital camera views
    eyes = []
    for i in range(8):
        ang = 2.0 * np.pi * i / 8.0
        r = 1.65
        eyes.append([float(r * np.sin(ang)), 0.28, float(r * np.cos(ang))])

    renders = {k: render_views(meshes[k], eyes, res=512) for k in ["A", "B", "C", "D"]}

    print("\n=== 4. 8-View Common-Renderer Image Metrics (vs Reference A) ===")
    img_cmp = {}
    for pair_name, (k1, k2) in [("A_vs_B_neural", ("A", "B")), ("A_vs_C_postproc", ("A", "C")), ("A_vs_D_end2end", ("A", "D")), ("B_vs_D_postproc_on_xpu", ("B", "D"))]:
        img_cmp[pair_name] = {
            mode: image_metrics(renders[k1][mode], renders[k2][mode])
            for mode in ("albedo", "clay", "normal")
        }
    print(json.dumps(img_cmp, indent=2))

    labels = [
        "A: CUDA + CUDA (Ref)",
        "B: XPU + CUDA (Neural)",
        "C: CUDA + Open3D (Post)",
        "D: XPU + Open3D (Full)",
    ]
    make_contact_sheet(renders, ["A", "B", "C", "D"], labels, "albedo", [0, 1, 4], os.path.join(out_docs, "parity_contact_albedo.png"))
    make_contact_sheet(renders, ["A", "B", "C", "D"], labels, "clay", [0, 1, 4], os.path.join(out_docs, "parity_contact_clay.png"))

    summary = {"neural": neural, "glb_stats": glb_stats, "geom_cmp": geom_cmp, "img_cmp": img_cmp}
    with open("/tmp/parity_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved /tmp/parity_summary.json and contact sheets in docs/.")


if __name__ == "__main__":
    main()
