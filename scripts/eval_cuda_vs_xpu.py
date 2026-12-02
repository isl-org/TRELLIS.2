"""Quantitative & visual quality comparison for 2x2 CUDA vs XPU TRELLIS.2 ablation.

Variants:
  A: CUDA neural + CUDA to_glb (reference)
  B: XPU neural  + CUDA to_glb (isolates neural port parity)
  C: CUDA neural + Open3D to_glb (isolates Open3D postprocessing parity)
  D: XPU neural  + Open3D to_glb (end-to-end XPU)
"""
import json
import os
import struct
import numpy as np
import torch
import trimesh
import open3d as o3d
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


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


def inspect_glb(path: str) -> tuple:
    scene = trimesh.load(path)
    g = list(scene.geometry.values())[0]
    v = np.asarray(g.vertices, dtype=np.float32)
    f = np.asarray(g.faces, dtype=np.uint32)
    vn = np.asarray(g.vertex_normals, dtype=np.float32)
    uv = np.asarray(g.visual.uv, dtype=np.float32)
    albedo = np.array(g.visual.material.baseColorTexture)[..., :3]
    mr = np.array(g.visual.material.metallicRoughnessTexture)

    e0 = v[f[:, 1]] - v[f[:, 0]]
    e1 = v[f[:, 2]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 1]]
    fn = np.cross(e0, e1)
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    l0, l1, l2 = np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
    max_e = np.maximum(np.maximum(l0, l1), l2)
    min_e = np.minimum(np.minimum(l0, l1), l2)
    aspect = max_e / np.maximum(min_e, 1e-8)
    norms = np.linalg.norm(vn, axis=1)
    vdot = (vn[f[:, 0]] * fn_u).sum(axis=1)

    m_weld = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    m_weld.remove_duplicated_vertices()
    _, c_n, _ = m_weld.cluster_connected_triangles()
    c_n = np.asarray(c_n)

    m_t = o3d.t.io.read_triangle_mesh(path)
    o3d_tex = {k: list(t.as_tensor().shape) for k, t in m_t.material.texture_maps.items()} if m_t.material.is_valid() else {}

    stats = {
        "file_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
        "verts": int(len(v)),
        "faces": int(len(f)),
        "welded_verts": int(len(m_weld.vertices)),
        "components": int(len(c_n)),
        "largest_comp_faces": int(c_n.max()) if len(c_n) else 0,
        "edge_manifold": bool(m_weld.is_edge_manifold()),
        "vertex_manifold": bool(m_weld.is_vertex_manifold()),
        "non_unit_normals": int(np.sum(np.abs(norms - 1.0) > 1e-4)),
        "degenerate_faces": int(np.sum((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))),
        "flipped_winding_pct": round(100.0 * float((vdot < 0).mean()), 2),
        "edge_p50_p95_p99_max": [round(float(x), 5) for x in np.percentile(max_e, [50, 95, 99, 100])],
        "aspect_p50_p95_p99": [round(float(x), 2) for x in np.percentile(aspect, [50, 95, 99])],
        "o3d_loaded_textures": o3d_tex,
    }
    return stats, (v, f, vn, uv, albedo, mr)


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
    psnrs, maes, ssims = [], [], []
    for a, b in zip(imgs_a, imgs_b):
        af = a.astype(np.float32) / 255.0
        bf = b.astype(np.float32) / 255.0
        mse = float(np.mean((af - bf) ** 2))
        mae = float(np.mean(np.abs(af - bf)))
        psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))
        # Global SSIM approximation per channel
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_a, mu_b = af.mean(), bf.mean()
        va, vb = af.var(), bf.var()
        cov = float(np.mean((af - mu_a) * (bf - mu_b)))
        ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
        psnrs.append(psnr)
        maes.append(mae)
        ssims.append(float(ssim))
    return {
        "psnr_db": round(float(np.mean(psnrs)), 2),
        "ssim": round(float(np.mean(ssims)), 4),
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


def main():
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
        glb_stats[k], meshes[k] = inspect_glb(p)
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
