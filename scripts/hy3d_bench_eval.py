#!/usr/bin/env python3
"""WS2a.1 Stage-Isolated Diagnostic Benchmark Runner: CUDA cumesh vs. Open3D _to_glb_open3d.

Evaluates postprocessing stages 00_raw -> 01_cleaned -> 02_watertight -> 03_decimated -> 04_rebaked
across a deterministic stratified subset of the HY3D-Bench Test Split (5 stress buckets) plus
raw TRELLIS.2 O-Voxel meshes.

Usage:
  1. Select stratified subset:
       python scripts/hy3d_bench_eval.py --select --scan-json /tmp/hy3d_bench/scan_chunk1263.json \
           --per-bucket 5 --manifest docs/hy3d_bench/benchmark_manifest.json
  2. Run Open3D backend (local):
       python scripts/hy3d_bench_eval.py --run --backend open3d \
           --manifest docs/hy3d_bench/benchmark_manifest.json \
           --out-json docs/hy3d_bench/results_open3d.json
  3. Run CUDA cumesh backend (on CUDA host):
       python scripts/hy3d_bench_eval.py --run --backend cumesh \
           --manifest /path/to/benchmark_manifest.json \
           --out-json /path/to/results_cumesh.json
  4. Generate diagnostic_per_mesh.csv and pipeline_health_summary.md:
       python scripts/hy3d_bench_eval.py --summarize \
           --open3d-json docs/hy3d_bench/results_open3d.json \
           --cumesh-json docs/hy3d_bench/results_cumesh.json \
           --out-dir docs/hy3d_bench
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

# Ensure TRELLIS.2 repo and o-voxel are importable when run standalone
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
OVOXEL_ROOT = os.path.join(REPO_ROOT, "o-voxel")
if os.path.isdir(OVOXEL_ROOT) and OVOXEL_ROOT not in sys.path:
    sys.path.insert(0, OVOXEL_ROOT)


BUCKETS = [
    "01_thin_shells",
    "02_hard_surface",
    "03_multi_part",
    "04_micro_detail",
    "05_topo_chaos",
    "06_trellis2_ovoxel",
]


# ---------------------------------------------------------------------------
# 1. Stratified Benchmark Selection
# ---------------------------------------------------------------------------

def select_stratified_manifest(
    scan_json: str,
    per_bucket: int,
    max_faces: int,
    ovoxel_paths: list,
    out_manifest: str,
):
    with open(scan_json, "r") as f:
        rows = json.load(f)

    # Filter extreme face counts only if requested (keeps pilot fast while preserving stress)
    pool = [r for r in rows if r["faces"] <= max_faces]
    used = set()
    selected = []

    def pick_top(bucket_name, key_fn, filt_fn=None):
        cands = [r for r in pool if r["id"] not in used and (filt_fn is None or filt_fn(r))]
        cands.sort(key=key_fn, reverse=True)
        picked = cands[:per_bucket]
        for r in picked:
            used.add(r["id"])
            selected.append({
                "id": r["id"],
                "short_id": r["id"][:12],
                "bucket": bucket_name,
                "kind": "ply",
                "path": r["path"],
                "decimation_target": 100000,
                "scan_meta": {
                    "faces": r["faces"],
                    "verts": r["verts"],
                    "nonman_edges": r["nonman_edges"],
                    "boundary_edges": r["boundary_edges"],
                    "components": r["components"],
                    "thinness": r["thinness"],
                    "sharp_ratio": r["sharp_ratio"],
                    "face_density": r["face_density"],
                },
            })

    # Order from most specific topological/structural buckets first so disjoint sets stay sharp
    pick_top("03_multi_part", lambda r: (r["components"], r["faces"]), lambda r: r["components"] >= 2)
    pick_top("05_topo_chaos", lambda r: (r["nonman_edges"] + r["boundary_edges"], r["components"]))
    pick_top("02_hard_surface", lambda r: (r["sharp_ratio"], r["faces"]))
    pick_top("01_thin_shells", lambda r: (r["thinness"], r["faces"]))
    pick_top("04_micro_detail", lambda r: (r["face_density"], r["faces"]))

    # Re-sort by bucket order
    bucket_rank = {b: i for i, b in enumerate(BUCKETS)}
    selected.sort(key=lambda x: (bucket_rank[x["bucket"]], x["id"]))

    # Add TRELLIS.2 raw O-Voxel meshes in self-reference mode
    for idx, p in enumerate(ovoxel_paths):
        if os.path.exists(p):
            tag = os.path.basename(os.path.dirname(p)) + "_" + os.path.splitext(os.path.basename(p))[0]
            selected.append({
                "id": f"trellis2_{tag}",
                "short_id": f"ovox_{tag[:10]}",
                "bucket": "06_trellis2_ovoxel",
                "kind": "ovoxel_pt",
                "path": p,
                "decimation_target": 300000,
                "scan_meta": {},
            })

    os.makedirs(os.path.dirname(os.path.abspath(out_manifest)), exist_ok=True)
    with open(out_manifest, "w") as f:
        json.dump(selected, f, indent=2)

    counts = Counter(x["bucket"] for x in selected)
    print(f"Wrote manifest with {len(selected)} meshes to {out_manifest}: {dict(counts)}")
    return selected


# ---------------------------------------------------------------------------
# 2. Pure-NumPy / SciPy Geometry & Topology Metrics (Backend-Agnostic)
# ---------------------------------------------------------------------------

def normalize_unit_cube(v: np.ndarray):
    mn = v.min(axis=0)
    mx = v.max(axis=0)
    center = 0.5 * (mn + mx)
    scale = max(float((mx - mn).max()), 1e-8)
    return ((v - center) / scale).astype(np.float32)


def compute_face_curvature_deg(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Compute per-face mean dihedral angle (degrees) across shared manifold edges."""
    F = len(f)
    if F == 0:
        return np.zeros((0,), dtype=np.float32)
    v0, v1, v2 = v[f[:, 0]].astype(np.float64), v[f[:, 1]].astype(np.float64), v[f[:, 2]].astype(np.float64)
    cr = np.cross(v1 - v0, v2 - v0)
    fn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)

    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    keys = (lo << 32) | hi
    order = np.argsort(keys)
    ks = keys[order]
    fids = np.tile(np.arange(F, dtype=np.int32), 3)[order]
    diff = np.empty(len(ks) + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = ks[1:] != ks[:-1]
    starts = np.nonzero(diff)[0]
    counts = starts[1:] - starts[:-1]
    m2 = starts[:-1][counts == 2]
    if len(m2) == 0:
        return np.zeros((F,), dtype=np.float32)
    fa = fids[m2]
    fb = fids[m2 + 1]
    dots = np.clip(np.einsum("ij,ij->i", fn[fa], fn[fb]), -1.0, 1.0)
    angs = np.degrees(np.arccos(dots))
    curv_sum = np.zeros(F, dtype=np.float64)
    curv_cnt = np.zeros(F, dtype=np.int32)
    np.add.at(curv_sum, fa, angs)
    np.add.at(curv_sum, fb, angs)
    np.add.at(curv_cnt, fa, 1)
    np.add.at(curv_cnt, fb, 1)
    return (curv_sum / np.maximum(curv_cnt, 1)).astype(np.float32)


def sample_surface_points_and_normals(
    v: np.ndarray,
    f: np.ndarray,
    n_pts: int = 50000,
    seed: int = 0,
    face_curv: np.ndarray = None,
):
    if len(f) == 0 or len(v) == 0:
        empty_p = np.zeros((0, 3), dtype=np.float32)
        if face_curv is not None:
            return empty_p, empty_p, np.zeros((0,), dtype=np.float32)
        return empty_p, empty_p
    rng = np.random.default_rng(seed)
    v0 = v[f[:, 0]].astype(np.float64)
    v1 = v[f[:, 1]].astype(np.float64)
    v2 = v[f[:, 2]].astype(np.float64)
    cr = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cr, axis=1)
    areas = 0.5 * norms
    total = areas.sum()
    if total < 1e-15:
        empty_p = np.zeros((0, 3), dtype=np.float32)
        if face_curv is not None:
            return empty_p, empty_p, np.zeros((0,), dtype=np.float32)
        return empty_p, empty_p
    fn = cr / np.maximum(norms[:, None], 1e-12)
    probs = areas / total
    tri_idx = rng.choice(len(f), size=n_pts, p=probs)
    r1 = np.sqrt(rng.random(n_pts))[:, None]
    r2 = rng.random(n_pts)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + (r1 * (1.0 - r2)) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    if face_curv is not None:
        return pts.astype(np.float32), fn[tri_idx].astype(np.float32), face_curv[tri_idx].astype(np.float32)
    return pts.astype(np.float32), fn[tri_idx].astype(np.float32)


def surface_distance_metrics(
    pts_a,
    fn_a,
    pts_b,
    fn_b,
    fscore_thresh: float = 0.005,
    curv_b: np.ndarray = None,
):
    """Compute geometric and normal fidelity of candidate `a` against reference/GT `b`."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return {
            "chamfer_l1": 999.0,
            "hausdorff_p95": 999.0,
            "hausdorff_p99": 999.0,
            "hausdorff_max": 999.0,
            "ref_to_cand_p99": 999.0,
            "ref_to_cand_p999": 999.0,
            "ref_to_cand_p9999": 999.0,
            "ref_to_cand_max": 999.0,
            "fscore_005": 0.0,
            "fscore_002": 0.0,
            "normal_consistency": 0.0,
            "normal_err_deg_mean": 90.0,
            "flipped_vs_ref_pct": 100.0,
            "curv_normal_err_high_deg": 90.0,
            "curv_normal_err_flat_deg": 90.0,
            "curv_weighted_normal_err_deg": 90.0,
        }
    tree_a = cKDTree(pts_a)
    tree_b = cKDTree(pts_b)
    d_ab, idx_ab = tree_b.query(pts_a, workers=-1)
    d_ba, idx_ba = tree_a.query(pts_b, workers=-1)
    chamfer = float(0.5 * (d_ab.mean() + d_ba.mean()))
    hd95 = float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))
    hd99 = float(max(np.percentile(d_ab, 99), np.percentile(d_ba, 99)))
    hdmax = float(max(d_ab.max(), d_ba.max()))

    r2c_p99, r2c_p999, r2c_p9999, r2c_max = np.percentile(d_ba, [99.0, 99.9, 99.99, 100.0])

    def _fscore(thr: float) -> float:
        prec = float((d_ab < thr).mean())
        rec = float((d_ba < thr).mean())
        return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    signed_ab = np.einsum("ij,ij->i", fn_a, fn_b[idx_ab])
    signed_ba = np.einsum("ij,ij->i", fn_b, fn_a[idx_ba])
    abs_ab = np.clip(np.abs(signed_ab), 0.0, 1.0)
    abs_ba = np.clip(np.abs(signed_ba), 0.0, 1.0)
    nc = float(0.5 * (abs_ab.mean() + abs_ba.mean()))
    flipped_vs_ref_pct = 100.0 * float((signed_ab < 0.0).mean())

    err_ba_deg = np.degrees(np.arccos(abs_ba))
    normal_err_deg_mean = float(err_ba_deg.mean())

    curv_high_deg = normal_err_deg_mean
    curv_flat_deg = normal_err_deg_mean
    curv_w_deg = normal_err_deg_mean
    if curv_b is not None and len(curv_b) == len(err_ba_deg):
        p85 = float(np.percentile(curv_b, 85))
        p50 = float(np.percentile(curv_b, 50))
        high_mask = curv_b >= max(p85, 1e-4)
        flat_mask = curv_b <= p50
        if np.any(high_mask):
            curv_high_deg = float(err_ba_deg[high_mask].mean())
        if np.any(flat_mask):
            curv_flat_deg = float(err_ba_deg[flat_mask].mean())
        w = 1.0 + curv_b.astype(np.float64)
        curv_w_deg = float(np.sum(w * err_ba_deg) / max(float(np.sum(w)), 1e-12))

    return {
        "chamfer_l1": round(chamfer, 6),
        "hausdorff_p95": round(hd95, 6),
        "hausdorff_p99": round(hd99, 6),
        "hausdorff_max": round(hdmax, 6),
        "ref_to_cand_p99": round(float(r2c_p99), 6),
        "ref_to_cand_p999": round(float(r2c_p999), 6),
        "ref_to_cand_p9999": round(float(r2c_p9999), 6),
        "ref_to_cand_max": round(float(r2c_max), 6),
        "fscore_005": round(_fscore(fscore_thresh), 4),
        "fscore_002": round(_fscore(0.002), 4),
        "normal_consistency": round(nc, 4),
        "normal_err_deg_mean": round(normal_err_deg_mean, 3),
        "flipped_vs_ref_pct": round(flipped_vs_ref_pct, 2),
        "curv_normal_err_high_deg": round(curv_high_deg, 3),
        "curv_normal_err_flat_deg": round(curv_flat_deg, 3),
        "curv_weighted_normal_err_deg": round(curv_w_deg, 3),
    }


def connected_components_from_faces(f: np.ndarray, n_verts: int):
    """Fast union-find connected components over triangle vertex sharing."""
    if len(f) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    parent = np.arange(n_verts, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Use scipy.sparse.csgraph for fast C-level connected components on vertex-face graph
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
    _, labels_v = connected_components(adj, directed=False)
    face_labels = labels_v[f[:, 0]]
    _, inv, counts = np.unique(face_labels, return_inverse=True, return_counts=True)
    return inv.astype(np.int32), counts.astype(np.int32)


def compute_mesh_metrics(
    v: np.ndarray,
    f: np.ndarray,
    vn: np.ndarray = None,
    check_self_intersections: bool = False,
):
    """Compute topology, triangle quality, winding, and volume metrics."""
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int32)
    F = len(f)
    V = len(v)
    if F == 0 or V == 0:
        return {
            "verts": V, "faces": F, "components": 0, "floating_comps": 0,
            "debris_vol_pct": 0.0, "non_manifold_edges": 0, "non_manifold_vertices": 0,
            "boundary_edges": 0, "degenerate_faces": 0, "non_unit_normals": 0,
            "signed_volume": 0.0, "surface_area": 0.0,
            "edge_p50": 0.0, "edge_p95": 0.0, "edge_p99": 0.0, "edge_max": 0.0,
            "aspect_p50": 0.0, "aspect_p95": 0.0, "aspect_p99": 0.0,
            "min_inv_aspect": 0.0, "min_angle_p01_deg": 0.0, "min_angle_min_deg": 0.0,
            "sliver_pct": 0.0, "sharp_edge_ratio": 0.0,
            "flipped_winding_pct": 0.0, "self_intersections": -1,
        }

    # Degenerate faces
    degen_idx = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e0 = v1 - v0
    e1 = v2 - v0
    e2 = v2 - v1
    cr = np.cross(e0, e1)
    cr_norm = np.linalg.norm(cr, axis=1)
    areas = 0.5 * cr_norm
    degen = int(np.sum(degen_idx | (areas < 1e-14)))
    fn = cr / np.maximum(cr_norm[:, None], 1e-12)

    # Edge lengths, aspect ratios & minimum interior angles
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    max_e = np.maximum(np.maximum(l0, l1), l2)
    min_e = np.minimum(np.minimum(l0, l1), l2)
    aspect = max_e / np.maximum(min_e, 1e-8)
    inv_aspect = min_e / np.maximum(max_e, 1e-8)
    l0_sq, l1_sq, l2_sq = l0 * l0, l1 * l1, l2 * l2
    cos0 = np.clip((l0_sq + l1_sq - l2_sq) / np.maximum(2.0 * l0 * l1, 1e-16), -1.0, 1.0)
    cos1 = np.clip((l0_sq + l2_sq - l1_sq) / np.maximum(2.0 * l0 * l2, 1e-16), -1.0, 1.0)
    cos2 = np.clip((l1_sq + l2_sq - l0_sq) / np.maximum(2.0 * l1 * l2, 1e-16), -1.0, 1.0)
    min_angles_deg = np.degrees(np.arccos(np.maximum(np.maximum(cos0, cos1), cos2)))
    min_angle_p01_deg = float(np.percentile(min_angles_deg, 1))
    min_angle_min_deg = float(min_angles_deg.min())

    # Edge incidence (boundary & non-manifold edges, sharp dihedral ratio)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    keys = (lo << 32) | hi
    order = np.argsort(keys)
    ks = keys[order]
    fids = np.tile(np.arange(F, dtype=np.int32), 3)[order]
    diff = np.empty(len(ks) + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = ks[1:] != ks[:-1]
    starts = np.nonzero(diff)[0]
    counts = starts[1:] - starts[:-1]
    n_boundary = int((counts == 1).sum())
    n_nonman = int((counts > 2).sum())

    m2 = starts[:-1][counts == 2]
    if len(m2) > 0:
        dots = np.einsum("ij,ij->i", fn[fids[m2]], fn[fids[m2 + 1]])
        sharp_ratio = float((dots < 0.7071).mean())
    else:
        sharp_ratio = 0.0

    # Signed volume & components
    vol_per_face = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    signed_vol = float(vol_per_face.sum())
    surface_area = float(areas.sum())

    comp_ids, comp_counts = connected_components_from_faces(f, V)
    n_comps = int(len(comp_counts))
    tiny_thresh = max(4, int(1e-3 * F))
    floating_comps = int((comp_counts < tiny_thresh).sum())
    if n_comps > 1:
        largest_cid = int(np.argmax(comp_counts))
        comp_vols = np.bincount(comp_ids, weights=vol_per_face, minlength=n_comps)
        total_abs_vol = float(np.abs(comp_vols).sum())
        debris_vol = float(np.abs(comp_vols).sum() - abs(comp_vols[largest_cid]))
        debris_vol_pct = 100.0 * debris_vol / max(total_abs_vol, 1e-12)
    else:
        debris_vol_pct = 0.0

    # Flipped winding vs vertex normals & non-unit normals check
    non_unit_normals = 0
    if vn is None:
        vn_acc = np.zeros((V, 3), dtype=np.float64)
        np.add.at(vn_acc, f[:, 0], cr)
        np.add.at(vn_acc, f[:, 1], cr)
        np.add.at(vn_acc, f[:, 2], cr)
        vn_len = np.linalg.norm(vn_acc, axis=1, keepdims=True)
        vn_u = vn_acc / np.maximum(vn_len, 1e-12)
    else:
        vn_f = np.asarray(vn, dtype=np.float64)
        vn_len = np.linalg.norm(vn_f, axis=1, keepdims=True)
        non_unit_normals = int(np.sum(np.abs(vn_len[:, 0] - 1.0) > 1e-4))
        vn_u = vn_f / np.maximum(vn_len, 1e-12)
    vdot = np.einsum("ij,ij->i", vn_u[f[:, 0]], fn)
    flipped_pct = 100.0 * float((vdot < 0).mean())

    # Non-manifold vertices & optional self-intersection count (Open3D)
    n_nonman_verts = -1
    n_self_int = -1
    try:
        import open3d as o3d
        m_o3d = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f)
        )
        n_nonman_verts = int(len(m_o3d.get_non_manifold_vertices()))
        if check_self_intersections:
            si = np.asarray(m_o3d.get_self_intersecting_triangles())
            n_self_int = int(len(si))
    except Exception:
        n_nonman_verts = -1
        n_self_int = -1

    ep50, ep95, ep99, emax = np.percentile(max_e, [50, 95, 99, 100])
    ap50, ap95, ap99 = np.percentile(aspect, [50, 95, 99])

    return {
        "verts": int(V),
        "faces": int(F),
        "components": n_comps,
        "floating_comps": floating_comps,
        "debris_vol_pct": round(debris_vol_pct, 3),
        "non_manifold_edges": n_nonman,
        "non_manifold_vertices": n_nonman_verts,
        "boundary_edges": n_boundary,
        "degenerate_faces": degen,
        "non_unit_normals": non_unit_normals,
        "signed_volume": round(signed_vol, 6),
        "surface_area": round(surface_area, 5),
        "edge_p50": round(float(ep50), 5),
        "edge_p95": round(float(ep95), 5),
        "edge_p99": round(float(ep99), 5),
        "edge_max": round(float(emax), 5),
        "aspect_p50": round(float(ap50), 2),
        "aspect_p95": round(float(ap95), 2),
        "aspect_p99": round(float(ap99), 2),
        "min_inv_aspect": round(float(inv_aspect.min()), 4),
        "min_angle_p01_deg": round(min_angle_p01_deg, 2),
        "min_angle_min_deg": round(min_angle_min_deg, 2),
        "sliver_pct": round(100.0 * float((aspect > 10.0).mean()), 3),
        "sharp_edge_ratio": round(sharp_ratio, 4),
        "flipped_winding_pct": round(flipped_pct, 2),
        "self_intersections": n_self_int,
    }


def compute_uv_metrics(f_uv: np.ndarray, uvs: np.ndarray, v_3d: np.ndarray = None, grid_res: int = 1024):
    """Compute UV chart count, raster atlas utilization %, UV overlap %, and texel-density uniformity."""
    if len(f_uv) == 0 or len(uvs) == 0:
        return {
            "uv_charts": 0,
            "atlas_util_pct": 0.0,
            "uv_overlap_pct": 0.0,
            "texel_density_cv": 0.0,
            "texel_density_p95_p05": 0.0,
        }
    _, comp_counts = connected_components_from_faces(f_uv.astype(np.int32), len(uvs))
    n_charts = int(len(comp_counts))

    u0 = uvs[f_uv[:, 0]].astype(np.float64)
    u1 = uvs[f_uv[:, 1]].astype(np.float64)
    u2 = uvs[f_uv[:, 2]].astype(np.float64)
    tri_areas = 0.5 * np.abs((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u2[:, 0] - u0[:, 0]) * (u1[:, 1] - u0[:, 1]))
    sum_uv_area = float(tri_areas.sum())

    # Rasterize UV triangles to measure true non-overlapping coverage and overlap %
    util_pct = min(100.0, 100.0 * sum_uv_area)
    uv_overlap_pct = 0.0
    try:
        import cv2
        pts_px = np.stack([
            np.clip(uvs[:, 0], 0.0, 1.0) * (grid_res - 1),
            np.clip(uvs[:, 1], 0.0, 1.0) * (grid_res - 1),
        ], axis=1).astype(np.int32)
        tris_px = pts_px[f_uv]
        canvas = np.zeros((grid_res, grid_res), dtype=np.uint8)
        cv2.fillPoly(canvas, list(tris_px), 1)
        covered_area = float(canvas.mean())
        util_pct = min(100.0, 100.0 * covered_area)
        if sum_uv_area > 1e-9:
            uv_overlap_pct = max(0.0, 100.0 * (sum_uv_area - covered_area) / sum_uv_area)
    except Exception:
        pass

    # Texel-density uniformity: CV (std / mean) and p95/p05 of sqrt(UV_area / 3D_area)
    td_cv = 0.0
    td_ratio = 0.0
    if v_3d is not None and len(v_3d) >= int(f_uv.max()) + 1:
        p0 = v_3d[f_uv[:, 0]].astype(np.float64)
        p1 = v_3d[f_uv[:, 1]].astype(np.float64)
        p2 = v_3d[f_uv[:, 2]].astype(np.float64)
        area_3d = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        valid = (area_3d > 1e-12) & (tri_areas > 1e-12)
        if np.any(valid):
            td = np.sqrt(tri_areas[valid] / area_3d[valid])
            td_mean = float(td.mean())
            if td_mean > 1e-12:
                td_cv = float(td.std() / td_mean)
            p05, p95 = np.percentile(td, [5, 95])
            td_ratio = float(p95 / max(p05, 1e-12))

    return {
        "uv_charts": n_charts,
        "atlas_util_pct": round(util_pct, 2),
        "uv_overlap_pct": round(uv_overlap_pct, 3),
        "texel_density_cv": round(td_cv, 4),
        "texel_density_p95_p05": round(td_ratio, 2),
    }


def render_clay_and_normal_views_open3d(v: np.ndarray, f: np.ndarray, vn: np.ndarray, n_views: int = 12, res: int = 256):
    """Render orbital clay and RGB normal-map views in a single Open3D Embree raycast pass."""
    import open3d as o3d
    v32 = np.ascontiguousarray(v, dtype=np.float32)
    f32 = np.ascontiguousarray(f, dtype=np.uint32)
    vn32 = np.ascontiguousarray(vn, dtype=np.float32)
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(o3d.core.Tensor(v32), o3d.core.Tensor(f32))
    light = np.array([0.4, 0.6, 0.7], dtype=np.float32)
    light /= np.linalg.norm(light)
    clays, normals = [], []
    for i in range(n_views):
        ang = 2.0 * np.pi * i / n_views
        elev = 0.35 if (i % 2 == 0) else -0.20
        r = 1.65
        eye = [float(r * np.sin(ang)), elev, float(r * np.cos(ang))]
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            fov_deg=40.0, center=[0, 0, 0], eye=eye, up=[0, 1, 0], width_px=res, height_px=res
        )
        ans = rc.cast_rays(rays)
        hit = np.isfinite(ans["t_hit"].numpy())
        pids = ans["primitive_ids"].numpy()[hit]
        bary = ans["primitive_uvs"].numpy()[hit]
        w0 = 1.0 - bary[:, 0] - bary[:, 1]
        n_s = w0[:, None] * vn32[f32[pids, 0]] + bary[:, 0:1] * vn32[f32[pids, 1]] + bary[:, 1:2] * vn32[f32[pids, 2]]
        n_s /= np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-8)
        ndotl = np.clip(np.abs((n_s * light).sum(axis=1)), 0.0, 1.0)
        img_clay = np.zeros((res, res), dtype=np.float32)
        img_clay[hit] = ndotl
        img_norm = np.zeros((res, res, 3), dtype=np.float32)
        img_norm[hit] = np.clip(n_s * 0.5 + 0.5, 0.0, 1.0)
        clays.append(img_clay)
        normals.append(img_norm)
    return clays, normals


def render_clay_views_open3d(v: np.ndarray, f: np.ndarray, vn: np.ndarray, n_views: int = 12, res: int = 256):
    clays, _ = render_clay_and_normal_views_open3d(v, f, vn, n_views=n_views, res=res)
    return clays


def _windowed_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """11x11 Gaussian-windowed SSIM on float32 images in [0, 1] (2D or HxWxC)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    try:
        import cv2
        mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
        mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
        mu_a2 = mu_a * mu_a
        mu_b2 = mu_b * mu_b
        mu_ab = mu_a * mu_b
        sig_a2 = np.maximum(cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2, 0.0)
        sig_b2 = np.maximum(cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2, 0.0)
        sig_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab
        num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
        den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
        return float(np.mean(num / np.maximum(den, 1e-12)))
    except Exception:
        mu_a, mu_b = float(a.mean()), float(b.mean())
        va, vb = float(a.var()), float(b.var())
        cov = float(np.mean((a - mu_a) * (b - mu_b)))
        return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))


def _sobel_edge_f1(a: np.ndarray, b: np.ndarray, thresh: float = 0.12) -> float:
    """Sobel edge-map F1 score between two [0, 1] images (sensitive to thin pipes & wheel spokes)."""
    import cv2
    ga = a.mean(axis=2) if a.ndim == 3 else a
    gb = b.mean(axis=2) if b.ndim == 3 else b
    gax = cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3)
    gay = cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3)
    gbx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
    gby = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
    ea = np.hypot(gax, gay) > thresh
    eb = np.hypot(gbx, gby) > thresh
    tp = int(np.logical_and(ea, eb).sum())
    denom = int(ea.sum()) + int(eb.sum())
    return (2.0 * tp / denom) if denom > 0 else 1.0


def compute_view_metrics(imgs_a, imgs_b):
    """Compute PSNR, windowed SSIM, and Sobel Edge-F1 across multi-view renders."""
    psnrs, ssims, edge_f1s = [], [], []
    for a, b in zip(imgs_a, imgs_b):
        af = a.astype(np.float32)
        bf = b.astype(np.float32)
        mse = float(np.mean((af - bf) ** 2))
        psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))
        psnrs.append(psnr)
        ssims.append(_windowed_ssim(af, bf))
        try:
            edge_f1s.append(_sobel_edge_f1(af, bf))
        except Exception:
            edge_f1s.append(-1.0)
    ef1 = float(np.mean(edge_f1s)) if edge_f1s and edge_f1s[0] >= 0 else -1.0
    return {
        "psnr": round(float(np.mean(psnrs)), 2),
        "ssim": round(float(np.mean(ssims)), 4),
        "edge_f1": round(ef1, 4),
    }


def compute_view_psnr_ssim(imgs_a, imgs_b):
    m = compute_view_metrics(imgs_a, imgs_b)
    return m["psnr"], m["ssim"]


def compute_vertex_normals_np(v: np.ndarray, f: np.ndarray):
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v, dtype=np.float64)
    np.add.at(vn, f[:, 0], cr)
    np.add.at(vn, f[:, 1], cr)
    np.add.at(vn, f[:, 2], cr)
    nlen = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(nlen < 1e-12, np.array([[0.0, 0.0, 1.0]]), vn / np.maximum(nlen, 1e-12))
    return vn.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Loading Input Mesh
# ---------------------------------------------------------------------------

def load_entry_mesh(entry: dict):
    if entry["kind"] == "ply":
        try:
            import open3d as o3d
            m = o3d.io.read_triangle_mesh(entry["path"])
            v = np.asarray(m.vertices, dtype=np.float32)
            f = np.asarray(m.triangles, dtype=np.int32)
        except ImportError:
            import trimesh
            m = trimesh.load(entry["path"], process=False)
            v = np.asarray(m.vertices, dtype=np.float32)
            f = np.asarray(m.faces, dtype=np.int32)
        v = normalize_unit_cube(v)
        return v, f, None
    elif entry["kind"] == "ovoxel_pt":
        import torch
        d = torch.load(entry["path"], map_location="cpu", weights_only=False)
        v = d["vertices"].float().numpy()
        f = d["faces"].int().numpy()
        return v, f, d
    else:
        raise ValueError(f"Unknown kind: {entry['kind']}")


# ---------------------------------------------------------------------------
# 4. Stage-Isolated Runners (Open3D vs CUDA cumesh)
# ---------------------------------------------------------------------------

def run_open3d_stages(v_raw: np.ndarray, f_raw: np.ndarray, decimation_target: int, extra_ovoxel=None):
    import open3d as o3d
    from o_voxel.postprocess import _split_uv_seams

    stages = {}
    timings = {}

    cpu_dev = o3d.core.Device("CPU:0")
    mesh_dev_env = os.environ.get("TRELLIS_MESH_DEVICE", "").strip().lower()
    if mesh_dev_env in ("cpu", "cpu:0"):
        mesh_dev = cpu_dev
    elif mesh_dev_env in ("cuda", "cuda:0"):
        mesh_dev = o3d.core.Device("CUDA:0")
    elif mesh_dev_env in ("sycl", "sycl:0"):
        mesh_dev = o3d.core.Device("SYCL:0")
    else:
        mesh_dev = cpu_dev
        for dev_str in ("SYCL:0", "CUDA:0"):
            try:
                cand = o3d.core.Device(dev_str)
                _ = o3d.core.Tensor([0], o3d.core.int32, cand)
                mesh_dev = cand
                break
            except Exception:
                pass

    def _clean_t(tm):
        tm.remove_duplicated_triangles()
        tm.repair_non_manifold_edges()
        tm.remove_small_connected_components(1e-6, 0, True)

    def _fill_t(tm, hole_size: float = 0.015):
        if int(tm.triangle.indices.shape[0]) == 0:
            return tm
        tm_cpu = tm if tm.device == cpu_dev else tm.to(cpu_dev)
        filled = tm_cpu.fill_holes(hole_size=hole_size).clone()
        return filled if mesh_dev == cpu_dev else filled.to(mesh_dev)

    # Stage 00: Raw
    stages["00_raw"] = (v_raw.copy(), f_raw.copy(), None)

    # Stage 01: Cleanup & Filtering (evaluated on 01_cleaned)
    t0 = time.time()
    t_m1 = o3d.t.geometry.TriangleMesh(mesh_dev)
    t_m1.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(v_raw, dtype=np.float32), dtype=o3d.core.float32, device=mesh_dev)
    t_m1.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(f_raw, dtype=np.int32), dtype=o3d.core.int32, device=mesh_dev)
    _clean_t(t_m1)
    v1 = np.ascontiguousarray((t_m1.vertex.positions if t_m1.device == cpu_dev else t_m1.vertex.positions.to(cpu_dev)).numpy(), dtype=np.float32)
    f1 = np.ascontiguousarray((t_m1.triangle.indices if t_m1.device == cpu_dev else t_m1.triangle.indices.to(cpu_dev)).numpy(), dtype=np.int32)
    timings["s1"] = round(time.time() - t0, 3)
    stages["01_cleaned"] = (v1, f1, None)

    # Stage 02: Hole Repair on raw mesh (matching _to_glb_open3d: no pre-QEM repair_non_manifold_edges!)
    t0 = time.time()
    t_raw = o3d.t.geometry.TriangleMesh(cpu_dev)
    t_raw.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(v_raw, dtype=np.float32))
    t_raw.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(f_raw, dtype=np.int64))
    t_m2_cpu = t_raw.fill_holes(hole_size=0.015).clone()
    del t_raw
    v2 = np.ascontiguousarray(t_m2_cpu.vertex.positions.numpy(), dtype=np.float32)
    f2 = np.ascontiguousarray(t_m2_cpu.triangle.indices.numpy(), dtype=np.int32)
    timings["s2"] = round(time.time() - t0, 3)
    stages["02_watertight"] = (v2, f2, None)

    # Stage 03: Two-stage regularized QEM Decimation + Cleanup + Fill + Orient
    t0 = time.time()
    ref_scene = o3d.t.geometry.RaycastingScene()
    ref_scene.add_triangles(o3d.core.Tensor(v2, dtype=o3d.core.float32), o3d.core.Tensor(f2.astype(np.uint32)))
    _cr0 = np.cross(v2[f2[:, 1]] - v2[f2[:, 0]], v2[f2[:, 2]] - v2[f2[:, 0]]).astype(np.float32)
    ref_fn = _cr0 / np.maximum(np.linalg.norm(_cr0, axis=1, keepdims=True), 1e-12)

    t_m3 = t_m2_cpu if mesh_dev == cpu_dev else t_m2_cpu.to(mesh_dev)
    del t_m2_cpu

    if int(t_m3.triangle.indices.shape[0]) > decimation_target * 3:
        t_m3 = t_m3.simplify_quadric_decimation(
            int(decimation_target * 3),
            maximum_error=1.0,
            boundary_weight=10.0,
            lambda_edge_length=0.0,
            lambda_skinny=1e-6,
            max_passes=256,
        )
        _clean_t(t_m3)
        t_m3 = _fill_t(t_m3, 0.015)
        _clean_t(t_m3)

    if int(t_m3.triangle.indices.shape[0]) > decimation_target:
        t_m3 = t_m3.simplify_quadric_decimation(
            int(decimation_target),
            maximum_error=1.0,
            boundary_weight=10.0,
            lambda_edge_length=0.0,
            lambda_skinny=1e-6,
            max_passes=256,
        )
        _clean_t(t_m3)

    t_m3 = _fill_t(t_m3, 0.015)
    _clean_t(t_m3)

    v3_pre = (t_m3.vertex.positions if t_m3.device == cpu_dev else t_m3.vertex.positions.to(cpu_dev)).numpy()
    f3_pre = (t_m3.triangle.indices if t_m3.device == cpu_dev else t_m3.triangle.indices.to(cpu_dev)).numpy()
    if len(f3_pre) > 0:
        centroids = ((v3_pre[f3_pre[:, 0]] + v3_pre[f3_pre[:, 1]] + v3_pre[f3_pre[:, 2]]) / 3.0).astype(np.float32)
        ans = ref_scene.compute_closest_points(o3d.core.Tensor(centroids, dtype=o3d.core.float32))
        pids = np.clip(ans["primitive_ids"].numpy(), 0, max(0, len(ref_fn) - 1))
        ref_fn_t = o3d.core.Tensor(np.ascontiguousarray(ref_fn[pids], dtype=np.float32), dtype=o3d.core.float32, device=mesh_dev)
        t_m3.orient_triangles(ref_fn_t)
    t_m3.remove_unreferenced_vertices()

    # Stage 04: UV Parameterization on unsplit manifold mesh (ComputeCharts + ComputeUVAtlas, with xatlas fallback)
    # Run UV parameterization before 45 deg crease-normal splitting so UVAtlas sees true manifold connectivity.
    t_uv0 = time.time()
    texture_size = 2048
    t_m3.compute_charts(
        threshold_cone_half_angle_rad=float(np.radians(90.0)),
        refine_iterations=0,
        global_iterations=1,
        smooth_strength=1.0,
    )
    t_m4_cpu = t_m3.clone() if t_m3.device == cpu_dev else t_m3.to(cpu_dev)
    t_m3.compute_vertex_normals(True, 35.0)
    v3 = np.ascontiguousarray((t_m3.vertex.positions if t_m3.device == cpu_dev else t_m3.vertex.positions.to(cpu_dev)).numpy(), dtype=np.float32)
    f3 = np.ascontiguousarray((t_m3.triangle.indices if t_m3.device == cpu_dev else t_m3.triangle.indices.to(cpu_dev)).numpy(), dtype=np.int32)
    vn3 = np.ascontiguousarray((t_m3.vertex.normals if t_m3.device == cpu_dev else t_m3.vertex.normals.to(cpu_dev)).numpy(), dtype=np.float32)
    timings["s3"] = round(time.time() - t0, 3)
    stages["03_decimated"] = (v3, f3, vn3)

    t0 = t_uv0
    try:
        t_m4_cpu.compute_uvatlas(
            size=texture_size,
            gutter=2.0,
            max_stretch=1.0 / 6.0,
            parallel_partitions=12,
            nthreads=0,
        )
        t_m4_cpu.compute_vertex_normals(True, 35.0)
        v_raw4 = t_m4_cpu.vertex.positions.numpy().copy()
        f_raw4 = t_m4_cpu.triangle.indices.numpy().copy()
        n_raw4 = t_m4_cpu.vertex.normals.numpy().copy()
        tri_uvs = t_m4_cpu.triangle.texture_uvs.numpy().copy()
        v4, f4, _, uv4 = _split_uv_seams(v_raw4, f_raw4, n_raw4, tri_uvs)
    except Exception:
        import xatlas
        vm, xf, xuv = xatlas.parametrize(v3, np.ascontiguousarray(f3, dtype=np.uint32))
        v4 = v3[vm].astype(np.float32)
        f4 = xf.astype(np.int32)
        uv4 = xuv.astype(np.float32)
    timings["s4"] = round(time.time() - t0, 3)
    timings["total"] = round(sum(timings.values()), 3)
    uv_metrics = compute_uv_metrics(f4, uv4, v_3d=v4)
    return stages, uv_metrics, timings


def run_cumesh_stages(v_raw: np.ndarray, f_raw: np.ndarray, decimation_target: int, extra_ovoxel=None):
    import torch
    import cumesh

    stages = {}
    timings = {}
    stages["00_raw"] = (v_raw.copy(), f_raw.copy(), None)

    v_t = torch.from_numpy(v_raw).float().cuda()
    f_t = torch.from_numpy(f_raw).int().cuda()

    mesh = cumesh.CuMesh()
    mesh.init(v_t, f_t)

    # Stage 01: Cleanup & Filtering
    t0 = time.time()
    mesh.remove_duplicate_faces()
    mesh.repair_non_manifold_edges()
    mesh.remove_small_connected_components(1e-5)
    torch.cuda.synchronize()
    v1_t, f1_t = mesh.read()
    v1, f1 = v1_t.cpu().numpy().astype(np.float32), f1_t.cpu().numpy().astype(np.int32)
    timings["s1"] = round(time.time() - t0, 3)
    stages["01_cleaned"] = (v1, f1, None)

    # Stage 02: Manifold & Hole Repair
    t0 = time.time()
    mesh.fill_holes(max_hole_perimeter=3e-2)
    torch.cuda.synchronize()
    v2_t, f2_t = mesh.read()
    v2, f2 = v2_t.cpu().numpy().astype(np.float32), f2_t.cpu().numpy().astype(np.int32)
    timings["s2"] = round(time.time() - t0, 3)
    stages["02_watertight"] = (v2, f2, None)

    # Stage 03: Two-stage QEM Decimation + Cleanup + Unify (exact CUDA to_glb!)
    t0 = time.time()
    mesh.simplify(int(decimation_target * 3), verbose=False)
    mesh.remove_duplicate_faces()
    mesh.repair_non_manifold_edges()
    mesh.remove_small_connected_components(1e-5)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    mesh.simplify(int(decimation_target), verbose=False)
    mesh.remove_duplicate_faces()
    mesh.repair_non_manifold_edges()
    mesh.remove_small_connected_components(1e-5)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    mesh.unify_face_orientations()
    mesh.compute_vertex_normals()
    torch.cuda.synchronize()
    v3_t, f3_t = mesh.read()
    vn3_t = mesh.read_vertex_normals()
    v3 = v3_t.cpu().numpy().astype(np.float32)
    f3 = f3_t.cpu().numpy().astype(np.int32)
    vn3 = vn3_t.cpu().numpy().astype(np.float32)
    timings["s3"] = round(time.time() - t0, 3)
    stages["03_decimated"] = (v3, f3, vn3)

    # Stage 04: UV Parameterization (exact CUDA to_glb!)
    t0 = time.time()
    out_v, out_f, out_uv, _ = mesh.uv_unwrap(
        compute_charts_kwargs={
            "threshold_cone_half_angle_rad": np.radians(90.0),
            "refine_iterations": 0,
            "global_iterations": 1,
            "smooth_strength": 1,
        },
        return_vmaps=True,
        verbose=False,
    )
    torch.cuda.synchronize()
    v4 = out_v.cpu().numpy().astype(np.float32)
    f4 = out_f.cpu().numpy().astype(np.int32)
    uv4 = out_uv.cpu().numpy().astype(np.float32)
    timings["s4"] = round(time.time() - t0, 3)
    timings["total"] = round(sum(timings.values()), 3)
    uv_metrics = compute_uv_metrics(f4, uv4, v_3d=v4)
    return stages, uv_metrics, timings


# ---------------------------------------------------------------------------
# 5. Failure Attribution & Full Evaluation Loop
# ---------------------------------------------------------------------------

def assign_failure_codes(rec: dict) -> list:
    codes = []
    s0 = rec["stages"]["00_raw"]
    s1 = rec["stages"]["01_cleaned"]
    s2 = rec["stages"]["02_watertight"]
    s3 = rec["stages"]["03_decimated"]
    s4 = rec["stages"]["04_uv"]

    # Stage 1 checks
    if abs(s0["signed_volume"]) > 1e-6:
        vol_drop = 100.0 * (abs(s0["signed_volume"]) - abs(s1["signed_volume"])) / abs(s0["signed_volume"])
        if vol_drop > 2.0:
            codes.append("FAIL_S1_OVERPRUNE")
    if s1["floating_comps"] > 5 or s1["debris_vol_pct"] > 1.0:
        codes.append("FAIL_S1_DEBRIS")
    if s1["non_manifold_edges"] > 0:
        codes.append("FAIL_S1_NONMANIFOLD")

    # Stage 2 checks
    if s0["boundary_edges"] == 0 and s2["boundary_edges"] > 0:
        codes.append("FAIL_S2_OPEN_BOUNDARY")
    if abs(s0["signed_volume"]) > 1e-6 and s0["boundary_edges"] == 0 and s2["signed_volume"] < 0:
        codes.append("FAIL_S2_INVERTED_VOL")
    if s0["components"] >= 3 and s2["components"] < 0.5 * s0["components"]:
        codes.append("FAIL_S2_PART_FUSION")
    if s2.get("hausdorff_p95_vs_raw", 0.0) > 0.015:
        codes.append("FAIL_S2_DISTORTION")

    # Stage 3 checks
    if s3["aspect_p99"] > 8.0 or s3["edge_p99"] > 0.030:
        codes.append("FAIL_S3_SLIVERS")
    if s3["flipped_winding_pct"] > 6.0:
        codes.append("FAIL_S3_FLIPPED_WINDING")
    if s3.get("normal_consistency_vs_s2", 1.0) < 0.96:
        codes.append("FAIL_S3_NORMAL_LOSS")
    if s3["non_manifold_edges"] > 0:
        codes.append("FAIL_S3_NONMANIFOLD")

    # Stage 4 checks
    if s4["uv_charts"] > 500:
        codes.append("FAIL_S4_UV_FRAGMENTATION")
    if s4["atlas_util_pct"] < 35.0:
        codes.append("FAIL_S4_LOW_ATLAS_UTIL")
    if s4.get("clay_ssim_vs_raw", 1.0) < 0.965:
        codes.append("FAIL_S4_CLAY_SSIM")

    return codes


def _eval_one_entry(args_tuple):
    idx, total, entry, backend, render_clay, check_si = args_tuple
    t_mesh = time.time()
    v_raw, f_raw, extra = load_entry_mesh(entry)
    try:
        if backend == "open3d":
            stages, uv_m, timings = run_open3d_stages(v_raw, f_raw, entry["decimation_target"], extra)
        elif backend == "cumesh":
            stages, uv_m, timings = run_cumesh_stages(v_raw, f_raw, entry["decimation_target"], extra)
        else:
            raise ValueError(backend)
    except Exception as e:
        print(f"[{idx+1}/{total}] ({backend}) ERROR on {entry['short_id']}: {e}", flush=True)
        return {
            "id": entry["id"], "short_id": entry["short_id"],
            "bucket": entry["bucket"], "backend": backend,
            "error": str(e), "failure_codes": ["FAIL_CRASH"],
        }

    # Reference point clouds for geometric & curvature-weighted normal evaluation
    curv_raw_faces = compute_face_curvature_deg(stages["00_raw"][0], stages["00_raw"][1])
    pts_raw, fn_raw, curv_raw = sample_surface_points_and_normals(
        stages["00_raw"][0], stages["00_raw"][1], n_pts=40000, seed=0, face_curv=curv_raw_faces
    )
    pts_s2, fn_s2 = sample_surface_points_and_normals(stages["02_watertight"][0], stages["02_watertight"][1], n_pts=40000, seed=1)
    pts_s3, fn_s3 = sample_surface_points_and_normals(stages["03_decimated"][0], stages["03_decimated"][1], n_pts=40000, seed=2)

    m_s0 = compute_mesh_metrics(*stages["00_raw"], check_self_intersections=False)
    m_s1 = compute_mesh_metrics(*stages["01_cleaned"], check_self_intersections=False)
    m_s2 = compute_mesh_metrics(*stages["02_watertight"], check_self_intersections=False)
    m_s3 = compute_mesh_metrics(*stages["03_decimated"], check_self_intersections=check_si)

    d_s2_raw = surface_distance_metrics(pts_s2, fn_s2, pts_raw, fn_raw, curv_b=curv_raw)
    m_s2["chamfer_l1_vs_raw"] = d_s2_raw["chamfer_l1"]
    m_s2["hausdorff_p95_vs_raw"] = d_s2_raw["hausdorff_p95"]

    d_s3_raw = surface_distance_metrics(pts_s3, fn_s3, pts_raw, fn_raw, curv_b=curv_raw)
    d_s3_s2 = surface_distance_metrics(pts_s3, fn_s3, pts_s2, fn_s2)
    m_s3["chamfer_l1_vs_raw"] = d_s3_raw["chamfer_l1"]
    m_s3["hausdorff_p95_vs_raw"] = d_s3_raw["hausdorff_p95"]
    m_s3["hausdorff_p99_vs_raw"] = d_s3_raw["hausdorff_p99"]
    m_s3["hausdorff_max_vs_raw"] = d_s3_raw["hausdorff_max"]
    m_s3["raw_to_s3_p99"] = d_s3_raw["ref_to_cand_p99"]
    m_s3["raw_to_s3_p999"] = d_s3_raw["ref_to_cand_p999"]
    m_s3["raw_to_s3_p9999"] = d_s3_raw["ref_to_cand_p9999"]
    m_s3["raw_to_s3_max"] = d_s3_raw["ref_to_cand_max"]
    m_s3["fscore_005_vs_raw"] = d_s3_raw["fscore_005"]
    m_s3["fscore_002_vs_raw"] = d_s3_raw["fscore_002"]
    m_s3["normal_consistency_vs_raw"] = d_s3_raw["normal_consistency"]
    m_s3["normal_err_deg_mean_vs_raw"] = d_s3_raw["normal_err_deg_mean"]
    m_s3["flipped_winding_vs_raw_pct"] = d_s3_raw["flipped_vs_ref_pct"]
    m_s3["curv_normal_err_high_deg"] = d_s3_raw["curv_normal_err_high_deg"]
    m_s3["curv_normal_err_flat_deg"] = d_s3_raw["curv_normal_err_flat_deg"]
    m_s3["curv_weighted_normal_err_deg"] = d_s3_raw["curv_weighted_normal_err_deg"]
    m_s3["components_delta_vs_raw"] = int(m_s3["components"] - m_s0["components"])
    m_s3["normal_consistency_vs_s2"] = d_s3_s2["normal_consistency"]
    if m_s0["sharp_edge_ratio"] > 1e-4:
        m_s3["sharp_edge_retention"] = round(m_s3["sharp_edge_ratio"] / m_s0["sharp_edge_ratio"], 3)
    else:
        m_s3["sharp_edge_retention"] = 1.0

    if abs(m_s0["signed_volume"]) > 1e-6:
        m_s1["vol_drop_pct"] = round(
            100.0 * (abs(m_s0["signed_volume"]) - abs(m_s1["signed_volume"])) / abs(m_s0["signed_volume"]), 3
        )
    else:
        m_s1["vol_drop_pct"] = 0.0

    clays_s3, norms_s3 = None, None
    if render_clay:
        try:
            vn_raw = compute_vertex_normals_np(stages["00_raw"][0], stages["00_raw"][1])
            vn_s3 = stages["03_decimated"][2]
            if vn_s3 is None:
                vn_s3 = compute_vertex_normals_np(stages["03_decimated"][0], stages["03_decimated"][1])
            clays_raw, norms_raw = render_clay_and_normal_views_open3d(
                stages["00_raw"][0], stages["00_raw"][1], vn_raw, n_views=12, res=256
            )
            clays_s3, norms_s3 = render_clay_and_normal_views_open3d(
                stages["03_decimated"][0], stages["03_decimated"][1], vn_s3, n_views=12, res=256
            )
            cm = compute_view_metrics(clays_raw, clays_s3)
            nm = compute_view_metrics(norms_raw, norms_s3)
            uv_m["clay_psnr_vs_raw"] = cm["psnr"]
            uv_m["clay_ssim_vs_raw"] = cm["ssim"]
            uv_m["clay_edge_f1_vs_raw"] = cm["edge_f1"]
            uv_m["normal_psnr_vs_raw"] = nm["psnr"]
            uv_m["normal_ssim_vs_raw"] = nm["ssim"]
            uv_m["normal_edge_f1_vs_raw"] = nm["edge_f1"]
        except Exception:
            uv_m["clay_psnr_vs_raw"] = -1.0
            uv_m["clay_ssim_vs_raw"] = -1.0
            uv_m["clay_edge_f1_vs_raw"] = -1.0
            uv_m["normal_psnr_vs_raw"] = -1.0
            uv_m["normal_ssim_vs_raw"] = -1.0
            uv_m["normal_edge_f1_vs_raw"] = -1.0

    # Optional external clean GT evaluation (e.g., HY3D water_tight_meshes GT for end-to-end TRELLIS.2 runs)
    gt_path = entry.get("gt_path")
    if gt_path and os.path.exists(gt_path):
        v_gt, f_gt, _ = load_entry_mesh({"kind": "ply", "path": gt_path})
        curv_gt_faces = compute_face_curvature_deg(v_gt, f_gt)
        pts_gt, fn_gt, curv_gt = sample_surface_points_and_normals(
            v_gt, f_gt, n_pts=40000, seed=3, face_curv=curv_gt_faces
        )
        m_gt = compute_mesh_metrics(v_gt, f_gt, check_self_intersections=False)
        d_s3_gt = surface_distance_metrics(pts_s3, fn_s3, pts_gt, fn_gt, curv_b=curv_gt)
        m_s3["chamfer_l1_vs_gt"] = d_s3_gt["chamfer_l1"]
        m_s3["fscore_002_vs_gt"] = d_s3_gt["fscore_002"]
        m_s3["fscore_005_vs_gt"] = d_s3_gt["fscore_005"]
        m_s3["gt_to_s3_p999"] = d_s3_gt["ref_to_cand_p999"]
        m_s3["curv_normal_err_high_deg_vs_gt"] = d_s3_gt["curv_normal_err_high_deg"]
        m_s3["sharp_edge_retention_vs_gt"] = (
            round(m_s3["sharp_edge_ratio"] / m_gt["sharp_edge_ratio"], 3)
            if m_gt["sharp_edge_ratio"] > 1e-4 else 1.0
        )
        if render_clay and clays_s3 is not None:
            try:
                vn_gt = compute_vertex_normals_np(v_gt, f_gt)
                clays_gt, norms_gt = render_clay_and_normal_views_open3d(v_gt, f_gt, vn_gt, n_views=12, res=256)
                cm_gt = compute_view_metrics(clays_gt, clays_s3)
                nm_gt = compute_view_metrics(norms_gt, norms_s3)
                uv_m["clay_ssim_vs_gt"] = cm_gt["ssim"]
                uv_m["clay_edge_f1_vs_gt"] = cm_gt["edge_f1"]
                uv_m["normal_ssim_vs_gt"] = nm_gt["ssim"]
            except Exception:
                pass

    rec = {
        "id": entry["id"],
        "short_id": entry["short_id"],
        "bucket": entry["bucket"],
        "backend": backend,
        "timings": timings,
        "stages": {
            "00_raw": m_s0,
            "01_cleaned": m_s1,
            "02_watertight": m_s2,
            "03_decimated": m_s3,
            "04_uv": uv_m,
        },
    }
    rec["failure_codes"] = assign_failure_codes(rec)
    print(
        f"[{idx+1}/{total}] ({backend}) {entry['bucket']}/{entry['short_id']} "
        f"{time.time()-t_mesh:.1f}s | F:{m_s0['faces']}->{m_s3['faces']} "
        f"| ep99={m_s3['edge_p99']} ap99={m_s3['aspect_p99']} "
        f"| flip={m_s3['flipped_winding_pct']}% | fails={rec['failure_codes']}",
        flush=True,
    )
    return rec


def evaluate_backend(manifest_path: str, backend: str, out_json: str, render_clay: bool = True, check_si: bool = False, workers: int = 1, resume: bool = False, max_new: int = 0):
    import gc
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    results = []
    done_ids = set()
    if resume and os.path.exists(out_json):
        with open(out_json, "r") as f:
            results = json.load(f)
        done_ids = {r["id"] for r in results if "error" not in r}
        print(f"Resuming from {out_json}: {len(done_ids)}/{len(manifest)} already done")

    tasks = [(i, len(manifest), e, backend, render_clay, check_si) for i, e in enumerate(manifest) if e["id"] not in done_ids]
    if max_new > 0:
        tasks = tasks[:max_new]
    if workers > 1 and backend == "open3d":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results.extend(list(ex.map(_eval_one_entry, tasks)))
    else:
        for idx, t in enumerate(tasks):
            results.append(_eval_one_entry(t))
            gc.collect()
            if (idx + 1) % 10 == 0:
                with open(out_json, "w") as f:
                    json.dump(results, f, indent=2)

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} records to {out_json}")


# ---------------------------------------------------------------------------
# 6. Summary CSV & Markdown Health Report Generator
# ---------------------------------------------------------------------------

def generate_summary(open3d_json: str, cumesh_json: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(open3d_json, "r") as f:
        o3d_res = json.load(f)
    with open(cumesh_json, "r") as f:
        cu_res = json.load(f)

    all_res = o3d_res + cu_res

    # 1. Write diagnostic_per_mesh.csv
    csv_path = os.path.join(out_dir, "diagnostic_per_mesh.csv")
    fieldnames = [
        "mesh_id", "short_id", "bucket", "backend",
        "s0_faces", "s0_nonman_edges", "s0_boundary_edges", "s0_components",
        "s1_faces", "s1_vol_drop_pct", "s1_floating_comps", "s1_debris_vol_pct", "s1_nonman_edges",
        "s2_boundary_edges", "s2_signed_vol", "s2_chamfer_vs_raw", "s2_hd95_vs_raw",
        "s3_faces", "s3_nonman_edges", "s3_nonman_verts", "s3_boundary_edges", "s3_degen_faces",
        "s3_non_unit_normals", "s3_self_intersections", "s3_comp_delta_vs_raw",
        "s3_edge_p99", "s3_edge_max", "s3_aspect_p99", "s3_min_inv_aspect",
        "s3_min_angle_p01_deg", "s3_sliver_pct", "s3_flipped_pct", "s3_flipped_vs_raw_pct",
        "s3_nc_vs_s2", "s3_nc_vs_raw", "s3_curv_nerr_high_deg", "s3_curv_nerr_flat_deg",
        "s3_sharp_retention", "s3_chamfer_vs_raw", "s3_hd95_vs_raw",
        "s3_raw_to_s3_p999", "s3_raw_to_s3_p9999", "s3_raw_to_s3_max",
        "s3_fscore_005", "s3_fscore_002",
        "s4_uv_charts", "s4_atlas_util_pct", "s4_uv_overlap_pct", "s4_texel_density_cv",
        "s4_clay_psnr", "s4_clay_ssim", "s4_clay_edge_f1", "s4_normal_ssim",
        "t_s1", "t_s2", "t_s3", "t_s4", "t_total",
        "failure_codes",
    ]
    with open(csv_path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        for r in all_res:
            if "error" in r:
                w.writerow({"mesh_id": r["id"], "short_id": r["short_id"], "bucket": r["bucket"], "backend": r["backend"], "failure_codes": "FAIL_CRASH"})
                continue
            s0, s1, s2, s3, s4 = r["stages"]["00_raw"], r["stages"]["01_cleaned"], r["stages"]["02_watertight"], r["stages"]["03_decimated"], r["stages"]["04_uv"]
            tm = r["timings"]
            w.writerow({
                "mesh_id": r["id"], "short_id": r["short_id"], "bucket": r["bucket"], "backend": r["backend"],
                "s0_faces": s0["faces"], "s0_nonman_edges": s0["non_manifold_edges"],
                "s0_boundary_edges": s0["boundary_edges"], "s0_components": s0["components"],
                "s1_faces": s1["faces"], "s1_vol_drop_pct": s1.get("vol_drop_pct", 0.0),
                "s1_floating_comps": s1["floating_comps"], "s1_debris_vol_pct": s1["debris_vol_pct"],
                "s1_nonman_edges": s1["non_manifold_edges"],
                "s2_boundary_edges": s2["boundary_edges"], "s2_signed_vol": s2["signed_volume"],
                "s2_chamfer_vs_raw": s2.get("chamfer_l1_vs_raw", 0.0), "s2_hd95_vs_raw": s2.get("hausdorff_p95_vs_raw", 0.0),
                "s3_faces": s3["faces"], "s3_nonman_edges": s3["non_manifold_edges"],
                "s3_nonman_verts": s3.get("non_manifold_vertices", -1),
                "s3_boundary_edges": s3["boundary_edges"], "s3_degen_faces": s3.get("degenerate_faces", 0),
                "s3_non_unit_normals": s3.get("non_unit_normals", 0),
                "s3_self_intersections": s3.get("self_intersections", -1),
                "s3_comp_delta_vs_raw": s3.get("components_delta_vs_raw", s3["components"] - s0["components"]),
                "s3_edge_p99": s3["edge_p99"], "s3_edge_max": s3["edge_max"],
                "s3_aspect_p99": s3["aspect_p99"], "s3_min_inv_aspect": s3["min_inv_aspect"],
                "s3_min_angle_p01_deg": s3.get("min_angle_p01_deg", -1.0),
                "s3_sliver_pct": s3["sliver_pct"], "s3_flipped_pct": s3["flipped_winding_pct"],
                "s3_flipped_vs_raw_pct": s3.get("flipped_winding_vs_raw_pct", -1.0),
                "s3_nc_vs_s2": s3.get("normal_consistency_vs_s2", 0.0),
                "s3_nc_vs_raw": s3.get("normal_consistency_vs_raw", 0.0),
                "s3_curv_nerr_high_deg": s3.get("curv_normal_err_high_deg", -1.0),
                "s3_curv_nerr_flat_deg": s3.get("curv_normal_err_flat_deg", -1.0),
                "s3_sharp_retention": s3.get("sharp_edge_retention", 1.0),
                "s3_chamfer_vs_raw": s3.get("chamfer_l1_vs_raw", 0.0),
                "s3_hd95_vs_raw": s3.get("hausdorff_p95_vs_raw", 0.0),
                "s3_raw_to_s3_p999": s3.get("raw_to_s3_p999", -1.0),
                "s3_raw_to_s3_p9999": s3.get("raw_to_s3_p9999", -1.0),
                "s3_raw_to_s3_max": s3.get("raw_to_s3_max", -1.0),
                "s3_fscore_005": s3.get("fscore_005_vs_raw", 0.0),
                "s3_fscore_002": s3.get("fscore_002_vs_raw", -1.0),
                "s4_uv_charts": s4["uv_charts"], "s4_atlas_util_pct": s4["atlas_util_pct"],
                "s4_uv_overlap_pct": s4.get("uv_overlap_pct", -1.0),
                "s4_texel_density_cv": s4.get("texel_density_cv", -1.0),
                "s4_clay_psnr": s4.get("clay_psnr_vs_raw", -1.0),
                "s4_clay_ssim": s4.get("clay_ssim_vs_raw", -1.0),
                "s4_clay_edge_f1": s4.get("clay_edge_f1_vs_raw", -1.0),
                "s4_normal_ssim": s4.get("normal_ssim_vs_raw", -1.0),
                "t_s1": tm["s1"], "t_s2": tm["s2"], "t_s3": tm["s3"], "t_s4": tm["s4"], "t_total": tm["total"],
                "failure_codes": ";".join(r["failure_codes"]) if r["failure_codes"] else "PASS",
            })

    # 2. Build pipeline_health_summary.md
    md_path = os.path.join(out_dir, "pipeline_health_summary.md")
    lines = []
    lines.append("# WS2a.1 Pipeline Health Summary — CUDA `cumesh` vs. Open3D `_to_glb_open3d`\n")
    lines.append(f"- **Meshes evaluated:** `{len(o3d_res)}` (`5` HY3D-Bench Test Split stress buckets from `tencent/HY3D-Bench` `full/test/water_tight_meshes/chunk_1263.tar.gz` + real TRELLIS.2 raw O-Voxel outputs in self-reference mode).")
    lines.append("- **Reference baseline:** CUDA `cumesh==0.0.1` on `ssheorey-desk5` (RTX 4090) vs. Open3D `0.20.0` `_to_glb_open3d` on local host (unmodified Phase 1 code).\n")

    # Overall metric comparison table
    def agg(recs, path_fn):
        vals = [path_fn(r) for r in recs if "error" not in r and path_fn(r) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    lines.append("## 1. Overall Stage-by-Stage Comparison (Mean Across All Meshes)\n")
    lines.append("| Stage | Metric | CUDA `cumesh` | Open3D `_to_glb_open3d` | Delta / Status |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    metric_specs = [
        ("S1 Cleanup", "Volume drop (%)", lambda r: r["stages"]["01_cleaned"].get("vol_drop_pct", 0.0), "{:.3f}%", "low"),
        ("S1 Cleanup", "Non-manifold edges remaining", lambda r: r["stages"]["01_cleaned"]["non_manifold_edges"], "{:.1f}", "low"),
        ("S2 Repair", "Boundary edges remaining", lambda r: r["stages"]["02_watertight"]["boundary_edges"], "{:.1f}", "low"),
        ("S2 Repair", "Hausdorff-95 vs `00_raw`", lambda r: r["stages"]["02_watertight"]["hausdorff_p95_vs_raw"], "{:.5f}", "low"),
        ("S3 Decimate", "Non-manifold vertices", lambda r: r["stages"]["03_decimated"].get("non_manifold_vertices"), "{:.1f}", "low"),
        ("S3 Decimate", "Degenerate faces", lambda r: r["stages"]["03_decimated"].get("degenerate_faces"), "{:.1f}", "low"),
        ("S3 Decimate", "Edge length `p99`", lambda r: r["stages"]["03_decimated"]["edge_p99"], "{:.5f}", "low"),
        ("S3 Decimate", "Edge length `max`", lambda r: r["stages"]["03_decimated"]["edge_max"], "{:.5f}", "low"),
        ("S3 Decimate", "Aspect ratio `p99`", lambda r: r["stages"]["03_decimated"]["aspect_p99"], "{:.2f}", "low"),
        ("S3 Decimate", "Min interior angle `p01` (deg)", lambda r: r["stages"]["03_decimated"].get("min_angle_p01_deg"), "{:.2f}", "high"),
        ("S3 Decimate", "Sliver triangles (`aspect > 10`) %", lambda r: r["stages"]["03_decimated"]["sliver_pct"], "{:.2f}%", "low"),
        ("S3 Decimate", "Flipped face windings (`vn·fn < 0`) %", lambda r: r["stages"]["03_decimated"]["flipped_winding_pct"], "{:.2f}%", "low"),
        ("S3 Decimate", "Flipped winding vs `00_raw` %", lambda r: r["stages"]["03_decimated"].get("flipped_winding_vs_raw_pct"), "{:.2f}%", "low"),
        ("S3 Decimate", "Normal Consistency vs S2", lambda r: r["stages"]["03_decimated"]["normal_consistency_vs_s2"], "{:.4f}", "high"),
        ("S3 Decimate", "Curvature-high normal err (deg)", lambda r: r["stages"]["03_decimated"].get("curv_normal_err_high_deg"), "{:.2f}", "low"),
        ("S3 Decimate", "Curvature-flat normal err (deg)", lambda r: r["stages"]["03_decimated"].get("curv_normal_err_flat_deg"), "{:.2f}", "low"),
        ("S3 Decimate", "Chamfer L1 vs `00_raw`", lambda r: r["stages"]["03_decimated"]["chamfer_l1_vs_raw"], "{:.6f}", "low"),
        ("S3 Decimate", "`raw → s3` tail `p99.9`", lambda r: r["stages"]["03_decimated"].get("raw_to_s3_p999"), "{:.5f}", "low"),
        ("S3 Decimate", "`raw → s3` tail `p99.99`", lambda r: r["stages"]["03_decimated"].get("raw_to_s3_p9999"), "{:.5f}", "low"),
        ("S3 Decimate", "`raw → s3` max", lambda r: r["stages"]["03_decimated"].get("raw_to_s3_max"), "{:.5f}", "low"),
        ("S3 Decimate", "F-Score @ 0.005 vs `00_raw`", lambda r: r["stages"]["03_decimated"]["fscore_005_vs_raw"], "{:.4f}", "high"),
        ("S3 Decimate", "F-Score @ 0.002 vs `00_raw`", lambda r: r["stages"]["03_decimated"].get("fscore_002_vs_raw"), "{:.4f}", "high"),
        ("S4 UV/Bake", "UV chart count", lambda r: r["stages"]["04_uv"]["uv_charts"], "{:.1f}", "low"),
        ("S4 UV/Bake", "Atlas utilization (%)", lambda r: r["stages"]["04_uv"]["atlas_util_pct"], "{:.1f}%", "high"),
        ("S4 UV/Bake", "UV overlap (%)", lambda r: r["stages"]["04_uv"].get("uv_overlap_pct"), "{:.2f}%", "low"),
        ("S4 UV/Bake", "Texel-density CV (`std/mean`)", lambda r: r["stages"]["04_uv"].get("texel_density_cv"), "{:.3f}", "low"),
        ("S4 UV/Bake", "Clay SSIM vs `00_raw` (windowed)", lambda r: r["stages"]["04_uv"].get("clay_ssim_vs_raw"), "{:.4f}", "high"),
        ("S4 UV/Bake", "Clay Sobel Edge-F1 vs `00_raw`", lambda r: r["stages"]["04_uv"].get("clay_edge_f1_vs_raw"), "{:.4f}", "high"),
        ("S4 UV/Bake", "Normal-map SSIM vs `00_raw`", lambda r: r["stages"]["04_uv"].get("normal_ssim_vs_raw"), "{:.4f}", "high"),
        ("Runtime", "Total postproc time (s/mesh)", lambda r: r["timings"]["total"], "{:.2f}s", "low"),
    ]
    for stg, name, fn, fmt, pref in metric_specs:
        vc = agg(cu_res, fn)
        vo = agg(o3d_res, fn)
        diff = vo - vc
        status = "PARITY"
        if pref == "low" and vo > vc * 1.25 + 1e-4:
            status = "**OPEN3D GAP**"
        elif pref == "high" and vo < vc - 0.01:
            status = "**OPEN3D GAP**"
        lines.append(f"| {stg} | {name} | `{fmt.format(vc)}` | `{fmt.format(vo)}` | {status} (`{diff:+.4f}`) |")
    lines.append("")

    # Per-bucket pass rates & key metrics
    lines.append("## 2. Per-Stress-Bucket Breakdown (`cumesh` vs. Open3D)\n")
    lines.append("| Stress Bucket | N | `cumesh` S3 Edge p99 / Asp p99 / Flip% | Open3D S3 Edge p99 / Asp p99 / Flip% | `cumesh` Pass% | Open3D Pass% |")
    lines.append("| --- | ---: | --- | --- | ---: | ---: |")
    for b in BUCKETS:
        cb = [r for r in cu_res if r["bucket"] == b and "error" not in r]
        ob = [r for r in o3d_res if r["bucket"] == b and "error" not in r]
        if not cb and not ob:
            continue
        c_pass = 100.0 * sum(len(r["failure_codes"]) == 0 for r in cb) / max(1, len(cb))
        o_pass = 100.0 * sum(len(r["failure_codes"]) == 0 for r in ob) / max(1, len(ob))
        c_str = f"`{agg(cb, lambda r: r['stages']['03_decimated']['edge_p99']):.4f}` / `{agg(cb, lambda r: r['stages']['03_decimated']['aspect_p99']):.2f}` / `{agg(cb, lambda r: r['stages']['03_decimated']['flipped_winding_pct']):.1f}%`"
        o_str = f"`{agg(ob, lambda r: r['stages']['03_decimated']['edge_p99']):.4f}` / `{agg(ob, lambda r: r['stages']['03_decimated']['aspect_p99']):.2f}` / `{agg(ob, lambda r: r['stages']['03_decimated']['flipped_winding_pct']):.1f}%`"
        lines.append(f"| `{b}` | {len(ob)} | {c_str} | {o_str} | {c_pass:.0f}% | {o_pass:.0f}% |")
    lines.append("")

    # Failure code frequency
    lines.append("## 3. Automated Failure Code Attribution\n")
    cu_fc = Counter(c for r in cu_res for c in r.get("failure_codes", []))
    o3d_fc = Counter(c for r in o3d_res for c in r.get("failure_codes", []))
    all_codes = sorted(set(cu_fc.keys()) | set(o3d_fc.keys()), key=lambda c: -o3d_fc[c])
    lines.append("| Failure Code | CUDA `cumesh` Count | Open3D Count | Primary Stage |")
    lines.append("| --- | ---: | ---: | --- |")
    for c in all_codes:
        stg = c.split("_")[1] if "_" in c else "?"
        lines.append(f"| `{c}` | {cu_fc[c]} / {len(cu_res)} | **{o3d_fc[c]} / {len(o3d_res)}** | {stg} |")
    lines.append("")

    # Top-5 worst regressing meshes on Open3D
    lines.append("## 4. Top-5 Worst Open3D Regressions (by Slivers, Flipped Windings & Open Boundaries)\n")
    valid_o3d = [r for r in o3d_res if "error" not in r]
    worst_sliv = sorted(valid_o3d, key=lambda r: -r["stages"]["03_decimated"]["aspect_p99"])[:5]
    lines.append("### Worst S3 Slivers (`aspect_p99` & `edge_max`)")
    lines.append("| Mesh ID | Bucket | `edge_p99` | `edge_max` | `aspect_p99` | `sliver_pct` | Failure Codes |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for r in worst_sliv:
        s3 = r["stages"]["03_decimated"]
        lines.append(f"| `{r['short_id']}` | `{r['bucket']}` | `{s3['edge_p99']:.5f}` | `{s3['edge_max']:.5f}` | `{s3['aspect_p99']:.2f}` | `{s3['sliver_pct']:.2f}%` | `{', '.join(r['failure_codes'])}` |")
    lines.append("")

    worst_flip = sorted(valid_o3d, key=lambda r: -r["stages"]["03_decimated"]["flipped_winding_pct"])[:5]
    lines.append("### Worst S3 Flipped Face Windings (`vn · fn < 0`)")
    lines.append("| Mesh ID | Bucket | `flipped_pct` | `s2_boundary_edges` | `s3_boundary_edges` | `nc_vs_s2` | Failure Codes |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for r in worst_flip:
        s2, s3 = r["stages"]["02_watertight"], r["stages"]["03_decimated"]
        lines.append(f"| `{r['short_id']}` | `{r['bucket']}` | `{s3['flipped_winding_pct']:.2f}%` | `{s2['boundary_edges']}` | `{s3['boundary_edges']}` | `{s3['normal_consistency_vs_s2']:.4f}` | `{', '.join(r['failure_codes'])}` |")
    lines.append("")

    with open(md_path, "w") as fp:
        fp.write("\n".join(lines))
    print(f"Wrote {csv_path} and {md_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--scan-json", default="/tmp/hy3d_bench/scan_chunk1263.json")
    ap.add_argument("--per-bucket", type=int, default=5)
    ap.add_argument("--max-faces", type=int, default=1600000)
    ap.add_argument("--manifest", default="docs/hy3d_bench/benchmark_manifest.json")
    ap.add_argument("--backend", choices=["open3d", "cumesh"], default="open3d")
    ap.add_argument("--device", choices=["auto", "cpu", "sycl", "cuda"], default="auto")
    ap.add_argument("--out-json", default="docs/hy3d_bench/results_open3d.json")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--check-si", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--open3d-json", default="docs/hy3d_bench/results_open3d.json")
    ap.add_argument("--cumesh-json", default="docs/hy3d_bench/results_cumesh.json")
    ap.add_argument("--out-dir", default="docs/hy3d_bench")
    args = ap.parse_args()

    if args.device != "auto":
        os.environ["TRELLIS_MESH_DEVICE"] = args.device

    if args.select:
        select_stratified_manifest(
            scan_json=args.scan_json,
            per_bucket=args.per_bucket,
            max_faces=args.max_faces,
            ovoxel_paths=["/tmp/parity_cuda/raw_mesh.pt", "/tmp/parity_xpu/raw_mesh.pt"],
            out_manifest=args.manifest,
        )
    if args.run:
        evaluate_backend(
            manifest_path=args.manifest,
            backend=args.backend,
            out_json=args.out_json,
            render_clay=(not args.no_render),
            check_si=args.check_si,
            workers=args.workers,
            resume=args.resume,
            max_new=args.max_new,
        )
    if args.summarize:
        generate_summary(args.open3d_json, args.cumesh_json, args.out_dir)


if __name__ == "__main__":
    main()
