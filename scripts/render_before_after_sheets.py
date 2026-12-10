#!/usr/bin/env python3
"""Render Before vs. After multi-view clay, textured, texture-map, and UV-map comparison sheets."""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_cuda_vs_xpu import inspect_glb, render_views


def draw_uv_wireframe(uv: np.ndarray, faces: np.ndarray, size: int = 1024) -> Image.Image:
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    u = np.clip(uv[:, 0], 0.0, 1.0) * (size - 1)
    v = (1.0 - np.clip(uv[:, 1], 0.0, 1.0)) * (size - 1)
    pts = np.stack([u, v], axis=1).astype(np.int32)
    # Draw triangle edges in batches using cv2.polylines for speed
    tris = pts[faces]  # [F, 3, 2]
    # Subsample slightly only if huge; 300K triangles is fast in cv2.polylines
    for i in range(0, len(tris), 50000):
        cv2.polylines(canvas, list(tris[i:i + 50000]), isClosed=True, color=(80, 200, 255), thickness=1, lineType=cv2.LINE_AA)
    return Image.fromarray(canvas)


def make_grid(rows_imgs, row_labels, col_labels, cell_w=512, cell_h=512, pad=8, header_h=34, label_w=130):
    n_rows = len(rows_imgs)
    n_cols = len(rows_imgs[0])
    W = label_w + n_cols * cell_w + (n_cols + 1) * pad
    H = header_h + n_rows * cell_h + (n_rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for c, title in enumerate(col_labels):
        x = label_w + pad + c * (cell_w + pad) + 6
        draw.text((x, 8), title, fill=(20, 20, 20))
    for r, (row, rlabel) in enumerate(zip(rows_imgs, row_labels)):
        y = header_h + pad + r * (cell_h + pad)
        draw.text((10, y + cell_h // 2 - 8), rlabel, fill=(20, 20, 20))
        for c, im in enumerate(row):
            x = label_w + pad + c * (cell_w + pad)
            if im.size != (cell_w, cell_h):
                im = im.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="/tmp/phase2_bench/baseline_512/out_512.glb")
    ap.add_argument("--after", default="/tmp/phase2_bench/ws2c_o3d_fp16_512/out_512.glb")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "docs/hy3d_bench/visuals"))
    ap.add_argument("--res", type=int, default=512)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eyes = [
        [0.0, 0.25, 1.85],   # Front
        [1.35, 0.45, 1.35],  # 3/4 Front-Right
        [0.0, 0.25, -1.85],  # Back
        [-1.85, 0.25, 0.0],  # Left
    ]
    view_names = ["Front", "3/4 View", "Back", "Left"]

    stats_b, mesh_b = inspect_glb(args.before)
    stats_a, mesh_a = inspect_glb(args.after)
    views_b = render_views(mesh_b, eyes, res=args.res)
    views_a = render_views(mesh_a, eyes, res=args.res)

    row_labels = [
        f"Before\n(Phase 1)\n{stats_b['faces']:,} tris\np99={stats_b['edge_p50_p95_p99_max'][2]}",
        f"After\n(WS2a.1+2c)\n{stats_a['faces']:,} tris\np99={stats_a['edge_p50_p95_p99_max'][2]}",
    ]

    clay_sheet = make_grid(
        [[Image.fromarray(im) for im in views_b["clay"]], [Image.fromarray(im) for im in views_a["clay"]]],
        row_labels, view_names, cell_w=args.res, cell_h=args.res,
    )
    clay_path = out_dir / "t_png_before_after_clay.png"
    clay_sheet.save(clay_path)

    tex_sheet = make_grid(
        [[Image.fromarray(im) for im in views_b["albedo"]], [Image.fromarray(im) for im in views_a["albedo"]]],
        row_labels, view_names, cell_w=args.res, cell_h=args.res,
    )
    tex_path = out_dir / "t_png_before_after_textured.png"
    tex_sheet.save(tex_path)

    uv_b = draw_uv_wireframe(mesh_b[3], mesh_b[1], size=args.res)
    uv_a = draw_uv_wireframe(mesh_a[3], mesh_a[1], size=args.res)
    maps_sheet = make_grid(
        [
            [Image.fromarray(mesh_b[4]), Image.fromarray(mesh_b[5]), uv_b],
            [Image.fromarray(mesh_a[4]), Image.fromarray(mesh_a[5]), uv_a],
        ],
        row_labels, ["Base Color (Albedo)", "Metallic / Roughness", "UV Map ([0, 1]^2)"],
        cell_w=args.res, cell_h=args.res,
    )
    maps_path = out_dir / "t_png_before_after_textures_uv.png"
    maps_sheet.save(maps_path)

    print("Saved:", clay_path)
    print("Saved:", tex_path)
    print("Saved:", maps_path)


if __name__ == "__main__":
    main()
