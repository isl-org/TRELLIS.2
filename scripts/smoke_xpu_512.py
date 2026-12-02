#!/usr/bin/env python3
"""
Stage 6 & 9a smoke runner for TRELLIS.2 on Intel Arc Pro B70 (XPU).

Loads all 8 non-gated TRELLIS.2-4B submodels with low_vram=False (or --low-vram),
measures resident & peak VRAM per stage, and runs the full 512 image-to-3D pipeline
using either real DINOv3 conditioning (if cached/available) or synthetic conditioning
(when holding off on gated DINOv3 weights).
"""
import argparse
import os
import time

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.renderers import EnvMap
from trellis2.utils import render_utils
from trellis2.utils.device_utils import (
    empty_accelerator_cache,
    manual_seed_all,
    resolve_device,
    synchronize_accelerator,
)
import o_voxel


def mem_stats_gb(dev):
    if dev.type == "xpu":
        alloc = torch.xpu.memory_allocated(dev) / 1024**3
        peak = torch.xpu.max_memory_allocated(dev) / 1024**3
        free, total = torch.xpu.mem_get_info(dev)
        return alloc, peak, (total - free) / 1024**3, total / 1024**3
    return 0.0, 0.0, 0.0, 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low-vram", action="store_true", help="Enable low_vram offloading")
    parser.add_argument("--use-real-dinov3", action="store_true", help="Load gated DINOv3 image encoder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out-glb", type=str, default="sample_smoke_512.glb")
    parser.add_argument("--render-preview", action="store_true")
    parser.add_argument("--skip-glb", action="store_true")
    parser.add_argument("--save-mesh", type=str, default=None)
    parser.add_argument("--load-mesh", type=str, default=None)
    args = parser.parse_args()

    dev = resolve_device()
    print(f"[INFO] Device: {dev} | low_vram={args.low_vram} | steps={args.steps} | seed={args.seed}", flush=True)

    if args.load_mesh:
        data = torch.load(args.load_mesh, map_location=dev, weights_only=False)
        from trellis2.representations import MeshWithVoxel
        mesh = MeshWithVoxel(
            data["vertices"].to(dev),
            data["faces"].to(dev),
            origin=data["origin"],
            voxel_size=data["voxel_size"],
            coords=data["coords"].to(dev),
            attrs=data["attrs"].to(dev),
            voxel_shape=data["voxel_shape"],
            layout=data["layout"],
        )
        print(f"[INFO] Loaded cached mesh: verts={tuple(mesh.vertices.shape)}, faces={tuple(mesh.faces.shape)}", flush=True)
    else:
        t0 = time.perf_counter()
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(
            "microsoft/TRELLIS.2-4B",
            load_image_cond_model=args.use_real_dinov3,
            load_rembg_model=False,
        )
        pipeline.low_vram = args.low_vram
        t_load_cpu = time.perf_counter() - t0
        print(f"[STAGE] Loaded 8 models on CPU in {t_load_cpu:.2f}s", flush=True)

        t1 = time.perf_counter()
        pipeline.to(dev)
        synchronize_accelerator(dev)
        t_to_dev = time.perf_counter() - t1
        alloc, peak, drv_used, drv_tot = mem_stats_gb(dev)
        print(
            f"[STAGE] Moved pipeline to {dev} in {t_to_dev:.2f}s | "
            f"alloc={alloc:.2f} GiB, peak={peak:.2f} GiB, drv_used={drv_used:.2f}/{drv_tot:.2f} GiB",
            flush=True,
        )

        manual_seed_all(args.seed)
        if args.use_real_dinov3:
            image = Image.open("assets/example_image/T.png")
            image = pipeline.preprocess_image(image)
            cond_512 = pipeline.get_cond([image], 512)
        else:
            # DINOv3-ViT-L/16 @ 512x512 produces 1 + 4 + (32*32) = 1029 tokens of dim 1024
            cond = torch.randn(1, 1029, 1024, device=dev, dtype=torch.float32)
            cond = torch.nn.functional.layer_norm(cond, cond.shape[-1:])
            cond_512 = {"cond": cond, "neg_cond": torch.zeros_like(cond)}

        sampler_override = {"steps": args.steps}

        # Stage A: Sparse structure
        t = time.perf_counter()
        coords = pipeline.sample_sparse_structure(cond_512, 32, num_samples=1, sampler_params=sampler_override)
        synchronize_accelerator(dev)
        alloc, peak, _, _ = mem_stats_gb(dev)
        print(
            f"[STAGE] sample_sparse_structure: {time.perf_counter()-t:.2f}s | "
            f"coords={tuple(coords.shape)} | alloc={alloc:.2f} GiB, peak={peak:.2f} GiB",
            flush=True,
        )
        assert coords.shape[0] > 0, "Empty sparse structure!"

        # Stage B: Shape SLat
        t = time.perf_counter()
        shape_slat = pipeline.sample_shape_slat(
            cond_512, pipeline.models["shape_slat_flow_model_512"], coords, sampler_params=sampler_override
        )
        synchronize_accelerator(dev)
        alloc, peak, _, _ = mem_stats_gb(dev)
        print(
            f"[STAGE] sample_shape_slat: {time.perf_counter()-t:.2f}s | "
            f"feats={tuple(shape_slat.feats.shape)} finite={shape_slat.feats.isfinite().all().item()} | "
            f"alloc={alloc:.2f} GiB, peak={peak:.2f} GiB",
            flush=True,
        )

        # Stage C: Texture SLat
        t = time.perf_counter()
        tex_slat = pipeline.sample_tex_slat(
            cond_512, pipeline.models["tex_slat_flow_model_512"], shape_slat, sampler_params=sampler_override
        )
        synchronize_accelerator(dev)
        alloc, peak, _, _ = mem_stats_gb(dev)
        print(
            f"[STAGE] sample_tex_slat: {time.perf_counter()-t:.2f}s | "
            f"feats={tuple(tex_slat.feats.shape)} finite={tex_slat.feats.isfinite().all().item()} | "
            f"alloc={alloc:.2f} GiB, peak={peak:.2f} GiB",
            flush=True,
        )

        empty_accelerator_cache(dev)

        # Stage D: Decode latent -> MeshWithVoxel
        t = time.perf_counter()
        mesh = pipeline.decode_latent(shape_slat, tex_slat, 512)[0]
        synchronize_accelerator(dev)
        alloc, peak, _, _ = mem_stats_gb(dev)
        print(
            f"[STAGE] decode_latent: {time.perf_counter()-t:.2f}s | "
            f"verts={tuple(mesh.vertices.shape)}, faces={tuple(mesh.faces.shape)}, "
            f"voxels={tuple(mesh.coords.shape)} | alloc={alloc:.2f} GiB, peak={peak:.2f} GiB",
            flush=True,
        )
        assert mesh.vertices.isfinite().all() and mesh.faces.shape[0] > 0

        if args.save_mesh:
            torch.save(
                {
                    "vertices": mesh.vertices.cpu(),
                    "faces": mesh.faces.cpu(),
                    "origin": mesh.origin.cpu().tolist(),
                    "voxel_size": mesh.voxel_size,
                    "coords": mesh.coords.cpu(),
                    "attrs": mesh.attrs.cpu(),
                    "voxel_shape": mesh.voxel_shape,
                    "layout": mesh.layout,
                },
                args.save_mesh,
            )
            print(f"[INFO] Saved decoded mesh to {args.save_mesh}", flush=True)

    if args.render_preview:
        t = time.perf_counter()
        hdri = cv2.imread("assets/hdri/forest.exr", cv2.IMREAD_UNCHANGED)
        if hdri is not None:
            hdri_rgb = cv2.cvtColor(hdri, cv2.COLOR_BGR2RGB).astype(np.float32)
        else:
            # Fallback studio gradient HDRI if OpenCV wheel lacks OpenEXR support
            y = np.linspace(1.2, 0.2, 128, dtype=np.float32)[:, None, None]
            hdri_rgb = np.broadcast_to(y, (128, 256, 3)).copy()
        envmap = EnvMap(torch.tensor(hdri_rgb, dtype=torch.float32, device=dev))
        res = render_utils.render_snapshot(mesh, resolution=512, nviews=4, envmap=envmap)
        frames = render_utils.make_pbr_vis_frames(res, resolution=512)
        Image.fromarray(frames[0]).save("sample_smoke_512_preview.png")
        print(f"[STAGE] render_preview: {time.perf_counter()-t:.2f}s | saved sample_smoke_512_preview.png", flush=True)

    if args.skip_glb:
        print("[DONE] Skipped GLB export (--skip-glb).", flush=True)
        return

    # Stage E: Export GLB via Open3D postprocess
    t = time.perf_counter()
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=300000,
        texture_size=2048,
        remesh=False,
        verbose=True,
    )
    glb.export(args.out_glb, extension_webp=False)
    reloaded = trimesh.load(args.out_glb)
    print(
        f"[STAGE] to_glb + export ({args.out_glb}): {time.perf_counter()-t:.2f}s | "
        f"file_bytes={os.path.getsize(args.out_glb)} | reloaded={type(reloaded).__name__}",
        flush=True,
    )

    print("[DONE] TRELLIS.2 XPU smoke run succeeded!", flush=True)


if __name__ == "__main__":
    main()
