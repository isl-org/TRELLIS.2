#!/usr/bin/env python3
"""
Phase 2 (WS2b/WS2c) measurement & profiling harness for TRELLIS.2 on Intel XPU.

Runs a fresh-process inference + to_glb benchmark with:
- Fixed CPU-seeded initial noise (deterministic starting latents across runs)
- Per-phase wall-clock timers (with XPU syncs around each timed phase)
- Named memory counters (max_memory_allocated, max_memory_reserved, mem_get_info)
- Granular sub-step breakdown inside o_voxel.postprocess._to_glb_open3d
- Optional bounded steady-state torch.profiler (CPU + XPU) capture
- Automated GLB geometry quality gate (vertices, faces, normals, flipped windings, edge percentiles)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
os.environ["TRELLIS_PROFILE_TO_GLB"] = "1"

import numpy as np
import torch
import trimesh
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "o-voxel"))

import o_voxel
import o_voxel.postprocess as ov_post
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils.device_utils import (
    empty_accelerator_cache,
    manual_seed_all,
    resolve_device,
    synchronize_accelerator,
)


def mem_snapshot(device: torch.device) -> dict:
    if device.type == "xpu":
        alloc = torch.xpu.memory_allocated(device) / (1024**3)
        max_alloc = torch.xpu.max_memory_allocated(device) / (1024**3)
        res = torch.xpu.memory_reserved(device) / (1024**3)
        max_res = torch.xpu.max_memory_reserved(device) / (1024**3)
        free_b, total_b = torch.xpu.mem_get_info(device)
        return {
            "allocated_gib": round(alloc, 3),
            "max_allocated_gib": round(max_alloc, 3),
            "reserved_gib": round(res, 3),
            "max_reserved_gib": round(max_res, 3),
            "driver_used_gib": round((total_b - free_b) / (1024**3), 3),
            "driver_total_gib": round(total_b / (1024**3), 3),
        }
    return {}


def inspect_glb(glb_path: Path) -> dict:
    loaded = trimesh.load(str(glb_path), force="mesh")
    v = np.asarray(loaded.vertices, dtype=np.float32)
    f = np.asarray(loaded.faces, dtype=np.int32)
    vn = np.asarray(loaded.vertex_normals, dtype=np.float32)
    e0 = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=1)
    e1 = np.linalg.norm(v[f[:, 2]] - v[f[:, 1]], axis=1)
    e2 = np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=1)
    edges = np.concatenate([e0, e1, e2])
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    degen = int(np.sum(fn_len[:, 0] < 1e-12))
    fn_unit = fn / np.maximum(fn_len, 1e-12)
    v_avg = vn[f].mean(axis=1)
    v_avg_len = np.linalg.norm(v_avg, axis=1, keepdims=True)
    v_avg_unit = v_avg / np.maximum(v_avg_len, 1e-12)
    flipped_pct = float(100.0 * np.mean(np.sum(fn_unit * v_avg_unit, axis=1) < 0))
    n_err = np.abs(np.linalg.norm(vn, axis=1) - 1.0)
    non_unit = int(np.sum(n_err > 1e-4))
    return {
        "file_mb": round(glb_path.stat().st_size / (1024**2), 2),
        "vertices": int(len(v)),
        "faces": int(len(f)),
        "finite": bool(np.isfinite(v).all() and np.isfinite(vn).all()),
        "degenerate_faces": degen,
        "non_unit_normals": non_unit,
        "flipped_winding_pct": round(flipped_pct, 2),
        "edge_p50": round(float(np.percentile(edges, 50)), 4),
        "edge_p95": round(float(np.percentile(edges, 95)), 4),
        "edge_p99": round(float(np.percentile(edges, 99)), 4),
        "edge_max": round(float(np.max(edges)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(REPO_ROOT / "assets/example_image/T.png"))
    ap.add_argument("--pipeline-type", default="512", choices=["512", "1024_cascade", "1536_cascade"])
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--decimation-target", type=int, default=300000)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--remesh", action="store_true")
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--dinov3-dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--compile-ss", action="store_true", help="torch.compile sparse_structure_flow_model")
    ap.add_argument("--profile-neural", action="store_true", help="Capture bounded torch.profiler CPU+XPU summary")
    ap.add_argument("--out-dir", default="/tmp/phase2_bench")
    ap.add_argument("--tag", default="baseline")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    print(f"[bench] tag={args.tag} device={device} pipeline={args.pipeline_type} steps={args.steps} "
          f"low_vram={args.low_vram} dinov3={args.dinov3_dtype} compile_ss={args.compile_ss} remesh={args.remesh}")

    t_load0 = time.perf_counter()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.low_vram = args.low_vram
    pipeline.to(device)
    if args.dinov3_dtype != "fp32":
        dt = torch.float16 if args.dinov3_dtype == "fp16" else torch.bfloat16
        pipeline.image_cond_model.model.to(dtype=dt)
        orig_call = pipeline.image_cond_model.__call__
        def _cast_call(imgs):
            with torch.amp.autocast(device_type=device.type, dtype=dt):
                return orig_call(imgs)
        pipeline.image_cond_model.__call__ = _cast_call
    if args.compile_ss:
        pipeline.models["sparse_structure_flow_model"] = torch.compile(
            pipeline.models["sparse_structure_flow_model"]
        )
    synchronize_accelerator(device)
    t_load = time.perf_counter() - t_load0
    mem_after_load = mem_snapshot(device)
    print(f"[bench] load: {t_load:.2f}s | mem={mem_after_load}")

    image = Image.open(args.image)
    image = pipeline.preprocess_image(image)

    # Instrument decode_shape_slat & flexible_dual_grid_to_mesh & decode_tex_slat
    stage_times = {}
    orig_fdg = o_voxel.convert.flexible_dual_grid_to_mesh
    fdg_time = [0.0]

    def _timed_fdg(*a, **kw):
        synchronize_accelerator(device)
        t0 = time.perf_counter()
        res = orig_fdg(*a, **kw)
        synchronize_accelerator(device)
        fdg_time[0] += time.perf_counter() - t0
        return res

    o_voxel.convert.flexible_dual_grid_to_mesh = _timed_fdg

    # Warmup / measured single run (or 2nd run if compile_ss enabled)
    iters = 2 if args.compile_ss else 1
    for it in range(iters):
        manual_seed_all(args.seed)
        fdg_time[0] = 0.0
        if device.type == "xpu":
            torch.xpu.reset_peak_memory_stats(device)

        # 1. Conditioning
        synchronize_accelerator(device)
        t0 = time.perf_counter()
        cond_512 = pipeline.get_cond([image], 512)
        cond_1024 = pipeline.get_cond([image], 1024) if args.pipeline_type != "512" else None
        synchronize_accelerator(device)
        stage_times["get_cond"] = time.perf_counter() - t0

        # 2. Sparse structure
        ss_res = {"512": 32, "1024_cascade": 32, "1536_cascade": 32}[args.pipeline_type]
        synchronize_accelerator(device)
        t0 = time.perf_counter()
        coords = pipeline.sample_sparse_structure(
            cond_512, ss_res, num_samples=1,
            sampler_params={"steps": args.steps},
        )
        synchronize_accelerator(device)
        stage_times["sample_sparse_structure"] = time.perf_counter() - t0
        coords_sha = hashlib.sha256(coords.detach().cpu().numpy().tobytes()).hexdigest()[:16]

        # 3. Shape SLat
        synchronize_accelerator(device)
        t0 = time.perf_counter()
        if args.pipeline_type == "512":
            shape_slat = pipeline.sample_shape_slat(
                cond_512, pipeline.models["shape_slat_flow_model_512"],
                coords, sampler_params={"steps": args.steps},
            )
            res = 512
        else:
            lr_res = 512
            hr_res = 1024 if args.pipeline_type == "1024_cascade" else 1536
            shape_slat, res = pipeline.sample_shape_slat_cascade(
                cond_512, cond_1024,
                pipeline.models["shape_slat_flow_model_512"],
                pipeline.models["shape_slat_flow_model_1024"],
                lr_res, hr_res, coords,
                sampler_params={"steps": args.steps},
                max_num_tokens=49152,
            )
        synchronize_accelerator(device)
        stage_times["sample_shape_slat"] = time.perf_counter() - t0

        # 4. Tex SLat
        synchronize_accelerator(device)
        t0 = time.perf_counter()
        tex_model = pipeline.models["tex_slat_flow_model_512"] if args.pipeline_type == "512" else pipeline.models["tex_slat_flow_model_1024"]
        tex_cond = cond_512 if args.pipeline_type == "512" else cond_1024
        tex_slat = pipeline.sample_tex_slat(
            tex_cond, tex_model, shape_slat,
            sampler_params={"steps": args.steps},
        )
        synchronize_accelerator(device)
        stage_times["sample_tex_slat"] = time.perf_counter() - t0

        # 5. Decode latent (split shape VAE vs tex VAE vs FDG)
        synchronize_accelerator(device)
        t0 = time.perf_counter()
        if args.profile_neural and it == iters - 1:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.XPU],
                record_shapes=False,
            ) as prof:
                out_mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]
                synchronize_accelerator(device)
            prof_txt = prof.key_averages().table(sort_by="self_xpu_time_total", row_limit=25)
            (out_dir / "decode_profiler.txt").write_text(prof_txt)
            print("\n[decode_latent top XPU ops]\n" + prof_txt)
        else:
            out_mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]
            synchronize_accelerator(device)
        stage_times["decode_latent"] = time.perf_counter() - t0
        stage_times["decode_fdg_subset"] = fdg_time[0]
        mem_peak_neural = mem_snapshot(device)

        neural_total = (
            stage_times["get_cond"]
            + stage_times["sample_sparse_structure"]
            + stage_times["sample_shape_slat"]
            + stage_times["sample_tex_slat"]
            + stage_times["decode_latent"]
        )
        print(f"[bench iter {it}] neural={neural_total:.2f}s "
              f"(cond={stage_times['get_cond']:.2f} ss={stage_times['sample_sparse_structure']:.2f} "
              f"shape={stage_times['sample_shape_slat']:.2f} tex={stage_times['sample_tex_slat']:.2f} "
              f"dec={stage_times['decode_latent']:.2f} [fdg={fdg_time[0]:.2f}]) coords_sha={coords_sha}")

    # 6. to_glb + export
    synchronize_accelerator(device)
    t0 = time.perf_counter()
    glb = o_voxel.postprocess.to_glb(
        vertices=out_mesh.vertices,
        faces=out_mesh.faces,
        attr_volume=out_mesh.attrs,
        coords=out_mesh.coords,
        attr_layout=out_mesh.layout,
        voxel_size=out_mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=args.decimation_target,
        texture_size=args.texture_size,
        remesh=args.remesh,
        remesh_band=1,
        remesh_project=0,
        verbose=True,
    )
    synchronize_accelerator(device)
    stage_times["to_glb"] = time.perf_counter() - t0

    glb_path = out_dir / f"out_{args.pipeline_type}.glb"
    t0 = time.perf_counter()
    glb.export(str(glb_path), extension_webp=False)
    stage_times["glb_export"] = time.perf_counter() - t0

    glb_stats = inspect_glb(glb_path)
    report = {
        "tag": args.tag,
        "pipeline_type": args.pipeline_type,
        "steps": args.steps,
        "seed": args.seed,
        "remesh": args.remesh,
        "low_vram": args.low_vram,
        "dinov3_dtype": args.dinov3_dtype,
        "compile_ss": args.compile_ss,
        "coords_sha256_16": coords_sha,
        "raw_mesh": {"vertices": int(out_mesh.vertices.shape[0]), "faces": int(out_mesh.faces.shape[0])},
        "load_s": round(t_load, 3),
        "stage_times_s": {k: round(v, 3) for k, v in stage_times.items()},
        "neural_total_s": round(neural_total, 3),
        "e2e_excl_load_s": round(neural_total + stage_times["to_glb"] + stage_times["glb_export"], 3),
        "to_glb_substeps_s": {k: round(v, 3) for k, v in ov_post.LAST_TO_GLB_TIMINGS.items()},
        "mem_after_load": mem_after_load,
        "mem_peak_neural": mem_peak_neural,
        "glb_stats": glb_stats,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
