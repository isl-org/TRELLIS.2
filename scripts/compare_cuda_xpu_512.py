"""Controlled-input CUDA vs XPU 512 parity & 2x2 postprocessing ablation runner.

Works identically on both:
  - Intel Arc Pro B70 (XPU, Open3D backend)
  - NVIDIA RTX 4090 (CUDA, upstream cumesh/flex_gemm/nvdiffrast backend)

Uses deterministic CPU-generated noise tensors so CUDA and XPU receive bit-identical
initial noise at every diffusion stage.
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve_dev(explicit: str = None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu:0")
    return torch.device("cpu")


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "xpu":
        torch.xpu.synchronize(dev)


def _empty_cache(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "xpu":
        torch.xpu.empty_cache()


def _cpu_randn(shape, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(device)


def run_postproc_only(raw_mesh_path: str, out_glb: str, dev: torch.device,
                      decimation_target: int, texture_size: int, remesh: bool):
    import o_voxel
    d = torch.load(raw_mesh_path, map_location="cpu", weights_only=False)
    t0 = time.perf_counter()
    glb = o_voxel.postprocess.to_glb(
        vertices=d["vertices"].to(dev),
        faces=d["faces"].to(dev),
        attr_volume=d["attrs"].to(dev),
        coords=d["coords"].to(dev),
        attr_layout=d["layout"],
        voxel_size=d["voxel_size"],
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
        verbose=True,
    )
    glb.export(out_glb, extension_webp=False)
    _sync(dev)
    print(f"[POSTPROC] Exported {out_glb} in {time.perf_counter()-t0:.2f}s ({os.path.getsize(out_glb)} bytes)", flush=True)


def run_neural_and_export(args, dev: torch.device):
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.modules.sparse import SparseTensor

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[INFO] Device={dev} | low_vram={args.low_vram} | seed={args.seed} | steps={args.steps}", flush=True)

    # Load pipeline (handle both ported and upstream from_pretrained signatures)
    t0 = time.perf_counter()
    try:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(
            "microsoft/TRELLIS.2-4B", load_rembg_model=False
        )
    except TypeError:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.low_vram = args.low_vram
    pipeline.to(dev)
    print(f"[STAGE] Pipeline loaded in {time.perf_counter()-t0:.2f}s", flush=True)

    image = Image.open(args.image)
    image = pipeline.preprocess_image(image)

    with torch.no_grad():
        # 1. DINOv3 image conditioning
        t = time.perf_counter()
        cond_512 = pipeline.get_cond([image], 512)
        _sync(dev)
        print(f"[STAGE] get_cond(512): {time.perf_counter()-t:.2f}s | shape={tuple(cond_512['cond'].shape)}", flush=True)
        torch.save(cond_512["cond"].detach().cpu(), os.path.join(args.out_dir, "cond_512.pt"))

        sampler_override = {"steps": args.steps}

        # 2. Sparse structure with deterministic CPU noise
        t = time.perf_counter()
        flow_ss = pipeline.models["sparse_structure_flow_model"]
        noise_ss = _cpu_randn((1, flow_ss.in_channels, flow_ss.resolution, flow_ss.resolution, flow_ss.resolution), args.seed, dev)
        ss_params = {**pipeline.sparse_structure_sampler_params, **sampler_override}
        if pipeline.low_vram:
            flow_ss.to(dev)
        z_s = pipeline.sparse_structure_sampler.sample(
            flow_ss, noise_ss, **cond_512, **ss_params, verbose=True, tqdm_desc="Sampling sparse structure"
        ).samples
        if pipeline.low_vram:
            flow_ss.cpu()
        dec_ss = pipeline.models["sparse_structure_decoder"]
        if pipeline.low_vram:
            dec_ss.to(dev)
        decoded = dec_ss(z_s) > 0
        if pipeline.low_vram:
            dec_ss.cpu()
        if 32 != decoded.shape[2]:
            ratio = decoded.shape[2] // 32
            decoded = torch.nn.functional.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
        # Always use CPU argwhere for exact cross-backend parity & B70 safety
        coords = torch.argwhere(decoded.cpu())[:, [0, 2, 3, 4]].int().to(dev)
        _sync(dev)
        print(f"[STAGE] sample_sparse_structure: {time.perf_counter()-t:.2f}s | coords={tuple(coords.shape)}", flush=True)
        torch.save(z_s.detach().cpu(), os.path.join(args.out_dir, "z_s.pt"))
        torch.save(coords.detach().cpu(), os.path.join(args.out_dir, "coords.pt"))

        if args.ref_coords:
            coords = torch.load(args.ref_coords, map_location="cpu", weights_only=False).to(dev)
            print(f"[INFO] Overriding coords with {args.ref_coords}: {tuple(coords.shape)}", flush=True)

        # 3. Shape SLat with deterministic CPU noise
        t = time.perf_counter()
        flow_shape = pipeline.models["shape_slat_flow_model_512"]
        noise_shape = SparseTensor(
            feats=_cpu_randn((coords.shape[0], flow_shape.in_channels), args.seed + 1, dev),
            coords=coords,
        )
        sh_params = {**pipeline.shape_slat_sampler_params, **sampler_override}
        if pipeline.low_vram:
            flow_shape.to(dev)
        shape_slat = pipeline.shape_slat_sampler.sample(
            flow_shape, noise_shape, **cond_512, **sh_params, verbose=True, tqdm_desc="Sampling shape SLat"
        ).samples
        if pipeline.low_vram:
            flow_shape.cpu()
        std = torch.tensor(pipeline.shape_slat_normalization["std"])[None].to(shape_slat.device)
        mean = torch.tensor(pipeline.shape_slat_normalization["mean"])[None].to(shape_slat.device)
        shape_slat = shape_slat * std + mean
        _sync(dev)
        print(f"[STAGE] sample_shape_slat: {time.perf_counter()-t:.2f}s | feats={tuple(shape_slat.feats.shape)}", flush=True)
        torch.save({"coords": shape_slat.coords.cpu(), "feats": shape_slat.feats.cpu()}, os.path.join(args.out_dir, "shape_slat.pt"))

        # 4. Texture SLat with deterministic CPU noise
        t = time.perf_counter()
        flow_tex = pipeline.models["tex_slat_flow_model_512"]
        shape_norm = (shape_slat - mean) / std
        in_ch = flow_tex.in_channels
        noise_tex = shape_norm.replace(
            feats=_cpu_randn((shape_norm.coords.shape[0], in_ch - shape_norm.feats.shape[1]), args.seed + 2, dev)
        )
        tx_params = {**pipeline.tex_slat_sampler_params, **sampler_override}
        if pipeline.low_vram:
            flow_tex.to(dev)
        tex_slat = pipeline.tex_slat_sampler.sample(
            flow_tex, noise_tex, concat_cond=shape_norm, **cond_512, **tx_params, verbose=True, tqdm_desc="Sampling texture SLat"
        ).samples
        if pipeline.low_vram:
            flow_tex.cpu()
        t_std = torch.tensor(pipeline.tex_slat_normalization["std"])[None].to(tex_slat.device)
        t_mean = torch.tensor(pipeline.tex_slat_normalization["mean"])[None].to(tex_slat.device)
        tex_slat = tex_slat * t_std + t_mean
        _sync(dev)
        print(f"[STAGE] sample_tex_slat: {time.perf_counter()-t:.2f}s | feats={tuple(tex_slat.feats.shape)}", flush=True)
        torch.save({"coords": tex_slat.coords.cpu(), "feats": tex_slat.feats.cpu()}, os.path.join(args.out_dir, "tex_slat.pt"))

        _empty_cache(dev)

        # 5. Decode latent -> MeshWithVoxel
        t = time.perf_counter()
        mesh = pipeline.decode_latent(shape_slat, tex_slat, 512)[0]
        _sync(dev)
        print(f"[STAGE] decode_latent: {time.perf_counter()-t:.2f}s | verts={tuple(mesh.vertices.shape)}, faces={tuple(mesh.faces.shape)}", flush=True)
        raw_path = os.path.join(args.out_dir, "raw_mesh.pt")
        torch.save(
            {
                "vertices": mesh.vertices.detach().cpu(),
                "faces": mesh.faces.detach().cpu(),
                "origin": mesh.origin.detach().cpu().tolist() if isinstance(mesh.origin, torch.Tensor) else mesh.origin,
                "voxel_size": mesh.voxel_size,
                "coords": mesh.coords.detach().cpu(),
                "attrs": mesh.attrs.detach().cpu(),
                "voxel_shape": mesh.voxel_shape,
                "layout": mesh.layout,
            },
            raw_path,
        )

    if not args.skip_glb:
        out_glb = os.path.join(args.out_dir, f"{args.label}.glb")
        run_postproc_only(raw_path, out_glb, dev, args.decimation_target, args.texture_size, args.remesh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None)
    p.add_argument("--image", default="assets/example_image/T.png")
    p.add_argument("--out-dir", default="/tmp/parity_run")
    p.add_argument("--label", default="output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--ref-coords", default=None)
    p.add_argument("--decimation-target", type=int, default=300000)
    p.add_argument("--texture-size", type=int, default=2048)
    p.add_argument("--remesh", action="store_true")
    p.add_argument("--skip-glb", action="store_true")
    p.add_argument("--postproc-only", action="store_true")
    p.add_argument("--raw-mesh", default=None)
    p.add_argument("--out-glb", default=None)
    args = p.parse_args()

    dev = _resolve_dev(args.device)
    if args.postproc_only:
        run_postproc_only(args.raw_mesh, args.out_glb, dev, args.decimation_target, args.texture_size, args.remesh)
    else:
        run_neural_and_export(args, dev)


if __name__ == "__main__":
    main()
