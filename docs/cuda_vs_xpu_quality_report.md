# TRELLIS.2 Intel XPU Port — Phase 1 Final Report (Architecture, Porting Summary & CUDA vs. XPU Quality Comparison)

**Date:** 2026-12-01  
**Scope:** Inference-only port of `microsoft/TRELLIS.2-4B` to Intel Arc Pro B70 (`xpu:0`) using PyPI `open3d-xpu==0.20.0` (Phase 1 baseline, prior to Phase 2 optimization and Open3D source updates).

---

## 1. Model Overview & XPU Porting Summary

### Original TRELLIS.2 Inference Architecture
TRELLIS.2 generates textured PBR 3D assets from a single input image in five stages:
1. **Image Conditioning:** `facebook/dinov3-vitl16-pretrain-lvd1689m` encodes the segmented RGBA image into patch tokens (`512` and `1024` resolutions).
2. **Stage 1 — Sparse Structure Diffusion:** Dense 3D DiT (`sparse_structure_flow_model`) + 3D Conv decoder (`sparse_structure_decoder`) predicts occupied voxel coordinates on a `32³` grid.
3. **Stage 2 — Shape Structured Latent (SLat) Diffusion:** Sparse DiT (`shape_slat_flow_model_{512,1024}`) denoises per-voxel geometry latents using sparse full and shifted-window attention.
4. **Stage 3 — Texture SLat Diffusion:** Sparse DiT (`tex_slat_flow_model_{512,1024}`) denoises per-voxel PBR appearance latents conditioned on shape latents and image features.
5. **Latent Decoding & Postprocessing:** Two sparse 3D UNet VAEs (`shape_slat_decoder`, `tex_slat_decoder`) decode flexible dual-grid (FDG) mesh geometry (`o_voxel.convert.flexible_dual_grid_to_mesh`) and sparse 3D PBR voxel attributes (`base_color`, `metallic`, `roughness`, `alpha`). `o_voxel.postprocess.to_glb` then cleans, simplifies (or remeshes), UV-unwraps, bakes PBR textures, and exports a glTF 2.0 `.glb` asset.

### CUDA → XPU Component Replacements (Phase 1 Baseline)

| Component | Original CUDA Implementation | Phase 1 XPU Port Implementation | Device / Round-Trip Notes |
| --- | --- | --- | --- |
| Core runtime & models | PyTorch CUDA (`torch+cu130`) | PyTorch XPU (`torch==2.13.0+xpu`) via `trellis2/utils/device_utils.py` | All neural weights & dense ops resident on `xpu:0` (`low_vram=False`). |
| Dense & sparse attention | `flash_attn` (dense, varlen, windowed) | PyTorch native XPU SDPA (`F.scaled_dot_product_attention`) | Runs natively on `xpu:0` (`ATTN_BACKEND=sdpa`, `SPARSE_ATTN_BACKEND=sdpa`). |
| 3×3×3 submanifold `SparseConv3d` | `flex_gemm` (CUDA/Triton implicit GEMM) | Open3D `open3d.ml.torch.ops.sparse_conv` (SYCL) + Open3D SYCL `core.HashMap` neighbor map (`conv_open3d.py`) | Conv runs on `xpu:0` in `fp32` (cast at `fp16` boundary). Neighbor map queries chunked (`262K` pts) with CPU host round-trip for PyTorch XPU ↔ Open3D `SYCL:0` cross-context interop. |
| Sparse 3D hashmap (`o-voxel` FDG & `grid_sample_3d`) | `o_voxel._C` CUDA hashmap & `flex_gemm.ops.grid_sample` | `Open3DSparseHashMap` (Open3D SYCL `core.HashMap`) + PyTorch XPU trilinear interpolation (`open3d_utils.py`) | Hash lookup runs on `SYCL:0` with CPU host round-trip for cross-context transfer; trilinear gather/interpolation runs on `xpu:0`. |
| Mesh postprocessing (`to_glb`) | `cumesh` (CUDA) + `nvdiffrast` (CUDA) | Open3D `TriangleMesh` (legacy & tensor), `RaycastingScene`, `pca_partition` + parallel `xatlas`, `bake_vertex_attr_textures`, and `open3d_grid_sample_3d` | Hybrid CPU + XPU (detailed breakdown below). Exports standard PNG glTF 2.0 (`extension_webp=False`) for universal/Open3D viewer compatibility. |
| Preview rendering (`PbrMeshRenderer`) | `nvdiffrast` + `nvdiffrec` (CUDA) | Open3D Embree 4 `RaycastingScene(SYCL:0)` + PyTorch XPU IBL PBR shader | Raycasting on `SYCL:0` (host transfer for rays/hits); PBR shading on `xpu:0`. |
| Runtime workarounds | — | CPU-routed `safe_{nonzero,argwhere,boolean_index,unique,bincount}` (`device_utils.py`); explicit `.clone()` after `TriangleMesh.fill_holes()` | Small index/mask tensors round-trip through CPU; `PYTORCH_DEBUG_XPU_FALLBACK=1` logs **0** unintended PyTorch CPU fallbacks. |

### Postprocessing (`o_voxel.postprocess.to_glb`) Execution Placement (CPU vs. XPU)

| Step | Operation | Implementation | Execution Device | Notes |
| --- | --- | --- | --- | --- |
| 1 | Initial hole filling | `o3d.t.geometry.TriangleMesh.fill_holes().clone()` | **CPU** | Mesh transferred from `xpu:0` → CPU once at entry. |
| 2 | High-res BVH build | `o3d.t.geometry.RaycastingScene` (Embree 4) | **CPU** | Built on original mesh for closest-point attribute projection. |
| 3 | Optional remeshing (`remesh=True`) | `RaycastingScene.compute_signed_distance` + `create_isosurfaces` | **CPU** | Flying Edges isosurface extraction (not used in `remesh=False` 512 runs). |
| 4 | Cleanup, QEM simplification & face orientation | `o3d.geometry.TriangleMesh` (`remove_non_manifold_edges`, `cluster_connected_triangles`, bounded-error `simplify_quadric_decimation`) + BFS signed-volume orientation | **CPU** | Dominant `to_glb` runtime cost (~`35s` on `3.16M → 300K` faces). |
| 5 | UV parameterization | Open3D `pca_partition` + `ThreadPoolExecutor` `xatlas.parametrize` | **CPU** (multi-threaded) | Partitions meshes `>50K` faces into ~`50K`-face tiles (~`5.5s` on `300K` faces). |
| 6 | UV position rasterization | `o3d.t.geometry.TriangleMesh.bake_vertex_attr_textures` | **CPU** | Bakes 3D surface positions into `[H, W, 3]` UV map. |
| 7 | Surface projection (BVH) | `RaycastingScene.compute_closest_points` | **CPU** (Embree TBB/SIMD) | Projects valid UV texel positions onto the original high-res mesh. |
| 8 | Sparse 3D PBR attribute sampling | `open3d_grid_sample_3d` (`Open3DSparseHashMap` + trilinear) | **XPU (`SYCL:0` + `xpu:0`)** | Includes CPU host round-trip for PyTorch↔Open3D cross-context SYCL transfer. |
| 9 | Border dilation & GLB export | `cv2.inpaint` (`INPAINT_TELEA`) + unit-normal clamp + `trimesh` PNG GLB export | **CPU** | Produces glTF 2.0 compliant `.glb` with embedded PNG textures. |

---

## 2. CUDA vs. XPU Quality Comparison Setup

**Input:** `assets/example_image/T.png` (`512` pipeline, 12 steps, `seed=42`, bit-identical CPU-generated initial noise)  
**Settings:** `decimation_target=300000`, `texture_size=2048`, `remesh=False`, PNG glTF 2.0 (`extension_webp=False`)  
**Backends:**
- **CUDA Reference (`ssheorey-desk5`):** NVIDIA GeForce RTX 4090 (24 GB), `torch==2.14.1+cu130`, `SPARSE_CONV_BACKEND=flex_gemm`, `ATTN_BACKEND=sdpa`, `cumesh==0.0.1`, `nvdiffrast==0.4.0`, `o-voxel` CUDA.
- **XPU Port (local):** Intel Arc Pro B70 (31 GB), `torch==2.13.0+xpu`, PyPI `open3d-xpu==0.20.0`, `SPARSE_CONV_BACKEND=open3d`, `ATTN_BACKEND=sdpa`, Open3D `_to_glb_open3d` (`low_vram=False`).

---

## Executive Verdict

- **Neural port (`XPU` vs. `CUDA`): PASS.** Stage-by-stage latent parity is tight (`cond_512` cosine similarity `1.0000`, `z_s` cosine similarity `0.9979`, sparse-voxel `coords` IoU `0.9966`), raw decoded surface Chamfer distance is `0.00448` (`0.45%` of the 1.0-unit bounding box), and when postprocessed with the identical CUDA `to_glb` (**A vs. B**), the generated 3D assets are visually indistinguishable in geometric detail and fidelity.
- **Open3D postprocessing (`_to_glb_open3d` vs. CUDA `cumesh + nvdiffrast`): VERY CLOSE, 2 minor geometric polish gaps identified.** On the exact same raw mesh (**A vs. C** and **B vs. D**), Open3D postprocessing achieves **`28.69–29.08 dB` albedo PSNR (`SSIM = 0.975–0.978`)** and **`0.00313–0.00321` Chamfer distance (`0.31%` of bbox)**. Two remaining geometric differences explain the small clay-render gap (`SSIM = 0.944`):
  1. Open3D's `legacy.simplify_quadric_decimation` allows longer sliver triangles (`p99 edge = 0.052`, `max = 0.238`) than `cumesh.simplify` (`p99 = 0.017`, `max = 0.031`).
  2. Flipped face windings (`vn · fn < 0`) are `16.0%` in Open3D vs. `5.0%` in `cumesh` (mostly small open patches and post-BFS `fill_holes` triangles).

---

## 3. Stage-by-Stage Neural Parity & Measured Runtime

| Stage | Metric | CUDA (RTX 4090) | XPU (Arc Pro B70) | Parity (measured) |
| --- | --- | --- | --- | --- |
| DINOv3 `cond_512` | Cosine sim / MAE / Max abs | `(1, 1029, 1024)` | `(1, 1029, 1024)` | `cos=1.0000`, `MAE=1.19e-4`, `max=7.36e-3` |
| Sparse struct `z_s` | Cosine sim / MAE | `(1, 8, 16, 16, 16)` | `(1, 8, 16, 16, 16)` | `cos=0.9979`, `MAE=0.0157` |
| Sparse struct `coords` | Occupied voxels / IoU | `3,527` | `3,529` | **`IoU = 0.9966`** (`3,522` intersection / `3,534` union) |
| `shape_slat` (common voxels) | Mean / Std / Cos sim | `0.10 / 6.00` | `0.03 / 5.95` | `cos=0.6574`* |
| `tex_slat` (common voxels) | Mean / Std / Cos sim | `0.33 / 3.07` | `0.41 / 3.03` | `cos=0.7167`* |
| Raw decoded mesh | Vertices / Faces | `1,414,319` / `3,137,202` | `1,474,083` / `3,287,452` | Chamfer L1 = `0.00448`, p99 Hausdorff = `0.01505` |

*\*Note: `shape_slat` and `tex_slat` noise tensors were indexed by row in `coords`, so the 12 boundary voxels differing between CUDA (`3,527`) and XPU (`3,529`) shifted the per-voxel noise assignment for Stage 2/3, producing two valid diffusion samples of the same `T.png` with matching latent distributions and `0.45%` surface Chamfer distance.*

### Measured Neural & End-to-End Runtime (`512` Pipeline, 12 Steps, `low_vram=False`, Warm)

| Stage | CUDA RTX 4090 (warm) | XPU Arc Pro B70 (Phase 1 unoptimized) | XPU / CUDA |
| --- | --- | --- | --- |
| Pipeline load (CPU + move) | `91.32s` | `46.28s` | `0.51×` |
| DINOv3 `get_cond(512)` | `0.05s` | `0.71s` | `14.2×` |
| `sample_sparse_structure` (12 steps) | `2.46s` | `6.19s` | `2.52×` |
| `sample_shape_slat` (12 steps) | `2.14s` | `7.49s` | `3.50×` |
| `sample_tex_slat` (12 steps) | `1.22s` | `2.84s` | `2.33×` |
| `decode_latent` (2× Sparse VAEs + FDG) | `0.26s` | `11.29s` | `43.4×` |
| **Total neural generation (excl. load)** | **`6.12s`** | **`28.52s`** | **`4.66×`** |
| **Sampling-only subtotal (SS + Shape + Tex)** | **`5.82s`** | **`16.52s`** | **`2.84×`** |
| `to_glb` postproc (`300K` faces, `2048²`) | `13.58s` | `76.34s` | `5.62×` |
| **Total end-to-end (neural + `to_glb`, excl. load)** | **`19.70s`** | **`104.86s`** | **`5.32×`** |
| Peak VRAM allocated | `16.84 GiB` | `16.97 GiB` | `1.01×` |

*\*Note: RTX 4090 timings are steady-state 2nd-iteration measurements in the same process (`low_vram=False`, `15.40 GiB` resident, `16.84 GiB` peak). `decode_latent` (`11.29s` vs `0.26s` = `43.4×`) and `to_glb` (`76.34s` vs `13.58s` = `5.62×`) dominate the Phase 1 XPU gap — directly targeting our Open3D WS2/WS3 (`fp16`/`bf16` `SparseConvSYCL` + fused SYCL neighbor/grid_sample ops) and Phase 2 optimization work.*

---

## 4. 2×2 Cross-Backend Ablation (Measured)

Variants:
- **A (`CUDA + CUDA`):** Upstream RTX 4090 reference (`/tmp/parity_cuda/A_cuda_cuda.glb`)
- **B (`XPU + CUDA`):** XPU raw mesh + CUDA `to_glb` — isolates **neural port** (`/tmp/parity_cuda/B_xpu_cuda.glb`)
- **C (`CUDA + Open3D`):** CUDA raw mesh + Open3D `to_glb` — isolates **Open3D postproc** (`/tmp/parity_xpu/C_cuda_open3d.glb`)
- **D (`XPU + Open3D`):** Full XPU end-to-end (`/tmp/parity_xpu/D_xpu_open3d.glb`)

### Mesh Topology, glTF Validity & Open3D Load

| Metric | A (`CUDA+CUDA`) | B (`XPU+CUDA`) | C (`CUDA+Open3D`) | D (`XPU+Open3D`) |
| --- | --- | --- | --- | --- |
| Postproc runtime (`300K`, `2048²`) | `21.44s` | `19.77s` | `72.36s` | `76.34s` |
| File size (PNG GLB) | `21.87 MB` | `22.89 MB` | `27.25 MB` | `28.41 MB` |
| Vertices (export / welded) | `307,473` / `177,871` | `298,903` / `178,606` | `452,991` / `139,739` | `451,892` / `141,302` |
| Faces | `296,519` | `295,597` | `301,321` | `301,278` |
| Largest component faces | `211,424` | `223,909` | `295,631` | `295,098` |
| Non-unit normals (`\|n\|-1 > 1e-4`) | `1` | `0` | `0` | `0` |
| Degenerate faces | `0` | `0` | `0` | `0` |
| Flipped winding (`vn · fn < 0`) | `5.14%` | `4.89%` | `16.10%` | `15.95%` |
| Edge length `p50 / p95 / p99 / max` | `0.007 / 0.013 / 0.017 / 0.031` | `0.008 / 0.014 / 0.017 / 0.030` | `0.005 / 0.023 / 0.052 / 0.238` | `0.005 / 0.024 / 0.058 / 0.205` |
| Aspect ratio `p50 / p95 / p99` | `1.78 / 3.77 / 5.75` | `1.82 / 3.87 / 5.87` | `1.84 / 4.74 / 9.94` | `1.86 / 4.83 / 10.18` |
| Open3D `t.io` textures loaded | `albedo` + `ao_rough_metal` (`2048²`) | `albedo` + `ao_rough_metal` (`2048²`) | `albedo` + `ao_rough_metal` (`2048²`) | `albedo` + `ao_rough_metal` (`2048²`) |

### 3D Surface Fidelity & 8-View Common-Renderer Image Metrics

| Comparison | What It Measures | Chamfer L1 | Hausdorff p99 | Albedo PSNR / SSIM | Clay PSNR / SSIM |
| --- | --- | --- | --- | --- | --- |
| **A vs. B** | Neural port parity (same CUDA postproc) | `0.00467` | `0.01571` | `20.86 dB` / `0.8534` | `17.88 dB` / `0.8825` |
| **A vs. C** | **Open3D postproc parity (same CUDA mesh)** | **`0.00313`** | **`0.00802`** | **`29.08 dB` / `0.9754`** | **`21.10 dB` / `0.9442`** |
| **B vs. D** | **Open3D postproc parity (same XPU mesh)** | **`0.00321`** | **`0.00818`** | **`28.69 dB` / `0.9784`** | **`21.16 dB` / `0.9454`** |
| **A vs. D** | Full end-to-end (CUDA vs. XPU) | `0.00469` | `0.01523` | `20.95 dB` / `0.8548` | `17.47 dB` / `0.8714` |

---

## 5. Side-by-Side Visual Contact Sheets (3 Views: Front, 3/4, Back)

- **Textured Albedo (A | B | C | D):** `docs/parity_contact_albedo.png`
- **Untextured Smooth Clay (A | B | C | D):** `docs/parity_contact_clay.png`

Visual inspection confirms:
- **A vs. B** (CUDA neural vs. XPU neural): Identical structural quality across gears, rivets, cables, pipes, and glass tubes (only minor diffusion-sample tint differences on the cyan glass tubes).
- **A vs. C** and **B vs. D** (CUDA postproc vs. Open3D postproc): Nearly indistinguishable in textured albedo (`SSIM = 0.975–0.978`); clay renders show slightly more localized normal-crease specks on C/D from the `16%` vs `5%` flipped-winding patches and occasional long edges.
