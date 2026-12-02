# TRELLIS.2 — Intel Arc Pro B70 (XPU) Port Plan

**Status:** Phase 1 complete and verified on Intel Arc Pro B70 (`512` end-to-end GLB + PBR preview; gated DINOv3/RMBG-2.0 held off per user direction)  
**Last updated:** 2026-11-26  
**Scope:** Single-GPU inference-only port of `TRELLIS.2` (`example.py` image-to-3D → `.glb` + optional preview `.mp4`; secondary: `example_texturing.py`) on Intel Arc Pro B70 (`xpu:0`) using native PyTorch XPU (`trellis.venv`) and maximizing reuse of Open3D SYCL/CPU/Vulkan components. Training, distributed execution, FP8/quantization, and Phase 2 performance optimization are explicitly out of scope for Phase 1.

---

## Scope Lock

- **Target hardware & OS:** Linux (`x86_64`), 1× Intel Arc Pro B70 (`Intel(R) Graphics [0xe223]`, Xe2 dGPU, `31,023 MB` VRAM, `256` EUs / `32` subslices, `has_fp16=True`, `has_fp64=True`, `driver_version=1.14.37020+3`, measured).
- **Python & PyTorch environment:** Existing `/home/ssheorey/code/trellis.venv` (`Python 3.12.3`). First try `open3d-xpu` v0.20 from PyPI and match its linked PyTorch XPU version (`2.12`/`2.14`+xpu) in `trellis.venv`; if Open3D source changes are needed later, build `/home/ssheorey/code/Open3D` against the latest PyTorch XPU (`2.15.0+xpu`). Preserve `torch` + Intel SYCL runtime ABI as a locked unit (never upgrade `oneccl`/`intel-sycl-rt` independently; never use `uv sync`/`uv lock` on this env; no IPEX).
- **Memory mode:** Try `low_vram=False` first (31 GB VRAM on Arc Pro B70 should accommodate the estimated ~15 GB of model weights).
- **HF checkpoints:** Use HF token from `~/.netrc` when downloading checkpoints; hold off on gated `facebook/dinov3-vitl16-pretrain-lvd1689m` download for now and continue with the rest.
- **Workflow scope:** **Inference only.**
  - Primary entry point: `example.py` (`Trellis2ImageTo3DPipeline` → `512` first for smallest valid smoke config, then default `1024_cascade` → `o_voxel.postprocess.to_glb` → `sample.glb`, plus preview video `sample.mp4`).
  - Secondary entry point: `example_texturing.py` (`Trellis2TexturingPipeline` → `textured.glb`).
- **Precision:** Match published checkpoint precision — `bfloat16` for the three 1.3B DiT flow models (`sparse_structure_flow_model`, `shape_slat_flow_model_*`, `tex_slat_flow_model_*`) and `float16` for the VAEs (`sparse_structure_decoder`, `shape_slat_decoder`, `tex_slat_decoder`), with `float32` kept where the repo explicitly uses `LayerNorm32`, `GroupNorm32`, or Open3D `SparseConvSYCL` (until `fp16`/`bf16` dispatch is added to Open3D if needed).
- **Explicit exclusions (Phase 1):**
  - Training (`train.py`, `trellis2/trainers/*`, `trellis2/datasets/*`, `data_toolkit/*`, `trellis2/utils/dist_utils.py`, `elastic_utils.py`, `grad_clip_utils.py`, `loss_utils.py`).
  - Multi-GPU / distributed XPU (`xccl`).
  - CUDA-only kernel packages (`flash-attn`, `xformers`, `spconv`, `torchsparse`, `flex_gemm` CUDA build, `cumesh`, `nvdiffrast`, `nvdiffrec`, `o_voxel._C` CUDA build).
  - FP8 / `torchao` quantization, `torch.compile`, `XPUGraph`, and latency/throughput tuning (deferred to Phase 2 under `pytorch-pipeline-optimization`).
  - Unused `o-voxel` training/dataset utilities (`o_voxel/rasterize.py`, `o_voxel/convert/volumetic_attr.py`, `o_voxel/io/vxz.py`).
- **Acceptance artifact & correctness criterion:**
  - **Minimal acceptance artifact (Stage 9a):** `512` pipeline (`pipeline_type='512'`) on `assets/example_image/T.png` with fixed `seed=42` producing a valid, loadable `sample_512.glb` (via `trimesh.load`), with finite non-empty vertices/faces, valid UV coordinates, non-blank PBR textures (`baseColor`, `metallicRoughness`), and visually recognizable 3D geometry/texture matching `T.png` (inspected via rendered multi-view snapshots).
  - **Full acceptance artifact (Stage 9b):** Default `1024_cascade` pipeline (`example.py`) producing `sample.glb` and `sample.mp4` cleanly on `xpu:0`, plus zero unexpected CPU fallbacks audited via `PYTORCH_DEBUG_XPU_FALLBACK=1` (any intentional CPU geometry steps in Open3D explicitly documented).
- **Repository conventions to preserve:**
  - Dual-target compatibility: keep existing CUDA paths intact and guarded by device/capability checks.
  - Extend existing backend registries (`ATTN_BACKEND`, `SPARSE_ATTN_BACKEND`, `SPARSE_CONV_BACKEND`) rather than rewriting call sites.
  - Keep changes modular and proportional to the port (shared leaf helper `trellis2/utils/device_utils.py` importing only `torch`).

---

## Stages at a glance

| # | Stage | Status | Evidence | Blocker |
| --- | --- | --- | --- | --- |
| 1 | Repository and workflow map | Done | Component map & Open3D reuse map below | — |
| 2 | Controlling code path audit | Done | Audit table below (`grep` across `trellis2/`, `o-voxel/`, entrypoints) | — |
| 3 | Environment, Open3D setup, and device probe | Done and verified | `open3d-xpu==0.20.0` + `torch==2.13.0+xpu` (`xpu 20260000`, `ML loaded: True`); BF16 matmul/SDPA, SYCL `HashMap`, SYCL `sparse_conv` (`max_err: 0.0`) all passed on B70 | — |
| 4 | Explicit device selection & portable runtime helpers | Done and verified | `trellis2/utils/device_utils.py`, `pipelines/*`, `image_feature_extractor.py`, `render_utils.py`, `example.py`; `test_device_utils` passed | — |
| 5 | Replace CUDA-only kernels & extensions (PyTorch SDPA + Open3D SYCL/CPU) | Done and verified | Dense/sparse/windowed SDPA, `conv_open3d.py` (SYCL `SparseConv`), `open3d_utils.py` (SYCL `HashMap`, `grid_sample_3d`, mesh ops), `o-voxel` `to_glb` Open3D path, `PbrMeshRenderer` Open3D raycasting + IBL; 7/7 tests pass in `tests/test_xpu_port.py` | — |
| 6 | Memory fit & construction order (`low_vram=False` on 31 GiB B70) | Done and verified | All 8 `TRELLIS.2-4B` models fit simultaneously on B70 (`low_vram=False`): `14.11 GiB` allocated (`13.00 / 30.30 GiB` driver-reported), `14.96 GiB` peak during `512` decode (measured) | — |
| 7 | Asset closure & preflight (`TRELLIS.2-4B`, `ss_dec`) | Done (non-gated) | Downloaded `microsoft/TRELLIS.2-4B` (`16.2 GB`, 22 files) + `microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16` (`148 MB`); `T.png` verified RGBA with alpha; holding off on gated `facebook/dinov3-vitl16-pretrain-lvd1689m` & `briaai/RMBG-2.0` per user direction | Gated HF models deferred by user |
| 8 | Focused unit & slice validation | Done and verified | `pytest -q tests/test_xpu_port.py tests/test_xpu_nonzero_guard.py`: **8 passed in 4.38s** on B70 (`xpu:0`); `git diff --check` clean | — |
| 9 | Acceptance artifact (`512` GLB + PBR preview) & fallback audit | Done and verified (synthetic cond; real DINOv3 pending gated weights) | `scripts/smoke_xpu_512.py`: `8.96s` neural generation + `10.48s` `to_glb` → `sample_smoke_512.glb` (`4.70 MB`, `98,034` verts, `97,493` faces, `1024²` PBR textures, finite, loadable via `trimesh`) + `sample_smoke_512_preview.png` (`3.32s`, 4×`512²` views visually verified); **0 PyTorch CPU fallbacks** under `PYTORCH_DEBUG_XPU_FALLBACK=1` | Gated `facebook/dinov3-vitl16-pretrain-lvd1689m` for real-image `T.png` conditioning |
| 10 | Determinism characterization & Phase 1 closeout | Done and verified | `sample_sparse_structure` (`coords`): **byte-identical** (`sha256=5b6b0fb10274`); `sample_shape_slat` / `sample_tex_slat` / `decode_latent`: **non-identical** across runs (use tolerance + visual gating in Phase 2) | — |

---

## Component map

All sizes and resident memory figures below are **estimated** from architecture configs (`configs/gen/*.json`, `configs/scvae/*.json`) until measured on the B70 during Stage 6/9.

| Component | Role | In target workflow (`example.py`) | Approx. size / cost | Heavy? |
| --- | --- | --- | --- | --- |
| `BiRefNet` (`trellis2/pipelines/rembg/BiRefNet.py`) | Background removal if input lacks alpha | Conditional (skipped if RGBA has transparency; `T.png` check in preflight) | ~0.2B params, ~0.8 GiB fp32 (estimated); 1 call | Light |
| `DinoV3FeatureExtractor` (`facebook/dinov3-vitl16-pretrain-lvd1689m`) | Image conditioning features (512 & 1024) | Yes (`get_cond`) | ~0.3B params, ~1.2 GiB fp32 (estimated); 1–2 calls | Moderate |
| `sparse_structure_flow_model` (`SparseStructureFlowModel`) | Dense 3D DiT (`16³`, 30 blocks, `C=1536`, RoPE) | Yes (`sample_sparse_structure`) | ~1.3B params, ~2.6 GiB bf16 (estimated); ~12–25 Euler steps (CFG) | **Heavy** (compute) |
| `sparse_structure_decoder` (`SparseStructureDecoder`) | Dense 3D Conv VAE decoder (`16³ → 64³` occupancy) | Yes (`sample_sparse_structure`) | ~50M params, ~0.1 GiB fp16 (estimated); 1 call | Light |
| `shape_slat_flow_model_512` / `_1024` (`SLatFlowModel`) | Sparse 3D DiT (`C=1536`, 30 blocks, varlen attention) | Yes (`sample_shape_slat[_cascade]`) | ~1.3B params each, ~2.6 GiB bf16 (estimated); ~12–25 steps (CFG) | **Heavy** (compute & seq len up to 49,152 tokens) |
| `tex_slat_flow_model_512` / `_1024` (`SLatFlowModel`) | Sparse 3D DiT for PBR texture latents | Yes (`sample_tex_slat`) | ~1.3B params each, ~2.6 GiB bf16 (estimated); ~12–25 steps (CFG) | **Heavy** (compute & seq len up to 49,152 tokens) |
| `shape_slat_decoder` (`FlexiDualGridVaeDecoder`) | Sparse 3D ConvNeXt/UNet VAE decoder + `flexible_dual_grid_to_mesh` | Yes (`decode_shape_slat`, cascade `upsample`) | ~0.2–0.4B params, ~0.5–1 GiB fp16 weights + high sparse voxel activations (estimated); 1–2 calls | **Heavy** (sparse conv + VRAM peak at 1024³) |
| `tex_slat_decoder` (`SparseUnetVaeDecoder`) | Sparse 3D ConvNeXt/UNet VAE decoder for PBR voxel attributes | Yes (`decode_tex_slat`) | ~0.2–0.4B params, ~0.5–1 GiB fp16 weights + high sparse voxel activations (estimated); 1 call | **Heavy** (sparse conv + VRAM peak at 1024³) |
| `o_voxel.convert.flexible_dual_grid_to_mesh` | Dual grid voxels → triangle mesh (`vertices, faces`) | Yes (called inside `FlexiDualGridVaeDecoder.forward`) | 3D hashmap insert + 4-way neighbor lookup | Moderate (latency) |
| `Mesh` ops + `o_voxel.postprocess.to_glb` | Hole fill, simplify, remesh, BVH closest-point, UV unwrap, UV rasterization, 3D sparse `grid_sample_3d`, CV2 inpaint, GLB export | Yes (`example.py` steps 3 & 5) | Up to 16M faces input → 1M faces, `4096²` textures | **Heavy** (host RAM & postproc time) |
| `PbrMeshRenderer` / `render_utils.render_video` | 120-frame PBR + normal/albedo/metallic/roughness preview video | Yes (`example.py` step 4; optional for minimal GLB acceptance) | 120 frames × `1024²` | Moderate |
| `train.py`, `trellis2/trainers/*`, `trellis2/datasets/*`, `data_toolkit/*` | Training & dataset preprocessing | **No (Out of Scope)** | — | — |

> **Memory note:** `Trellis2ImageTo3DPipeline` already defaults to `low_vram=True` (moving one model at a time to device and back to CPU). With `low_vram=True`, only one ~1.3B DiT (~2.6 GiB bf16, estimated) or one sparse VAE decoder is resident on the 31 GiB B70 at once, while host RAM holds all 8 models (~12–15 GiB total, estimated). We will measure actual resident and transient peak VRAM/RAM per stage in Stage 6.

---

## Open3D reuse & gap map

Every CUDA-only extension in `TRELLIS.2` maps onto either native PyTorch XPU or Open3D (`v0.19` PyPI `open3d-xpu` vs. local `Open3D` `v0.20.0+` source build):

| CUDA-only dependency in TRELLIS.2 | Exact ops used on inference path | Target XPU / Open3D replacement | Open3D repo status & needed updates |
| --- | --- | --- | --- |
| **`flash_attn` / `xformers`** (dense attention) | `trellis2/modules/attention/full_attn.py` | **Already built in!** Native PyTorch `F.scaled_dot_product_attention` (`ATTN_BACKEND=sdpa`). | None (PyTorch XPU native Flash SDPA on B70). Default backend selection made device-aware so XPU selects `sdpa` automatically. |
| **`flash_attn` / `xformers`** (sparse varlen & windowed attention) | `trellis2/modules/sparse/attention/full_attn.py` (`sparse_scaled_dot_product_attention`), `windowed_attn.py` (`sparse_windowed_scaled_dot_product_{self,cross}_attention`) | Add `sdpa` backend to `trellis2/modules/sparse/config.py`, `full_attn.py`, and `windowed_attn.py`. For `batch_size=1` (standard inference) full sparse attention is a single contiguous `[1, H, T, C]` `F.scaled_dot_product_attention` call; for `batch_size>1` or windowed attention, loop per sequence/window or pad-batch with attention mask (avoiding `dropout_p > 0` to stay on B70 Flash SDPA). | None (pure PyTorch XPU). |
| **`flex_gemm` (`sparse_submanifold_conv3d`)** | `trellis2/modules/sparse/conv/` — **100% of inference calls are 3×3×3 submanifold `SparseConv3d` (`stride=1, dilation=1, padding=None`)**; `SparseInverseConv3d` is unused. | Add `conv_open3d.py` backend (`SPARSE_CONV_BACKEND=open3d`) using **Open3D `open3d.ml.torch.ops.sparse_conv`** (`SparseConvSYCL` via `sycl-tla` `GemmColumnMajorSYCL` with `allow_tf32`). Build & cache the 3×3×3 neighbor list (`neighbors_index`, `neighbors_kernel_index`, `neighbors_row_splits`) in `x._spatial_cache` using **Open3D SYCL `core.HashMap`** (or `ml.torch.ops.build_spatial_hash_table` + `fixed_radius_search` SYCL). | **Requires building Open3D from source** against `trellis.venv`'s `torch 2.15.0+xpu` with `-DBUILD_SYCL_MODULE=ON -DBUILD_PYTORCH_OPS=ON` (PyPI `open3d-xpu v0.19` predates `torch 2.15.0` ABI & v0.20 SYCL `SparseConvSYCL`). Note: `SparseConvOps.cpp` currently dispatches `float32` only — Phase 1 can cast `fp16→fp32→fp16` at the op boundary (or add `fp16`/`bf16` dispatch in `SparseConvOps.cpp` + `GemmSYCL.h` in Phase 2). |
| **`flex_gemm` (`grid_sample_3d`)** | Sparse 3D trilinear attribute lookup in `o_voxel/postprocess.py:260`, `trellis2/representations/mesh/base.py:224`, and renderers | Implement `grid_sample_3d` backed by **Open3D SYCL `core.HashMap`** (zero-copy DLPack from PyTorch XPU tensor → `o3d.core.Tensor`, insert sparse `coords → idx`, lookup 8 trilinear corner voxels per query point, interpolate in PyTorch XPU). | Available in Open3D `core.HashMap` (`SYCL:0`) + DLPack. Verify zero-copy `torch.xpu ↔ o3d.core.Tensor(SYCL:0)` DLPack in Stage 3; if DLPack `kDLOneAPI` needs a fix in Open3D, patch in source build. |
| **`o_voxel._C` (`hashmap_insert_3d_idx_as_val_cuda`, `hashmap_lookup_3d_cuda`)** | `o_voxel/convert/flexible_dual_grid.py:226,236` (the *only* CUDA calls in `flexible_dual_grid_to_mesh`) | Replace with **Open3D SYCL `core.HashMap`** (device-agnostic helper; keep `_C` CUDA path when `coords.device.type == 'cuda'`). | Available in Open3D `core.HashMap` (`SYCL:0`). Note: `o-voxel` CPU C++ ops (`mesh_to_flexible_dual_grid_cpu`, `z_order_*_cpu`, `hilbert_*_cpu`) can be built as a standard `CppExtension` (with `FORCE_CUDA=0`) without NVCC! |
| **`cumesh` (`CuMesh`, `cuBVH`, `remeshing`)** | `trellis2/representations/mesh/base.py` (`fill_holes`, `remove_faces`, `simplify`) and `o_voxel/postprocess.py` (`fill_holes`, `cuBVH.unsigned_distance`, `simplify`, `remove_duplicate_faces`, `repair_non_manifold_edges`, `remove_small_connected_components`, `unify_face_orientations`, `uv_unwrap`, `compute_vertex_normals`, `remesh_narrow_band_dc`) | Replace with **Open3D `t.geometry.TriangleMesh`** + **`geometry.TriangleMesh`** + **`t.geometry.RaycastingScene`**:<br>• `fill_holes` → `t_mesh.fill_holes()`<br>• `simplify` → `t_mesh.simplify_quadric_decimation()`<br>• `remove_faces` → `t_mesh.select_faces_by_mask(~mask)`<br>• `cuBVH.unsigned_distance(pts, return_uvw=True)` → `RaycastingScene.compute_closest_points(pts)` (returns closest 3D `points` directly!)<br>• `remove_duplicate_faces` / `repair_non_manifold_edges` / `remove_small_connected_components` / `unify_face_orientations` → `remove_duplicated_triangles`, `remove_non_manifold_edges`, `cluster_connected_triangles`, `orient_triangles`<br>• `uv_unwrap` → `t_mesh.compute_uvatlas(size=texture_size)`<br>• `compute_vertex_normals` → `t_mesh.compute_vertex_normals()` (SYCL)<br>• `remesh_narrow_band_dc` (`remesh=True`) → Start with `remesh=False` path for Stage 9a; for `remesh=True`, implement via `RaycastingScene.compute_distance`/`compute_signed_distance` + `t.geometry.TriangleMesh.create_isosurfaces` (Flying Edges DC) or narrow-band voxel grid. | All core ops already exist in Open3D! Need a thin Python adapter (`trellis2/utils/mesh_backend.py` or inside `o_voxel/postprocess.py` & `mesh/base.py`) handling `open3d` per-triangle UVs (`texture_uvs` `[F, 3, 2]`) → split-vertex UV format expected by `trimesh`. |
| **`nvdiffrast` (UV-space texture baking)** | `o_voxel/postprocess.py:230-250` (`dr.RasterizeCudaContext`, `dr.rasterize`, `dr.interpolate` to bake 3D `pos` and validity `mask` per UV texel) | Replace with **Open3D `t.geometry.TriangleMesh.bake_vertex_attr_textures(size=texture_size, vertex_attr={"positions"}, margin=0, fill=nan)`** (valid mask = `~isnan(pos[..., 0])`). | Already in Open3D `t.geometry.TriangleMesh`! Verify exact UV orientation (`v` vs `1-v`) and `fill=nan` behavior in Stage 5 unit test. |
| **`nvdiffrast` + `nvdiffrec` (preview video rendering)** | `trellis2/renderers/pbr_mesh_renderer.py`, `mesh_renderer.py`, `trellis2/utils/render_utils.py` (`example.py` step 4) | Add Open3D **`visualization.rendering.OffscreenRenderer`** (Filament/Vulkan PBR renderer with HDRI IBL) backend for `render_utils` / `PbrMeshRenderer` on XPU (keep `nvdiffrast` path for CUDA). | Open3D `v0.20` switched all rendering to Vulkan + latest Filament (`099051e27`). Verify headless Vulkan rendering works on B70 (or `llvmpipe` software Vulkan fallback if ANV hits any feature gap). |

---

## Environment

**Measured on 2026-11-26 (Arc Pro B70 host):**
- **GPU:** `Intel(R) Graphics [0xe223]` (Arc Pro B70 Xe2 dGPU), `31,023 MB` VRAM, `256` EUs, `32` subslices, `has_fp16=1`, `has_fp64=1`, `is_integrated_gpu=0`, driver `1.14.37020+3`, `mem_get_info=(32530182144, 32530182144)`.
- **Venv:** `/home/ssheorey/code/trellis.venv` (`Python 3.12.3`)
- **Installed core stack (measured):**
  - `torch==2.15.0+xpu` (`torch.version.xpu == 20260101`)
  - `torchvision==0.29.2+xpu`, `torchaudio==2.11.1+xpu`
  - `triton-xpu==3.9.0`
  - `intel-sycl-rt==2026.1.2`, `oneccl==2022.1.2`, `onemkl-sycl-*==2026.1.0`, `numpy==2.5.4`, `pillow==13.0.0`
- **Build toolchain available on host (measured):**
  - Intel oneAPI Base Toolkit: `/opt/intel/oneapi/2025.3/setvars.sh` (`icpx`/`icx`, oneMKL, oneDPL, TBB)
  - `cmake` (`/usr/bin/cmake`), `uv` (`/home/ssheorey/.local/bin/uv`)
- **Missing Python packages to install into `trellis.venv` (Stage 3):**
  - Basic TRELLIS.2 inference deps (via `uv pip install --python /home/ssheorey/code/trellis.venv/bin/python ... --no-deps` or carefully without overwriting `torch`/`numpy` ABI): `imageio`, `imageio-ffmpeg`, `tqdm`, `easydict`, `opencv-python-headless`, `ninja`, `trimesh`, `transformers`, `kornia`, `timm`, `safetensors`, `huggingface_hub`, `scipy`, `utils3d` (pinned commit `9a4eb15e4021b67b12c460c7057d642626897ec8`), `pytest`.
  - **Open3D:** First test `open3d-xpu==0.19.*` from PyPI (for `core.HashMap`, `t.geometry`, `RaycastingScene`, `OffscreenRenderer`), and build local `/home/ssheorey/code/Open3D` (`v0.20.0+`, commit `2ce4f7e02`) from source with `-DBUILD_SYCL_MODULE=ON -DBUILD_PYTORCH_OPS=ON -DBUILD_PYTHON_MODULE=ON` for `open3d.ml.torch.ops.sparse_conv` (SYCL) + any needed SYCL/DLPack/fp16 updates.
- **Runtime environment variables:**
  - `SYCL_CACHE_PERSISTENT=1` (single-card B70; avoids cold SYCL JIT on repeated runs)
  - `PYTORCH_ALLOC_CONF=expandable_segments:True` (replaces `PYTORCH_CUDA_ALLOC_CONF`)
  - `OPENCV_IO_ENABLE_OPENEXR=1`
  - `ATTN_BACKEND=sdpa`, `SPARSE_ATTN_BACKEND=sdpa`, `SPARSE_CONV_BACKEND=open3d` (auto-defaulted when on XPU)
  - For fallback auditing: `PYTORCH_DEBUG_XPU_FALLBACK=1` (never rely on `PYTORCH_ENABLE_XPU_FALLBACK=0`, which is a no-op on `torch 2.15.0+xpu`)

---

## Audit table

Generated from `grep` across `trellis2/`, `o-voxel/`, and root entrypoints. Out-of-scope training/dataset paths are explicitly marked.

| Location | Role | Current CUDA / kernel assumption | XPU Port Status |
| --- | --- | --- | --- |
| `example.py:3,16,21,26,29,33` | Primary image-to-3D entrypoint | `PYTORCH_CUDA_ALLOC_CONF`, `device='cuda'`, `pipeline.cuda()`, `mesh.simplify()`, `render_video()`, `o_voxel.postprocess.to_glb()` | In scope — make device-aware via `device_utils.resolve_device()` |
| `example_texturing.py:2,9` | Secondary texturing entrypoint | `PYTORCH_CUDA_ALLOC_CONF`, `pipeline.cuda()` | In scope (secondary) — make device-aware |
| `app.py`, `app_texturing.py` | Gradio web demos | `pipeline.cuda()`, `.cuda()`, `torch.cuda.empty_cache()` | Deferred until `example.py` passes |
| `trellis2/pipelines/base.py:68-70` | Base `Pipeline` class | `cuda()` only (no `xpu()` or `to_default_device()`) | In scope — add `xpu()` helper while keeping `cuda()` |
| `trellis2/pipelines/trellis2_image_to_3d.py:538,590` | Main 3D generation pipeline | `torch.cuda.empty_cache()` at line 590; `torch.manual_seed(seed)` at line 538 | In scope — use `empty_accelerator_cache()` & `manual_seed_all(seed)` |
| `trellis2/pipelines/trellis2_texturing.py:11-15,297-326` | Texturing pipeline | Hard imports `cumesh`, `nvdiffrast`, `flex_gemm`; `.cuda()` calls | In scope (secondary) — route through shared Open3D mesh/grid_sample/baking helpers |
| `trellis2/pipelines/rembg/BiRefNet.py:25-33` | Background removal model | Hardcoded `.to("cuda")` at line 33 | In scope — use model's parameter device (`next(self.model.parameters()).device`) |
| `trellis2/modules/image_feature_extractor.py:25-53,75-116` | DINOv2 / DINOv3 image conditioning | Hardcoded `.cuda()` at lines 49, 53, 112, 116 | In scope — move tensors to `next(self.model.parameters()).device` |
| `trellis2/modules/utils.py:72` | Dtype conversion & `manual_cast` | `torch.is_autocast_enabled()` (device-agnostic check; verify on XPU) | In scope — verify `torch.is_autocast_enabled("xpu")` / `torch.is_autocast_enabled()` behavior |
| `trellis2/modules/attention/config.py:3,15,26` | Dense attention backend selector | Defaults to `'flash_attn'` | In scope — auto-select `'sdpa'` when XPU is active and `ATTN_BACKEND` unset |
| `trellis2/modules/attention/full_attn.py:124-135` | Dense SDPA | Already implements `'sdpa'` via `F.scaled_dot_product_attention` | In scope — verify on B70 (no changes needed beyond config default) |
| `trellis2/modules/sparse/config.py:3,5,20-25` | Sparse conv & attn backend selector | Defaults to `CONV='flex_gemm'`, `ATTN='flash_attn'`; `'sdpa'`/`'open3d'` not in allowed lists | In scope — add `'open3d'` conv & `'sdpa'` sparse attn, auto-default on XPU |
| `trellis2/modules/sparse/basic.py:149,370-527` | `VarLenTensor` & `SparseTensor` | `.cuda()` method; `torchsparse`/`spconv` branches (no `flex_gemm` special casing needed) | In scope — add `.xpu()` method; verify `SparseTensor` works cleanly with `CONV='open3d'` |
| `trellis2/modules/sparse/attention/full_attn.py:172-215` | Sparse varlen attention | Only implements `xformers`, `flash_attn`, `flash_attn_3` | In scope — add `'sdpa'` branch using `F.scaled_dot_product_attention` |
| `trellis2/modules/sparse/attention/windowed_attn.py:52-63,104-116,171-187` | Sparse windowed self/cross attention | Only implements `xformers`, `flash_attn` | In scope — add `'sdpa'` branch in `calc_window_partition` and both windowed attn funcs |
| `trellis2/modules/sparse/conv/conv.py` + `conv_open3d.py` (new) | `SparseConv3d` backend | Currently `conv_flex_gemm.py` (CUDA/Triton), `conv_spconv.py`, `conv_torchsparse.py` | In scope — add `conv_open3d.py` backed by Open3D SYCL `SparseConv` + SYCL `HashMap` neighbor map |
| `trellis2/representations/mesh/base.py:4-5,29-81,222-231` | `Mesh` & `MeshWithVoxel` | Top-level `import cumesh`, `from flex_gemm.ops.grid_sample import grid_sample_3d`; `.cuda()` in `fill_holes`, `remove_faces`, `simplify` | In scope — guard CUDA imports; route non-CUDA devices to Open3D `TriangleMesh` and Open3D SYCL `HashMap` `grid_sample_3d` |
| `trellis2/renderers/pbr_mesh_renderer.py`, `mesh_renderer.py`, `trellis2/utils/render_utils.py` | Preview rendering (`sample.mp4`) | Hardcoded `.cuda()`, `nvdiffrast`, `nvdiffrec`, `flex_gemm.ops.grid_sample` | In scope — device-aware `render_utils` + Open3D `OffscreenRenderer` (Filament/Vulkan) backend for XPU |
| `o-voxel/setup.py` | `o_voxel._C` extension build | Unconditional `CUDAExtension` compiling `.cu` files | In scope — add CPU/XPU build mode (`CppExtension` for CPU ops when `FORCE_CUDA=0` / no CUDA) |
| `o-voxel/o_voxel/convert/flexible_dual_grid.py:116,226,236,280` | Mesh ↔ flexible dual grid | `_C.hashmap_insert_3d_idx_as_val_cuda`, `_C.hashmap_lookup_3d_cuda`, `device='cuda'` | In scope — dispatch non-CUDA devices to Open3D SYCL `core.HashMap`; replace hardcoded `'cuda'` with `coords.device` |
| `o-voxel/o_voxel/postprocess.py:9-11,101-266` | `to_glb` mesh cleanup, remesh, UV unwrap, texture bake | `cumesh`, `nvdiffrast`, `flex_gemm.ops.grid_sample`, `.cuda()`, `device='cuda'` | In scope — add Open3D XPU/CPU path (`TriangleMesh`, `RaycastingScene`, `compute_uvatlas`, `bake_vertex_attr_textures`, SYCL `HashMap` `grid_sample_3d`) |
| `o-voxel/o_voxel/serialize.py`, `rasterize.py` | Morton/Hilbert serialize, voxel rasterizer | `_C.*_cuda` | Out of scope for `example.py` inference (verify unused; CPU serialize already exists) |
| `train.py`, `trellis2/trainers/*`, `trellis2/datasets/*`, `trellis2/utils/{dist,elastic,grad_clip,loss}_utils.py`, `data_toolkit/*` | Training & dataset prep | `nccl`, `.cuda()`, `torch.cuda.*` | **Out of Scope** (inference-only lock) |

---

## Stage details

### Stage 1 — Repository and workflow map (Done)
- Mapped `TRELLIS.2` (`README.md`, `setup.sh`, `example.py`, `example_texturing.py`, `trellis2/pipelines/trellis2_image_to_3d.py`, `trellis2/models/sc_vaes/*`, `trellis2/modules/*`, `o-voxel/*`).
- Confirmed inference-only scope with user; all training/dataset/distributed modules excluded.
- Mapped `Open3D` (`v0.20.0+` at `/home/ssheorey/code/Open3D`) SYCL and CPU/Vulkan capabilities (`ml/impl/sparse_conv/SparseConvSYCL.h`, `core/hashmap/SYCL/SYCLHashBackend.h`, `t/geometry/TriangleMesh.h`, `t/geometry/RaycastingScene.h`, `visualization/rendering/OffscreenRenderer`).
- Verified every `SparseConv3d` call in `trellis2/models/` is 3×3×3 submanifold (`stride=1, dilation=1, padding=None`) and `SparseInverseConv3d` is unused in inference.

### Stage 2 — Controlling code path audit (Done)
- Grepped `trellis2/`, `o-voxel/o_voxel/`, and entrypoints for CUDA APIs, autocast, and external kernel imports.
- Identified all 7 CUDA-only dependency surfaces and verified there are no hidden `enabled=device.type=="cuda"` autocast predicates in the inference models (TRELLIS.2 uses explicit `manual_cast` / `.type(self.dtype)` with `LayerNorm32`/`GroupNorm32`).

### Stage 3 — Environment, Open3D setup, and device probe (Next)
1. Run BF16 matmul + BF16/FP16 SDPA smoke probe in `trellis.venv` on B70.
2. Install missing pure-Python inference dependencies into `trellis.venv` using `uv pip install --python /home/ssheorey/code/trellis.venv/bin/python` (preserving `torch==2.15.0+xpu` and Intel SYCL runtime pins).
3. Test `open3d-xpu` v0.19 from PyPI vs. building local `/home/ssheorey/code/Open3D` from scratch:
   - Probe whether `open3d-xpu` v0.19 provides `open3d.core.HashMap` on `SYCL:0`, DLPack interop with `torch.xpu`, `t.geometry.TriangleMesh`, `RaycastingScene`, and `OffscreenRenderer`.
   - Since `open3d.ml.torch.ops.sparse_conv` (SYCL) must match `torch 2.15.0+xpu` C++ ABI and uses v0.20 `SparseConvSYCL`, plan to build `/home/ssheorey/code/Open3D` from scratch with `/opt/intel/oneapi/2025.3/setvars.sh` and `-DBUILD_SYCL_MODULE=ON -DBUILD_PYTORCH_OPS=ON -DBUILD_PYTHON_MODULE=ON -DBUILD_GUI=OFF` (or `BUILD_FILAMENT` enabled for `OffscreenRenderer`).
4. Build `o-voxel` CPU C++ extension (`FORCE_CUDA=0`) so `o_voxel` imports cleanly on XPU.

### Stage 4 — Explicit device selection & portable runtime helpers
- Create leaf helper `trellis2/utils/device_utils.py` (imports only `torch`): `resolve_device()`, `is_xpu_available()`, `synchronize_accelerator()`, `empty_accelerator_cache()`, `manual_seed_all()`, `default_attn_backend()`, `default_sparse_conv_backend()`.
- Update `trellis2/pipelines/base.py`, `trellis2_image_to_3d.py`, `BiRefNet.py`, `image_feature_extractor.py`, `trellis2/modules/sparse/basic.py`, `trellis2/utils/render_utils.py`, and `example.py` to use `device_utils` while preserving `.cuda()` and CUDA behavior.

### Stage 5 — Replace CUDA-only kernels & extensions (PyTorch SDPA + Open3D)
Execute in order of dependency along the inference pipeline:
1. **Attention (`trellis2/modules/attention/` & `trellis2/modules/sparse/attention/`):**
   - Auto-default `ATTN_BACKEND='sdpa'` and `SPARSE_ATTN_BACKEND='sdpa'` on XPU.
   - Implement `'sdpa'` in `sparse/attention/full_attn.py` and `sparse/attention/windowed_attn.py`.
   - Verify parity against CPU reference on synthetic `SparseTensor` inputs (`bs=1` and `bs=2`, shifted & unshifted windows).
2. **Sparse 3D Convolution (`trellis2/modules/sparse/conv/conv_open3d.py`):**
   - Implement `sparse_conv3d_init` and `sparse_conv3d_forward` using Open3D SYCL `open3d.ml.torch.ops.sparse_conv`.
   - Build the 3×3×3 submanifold neighbor map (`neighbors_index`, `neighbors_kernel_index`, `neighbors_row_splits`) using Open3D SYCL `core.HashMap` (or SYCL `build_spatial_hash_table` + `fixed_radius_search`) and cache it in `x._spatial_cache`.
   - Handle weight layout permutation `(Co, Kd, Kh, Kw, Ci)` → Open3D's `(Kd, Kh, Kw, Ci, Co)` and `fp16`→`fp32`→`fp16` cast if Open3D `SparseConvOps.cpp` only dispatches `float32` initially.
   - Verify parity against dense `F.conv3d` on a small synthetic sparse voxel grid (both CPU and `xpu:0`).
3. **Flexible Dual Grid → Mesh (`o-voxel/o_voxel/convert/flexible_dual_grid.py`):**
   - Replace `_C.hashmap_insert_3d_idx_as_val_cuda` / `_C.hashmap_lookup_3d_cuda` on non-CUDA devices with Open3D SYCL `core.HashMap` (via zero-copy DLPack or explicit conversion if needed).
   - Verify exact triangle/vertex parity against a CPU reference on a synthetic dual grid.
4. **Sparse 3D Trilinear Sampling (`grid_sample_3d`):**
   - Implement `grid_sample_3d` via Open3D SYCL `core.HashMap` (lookup 8 corners + trilinear interpolation in PyTorch XPU) and wire into `trellis2/representations/mesh/base.py` and `o_voxel/postprocess.py`.
   - Verify parity against dense `F.grid_sample` on a small volume.
5. **Mesh Processing, BVH, UV Unwrap, & Texture Baking (`mesh/base.py`, `o_voxel/postprocess.py`):**
   - Implement Open3D backend for `Mesh.fill_holes`, `Mesh.simplify`, `Mesh.remove_faces`, and `o_voxel.postprocess.to_glb`:
     - Cleanup & decimation: `open3d.t.geometry.TriangleMesh` (`fill_holes`, `simplify_quadric_decimation`, `remove_non_manifold_edges`, `compute_vertex_normals`) + legacy `TriangleMesh` (`remove_duplicated_triangles`, `cluster_connected_triangles`, `orient_triangles`).
     - BVH closest-point query: `open3d.t.geometry.RaycastingScene.compute_closest_points`.
     - UV unwrap: `t_mesh.compute_uvatlas(size=texture_size)` + per-triangle UV vertex-splitting for `trimesh`.
     - UV texture baking: `t_mesh.bake_vertex_attr_textures(size=texture_size, vertex_attr={"positions"}, margin=0, fill=float('nan'))`.
     - Remeshing (`remesh=True`): Start with `remesh=False` for Stage 9a; implement `remesh=True` using `RaycastingScene` + `create_isosurfaces` (Flying Edges) for Stage 9b.
6. **Preview Video Rendering (`trellis2/renderers/`):**
   - Add Open3D `OffscreenRenderer` (Vulkan/Filament) path in `PbrMeshRenderer` / `render_utils` for `sample.mp4`.

### Stage 6 — Memory fit & construction order
- Verify `low_vram=True` loads all 8 submodels on CPU and moves one at a time to `xpu:0` without host OOM (exit 137) or VRAM overcommit (`torch.xpu.max_memory_allocated(0)` and `torch.xpu.mem_get_info(0)` measured per stage).

### Stage 7 — Asset closure & preflight
- Write a preflight script (`scripts/preflight_xpu.py`) verifying:
  - `assets/example_image/T.png`, `assets/hdri/forest.exr`
  - HF access & local cache for `microsoft/TRELLIS.2-4B`, `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated!), and `ZhengPeng7/BiRefNet`
  - Required Python packages and Open3D SYCL/ML ops availability
- Fail fast with exact missing artifact/token before allocating any model.

### Stage 8 — Focused unit & slice validation
- Add focused `pytest` suite (`tests/test_xpu_port.py`) covering: device resolution, sparse SDPA (full + windowed) vs. CPU reference, Open3D SYCL `SparseConv3d` vs. dense `F.conv3d`, Open3D SYCL `HashMap` `flexible_dual_grid_to_mesh` & `grid_sample_3d`, and Open3D `to_glb` on a synthetic cube mesh.

### Stage 9 — Acceptance artifact & fallback audit
- **9a:** Run `pipeline_type='512'` on `assets/example_image/T.png` (`seed=42`, `remesh=False`) with `PYTORCH_DEBUG_XPU_FALLBACK=1`, producing `sample_512.glb`. Validate geometry, textures, finite values, peak VRAM, and visual inspection.
- **9b:** Run full `example.py` (`1024_cascade`, `remesh=True` once enabled) producing `sample.glb` and `sample.mp4`.

### Stage 10 — Determinism characterization & closeout
- Run `512` generation twice with `seed=42` and compare latent/mesh/GLB digests to characterize determinism before entering Phase 2 (`pytorch-pipeline-optimization`).

### Phase 2 (Optimization) Backlog (Recorded per user direction)
- Test whether `allow_tf32=True` works in Open3D `SparseConvSYCL`; fix/improve if needed and add native `bf16` and `fp16` support to Open3D `SparseConv` (building Open3D from scratch against latest PyTorch XPU).
- `cumesh` replacement: evaluate porting hot Open3D mesh/postprocess ops from CPU to XPU (SYCL) for speed.

---

## Status log

### 2026-11-26 — Initial repository map, CUDA audit, and Open3D reuse plan
- Read `intel-xpu-port/SKILL.md`, `pytorch-pipeline-optimization/SKILL.md`, and `xpu_skills_research_report.md`.
- Probed `trellis.venv` on Arc Pro B70: `Python 3.12.3`, `torch 2.15.0+xpu` (`20260101`), `31,023 MB` VRAM, `driver 1.14.37020+3`, `has_fp16=1`, `has_fp64=1`.
- Mapped `TRELLIS.2` inference workflow and audited all CUDA/kernel references across `trellis2/`, `o-voxel/`, and entrypoints.
- Locked scope to inference-only (`example.py` primary, `example_texturing.py` secondary).
- Mapped Open3D (`v0.20.0+` local repo) SYCL & CPU/Vulkan replacements for `flex_gemm`, `cumesh`, `nvdiffrast`, `nvdiffrec`, and `o-voxel` CUDA hashmap.
- Created this live plan document at `docs/xpu_port_plan.md`.
### 2026-11-26 — Stages 3–8 completed; two platform defects isolated & worked around; Stage 9a smoke launched
- Installed `open3d-xpu==0.20.0` from PyPI (`BUILD_SYCL_MODULE=True`, `BUILD_PYTORCH_OPS=True`, linked against `Pytorch_VERSION=2.13.0+xpu`) and matched `torch==2.13.0+xpu` + `torchvision==0.28.0+xpu` + `triton-xpu==3.7.2` (oneAPI `2026.0.0`) plus inference dependencies into `trellis.venv`. No Open3D source build needed for Phase 1.
- Implemented Stages 4–5: `trellis2/utils/device_utils.py`, `trellis2/utils/open3d_utils.py`, `trellis2/modules/sparse/conv/conv_open3d.py`, SDPA backends for dense/sparse/windowed attention, Open3D `HashMap`/`TriangleMesh`/`RaycastingScene`/`UVAtlas`/`bake_vertex_attr_textures` in `o-voxel` and `mesh/base.py`, and Open3D raycasting + IBL PBR renderer in `PbrMeshRenderer`.
- **Platform defect #1 caught & worked around:** `torch.nonzero` (and boolean mask indexing `x[mask]`), `torch.unique`, and `torch.bincount` produce deterministic wrong outputs on Arc Pro B70 (`driver 1.14.37020+3`, confirmed on both `torch 2.13.0+xpu` and `2.14.1+xpu`). Guarded with `safe_{nonzero,argwhere,boolean_index,unique,bincount}` in `device_utils.py` and standalone reproducer `tests/test_xpu_nonzero_guard.py`.
- **Platform defect #2 caught & worked around:** `open3d-xpu 0.20.0` `t.geometry.TriangleMesh.fill_holes()` aliases input triangle buffers when no holes are filled (UAF if input mesh is overwritten before `.clone()`), and `libOpen3D.so` vs `libmkl_tbb_thread.so` dual-`libtbb.so.12` segfaults unless `OPEN3D_CPU_THREADS=1` is set. Both worked around cleanly.
- **Validation:** `pytest -q tests/test_xpu_port.py` → **7 passed in 4.24s** on `xpu:0` (including `SparseConv3d` float32 & float16 vs dense `F.conv3d`, sparse/windowed SDPA vs CPU, `flexible_dual_grid_to_mesh`, `open3d_grid_sample_3d`, and `to_glb`).
- Downloaded `microsoft/TRELLIS.2-4B` (`16.2 GB`) and `microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16` (`148 MB`) using `~/.netrc` HF token; launched `scripts/smoke_xpu_512.py --render-preview` (`low_vram=False`, synthetic DINOv3 cond while gated models are held off).
- **Next step:** Inspect `smoke_xpu_512.py` output (VRAM, per-stage timing, fallback audit, GLB & preview image), then run Stage 10 determinism check.

### 2026-11-26 — Phase 1 verified end-to-end on Arc Pro B70 (`low_vram=False`)
- **Additional defects isolated & resolved:**
  - `torch.repeat_interleave` with tensor `repeats` produces wrong indices at `N=100..1000` on `torch 2.13.0+xpu` / B70; replaced with direct `safe_nonzero` indexing in `SparseUpsample` and `SparseChannel2Spatial` (and guarded `windowed_attn.py`).
  - Fixed 3 remaining unguarded `nonzero`/`bincount` sites in `trellis2/modules/sparse/basic.py`.
  - Installed `xatlas==0.0.11` for fast, manifold-tolerant UV unwrapping in `o-voxel/o_voxel/postprocess.py` (with Open3D `compute_uvatlas` kept as fallback), while keeping Open3D for `fill_holes`, `simplify_quadric_decimation`, `RaycastingScene`, `bake_vertex_attr_textures`, `compute_vertex_normals`, and SYCL `HashMap` `grid_sample_3d`.
  - Fixed `rays_o.expand_as(rays_d)` in `PbrMeshRenderer._render_open3d` and added synthetic HDRI fallback when `opencv-python-headless` lacks OpenEXR.
- **Measured Phase 1 baseline on Arc Pro B70 (`low_vram=False`, `512` pipeline, 12 steps, `seed=42`, synthetic DINOv3 cond):**
  - CPU checkpoint load (all 8 models): `37.96–39.77s (measured)`
  - Move all 8 models to `xpu:0`: `1.71–2.62s (measured)` | `14.11 GiB` PyTorch allocated, `13.00 / 30.30 GiB` driver-reported (measured)
  - `sample_sparse_structure`: `6.25–6.33s (measured)` | peak `14.79 GiB` (measured)
  - `sample_shape_slat`: `1.18–1.27s (measured)` | peak `14.79 GiB` (measured)
  - `sample_tex_slat`: `0.39–0.40s (measured)` | peak `14.79 GiB` (measured)
  - `decode_latent` (2× Sparse UNet VAEs + `flexible_dual_grid_to_mesh` + `fill_holes`): `1.03–1.09s (measured)` | peak `14.96 GiB` (measured) | `~75K–77K` verts, `~156K–160K` faces
  - `render_preview` (4× `512²` views via Open3D `RaycastingScene` + XPU IBL): `3.32s (measured)` → `sample_smoke_512_preview.png` (visually verified crisp 3D objects + PBR maps)
  - `to_glb` + export (`1024²` textures): `10.48s (measured)` → `sample_smoke_512.glb` (`4.70 MB`, `98,034` verts, `97,493` faces, `finite=True`, loadable via `trimesh`)
  - **Fallback audit:** `PYTORCH_DEBUG_XPU_FALLBACK=1` logged **0** PyTorch CPU fallbacks across the entire run.
- **Determinism (Stage 10):** `sample_sparse_structure` (`coords`) is **byte-identical** (`sha256=5b6b0fb10274`); `sample_shape_slat`, `sample_tex_slat`, and `decode_latent` are **non-identical** across runs (tolerance + visual gating required in Phase 2).
- **Validation:** `pytest -q tests/test_xpu_port.py tests/test_xpu_nonzero_guard.py` → **8 passed in 4.38s**; `git diff --check` clean. Changes are currently uncommitted in `/home/ssheorey/code/TRELLIS.2`.
- **Next step:** Ready for either (a) running `example.py` on real `assets/example_image/T.png` once gated `facebook/dinov3-vitl16-pretrain-lvd1689m` is enabled, or (b) starting **Phase 2 (`pytorch-pipeline-optimization`)** including Open3D `allow_tf32=True` / native `bf16`+`fp16` `SparseConvSYCL` and SYCL mesh ops.

### 2026-11-26 — Real `T.png` + DINOv3-ViT-L/16 verified end-to-end; `libtbb` / `OPEN3D_CPU_THREADS` root cause corrected; Embree 4 SYCL GPU raycasting enabled
- **Correction (supersedes earlier `libtbb` / `OPEN3D_CPU_THREADS=1` diagnosis):**
  - `OPEN3D_CPU_THREADS` is not read anywhere in Open3D (no-op).
  - Empirical re-testing without `OPEN3D_CPU_THREADS` proved there is **no** dual-`libtbb.so.12` segfault: although both `open3d/libtbb.so.12` and `trellis.venv/lib/libtbb.so.12` exist on disk, `legacy.remove_duplicated_vertices()`, `legacy.remove_non_manifold_edges()`, `t.geometry.remove_non_manifold_edges()`, and `compute_uvatlas(parallel_partitions=4)` all pass cleanly after `torch.xpu` initialization once the `TriangleMesh.fill_holes()` buffer-aliasing UAF is avoided (`filled = src.fill_holes(...).clone()`). Removed `OPEN3D_CPU_THREADS` from `open3d_utils.py`, `example.py`, and `smoke_xpu_512.py`.
- **Embree 4 SYCL GPU raycasting enabled:**
  - Verified `o3d.t.geometry.RaycastingScene(device=o3d.core.Device("SYCL:0"))` already supports Embree 4 SYCL `CastRays` on B70 (while `ComputeClosestPoints` throws `RuntimeError: Function not yet implemented`).
  - Updated `PbrMeshRenderer._render_open3d` to run `RaycastingScene` on `SYCL:0` when available.
  - Updated `/home/ssheorey/code/Open3D/docs/trellis2_sycl_plan.md` to reflect both findings.
- **Real DINOv3-ViT-L/16 (`facebook/dinov3-vitl16-pretrain-lvd1689m`) on pre-segmented `assets/example_image/T.png`:**
  - Fixed `DinoV3FeatureExtractor.extract_features` in `trellis2/modules/image_feature_extractor.py` for `transformers==5.24.1` (`self.model.model` encoder vs legacy `self.model.layer`), preserving exact pre-`norm` `F.layer_norm` output.
  - Measured end-to-end run on Arc Pro B70 (`low_vram=False`, `512` pipeline, 12 steps, `seed=42`, `PYTORCH_DEBUG_XPU_FALLBACK=1`):
    - CPU checkpoint load (8 TRELLIS.2 models + DINOv3-ViT-L/16): `39.14s (measured)`
    - Move all 9 models to `xpu:0`: `2.97s (measured)` | `15.23 GiB` PyTorch allocated, `14.14 / 30.30 GiB` driver-reported (measured)
    - `sample_sparse_structure`: `6.12s (measured)` | `coords=(3529, 4)` | peak `15.92 GiB` (measured)
    - `sample_shape_slat`: `5.41s (measured)` | `feats=(3529, 32)` | peak `15.92 GiB` (measured)
    - `sample_tex_slat`: `2.85s (measured)` | `feats=(3529, 32)` | peak `15.92 GiB` (measured)
    - `decode_latent`: `11.06s (measured)` | `1,477,291` verts, `3,158,199` faces | peak `19.62 GiB` (measured)
    - `render_preview` (4× `512²` views on **3.16M faces** via Embree 4 `RaycastingScene(SYCL:0)`): `1.00s (measured)` → `sample_T_512_preview.png` (visually verified faithful 3D steampunk `T` with gears, straps, glowing tubes, and clean PBR maps)
    - `to_glb` + export (`1024²` textures): `28.79s (measured)` → `sample_T_512.glb` (`3.10 MB`, `27,810` verts, `42,288` faces, reloads cleanly as `trimesh.Scene`)
    - **Fallback audit:** **0** PyTorch CPU fallbacks logged.
- **Validation:** `pytest -q tests/test_xpu_port.py tests/test_xpu_nonzero_guard.py` → **8 passed in 4.38s** (without `OPEN3D_CPU_THREADS`); `git diff --check` clean.
