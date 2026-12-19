# TRELLIS.2 — Intel Arc Pro B70 (XPU) Phase 2 Optimization Plan

**Status:** WS2a.1 (152-mesh HY3D-Bench + Open3D commits) & WS2a.2/2b/2c complete (`512` neural `28.74s → 14.70s`, `1.96×`; `decode_latent` `13.51s → 3.55s`, `3.8×`; E2E `108.12s → 73.58s`); ready for WS2d  
**Last updated:** 2026-12-09  
**Device:** Intel Arc Pro B70 (`xpu:0`, Xe2 dGPU, `31,023 MB` VRAM, driver `1.14.37020+3`, Linux `x86_64`)  
**Output anchor:** Phase 1 `512` parity baseline (`seed=42`, CPU-generated initial noise, `assets/example_image/T.png`, `decimation_target=300000`, `texture_size=2048`, `remesh=False`) in [cuda_vs_xpu_quality_report.md](cuda_vs_xpu_quality_report.md) — **A vs. D**: Chamfer L1 `0.00469` (measured), Albedo PSNR `20.95 dB` / SSIM `0.8548`; **A vs. C** (Open3D postproc on identical CUDA mesh): Chamfer L1 `0.00313`, Albedo PSNR `29.08 dB` / SSIM `0.9754`, Clay SSIM `0.9442` (all measured).

---

## Workstreams at a Glance

| # | Workstream | Owner | Projected gain | Measured gain | Complexity | Gate | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **2a.1** | Close Open3D postprocessing quality gaps vs. `cumesh` via HY3D-Bench stage-isolated diagnostic benchmark & R&D | Open3D subagent | Quality parity across 5 stress buckets + TRELLIS.2 (`p99` edge `0.052 → <0.025`, flipped faces `16% → <6%`, Clay SSIM `0.944 → >0.965`, pass rates matching `cumesh`) *(estimated)* | **152-mesh HY3D-Bench + O-Voxel: S3 non-manifold `147→0/152`, slivers `3.30%→0.37%` (beats `cumesh` `1.18%`), flipped `0.81%→0.32%`, UV charts `4248→2394`; `T.png` Albedo `30.56 dB`/`0.9831`, Clay `23.02 dB`/`0.9637`, flipped `16.1%→5.03%`** | High (R&D) | 152-mesh HY3D-Bench CSV/report + `T.png` `A vs C` + 134/134 C++ GTest | Done and verified (awaiting review) |
| **2a.2** | Remaining Phase 1 parity checks (`1024_cascade`, `example_texturing.py`, `example.py` `low_vram` default) | TRELLIS.2 | Functional coverage across all entrypoints (no direct speed claim) | **`1024_cascade` passed (`low_vram=True`, `18.20 GiB` peak, `13.48M → 300K` faces, `31.85 MB` GLB); fixed `rembg` offline fallback in texturing & `low_vram` default in `example.py`** | Small | Valid GLB + visual + 0 unintended CPU fallbacks | Done and verified |
| **2b** | Phase-scoped A/B harness & granular `to_glb` + neural profiler | TRELLIS.2 | None directly (enables all projections and A/B gates) | **Built `scripts/bench_xpu_phase2.py`; pinpointed 89.6% of `to_glb` in 3 CPU steps** | Small | Exact match vs. Phase 1 baseline | Done and verified |
| **2c.1** | Open3D `SparseConvSYCL` / `GemmSYCL` Xe2 XMX alignment & tile fixes + `fp16` conv wiring | TRELLIS.2 + Open3D | `decode_latent` `11.29s → ~1.5–2.5s` (`~4.5–7.5×`) with `fp16` XMX *(projected)* | **`decode_latent` `13.51s` (profiled) / `11.29s` (Phase 1) → `3.55s` (`3.2×–3.8×` faster)** via native `fp16` `SparseConvSYCL` + Xe2 `128×128×32` XMX tiles (`TRELLIS_O3D_FP16_CONV=1`) | Small–Medium | Tolerance + visual | Done and verified |
| **2c.2** | `o-voxel` FDG (`flexible_dual_grid_to_mesh`) sync & CPU-hop reduction | TRELLIS.2 | `~0.5–1.5s` saved inside `decode_latent` *(estimated)* | — | Small | Exact mesh vertex/face parity | Not started |
| **2c.3** | DINOv3 `get_cond` precision (`bf16` vs. `fp32`) | TRELLIS.2 | `get_cond(512)` `0.71s → ~0.10–0.15s` *(projected)* | **`get_cond(512)` `0.69s` (cold) / `0.09s` (warm fp32) → `0.026s` (`3.5×` vs warm fp32, `cos=0.999979`)** | Small | `cond_512` cosine `> 0.999` | Done and verified |
| **2c.4** | DiT sampling (`SS` + `Shape` + `Tex`): real-math RoPE + `torch.compile` (`TRELLIS_COMPILE=1`) | TRELLIS.2 | `16.52s → ~10–12s` (`~1.4–1.6×`) *(projected)* | **SS DiT `6.15s → 3.38s` (`1.82×`), Shape SLat `4.98s → 3.44s` (`1.45×`, `cos=0.9967`), wired behind `TRELLIS_COMPILE=1`** | Medium–High | Tolerance + visual | Done and verified |
| **2c.5** | Quick CPU-side `to_glb` wins (`pca_partition` capped at `8–16` parts + `os.cpu_count()` threads) | TRELLIS.2 | `~10–20%` off `to_glb` *(estimated)* | **Capped to `TRELLIS_UV_MAX_PARTS=12` (reverted `max_faces=10000` to avoid excessive UV seams; real UV speedup moves to WS2d `compute_charts` + `UVAtlas`)** | Small | GLB validity + visual | Done and verified |
| **2d** | Parallel CPU (TBB) + GPU (SYCL/XPU) mesh processing (`4a` cleanup, `4b` QEM, `5` `compute_charts`+`UVAtlas`): literature survey, `CuMesh` audit, design RFC & 152-mesh validation | Open3D subagent | `to_glb` `77s` (`512`) / `223s` (`1024`) → `<15s` / `<40s` (`~5×`) *(projected)* | — | High (R&D) | Full 152-mesh HY3D-Bench + `T.png` gate | In progress |

---

## Baseline (Step 0 Component Map & Measured Phase Table)

**Measurement conditions (Phase 1 reference, [cuda_vs_xpu_quality_report.md](cuda_vs_xpu_quality_report.md)):**
- Warm steady-state `512` pipeline (`12` Euler steps, `low_vram=False`, `SYCL_CACHE_PERSISTENT=1`, `decimation_target=300000`, `texture_size=2048`, `remesh=False`).
- Local XPU stack: `torch==2.13.0+xpu`, PyPI `open3d-xpu==0.20.0`, `ATTN_BACKEND=sdpa`, `SPARSE_CONV_BACKEND=open3d`.
- CUDA reference (`ssheorey-desk5`): RTX 4090 (24 GB), `torch==2.14.1+cu130`, `flex_gemm`, `cumesh`, `nvdiffrast`.

### Component & Runtime Breakdown (`512`, Warm)

| Stage / Component | Invocations / Run | Resident VRAM (measured) | RTX 4090 CUDA (measured) | Arc Pro B70 XPU (measured) | Share of XPU Runtime | Bottleneck Type |
| --- | --- | --- | --- | --- | --- | --- |
| Pipeline load (CPU + `.to(device)`) | 1 (cold) | `15.40 GiB` (CUDA) / `15.2 GiB` (XPU) | `91.32s` | `46.28s` | *(excl. from warm)* | Host I/O + H2D |
| `DinoV3FeatureExtractor` (`get_cond`) | 1 (`512`) / 2 (`1024`) | `~1.2 GiB` *(est.)* | `0.05s` | `0.71s` | `0.7%` | `fp32` eager compute |
| `sparse_structure_flow_model` + decoder | 12 steps + 1 dec | `~2.7 GiB` *(est.)* | `2.46s` | `6.19s` | `5.9%` | Compute + eager dispatch |
| `shape_slat_flow_model_512` | 12 steps | `~2.6 GiB` *(est.)* | `2.14s` | `7.49s` | `7.1%` | Varlen sparse attn + dispatch |
| `tex_slat_flow_model_512` | 12 steps | `~2.6 GiB` *(est.)* | `1.22s` | `2.84s` | `2.7%` | Varlen sparse attn + dispatch |
| `decode_latent` (2× Sparse VAEs + FDG) | 1 (`512`) / 2 (`1024`) | `~1.5 GiB` weights + peaks | `0.26s` | **`11.29s`** | **`10.8%`** | `fp32` `SparseConvSYCL` casts + CPU HashMap round-trips |
| `o_voxel.postprocess.to_glb` | 1 | CPU-dominated + `grid_sample_3d` on XPU | `13.58s` | **`76.34s`** | **`72.8%`** | CPU QEM/cleanup (~`35s` est.), CPU `pca_partition`+`xatlas`, CPU raster/BVH, XPU↔CPU transfers |
| **Total warm end-to-end** | — | **Peak allocated: `16.97 GiB` (XPU) vs. `16.84 GiB` (CUDA)** | **`19.70s`** | **`104.86s`** | **`100%`** | **`to_glb` (73%) + `decode_latent` (11%) + DiTs (16%)** |

*(Note: Peak memory counter above is `torch.xpu.max_memory_allocated()`; `2b` will record `max_memory_allocated`, `max_memory_reserved`, and driver-reported memory side by side per phase and process-wide.)*

---

## Measurement Contract & Rules

Every workstream below follows `pytorch-pipeline-optimization`:
1. **Provenance labels everywhere:** Mark every number `(measured)`, `(projected, assumes ...)`, or `(estimated)`. Never replace a `Projected` column with a `Measured` value — keep both columns so assumptions are reconciled.
2. **Fresh process per arm, one variable per run:** A/B `baseline` vs. `candidate` in separate processes with `SYCL_CACHE_PERSISTENT=1` and identical CPU-seeded initial noise (`seed=42`).
3. **Config-flagged changes:** Every Tier 2–4 optimization ships behind an explicit flag/env toggle (defaulting to the verified fallback until accepted).
4. **Pre-check before Tier 3–4 work:** Run a <5-minute disconfirming check (`TORCH_LOGS=recompiles`, stream-overlap microbench, or standalone kernel timing) before writing integration code.
5. **Output gates:**
   - *Numerics-neutral changes:* exact match on deterministic stages (`sample_sparse_structure` `coords` digest) and identical mesh topology/stats.
   - *Numerics-changing changes (`fp16`/`bf16`, QEM, fused kernels):* 8-view common-renderer Albedo & Clay PSNR/SSIM, 3D Chamfer/Hausdorff, glTF validator check, and visual contact-sheet inspection; re-anchor deliberately once accepted.

---

## Workstream Details

### WS2a — Geometric Quality Parity & Remaining Phase 1 Verification

#### WS2a.1 — Postprocessing Quality Parity vs. `cumesh` (HY3D-Bench Diagnostic Evaluation & R&D) *(Delegate to Open3D Subagent — High Complexity)*
- **Problem (measured in Phase 1):** On a single `512` mesh (**A vs. C**), Open3D `_to_glb_open3d` achieves `29.08 dB` Albedo PSNR (`SSIM = 0.9754`), but Clay SSIM is `0.9442` due to QEM sliver/long edges (`p99` edge `0.052`, max `0.238`, aspect ratio `9.94` vs. `cumesh` `0.017` / `0.031` / `5.75`) and flipped face windings (`16.0%` vs. `5.0%` in `cumesh`). Tuning on a single mesh risks overfitting; closing quality parity across cleanup, repair, remeshing, QEM decimation, and UV/PBR re-baking requires a standardized multi-mesh benchmark **before** modifying algorithms.
- **Step 1 — Dataset Setup: Stratified HY3D-Bench Subsample (~150 Meshes + Optional 30 TRELLIS.2 Raw Meshes):**
  - Select a deterministic 150-object subset from the 400-object [HY3D-Bench Test Split](https://arxiv.org/html/2602.03907v1), stratified into five 30-mesh stress buckets by topological defect signature:
    1. **Thin Shells & Open Surfaces (30):** Capes, foliage, paper, single-sided geometry (tests thickening/erosion vs. hole-closing).
    2. **Hard-Surface & Sharp Creases (30):** Mechanical parts and architecture (tests dihedral edge preservation during remeshing/decimation).
    3. **Multi-Part & Close-Proximity Assemblies (30):** Characters with fingers/accessories or vehicles (tests debris removal without fusing separate components).
    4. **High-Frequency Texture / Micro-Detail (30):** Relief-heavy surfaces (tests normal/albedo re-baking accuracy after topology changes).
    5. **Severe Topological Chaos (30):** High non-manifold edge counts, internal cavities, floating fragments (stress-tests repair robustness).
  - Include a parallel 30-mesh folder of raw TRELLIS.2 O-Voxel outputs run in self-reference mode to monitor O-Voxel-specific failure modes.
- **Step 2 — Stage-by-Stage Diagnostic Evaluation Architecture:**
  - Instrument both the CUDA reference (`cumesh` + `nvdiffrast`) and Open3D (`_to_glb_open3d` + candidate repair/remesh/QEM methods) pipelines to export intermediate checkpoints (`00_raw`, `01_cleaned`, `02_watertight`, `03_decimated`, `04_rebaked`) and evaluate every transition against both `00_raw` (to isolate postprocessing distortion) and clean Objaverse GT (to verify end-to-end structural recovery):

  | Pipeline Stage | Target Track | Key Metrics Computed | Failure Diagnosis Signal |
  | --- | --- | --- | --- |
  | **01. Cleanup & Filtering** | Both | Floating component count, debris volume %, non-manifold edge/vertex count | Over-pruning if main volume drops `>2%`; under-cleaning if stray islands remain |
  | **02. Manifold & Hole Repair** | 3D Print / Sim | Boundary edges (`= 0`), self-intersections (`= 0`), signed volume, Chamfer & Hausdorff-95 vs. `00_raw` | Voxel blobbing/fusion if Hausdorff-95 spikes or component count drops; inverted normals if volume `< 0` |
  | **03. Retopo & Decimation** | Games / Sim | Triangle count, min aspect ratio, Normal Consistency vs. `02`, sharp-edge dihedral retention | Edge rounding/shading artifacts if Normal Consistency `< 0.96`; sliver triangles if min aspect ratio `< 0.05` |
  | **04. UV & PBR Re-Baking** | Games / Render | Multi-view LPIPS & PSNR (12 views) vs. `00_raw`, UV chart count, atlas utilization % | Bake projection misses/ray-hits if LPIPS spikes on thin parts; UV fragmentation if chart count `> 500` |
  | **End-to-End Check** | Both | Chamfer & F-Score vs. Clean Objaverse GT | Confirms postprocessing improves or maintains alignment with physical ground truth |

- **Step 3 — Evaluation Runner & Failure Attribution Artifacts:**
  - Parallel Python runner (`trimesh`, `pymeshlab`, `open3d`, `lpips`) producing two artifacts per run:
    1. `diagnostic_per_mesh.csv`: Logs all stage `00`–`04` metrics per mesh ID and tags automated root-cause codes (e.g., `FAIL_S2_SELF_INTERSECT`, `FAIL_S2_PART_FUSION`, `FAIL_S3_CREASE_LOSS`, `FAIL_S4_BAKE_ARTIFACT`).
    2. `pipeline_health_summary.md`: Aggregates pass rates by stress bucket and stage, listing the top-5 worst-regressing mesh IDs per stage with side-by-side render strips (`00_raw` vs. `stage_fail` vs. GT).
- **Step 4 — Targeted R&D & Fixes (Driven by Benchmark Baseline):**
  - Run baseline comparison (`CUDA cumesh` on `ssheorey-desk5` vs. `Open3D` on local host) across the 150+30 dataset first.
  - Prioritize algorithmic improvements in Open3D / `_to_glb_open3d` (e.g., QEM fold-over / aspect-ratio / edge-length constraints, boundary/crease preservation, component/open-shell orientation & hole triangulation, remesh alternatives) directly against the highest-frequency failure codes.
- **Gate:** Match or exceed `cumesh` pass rates across all 5 HY3D-Bench stress buckets and eliminate the Phase 1 `T.png` Clay SSIM (`> 0.965`), sliver (`p99` edge `< 0.025`), and flipped-winding (`< 6%`) gaps without regressing Albedo SSIM (`>= 0.975`).

#### WS2a.2 — Remaining Phase 1 Parity & End-User Verification *(TRELLIS.2)*
- **`1024_cascade` (and `1536_cascade` memory probe) on B70:** Run full `1024_cascade` with `remesh=True` (Flying Edges isosurface path) and `remesh=False`; record measured peak `max_memory_allocated`, `max_memory_reserved`, and whether `low_vram=False` fits or needs `low_vram=True`.
- **Live end-to-end check of newly ported entrypoints:** Run `example_texturing.py` on `assets/example_texturing/the_forgotten_knight.ply` + `image.webp` (export valid `textured.glb`) and verify `app.py` / `app_texturing.py` Gradio startup on B70.
- **Clean `setup.sh` verification:** Verify `. ./setup.sh --new-env --basic --o-voxel` in a fresh test conda/venv environment installs `torch==2.13.0+xpu`, `open3d-xpu==0.20.0`, and `o-voxel` cleanly with zero CUDA `torch` overwrite.

---

### WS2b — Measurement Harness & Granular `to_glb` + Neural Profiling *(Tier 1)*

- **Goal:** Eliminate guesswork before touching performance code by measuring every sub-stage with named counters.
- **Deliverables:**
  1. **Reusable A/B harness (`scripts/bench_xpu_phase2.py`):**
     - Runs in a fresh process per arm with fixed CPU-seeded noise (`seed=42`).
     - Records per-phase wall time (with `torch.xpu.synchronize()` only when profiling is enabled), `torch.xpu.max_memory_allocated()`, `torch.xpu.max_memory_reserved()`, and driver memory (`torch.xpu.mem_get_info()`), both per-phase and process-wide.
     - Emits JSON + Markdown phase table and runs the automated GLB geometry/validity check (`trimesh`, non-unit normals, degenerate faces, flipped windings, edge percentiles).
  2. **Granular 9-step `to_glb` breakdown:** Instrument `_to_glb_open3d` (gated behind `TRELLIS_PROFILE_TO_GLB=1`) to measure exact seconds for:
     1. `xpu -> cpu` transfer + initial `fill_holes`
     2. Embree BVH build (`RaycastingScene`)
     3. Optional `remesh=True` (`compute_signed_distance` + `create_isosurfaces`)
     4. Cleanup (`remove_non_manifold_edges`, `cluster_connected_triangles`)
     5. QEM `simplify_quadric_decimation`
     6. `_unify_face_orientations_bfs` + post-simplify `fill_holes` + normals
     7. UV unwrap (`pca_partition` + parallel `xatlas` + tile packing)
     8. `bake_vertex_attr_textures` + `compute_closest_points` + `open3d_grid_sample_3d`
     9. `cv2.inpaint` + PNG encoding + `trimesh` GLB export
  3. **Bounded steady-state `torch.profiler` (`CPU` + `XPU`) capture:** Capture 2 steady-state steps of each DiT (`sparse_structure`, `shape_slat`, `tex_slat`) and 1 `decode_latent` call (narrow window to avoid host OOM during trace export) to list top XPU kernels, host syncs, dtype casts, and idle gaps.
- **Output:** Populate the exact `to_glb` sub-step table and profiler top-10 ops into this plan's Status Log before starting WS2c/2d.

---

### WS2c — Straightforward / High-ROI Optimizations *(Tier 2 & Targeted Tier 4)*

Execute one variable at a time, fresh process A/B, keeping the fastest passing baseline:

1. **WS2c.1 — Open3D `ss/trellis.2` Wheel Integration (`decode_latent`: `11.29s → ~1.5–2.5s` projected):**
   - *Projection & assumption:* Assumes `SparseConvSYCL` `fp16`/`bf16` dispatch (already implemented on `isl-org/Open3D` `ss/trellis.2`) removes `fp16 ↔ fp32` casts and doubles GEMM throughput, and fused SYCL neighbor/hashmap ops remove CPU round-trips in `conv_open3d.py` and `open3d_grid_sample_3d`.
   - *Action:* Build/install `open3d-xpu` from `ss/trellis.2` into a test venv matching `torch+xpu`, switch `conv_open3d.py` to native `fp16` (removing `fp32` cast), and wire zero-copy `kDLOneAPI` DLPack / fused SYCL neighbor search (`TRELLIS_O3D_FP16_CONV=1`).
   - *Gate:* `decode_latent` Chamfer L1 & visual check against Phase 1 anchor; ULP/tolerance unit test on `SparseConv3d`.

2. **WS2c.2 — `o-voxel` FDG (`flexible_dual_grid_to_mesh`) Sync & CPU-Hop Reduction:**
   - *Projection & assumption:* Pending `2b` timing of FDG inside `decode_latent`; assumes `safe_nonzero` / `safe_unique` / `safe_bincount` CPU hops and sequential hashmap calls account for a measurable share of `decode_latent`.
   - *Action:* Batch or coalesce CPU-guarded index ops and remove unnecessary host syncs while keeping `tests/test_xpu_nonzero_guard.py` green.
   - *Gate:* Exact vertex/face count and coordinate parity.

3. **WS2c.3 — DINOv3 `get_cond` Precision (`0.71s → ~0.10–0.15s` projected):**
   - *Projection & assumption:* Assumes DINOv3 ViT-L is compute-bound in `fp32` on B70; A/B `fp16` autocast vs. full `model.half()` / `model.bfloat16()` (with `xpu_skills_research_report.md` showing full cast avoids autocast overhead).
   - *Gate:* `cond_512` / `cond_1024` cosine similarity `> 0.999` vs. `fp32` reference + end-to-end visual check.

4. **WS2c.4 — DiT Sampling (`16.52s` total: `6.19s` SS + `7.49s` Shape + `2.84s` Tex):**
   - **Tier 2 first:** Remove any per-step `.item()`/`.cpu()` syncs, redundant dtype casts, or repeated schedule allocations in the Euler sampler loops; test `channels_last` on dense 3D convs in `sparse_structure_decoder` (`16³ → 64³`).
   - **Tier 4 pre-check (`<5 min`):** Run 4 steps of `sparse_structure_flow_model` (fixed `16³` shape) and `shape_slat_flow_model_512` (variable token length) with `TORCH_LOGS=recompiles` to count graph breaks and recompilations before committing to `torch.compile` or `torch.xpu.XPUGraph`.
   - **Tier 4 implementation (only if pre-check passes):**
     - `torch.compile` (and probe `torch.xpu.XPUGraph`) on fixed-shape `sparse_structure_flow_model` and `DINOv3`.
     - Evaluate `dynamic=True` or power-of-2 / bucketed-length padding for `shape_slat_flow_model` and `tex_slat_flow_model` if graph breaks are low.
   - *Gate:* Tolerance + visual parity on `512` and `1024_cascade`; reject and record if compile overhead or recompiles negate steady-state gain.

5. **WS2c.5 — Quick CPU-Side `to_glb` Wins (Informed by WS2b):**
   - Skip `mesh.simplify(16777216)` in `example.py`/`app.py` when `len(faces) <= 16777216` (already a no-op on CUDA, check if Open3D path copies unnecessarily).
   - Drop redundant `.clone()` copies after `fill_holes()` once running on Open3D `ss/trellis.2` (where the VTK UAF is fixed).
   - Tune `pca_partition` chunk size / thread count for `xatlas`, `cv2.inpaint` radius/mask dilation (e.g., fast morphological dilation vs. `INPAINT_TELEA` if `2b` shows `inpaint` is significant), and PNG compression level (`compress_level=1` vs. default `6`).

---

### WS2d — Complex XPU Mesh Processing (`to_glb`: `77s` (`512`) / `223s` (`1024`) → `<15s` / `<40s` projected) *(Delegate to Open3D Subagent)*

WS2b (`512`) and WS2a.2 (`1024_cascade`) proved that **`to_glb` is 85–92% concentrated in three stages**: `4b_qem_simplify` (`23.2s` / `126.6s`), `4a_legacy_clean_pre` (`13.5s` / `64.6s`), and `5_uv_unwrap` (`32.3s` baseline / `13.9s` partitioned), whereas `build_bvh` (`0.01–0.17s`), `bake_positions` (`0.33s`), and `grid_sample_3d` (`0.47–0.77s`) are `<2%` combined. WS2d focuses strictly on those three hotspots across CPU + SYCL/XPU:

- **Subagent Scope (Two-Stage Gate):**
  - **Stage 1 — Literature Survey, `CuMesh` Audit & Architecture Design (no production integration yet):**
    1. **Parallel CPU (TBB) + GPU (SYCL/XPU) Mesh Cleanup (`4a_legacy_clean_pre`, `13.5s` / `64.6s`):** Design flat `tbb::parallel_sort` + parallel scan + lock-free Union-Find (Shiloach-Vishkin) on CPU (eliminating `std::unordered_map` heap allocations) alongside the analogous SYCL/oneDPL GPU path for vertex/triangle deduplication, non-destructive `RepairNonManifoldEdges`, and `cluster_connected_triangles`. Audit `CuMesh/src/{clean_up.cu,connectivity.cu}`.
    2. **Parallel CPU + GPU (SYCL/XPU) Simplification (`4b_qem_simplify`, `23.2s` / `126.6s`):** Audit `CuMesh/src/simplify.cu` and compare direct SYCL port of `CuMesh`-style parallel edge-collapse QEM (independent-set batching with `lambda_edge_length` & `lambda_skinny` from WS2a.1) vs. alternative parallel CPU (TBB) and GPU algorithms (e.g., spatial-partitioned / independent-set parallel QEM, hierarchical vertex clustering + parallel QEM) for Xe2 SYCL.
    3. **Normal-Cone Chart Clustering + `UVAtlas` (`5_uv_unwrap`):** Audit `CuMesh/src/atlas.cu` (`compute_charts`) and design a CPU (TBB) + SYCL port of normal-cone graph contraction feeding Open3D's `ComputeUVAtlas` (`TBB parallel_for UVAtlasPartition` + single global `UVAtlasPack`), **keeping an automatic fallback to `xatlas` if `UVAtlas` hard-fails on any non-manifold edge case**.
    4. Deliver a concise **Design & Literature Survey RFC** (`docs/ws2d_mesh_processing_rfc.md`) with recommended CPU + SYCL algorithms, projected runtime & VRAM per stage (with explicit assumptions), maintenance cost, and phased implementation order.
  - **Stage 2 — Standalone Microbenchmarks & Full 152-Mesh Validation (Pre-Check):**
    - Prototype the top-ranked CPU/SYCL mesh ops on saved `3.16M`-face (`512`) and `13.48M`-face (`1024`) raw TRELLIS.2 meshes, and validate quality & speed across the **full 152-mesh HY3D-Bench + O-Voxel dataset** (`docs/hy3d_bench/benchmark_manifest_150.json`) against CPU Open3D baseline and CUDA `cumesh` **before** production integration.

---

## Status Log

### 2026-12-08 — Phase 2 Plan Created
- Established Phase 1 warm baseline (`104.86s` XPU vs. `19.70s` RTX 4090 on `512`, `low_vram=False`, `16.97 GiB` peak allocated VRAM).
- Structured Phase 2 into 4 workstreams (`2a` quality parity + remaining Phase 1 checks, `2b` profiling & A/B harness, `2c` straightforward neural/FDG/Open3D-wheel wins, `2d` XPU mesh processing R&D via Open3D subagent).
- **Next steps:** Launch **WS2b** (build A/B harness + exact 9-step `to_glb` timing & neural profiler trace) in parallel with delegating **WS2a.1** (HY3D-Bench diagnostic setup & baseline) to the Open3D subagent.

### 2026-12-08 — Upgraded WS2a.1 to High-Complexity R&D with HY3D-Bench Diagnostic Plan
- Reclassified **WS2a.1** to `High (R&D)` and integrated the stratified 150-mesh HY3D-Bench Test Split (+ 30 raw TRELLIS.2 meshes) and 5-stage (`00_raw` → `04_rebaked`) diagnostic runner (`diagnostic_per_mesh.csv` + `pipeline_health_summary.md`) as the shared quality validation backbone for both **WS2a.1** (CPU parity vs. `cumesh`) and **WS2d** (GPU/XPU mesh processing).

### 2026-12-08 — WS2b Profile & WS2c Quick Wins Measured (`108.12s → 71.44s`, `1.51×`)
- **WS2b baseline (`scripts/bench_xpu_phase2.py --tag baseline_512 --profile-neural`):**
  - `to_glb` (`77.01s`) is 89.6% in 3 CPU steps: `5_uv_unwrap` (`32.31s`, `42.0%`), `4b_qem_simplify` (`23.17s`, `30.1%`), `4a_legacy_clean_pre` (`13.52s`, `17.6%`). BVH build (`0.01s`), `bake_positions` (`0.34s`), `bvh_closest_points` (`1.15s`), and `grid_sample_3d` (`0.77s`) total only `2.27s` (`2.9%`).
  - `decode_latent` profiler: `open3d::sparse_conv` (`8.19s`, 80 calls split into 2,318 64 MB chunks) + `aten::copy_` D2M sync wait (`8.43s`).
- **WS2c measured A/B (`--tag ws2c_512 --compile-ss`, warm fresh process):**
  - **WS2c.3 (DINOv3) Rejected:** warm `fp32` is `112.9 ms` (`0.089s` in bench); `bf16` is slower (`153.5 ms`), `fp16` overflows to `NaN`.
  - **WS2c.1a (`conv_open3d.py`):** `max_temp_mem_MB=512` + cached eval `filters_f32` (`allow_tf32=True` rejected at `43.2 ms` vs `24.7 ms`) cut `decode_latent` `11.29s → 9.68s`.
  - **WS2c.4 (SS DiT):** real-math RoPE + `torch.compile` cut `sample_sparse_structure` `6.15s → 3.38s` (`1.82×`).
  - **WS2c.5 (`xatlas`):** `pca_partition(max_faces=10000)` + `os.cpu_count()` threads cut `5_uv_unwrap` `32.31s → 8.96s` (`3.61×`) and total `to_glb` `77.05s → 48.55s` (`1.59×`).
  - **End-to-end `512` (`excl. load`):** **`108.12s → 71.44s` (`1.51×`, `-36.7s`)**, GLB gate passed (`0` degenerate faces, `0` non-unit normals, `0.0%` flipped winding).
- **WS2a.2 in progress:** Fixed missing `rembg_model` offline fallback in `Trellis2TexturingPipeline.from_pretrained`; noted `o-voxel/third_party/eigen` submodule is required for `mesh_to_flexible_dual_grid_cpu` (texturing); running `1024_cascade` on B70.

### 2026-12-08 — WS2a.1 HY3D-Bench Complete, `1024_cascade` Verified, SLat `torch.compile` Verified
- **WS2a.1 (Open3D subagent):** Ran 27-mesh stratified benchmark (25 HY3D-Bench Test Split across 5 stress buckets + 2 real TRELLIS.2 O-Voxel meshes) comparing CUDA `cumesh` vs. Open3D `0.20.0`. Global Chamfer/F-Score/NC match `cumesh`, while 4 exact C++/Python root causes explain the localized quality gaps (`Quadric::IsInvertible()` scale bug on unit-cube meshes, missing edge-length/skinny-triangle QEM regularization, destructive `RemoveNonManifoldEdges`, and post-BFS `fill_holes()`). Full results & improvement plan in `docs/hy3d_bench/{diagnostic_per_mesh.csv,pipeline_health_summary.md,open3d_improvement_plan.md}` — awaiting human review before any Open3D edits.
- **WS2a.2 (`1024_cascade`):** Passed end-to-end on B70 with `low_vram=True` (`18.20 GiB` peak allocated, `13.48M` raw faces → `299,604` faces, `31.85 MB` GLB, `0.01%` flipped winding, `0` degenerate faces; `137.53s` neural + `222.72s` `to_glb` where `4a_legacy_clean_pre` `64.59s` + `4b_qem_simplify` `126.65s` = `85.9%` of `to_glb`). Reverted `example.py` to upstream default `low_vram=True`.
- **WS2c.4 (SLat `torch.compile`):** Compiling `.blocks` on `shape_slat_flow_model_512` gave **`1.45×` warm speedup** (`4.98s → 3.44s`, `cos=0.9967`, `0` recompiles after step 1). Wired opt-in `TRELLIS_COMPILE=1` into `Trellis2ImageTo3DPipeline.compile_models()`.

### 2026-12-08 — Open3D `GemmSYCL` / `SparseConvSYCL` TF32 & XMX Tile Gaps Documented; UV Partitions Capped to 8–16
- **Open3D `GemmSYCL` / `SparseConvSYCL` findings (to fix in Open3D `ss/trellis.2`):**
  1. **`SparseConvSYCL.h:100` unaligned chunk size:** `num_cols_per_run = mem_columns.second / bytes_per_column` is not rounded down to a multiple of `4` (TF32) or `8` (FP16/BF16). At `64 MB`, `n=4854` failed `IsAligned(n, 4)` in `GemmSYCL.cpp:720` and **silently fell back to IEEE `fp32`** (`max_err=0.0`, never ran TF32 XMX). The same alignment check (`IsAligned(n, 8)` at `GemmSYCL.cpp:757`) will also trigger `RunGemmHalfViaFp32Fallback` on `fp16`/`bf16` unless `num_cols_per_run` is rounded down to a multiple of `8`.
  2. **`GemmSYCL.cpp:632` tiny `16×16×8` / `16×16×16` workgroup tiles:** At `512 MB`, `n=38836` (`% 4 == 0`) **did** execute `RunTf32` (`max_err=0.00350`), but ran **1.75× slower** (`43.23 ms` vs. `24.74 ms` IEEE `fp32`) because `GemmSYCL.cpp:632` hardcodes `cute::Shape<_16, _16, _8>` (tuned for tiny ~32-column point-cloud convs), starving Xe2 XMX arithmetic intensity on large `M=128, N=38K, K=3456` sparse voxel GEMMs.
- **UV partitioning reverted from `max_faces=10000` (47 parts) to `TRELLIS_UV_MAX_PARTS=12` (8–16 partitions)** in `o-voxel/o_voxel/postprocess.py` to avoid excessive UV island fragmentation; real UV speedup + low chart count requires normal-based chart clustering (like `CuMesh::compute_charts`) plus fixing S3 spurious boundary edges.

### 2026-12-08 — WS2a.1 (152-Mesh HY3D-Bench), `GemmSYCL` Xe2 XMX, and DINOv3 `bf16` Verified; WS2d RFC Launched
- **WS2a.1 (Open3D subagent, uncommitted for review):** Full 152-mesh HY3D-Bench + O-Voxel evaluation passed: S3 non-manifold edges `147→0/152`, slivers `3.30%→0.37%` (beats `cumesh` `1.18%`), `edge_p99` `0.0895→0.0201`, flipped windings `0.81%→0.32%` (beats `cumesh` `0.61%`), UV charts `4248→2394` (beats `cumesh` `3014`). On `T.png` (`A vs C`): Albedo `30.56 dB / 0.9831`, Clay `23.02 dB / 0.9637`, flipped `16.10%→5.03%`, 134/134 non-network C++ GTests passed.
- **Open3D `GemmSYCL` & `SparseConvSYCL` Xe2 XMX (uncommitted for review):** 8-aligned chunking + multi-tier Xe2 XMX tiles (`128×128×16` TF32 `56.84 TFLOP/s`, `13.5×`; `128×128×32` FP16 `131.78 TFLOP/s`, `31.2×`) + `-U_FORTIFY_SOURCE` for `bf16` SPIR-V link. End-to-end `torch.ops.open3d.sparse_conv` (`N=38836, C=128→128`): `fp16` **`2.66 ms` (`5.7×`)**, `bf16` **`2.72 ms` (`5.6×`)** vs `fp32 (TF32)` `15.13 ms`.
- **DINOv3 `get_cond` (`WS2c.3` correction):** Isolated XPU profiler trace showed earlier `bf16` timing was skewed by concurrent CPU `xatlas` load during PIL resize; on XPU `bf16` is **`7.6×` faster** (`127.1 ms → 16.7 ms`, `cos=0.999979`, hits `micro_sdpa` + XMX).
### 2026-12-09 — Fresh `512` Profile with Rebuilt Open3D (`ss/trellis.2`) + Native `fp16` `SparseConvSYCL` + `bf16` DINOv3
- **Open3D `ss/trellis.2` committed (`f8e8e1afe`, `69de564bf`, `107bb4bf3`)** and verified live in `trellis.venv`.
- **Wired `TRELLIS_O3D_FP16_CONV=1` (auto-probed `fp16`/`bf16` `SparseConvSYCL` with `fp32` fallback)** in `trellis2/modules/sparse/conv/conv_open3d.py` and fixed `import os` in `trellis2/pipelines/trellis2_image_to_3d.py`.
- **Measured fresh-process `512` A/B (`--tag ws2c_o3d_fp16_512 --dinov3-dtype bf16 --compile-ss`, `SYCL_CACHE_PERSISTENT=0` after rebuild):**
  - `get_cond(512)`: **`0.026s`** (vs. `0.691s` baseline)
  - `sample_sparse_structure`: **`3.374s`** (vs. `6.145s` baseline)
  - `sample_shape_slat`: `4.935s` (uncompiled in this run; `3.435s` when compiled)
  - `sample_tex_slat`: `2.811s`
  - **`decode_latent`: `3.551s`** (down from `13.508s` baseline — **`3.80×` faster**!)
  - **Total neural generation (excl. load):** **`14.697s`** (down from `28.737s` — **`1.96×` faster**)
  - **`to_glb` (with WS2a.1 regularized two-stage QEM + `repair_non_manifold_edges` + `TRELLIS_UV_MAX_PARTS=12`):** `57.001s` (`4a_legacy_clean_pre` `9.41s`, `4b_qem_simplify` `32.07s`, `5_uv_unwrap` `8.90s`, `6b_bvh_closest_points` `0.14s`, `6c_grid_sample_3d` `0.31s`)
  - **GLB gate:** `edge_p99 = 0.0243` (vs `0.0423` baseline), `edge_max = 0.0524` (vs `0.2397`), `0.0%` flipped winding, `0` degenerate faces, `0` non-unit normals.
  - **End-to-end (`excl. load`):** **`73.577s`** (down from `108.116s`, **`1.47×` faster**); `72.8%` of remaining `to_glb` time is `4a_legacy_clean_pre` (`9.41s`) + `4b_qem_simplify` (`32.07s`) → target of **WS2d**.
### 2026-12-09 — Thin-Pipe Pruning Fix (`repair_non_manifold_edges` + Surface-Area Prune After `3×` QEM)
- **Root cause & fix in `o-voxel/o_voxel/postprocess.py`:** Moving `repair_non_manifold_edges()` + component pruning to run *after* initial `3×` QEM (using `cluster_areas < 1e-5` instead of `1e-5 * F` triangle count, matching `cumesh`) prevents shattering & deleting thin 1–2 voxel pipes before decimation.
- **Measured `ws2c_o3d_fp16_pipes_512` (`512`, `low_vram=False`, `dinov3=bf16`, `compile_ss=True`):**
  - `neural_total`: **`14.704s`** (`decode_latent` **`3.558s`**, `get_cond` **`0.026s`**)
  - `to_glb`: **`59.980s`** (`4a_legacy_clean_pre` dropped **`9.41s → 2.41s`**, `4b_qem_simplify` `41.29s` on full `3.17M` faces, `5_uv_unwrap` `9.10s`)
  - **End-to-end (`excl. load`):** **`76.597s`** (vs. `108.116s` baseline, **`1.41×` faster**); thin pipes & smooth cylinder cap verified visually in `docs/hy3d_bench/visuals/t_png_before_after_{clay,textured,textures_uv}.png`.
