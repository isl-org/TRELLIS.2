# WS2d Design & Literature Survey RFC: Parallel CPU (TBB) & GPU (SYCL/XPU) Mesh Processing for Open3D / TRELLIS.2

**Date:** 2026-12-08  
**Status:** Stage 1 Architecture RFC (Ready for Review — No Production Code Written Yet)  
**Scope:** Accelerate the three dominant `o_voxel.postprocess.to_glb` bottlenecks (`4a_legacy_clean_pre`, `4b_qem_simplify`, `5_uv_unwrap`) in Open3D (`ss/trellis.2`) for both multi-core CPU (TBB) and Intel Xe2 GPU (SYCL/XPU), targeting `<15s` on `512` (`3.16M` faces) and `<40s` on `1024_cascade` (`13.48M` faces) while preserving or exceeding our WS2a.1 152-mesh quality parity against CUDA `cumesh`.

---

## 1. Quantitative Baseline & Bottleneck Breakdown

WS2b (`512`, `3.16M → 300K` faces) and WS2a.2 (`1024_cascade`, `13.48M → 300K` faces) established that **85–92% of `to_glb` wall time** is concentrated in three CPU-serial/poorly-partitioned mesh operations, while BVH raycasting, UV position baking, and SYCL `grid_sample_3d` are already `<3%` combined:

| `to_glb` Stage | `512` (`3.16M` F) | `1024_cascade` (`13.48M` F) | Share of `to_glb` | Current Implementation Bottleneck |
| --- | ---: | ---: | ---: | --- |
| **`4a_legacy_clean_pre`** | `13.52s` (`11.7s` warm) | **`64.59s`** | `18–29%` | Serial `std::unordered_map<Vector2i, vector<int>>` (~10M–40M heap allocs) |
| **`4b_qem_simplify`** | `23.17s` (`20.5s` warm) | **`126.65s`** | `30–57%` | Serial `std::priority_queue` + `std::unordered_set<int>` per vertex |
| **`5_uv_unwrap`** | `32.31s` base / `13.9s` (`12` parts) | `~14–20s` | `18–42%` | Spatial `pca_partition` + multi-threaded `xatlas` + uniform grid tiling |
| All other stages (`fill_holes`, BVH, bake, `grid_sample_3d`, `inpaint`, GLB) | `8.01s` (`BVH+bake+grid = 2.27s`) | `~17.5s` | `8–10%` | Already fast (Embree TBB + SYCL HashMap) |
| **Total `to_glb`** | **`77.01s` base / `48.6s` WS2c** | **`222.72s`** | `100%` | CUDA `cumesh` reference: **`13.58s`** (`512`) |

**Quality Baseline (WS2a.1 152-Mesh HY3D-Bench + O-Voxel, [pipeline_health_summary_150.md](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/pipeline_health_summary_150.md)):**
- With WS2a.1 Fixes 1–3 (`RepairNonManifoldEdges`, regularized QEM `lambda_edge_length=1e-2, lambda_skinny=1e-3`, pre-unify `fill_holes`), Open3D **already matches or beats CUDA `cumesh`** across 152 meshes: `S3 non-manifold = 0/152`, `slivers = 0.37%` (vs `cumesh` `1.18%`), `aspect_p99 = 5.73` (vs `118.71`), `flipped = 0.32%` (vs `0.61%`), `UV charts = 2,394` (vs `3,014`), and `T.png` `A vs C` Albedo `30.56 dB / 0.9831`, Clay `23.02 dB / 0.9637`.
- **Remaining quality opportunity:** Atlas utilization (`48.1%` vs `cumesh` `57.6%`) due to `pca_partition` uniform-grid tiling instead of semantic normal-cone chart clustering + global packing.

---

## 2. `CuMesh` Source Audit (`extensions/CuMesh/src/`, 5,271 LOC)

Auditing `CuMesh` on `ssheorey-desk5` reveals a remarkably clean, flat-array GPU architecture built on **4 primitives** (`CUB` radix sort, prefix scan, 64-bit `atomicMin`, and Shiloach-Vishkin Hook-and-Compress Union-Find) with **zero pointer-chasing hash tables or dynamic per-vertex vectors**:

| `CuMesh` File (LOC) | Core Data Structures & Parallel Passes | Key Strengths & Known Weaknesses |
| --- | --- | --- |
| `connectivity.cu` (`1,125`) | Flat CSR arrays (`vert2face`, `vert2edge`, `edges` as `uint64_t (u<<32)\|v`, `manifold_face_adj`). Built via `expand_edges` → `cub::DeviceRadixSort` → `RunLengthEncode` → `ExclusiveSum`. | `O(F log F)` coalesced memory access; reusable across cleanup, simplify, and charting. |
| `clean_up.cu` (`1,254`) | `remove_duplicate_faces` (sort canonicalized `uint3`), `repair_non_manifold_edges` (Hook-and-Compress Union-Find on `3F` face-corners across manifold edges only), `remove_small_connected_components` (Hook-and-Compress + area reduction), `unify_face_orientations` (signed Hook-and-Compress parity bits). | **Strength:** Non-destructive vertex splitting (`0` holes punched), `~10–30 ms` on 3M faces. **Weakness:** `fill_holes` is boundary-loop ear-clipping only; open-shell orientation has no outward reference. |
| `simplify.cu` (`591`) | Iterative **Independent-Set Parallel Edge Collapse** (`simplify_step`): (1) `get_qem` (unweighted unit-normal planes), (2) `get_edge_collapse_cost` (`qem + λ_len·l² + λ_skinny·skinny·l²`, boundary-vertex anchoring), (3) `propagate_cost` (`atomicMin` of `uint64_t (float_bits<<32)\|eid` onto all incident faces of `e0, e1`), (4) `collapse_edges` (edge collapses iff it won `atomicMin` on *every* face in both 1-rings), (5) compact `V`/`F` via prefix sum. Escalates `thresh *= 10` whenever `ΔF/F < 1%`. | **Strength:** Extremely fast (`~0.5–1.5s` for `3.1M → 300K`), trivially parallel, bounded edge lengths. **Weakness:** No link-condition check during parallel collapse + midpoint-only placement (no `Q^{-1}b` solve) → produces extreme slivers on chaotic meshes (`aspect_p99 = 384` on `05_topo_chaos` vs Open3D Fixed `3.98`). |
| `atlas.cu` (`1,255`) + `uv_unwrap` | **Normal-Cone Graph Contraction (`compute_charts`):** Starts with `C = F` charts; iteratively builds chart adjacency (`get_chart_connectivity`), computes bounding normal cones `(axis, half_angle)`, evaluates merge cost `new_half_angle + w_area·A + w_perim·(P²/A)`, finds parallel independent-set minimum-cost edges via `propagate_cost` + `collapse_edges` below `threshold_cone_half_angle_rad` (`90°`), compresses chart IDs. Then passes `num_charts` submeshes to `xatlas.Atlas` (`compute_charts` + single global `pack_charts`). | **Strength:** Semantic normal-aligned cuts (no planar slicing artifacts like `pca_partition`), single global UV pack (`57.6%` atlas utilization), fast (`~1–3s` for charting). |

---

## 3. Architecture & Tradeoffs: Parallel CPU (TBB) vs. GPU (SYCL/XPU)

Open3D must serve both **CPU-only / host-memory** users and **Intel Arc / Xe2 SYCL** GPUs. Crucially, all three hotspots share the **exact same flat-array parallel algorithmic skeleton** (sort → scan → CSR → Hook-and-Compress / independent-set `atomicMin`), allowing clean dual-backend implementation in `open3d::t::geometry::kernel` (CPU TBB via `tbb::parallel_sort` + `std::atomic` / SYCL via `oneapi::dpl` + `sycl::atomic_ref`).

### Hotspot 1 — Mesh Cleanup & Topology (`4a_legacy_clean_pre`: `13.5s` / `64.6s`)

| Operation | Current Open3D (`legacy`) | Proposed Parallel CPU (TBB) | Proposed GPU (SYCL / oneDPL) |
| --- | --- | --- | --- |
| Edge map (`GetEdgeToTrianglesMap`) | Serial `std::unordered_map<Vector2i, vector<int>>` (10M–40M heap allocs) | Flat `uint64_t` `(min<<32)\|max` + `tbb::parallel_sort` + parallel run-length scan | `oneapi::dpl::sort` (radix) + `reduce_by_key` / CSR offsets |
| `RemoveDuplicatedVertices` | Serial `unordered_map` hash on quantized `Vector3d` | Flat morton/lexicographic key + `tbb::parallel_sort` + parallel unique | `oneapi::dpl::sort_by_key` + `unique_copy` |
| `RemoveDuplicatedTriangles` | Serial `unordered_set<Vector3i>` | Canonicalize `(min, mid, max)` → `tbb::parallel_sort` + parallel adjacent diff | `oneapi::dpl::sort` + `unique` |
| `RepairNonManifoldEdges` & `ClusterConnectedTriangles` | Serial Union-Find / BFS | **Lock-free Shiloach-Vishkin Hook-and-Compress** (`std::atomic<int>` `compare_exchange_weak` / `fetch_min` in `tbb::parallel_for`) | Identical Hook-and-Compress kernel using `sycl::atomic_ref<int, memory_order::relaxed, memory_scope::device>` |
| `OrientTrianglesBestEffort` | Python BFS + `np.argsort` | TBB parallel signed Hook-and-Compress (`(root << 1) \| flip_bit`) + closed-component volume reduction + batched Embree open-shell voting | SYCL signed Hook-and-Compress + parallel volume reduction |

- **Projected Runtime (assumes 14-core CPU TBB vs. Arc Pro B70 256-CU SYCL, `3.16M` / `13.48M` faces):**
  - **CPU (TBB):** `13.5s → ~1.5–2.5s` (`512`, `6–9×`), `64.6s → ~7–11s` (`1024`, `6–9×`) *(projected, assumes eliminating `unordered_map` heap contention + ~8× TBB scaling on 14 cores)*.
  - **GPU (SYCL):** `13.5s → ~0.15–0.35s` (`512`, `40–90×`), `64.6s → ~0.6–1.2s` (`1024`, `55–100×`) *(projected, assumes `oneDPL` radix sort at ~80–150 M keys/s on B70 + 1 host↔device transfer if mesh stays on CPU, or 0 transfers if chained with SYCL QEM)*.
- **VRAM (SYCL):** `~180 MB` (`512`, 3.16M F) / `~750 MB` (`1024`, 13.48M F) for `V`, `F`, `3F` edge keys + `3F` corner UF array *(projected, assumes `int32`/`float32` + 2× radix-sort scratch)*.

### Hotspot 2 — Mesh Simplification (`4b_qem_simplify`: `23.2s` / `126.6s`)

We compare three parallel algorithms against `CuMesh::simplify` and Open3D's serial heap QEM:

| Candidate Algorithm | Parallelism Model | Quality vs. WS2a.1 Baseline | Speed (`512` / `1024`, projected) | Complexity / Risk |
| --- | --- | --- | --- | --- |
| **Option 2A — SYCL Independent-Set Parallel QEM (`CuMesh` port + link-condition guard)** | Lock-free 64-bit `sycl::atomic_ref<uint64_t>::fetch_min` over `F` faces (native Xe2 hardware 64-bit atomics). Each step collapses a maximal independent set (~10–25% of faces/pass; ~15–25 passes for `10×` reduction). | **Matches/exceeds `cumesh`**: uses exact WS2a.1 `lambda_edge_length` + `lambda_skinny` + boundary anchoring + **adds link-condition check** (count shared neighbors of `e0, e1` == 2 for interior edges) to prevent `CuMesh`'s `aspect_p99 = 384` chaos slivers. | **`~1.0–2.0s`** (`512`) / **`~4.0–7.0s`** (`1024`) *(projected, assumes ~20–25 passes × 50–80 ms on B70)* | Medium (~650 LOC SYCL); shares CSR + compaction kernels with Hotspot 1. |
| **Option 2B — CPU TBB Independent-Set Batch QEM** | Identical independent-set matching on CPU using `std::atomic<uint64_t>` CAS loop + flat CSR adjacency (zero `priority_queue`, zero `unordered_set`!). | Identical quality to Option 2A; deterministic tie-breaking by `eid`. | **`~3.5–5.5s`** (`512`) / **`~15–24s`** (`1024`) *(projected, assumes 14-core TBB + flat CSR eliminating heap/hash overhead)* | Low–Medium (~400 LOC C++); portable CPU fallback with 0 VRAM. |
| **Option 2C — Two-Stage Spatial Vertex-Clustering + QEM** | Stage 1: `O(F)` parallel grid vertex clustering (`13.5M → ~2.5M` faces in `<0.4s`); Stage 2: regularized QEM (`2.5M → 300K`). | **Risk:** Uniform grid clustering rounds sharp creases and can fuse thin shells / close-proximity fingers (`01_thin_shells`, `02_hard_surface`, `03_multi_part`). | `~0.4s` pre-pass + Stage 2 | High quality risk on HY3D-Bench buckets 1–3; **not recommended as default**. |

- **Recommendation:** Implement **Option 2B (CPU TBB Independent-Set QEM)** and **Option 2A (SYCL Independent-Set QEM)** sharing the exact same cost formula (`qem + λ_len·l² + λ_skinny·skinny·l²`), boundary anchoring, and link-condition guard. Keep legacy serial `SimplifyQuadricDecimation` untouched for backward compatibility, and expose `t::geometry::TriangleMesh::SimplifyQuadricDecimationParallel(...)` (dispatched by `mesh.GetDevice()` to CPU TBB or SYCL:0).
- **VRAM (Option 2A SYCL):** `~380 MB` (`512`, 3.16M F) / `~1.6 GB` (`1024`, 13.48M F) for `V`, `F`, `E` (`~1.5F`), `vert2face` CSR (`3F`), `QEM` (`10 floats/V`), `costs`, `propagated_costs` (`8B/F`), and compaction buffers *(projected; easily fits in Arc Pro B70 31 GB even when neural decoders are resident)*.

### Hotspot 3 — Normal-Cone Chart Clustering + `UVAtlas` (`5_uv_unwrap`: `32.3s` base / `13.9s` partitioned)

Auditing Open3D's `cpp/open3d/t/geometry/kernel/UVUnwrapping.cpp` reveals a major opportunity: **`ComputeUVAtlas` ALREADY implements `tbb::parallel_for` over `UVAtlasPartition` followed by a single global `UVAtlasPack`!** The only reasons Phase 1 avoided `ComputeUVAtlas` were:
1. It previously used `PCAPartition` (arbitrary flat spatial cuts that slice smooth surfaces and create ugly seams).
2. Unrepaired non-manifold edges caused `UVAtlasPartition` to hard-fail (`HRESULT 0x8007000D: Non-manifold mesh`) — **which our WS2a.1 `RepairNonManifoldEdges()` just eliminated (`0/152` non-manifold edges)!**

**Proposed Architecture:**
1. **Port `ComputeCharts` (Normal-Cone Graph Contraction from `CuMesh/src/atlas.cu`) into `o3d.t.geometry.TriangleMesh`** (both CPU TBB and SYCL):
   - Operates on the *decimated* `300K`-face mesh (small: `<25 MB` VRAM, `~0.3–0.6s` on CPU TBB or `~0.08–0.15s` on SYCL!).
   - Merges adjacent manifold faces into semantic normal-cone charts (`threshold_cone_half_angle_rad = 90°`, `area_penalty_weight`, `perimeter_area_ratio_weight`) via parallel independent-set edge contraction — **no planar slicing artifacts**.
2. **Feed semantic chart groups into `ComputeUVAtlas` (`UVUnwrapping.cpp`)**:
   - Group normal-cone charts into `K ≈ 12–16` balanced TBB work buckets (preserving chart boundaries — never cutting across a chart!), run `tbb::parallel_for` over `UVAtlasPartition(fast_mode=true)`, and merge into a **single global `UVAtlasPack`** (`~55–65%` atlas utilization vs current `48.1%` uniform grid!).
3. **Automatic `xatlas` fallback (zero-crash guarantee):**
   - Wrap `ComputeUVAtlas` in a `try/except RuntimeError` (catching `UVAtlasPartition`/`UVAtlasPack` non-manifold or arithmetic-overflow errors on pathological meshes) that automatically falls back to `xatlas.Atlas` fed with the **exact same `ComputeCharts` normal-cone clusters** (matching `CuMesh::uv_unwrap` — single global `pack_charts()` instead of uniform grid tiling!).
- **Projected Runtime (`300K` faces):** `32.3s` baseline / `13.9s` partitioned → **`~2.5–4.5s`** *(projected, assumes `~0.1–0.5s` `ComputeCharts` + `~2.0–4.0s` TBB `UVAtlasPartition` + global `UVAtlasPack` across 14 cores)*.

---

## 4. Projected End-to-End `to_glb` Runtime & VRAM Summary

*All future numbers below are `(projected)` estimates on local 14-core CPU + Intel Arc Pro B70 (31 GB), assuming `decimation_target = 300,000`, `texture_size = 2048`, `remesh = False`.*

| `to_glb` Stage | `512` Measured (WS2b) | `512` CPU-TBB (projected) | `512` SYCL/XPU (projected) | `1024` Measured (WS2a.2) | `1024` CPU-TBB (projected) | `1024` SYCL/XPU (projected) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4a` Cleanup & Repair | `13.52s` | `~2.0s` | **`~0.3s`** | `64.59s` | `~9.0s` | **`~1.0s`** |
| `4b` Regularized QEM | `23.17s` | `~4.5s` | **`~1.5s`** | `126.65s` | `~20.0s` | **`~5.5s`** |
| `5` `ComputeCharts` + `UVAtlas` | `32.31s` (`13.9s` part.) | `~3.5s` | **`~3.0s`** | `~18.0s` | `~3.5s` | **`~3.0s`** |
| Remaining (`fill_holes`, BVH, bake, `grid_sample`, `inpaint`, GLB) | `8.01s` | `~5.5s` | **`~5.5s`** | `~13.5s` | `~9.0s` | **`~9.0s`** |
| **Total `to_glb`** | **`77.01s`** | **`~15.5s` (`5.0×`)** | **`~10.3s` (`7.5×`)** | **`222.72s`** | **`~41.5s` (`5.4×`)** | **`~18.5s` (`12.0×`)** |
| Peak Extra Mesh VRAM | `0 GB` | `0 GB` | `~0.4 GB` | `0 GB` | `0 GB` | `~1.6 GB` |

*Assumptions:* `SYCL/XPU` keeps the mesh resident on `SYCL:0` across `4a` → `4b` → `ComputeCharts` (1 H2D + 1 D2H transfer of `300K` faces = `<15 ms`). `UVAtlas` runs on CPU TBB (`300K` faces). Remaining stages include WS2c.5 quick wins (`compress_level=1`, dropping redundant `.clone()`).

---

## 5. Phased Implementation Roadmap & Maintenance Cost

| Phase | Scope | Estimated LOC (Open3D) | Maintenance Cost | Exit Milestone |
| --- | --- | ---: | --- | --- |
| **Phase 2A (CPU TBB First — Low Risk, High ROI)** | 1. Flat TBB CSR + `parallel_sort` + Hook-and-Compress cleanup (`4a`) in `t::geometry::kernel`.<br>2. CPU TBB `ComputeCharts` + chart-grouped `ComputeUVAtlas` with `xatlas` fallback (`5`).<br>3. CPU TBB Independent-Set QEM (`4b`). | ~1,100 LOC C++ (TBB) | Low — pure standard C++17 + TBB, zero GPU driver/JIT coupling, benefits all Open3D platforms. | `512` `to_glb` `<16s`, `1024` `<42s`, atlas util `>=55%`. |
| **Phase 2B (SYCL/XPU — Max Speed on Xe2)** | 1. SYCL/oneDPL CSR + Hook-and-Compress cleanup (`4a`).<br>2. SYCL Independent-Set QEM (`4b`) with 64-bit `sycl::atomic_ref::fetch_min` + link-condition guard.<br>3. SYCL `ComputeCharts` (`5`). | ~1,200 LOC SYCL (mirrors 2A kernels 1:1) | Medium — requires oneDPL + Xe2 64-bit atomic testing in `build_sycl` CI. | `512` `to_glb` `<11s` (beats CUDA `13.6s`!), `1024` `<20s`. |

---

## 6. Mandatory Stage 2 Validation & Acceptance Gates

Before integrating any Stage 2A/2B prototype into production `_to_glb_open3d`, every candidate must pass **both** speed and full-dataset quality gates:

1. **Full 152-Mesh HY3D-Bench + O-Voxel Regression Gate (`docs/hy3d_bench/benchmark_manifest_150.json`):**
   - Run `scripts/hy3d_bench_eval.py --manifest docs/hy3d_bench/benchmark_manifest_150.json` comparing CPU TBB and SYCL/XPU against **both** Open3D WS2a.1 Fixed and CUDA `cumesh`:
   - `S3 non_manifold_edges`: **`0 / 152`** meshes failing (strict parity with `cumesh` & WS2a.1).
   - `S3 edge_p99` `<= 0.022`, `aspect_p99` `<= 7.0`, `sliver_pct` `<= 0.6%`, `flipped_winding_pct` `<= 0.5%` (HY3D) and `< 6.0%` (O-Voxel).
   - `S4 atlas_util_pct` `>= 55.0%` (closing the `48.1% → 57.6%` gap vs `cumesh`), `UV charts` `<= 3,000`, **0 crashes** across all 152 meshes (verifying `UVAtlas` → `xatlas` fallback).
   - `Chamfer L1` and `F-Score@0.005` within `±0.5%` of WS2a.1 Fixed / `cumesh`.
2. **`512` (`T.png`) & `1024_cascade` End-to-End Parity + Timing Gate:**
   - `T.png` `A vs C`: Albedo SSIM `>= 0.980`, Clay SSIM `>= 0.963`, flipped winding `< 6%`, `p99` edge `<= 0.025`.
   - `512` (`3.16M` F) `to_glb` wall time `< 16s` (Phase 2A) / `< 11s` (Phase 2B); `1024_cascade` (`13.48M` F) `< 42s` (Phase 2A) / `< 20s` (Phase 2B), peak VRAM within Arc Pro B70 31 GB budget.
3. **C++ GTest & Python Unit Tests:** Add deterministic unit tests for CPU TBB + SYCL parity on `RepairNonManifoldEdges`, `SimplifyQuadricDecimationParallel`, and `ComputeCharts` + `ComputeUVAtlas` fallback.
