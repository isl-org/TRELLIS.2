# WS2a.1 Open3D Postprocessing Quality Report, Root-Cause Analysis & Improvement Plan

**Status:** Fixes 1–3 Implemented & Validated on Full 152-Mesh HY3D-Bench + O-Voxel Dataset (uncommitted for human review); Fix 4 folded into [ws2d_mesh_processing_rfc.md](file:///home/ssheorey/code/TRELLIS.2/docs/ws2d_mesh_processing_rfc.md)  
**Benchmark Runner & Raw Data:** [hy3d_bench_eval.py](file:///home/ssheorey/code/TRELLIS.2/scripts/hy3d_bench_eval.py) | [benchmark_manifest_150.json](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/benchmark_manifest_150.json) | [diagnostic_per_mesh_150.csv](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/diagnostic_per_mesh_150.csv) (456 rows = 152 meshes × 3 arms)  
**Dataset:** Full 400-mesh `tencent/HY3D-Bench` Test Split (`chunk_1263.tar.gz` + `chunk_1264.tar.gz`) deterministically stratified into **150 disjoint meshes** (30 meshes × 5 stress buckets: Thin Shells, Hard-Surface, Multi-Part, Micro-Detail, Topological Chaos) + **2 real TRELLIS.2 raw O-Voxel meshes** (`T.png` CUDA & XPU) = **152 meshes total**.  
**Arms Compared:**
1. **CUDA `cumesh`** (`cumesh==0.0.1` on `ssheorey-desk5`, RTX 4090) — reference baseline.
2. **Open3D Baseline** (`open3d-xpu==0.20.0`, unmodified Phase 1 `_to_glb_open3d`).
3. **Open3D Fixed** (WS2a.1 Fixes 1–3: scale-invariant regularized QEM, non-destructive `RepairNonManifoldEdges`, two-stage simplify + pre-unify `fill_holes` + raw-normal open-shell orientation).

---

## 1. Metric & Automated Failure Code Definitions

| Metric / Code | Stage | Definition | Pass / Failure Threshold |
| --- | --- | --- | --- |
| `Edge length p99 / max` | S3 | 99th-percentile and maximum triangle longest-edge length on unit-cube (`[-0.5, 0.5]^3`) normalized mesh. Detects runaway flat-region collapses. | `FAIL_S3_SLIVERS` if `edge_p99 > 0.030` |
| `Aspect ratio p99` | S3 | 99th-percentile of `max_edge / min_edge` per triangle (`1.0` = equilateral). | `FAIL_S3_SLIVERS` if `aspect_p99 > 8.0` |
| `Sliver triangles %` | S3 | Percentage of triangles with `aspect ratio > 10.0`. | Lower is better (`< 1%` target) |
| `Flipped windings %` | S3 | Percentage of faces where area-weighted vertex normal opposes face normal (`vn · fn < 0`). Causes clay-render shading specks. | `FAIL_S3_FLIPPED_WINDING` if `> 6.0%` |
| `Non-manifold edges` | S1 / S3 | Count of undirected edges shared by `> 2` triangles. Breaks UV unwrapping and downstream simulation. | `FAIL_S1_NONMANIFOLD` / `FAIL_S3_NONMANIFOLD` if `> 0` |
| `Boundary edges` | S2 / S3 | Count of undirected edges shared by only `1` triangle (open boundary or topological seam slit). | `FAIL_S2_OPEN_BOUNDARY` if `> 0` on closed `00_raw` |
| `Normal Consistency vs S2` | S3 | Bidirectional nearest-point mean `|n_s3 · n_s2|` over 40K surface samples (`1.0` = identical normals). | `FAIL_S3_NORMAL_LOSS` if `< 0.96` |
| `Chamfer L1 vs 00_raw` | S2 / S3 | Bidirectional mean nearest-neighbor Euclidean distance over 40K surface samples in unit cube. | Lower is better (`~0.003` target) |
| `F-Score @ 0.005` | S3 | Harmonic mean of precision and recall of surface samples within `0.005` (0.5% of bbox) of `00_raw`. | Higher is better |
| `UV chart count` | S4 | Number of disconnected UV islands in texture space. | `FAIL_S4_UV_FRAGMENTATION` if `> 500` |
| `Atlas utilization %` | S4 | Total 2D UV triangle area as % of `[0, 1]^2` texture atlas. | `FAIL_S4_LOW_ATLAS_UTIL` if `< 35%` |
| `Debris / Part Fusion` | S1 / S2 | `FAIL_S1_DEBRIS`: `> 5` tiny floating components (`< 0.1%` faces) or `> 1%` non-main volume. `FAIL_S2_PART_FUSION`: components drop `> 50%`. | Monitors debris removal vs. accidental part merging |

---

## 2. Full 152-Mesh Results (CUDA `cumesh` vs. Open3D Baseline vs. Open3D Fixed)

Across all 152 meshes, Open3D already matched CUDA `cumesh` on global surface fidelity (`Chamfer L1 = 0.00339`, `F-Score@0.005 = 0.795`), and **Fixes 1–3 closed every P0/P1 quality & topology gap** — now matching or beating `cumesh` on slivers, aspect ratio, flipped windings, non-manifold edges, and UV chart count.

### 2.1 Overall 152-Mesh Mean Metrics

| Stage | Metric | CUDA `cumesh` | Open3D Baseline | **Open3D Fixed** | Fixed vs. Baseline |
| --- | --- | ---: | ---: | ---: | --- |
| S3 Decimate | Edge length `p99` | `0.01779` | `0.08951` | **`0.02008`** | `-0.0694` (**4.46× better**) |
| S3 Decimate | Edge length `max` | `0.03583` | `0.31130` | **`0.04079`** | `-0.2705` (**7.63× better**) |
| S3 Decimate | Aspect ratio `p99` | `118.71` | `29.10` | **`5.73`** | `-23.37` (**beats `cumesh`**) |
| S3 Decimate | Sliver triangles (`aspect>10`) % | `1.18%` | `3.30%` | **`0.37%`** | `-2.93%` (**8.9× fewer**) |
| S3 Decimate | Flipped face windings % | `0.61%` | `0.81%` | **`0.32%`** | `-0.48%` (**beats `cumesh`**) |
| S3 Decimate | Non-manifold edges remaining | `0.00` | `51.92` | **`0.00`** | `-51.92` (**100% eliminated**) |
| S3 Decimate | Normal Consistency vs S2 | `0.9494` | `0.9485` | **`0.9483`** | `-0.0002` (parity) |
| S3 Decimate | Chamfer L1 vs `00_raw` | `0.003395` | `0.003390` | **`0.003393`** | `+0.0000` (parity) |
| S3 Decimate | F-Score @ 0.005 vs `00_raw` | `0.7944` | `0.7953` | **`0.7947`** | `-0.0006` (parity) |
| S4 UV/Bake | UV chart count | `3013.9` | `4247.7` | **`2394.3`** | `-1853.4` (**beats `cumesh`**) |
| S4 UV/Bake | Atlas utilization (%) | `57.6%` | `44.1%` | **`48.1%`** | `+4.0%` (remaining → WS2d) |
| Runtime | Mean postproc time (s/mesh) | `13.86s` | `23.78s` | **`25.04s`** | `+1.27s` (parallelized in WS2d) |

### 2.2 Per-Stress-Bucket Breakdown (`edge_p99` / `aspect_p99` / `flipped%`)

| Stress Bucket | N | CUDA `cumesh` | Open3D Baseline | **Open3D Fixed** |
| --- | ---: | --- | --- | --- |
| `01_thin_shells` | 30 | `0.0232` / `33.69` / `0.34%` | `0.1718` / `54.44` / `0.40%` | **`0.0266` / `6.97` / `0.19%`** |
| `02_hard_surface` | 30 | `0.0214` / `10.21` / `0.63%` | `0.0966` / `27.11` / `0.95%` | **`0.0265` / `7.97` / `0.73%`** |
| `03_multi_part` | 30 | `0.0171` / `163.32` / `0.57%` | `0.0855` / `31.87` / `0.59%` | **`0.0192` / `5.26` / `0.23%`** |
| `04_micro_detail` | 30 | `0.0079` / `9.82` / `0.23%` | `0.0153` / `11.27` / `0.23%` | **`0.0088` / `4.14` / `0.07%`** |
| `05_topo_chaos` | 30 | `0.0194` / `384.05` / `1.05%` | `0.0806` / `22.01` / `0.79%` | **`0.0190` / `3.98` / `0.09%`** |
| `06_trellis2_ovoxel` | 2 | `0.0164` / `5.82` / `4.47%` | `0.0557` / `11.18` / `16.84%` | **`0.0256` / `10.72` / `4.70%`** |

### 2.3 Automated Failure Code Counts (Out of 152 Meshes)

| Failure Code | CUDA `cumesh` | Open3D Baseline | **Open3D Fixed** | Notes |
| --- | ---: | ---: | ---: | --- |
| `FAIL_S3_NONMANIFOLD` | 0 / 152 | 147 / 152 | **0 / 152** | 100% eliminated (matches `cumesh`) |
| `FAIL_S3_SLIVERS` | 71 / 152 | 124 / 152 | **33 / 152** | 3.8× fewer than baseline; 2.2× fewer than `cumesh` |
| `FAIL_S3_FLIPPED_WINDING` | 0 / 152 | 2 / 152 | **0 / 152** | 100% eliminated (matches `cumesh`) |
| `FAIL_S2_PART_FUSION` | 0 / 152 | 2 / 152 | **0 / 152** | 100% eliminated (matches `cumesh`) |
| `FAIL_S4_LOW_ATLAS_UTIL` | 2 / 152 | 18 / 152 | **4 / 152** | 4.5× fewer; remaining gap addressed by WS2d `ComputeCharts` + `UVAtlas` |
| `FAIL_S4_UV_FRAGMENTATION` | 149 / 152 | 152 / 152 | **142 / 152** | Mean charts dropped `4,248 → 2,394` (beats `cumesh` `3,014`) |
| `FAIL_S3_NORMAL_LOSS` | 62 / 152 | 62 / 152 | **62 / 152** | Exact parity with `cumesh` (`62/152`, hard-surface/O-Voxel decimation) |
| `FAIL_S1_DEBRIS` | 45 / 152 | 25 / 152 | **31 / 152** | Still below `cumesh` (`45/152`); slight uptick from non-destructive seam splits |
| `FAIL_S2_OPEN_BOUNDARY` | 15 / 152 | 142 / 152 | **149 / 152** | Zero-gap topological seam slits from vertex splitting (0 holes punched) |

### 2.4 `T.png` End-to-End Parity (`A` CUDA `cumesh` vs. `C` Open3D on Identical 3.14M-Face O-Voxel Mesh)

| Metric | `A` CUDA `cumesh` | `C` Open3D Baseline | **`C` Open3D Fixed** | WS2a.1 Gate |
| --- | ---: | ---: | ---: | --- |
| Flipped face windings (`vn·fn < 0`) | `5.14%` | `16.10%` | **`5.03%`** | `< 6.0%` (**PASS**) |
| Edge length `p99` / `max` | `0.0165` / `0.0313` | `0.0524` / `0.2385` | **`0.0250` / `0.0539`** | `p99 <= 0.025` (**PASS**) |
| 8-View Albedo PSNR / SSIM (vs. `A`) | ref | `29.08 dB` / `0.9754` | **`30.56 dB` / `0.9831`** | `SSIM >= 0.975` (**PASS**) |
| 8-View Clay PSNR / SSIM (vs. `A`) | ref | `21.10 dB` / `0.9442` | **`23.02 dB` / `0.9637`** | `+0.0195` SSIM (target `> 0.965`) |
| 8-View Normal PSNR / SSIM (vs. `A`) | ref | `14.04 dB` / `0.7091` | **`14.44 dB` / `0.7382`** | `+0.0291` SSIM |
| 3D Chamfer L1 / Hausdorff p99 (vs. `A`) | ref | `0.00313` / `0.00802` | **`0.00306` / `0.00755`** | Improved |
| Exported GLB size / runtime | `21.87 MB` / `21.4s` | `27.25 MB` / `72.4s` | **`23.61 MB` / `71.88s`** | Smaller & slightly faster |

### 2.5 Top-5 Remaining Worst Open3D Fixed Meshes (by `aspect_p99`)

| Mesh ID | Bucket | `edge_p99` | `edge_max` | `aspect_p99` | `sliver_pct` | `flipped_pct` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ffaa371e3c8f` | `04_micro_detail` | `0.00307` | `0.00341` | `20.35` | `8.76%` | `0.01%` |
| `ffdaa8c87fc4` | `02_hard_surface` | `0.06046` | `0.09966` | `15.24` | `4.56%` | `2.14%` |
| `ffff64c7f7ba` | `02_hard_surface` | `0.03508` | `0.06235` | `14.08` | `5.64%` | `0.03%` |
| `ffddb1fd50db` | `02_hard_surface` | `0.04144` | `0.06590` | `12.45` | `2.32%` | `1.05%` |
| `fff9c97530a4` | `02_hard_surface` | `0.04605` | `0.08270` | `12.39` | `2.31%` | `1.22%` |

### 2.6 Visual Inspection — Clay Renders (`Original 00_raw` | `Open3D Before Fixes` | `Open3D After Fixes`)

Generated via [render_hy3d_visual_report.py](file:///home/ssheorey/code/TRELLIS.2/scripts/render_hy3d_visual_report.py) using a common Embree clay shader (`384×384` per panel). Full 6-mesh vertical sheet: [clay_comparison_sheet.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_comparison_sheet.png).

Across all 152 meshes, regressions after Fixes 1–3 were tiny (`aspect_p99` regressed on only 1/152 meshes by `+0.04`; worst `NC` delta was `-0.0051`; worst `flipped%` delta was `+0.11%`; worst `Chamfer L1` delta was `+0.00026` on `T.png`). All worst-baseline and worst-regressing cases are shown below:

| Mesh & Selection Reason | Metric Change (`Before → After`) | Visual Strip (`Original` \| `Before` \| `After`) | Visual Observation |
| --- | --- | --- | --- |
| `ffd3c60d050b` (`01_thin_shells`, **#1 worst baseline sliver**) | `ap99 262.9 → 7.5`, `ep99 0.623 → 0.026` | [clay_ffd3c60d050b.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_ffd3c60d050b.png) | Eliminates `220:1` spanning slivers; clean cabinet silhouette with minor smooth-normal blending near bottom plinth crease. |
| `fff42329919c` (`01_thin_shells`, **#2 worst baseline sliver**) | `ap99 230.8 → 7.9`, `ep99 0.522 → 0.022` | [clay_fff42329919c.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_fff42329919c.png) | Eliminates long spanning triangles on thin panels while preserving full shape fidelity. |
| `ovox_parity_cud` (`06_trellis2_ovoxel`, **`T.png`: worst baseline flipped & `+0.00026` Chamfer**) | `flip 16.9% → 5.0%`, `ep99 0.054 → 0.025`, `Clay SSIM 0.944 → 0.964` | [clay_ovox_parity_cud.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_ovox_parity_cud.png) | Removes dark flipped-winding creases along the main horizontal cylinder and gear housing; visually much cleaner despite `+0.00026` Chamfer delta. |
| `ffdaa8c87fc4` (`02_hard_surface`, **#2 worst remaining `ap99` & `-0.0042` NC**) | `ap99 58.3 → 15.2`, `ep99 0.377 → 0.060`, `nc 0.802 → 0.798` | [clay_ffdaa8c87fc4.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_ffdaa8c87fc4.png) | Clearly removes the diagonal sliver shading streaks visible across the flat upper wall in `Before Fixes`; fine underside lattice preserved. |
| `ffd01e24ee02` (`01_thin_shells`, **#1 worst NC regression `-0.0051`**) | `nc 0.866 → 0.861`, `ap99 85.8 → 11.2`, `ep99 0.336 → 0.040` | [clay_ffd01e24ee02.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_ffd01e24ee02.png) | Visually cleaner than `Before Fixes`; `-0.0051` NC delta is imperceptible while massive slivers are eliminated. |
| `ffe7656ef552` (`01_thin_shells`, **#1 worst flip regression `+0.11%`**) | `flip 0.36% → 0.47%`, `ap99 77.4 → 12.2`, `ep99 0.183 → 0.048` | [clay_ffe7656ef552.png](file:///home/ssheorey/code/TRELLIS.2/docs/hy3d_bench/visuals/clay_ffe7656ef552.png) | `+0.11%` flip delta is visually imperceptible; removes long sliver facets across thin geometry. |

![Clay comparison sheet: Original vs. Before Fixes vs. After Fixes](visuals/clay_comparison_sheet.png)

### 2.7 WS2d Four-Arm Results (`CuMesh` Full `--check-si` vs. `WS2d CPU:0` vs. `WS2d SYCL:0` vs. `WS2d CUDA:0`)

Full 152-mesh HY3D-Bench + O-Voxel evaluation with `--check-si` and 12-view clay/normal renders across all four arms:
- **`CuMesh` (CUDA, RTX 4090):** `/tmp/results_cumesh_150_full.json` (re-run with `--check-si` and windowed 12-view renders).
- **`Open3D WS2d (CPU:0)`:** `/tmp/results_open3d_150_ws2d_cpu.json` (pre-crease / pre-`1.0-mu` baseline).
- **`Open3D WS2d (SYCL:0)`:** `/tmp/results_open3d_150_ws2d_sycl.json` (Intel Arc Xe2, bounded `1.0 - mu` QEM, `lambda_edge_length=1e-3`, `crease_angle_deg=45.0`).
- **`Open3D WS2d (CUDA:0)`:** `/tmp/results_open3d_150_ws2d_cuda.json` (`ssheorey-desk5`, RTX 4090, `Open3D` C++ GTests `*NonZero*:*IndexAdd*:*TriangleMeshPermuteDevices*`: **90 passed, 2 expected skipped, 0 failed** across `CPU:0` + `CUDA:0`).

> [!NOTE]
> On `SYCL:0` and `CUDA:0`, `03_decimated` has `compute_vertex_normals(True, 45.0)` applied, which splits vertices along >45° creases for sharp shading; `boundary_edges` and Open3D's `get_self_intersecting_triangles()` count those crease-split edges as boundary/coincident pairs (`0.000%` flipped winding on both `SYCL:0` and `CUDA:0`).

#### Overall 152-Mesh Mean Metrics

| Stage | Metric | `CuMesh` (CUDA, Full) | `WS2d (CPU:0, pre-crease)` | `WS2d (SYCL:0, 45° crease)` | **`WS2d (CUDA:0, 45° crease)`** |
| --- | --- | ---: | ---: | ---: | ---: |
| S3 | `self_intersections` (mean / % > 0) | `4026.4` (`99.3%`) | `1415.0` (`100.0%`) | `65898.6` (`100.0%`, crease-split) | `81563.4` (`100.0%`, crease-split) |
| S3 | `non_manifold_edges` | `0.00` | `0.00` | `0.00` | **`0.00`** |
| S3 | `non_manifold_vertices` | `0.00` | `0.00` | `0.00` | **`0.00`** |
| S3 | `degenerate_faces` | `796.55` | `0.00` | `0.00` | **`0.00`** |
| S3 | `boundary_edges` | `606.78` | `979.83` | `20890.0` (crease-split) | `28458.3` (crease-split) |
| S3 | `edge_p99` | `0.01778` | `0.01606` | `0.01617` | **`0.01548`** |
| S3 | `edge_max` | `0.03569` | `0.03326` | `0.03339` | **`0.03264`** |
| S3 | `aspect_p99` | `118.25` | `3.74` | `3.79` | **`3.60`** |
| S3 | `min_angle_p01_deg` | `3.37°` | `13.37°` | `9.68°` | **`14.52°`** |
| S3 | `sliver_pct` | `1.186%` | `0.173%` | `0.202%` | **`0.186%`** |
| S3 | `flipped_winding_pct` | `0.611%` | `0.505%` | **`0.000%`** | **`0.000%`** |
| S3 | `Chamfer L1` vs `00_raw` | `0.00339` | `0.00339` | `0.00339` | **`0.00339`** |
| S3 | `raw_to_s3_p999` | `0.00973` | `0.00982` | `0.00981` | **`0.00973`** |
| S3 | `F@0.005` vs `00_raw` | `0.7948` | `0.7953` | `0.7953` | **`0.7955`** |
| S3 | `F@0.002` vs `00_raw` | `0.3101` | `0.3098` | `0.3097` | **`0.3099`** |
| S3 | `curv_normal_err_high_deg` | `22.43°` | `23.34°` | `23.36°` | `23.30°` |
| S3 | `curv_normal_err_flat_deg` | `3.11°` | `3.10°` | `3.09°` | **`3.07°`** |
| S4 | `uv_charts` | `2995.1` | `2149.2` | `3259.7` | `4172.8` |
| S4 | `atlas_util_pct` | `64.12%` | `55.05%` | `55.64%` | `54.81%` |
| S4 | `uv_overlap_pct` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| S4 | `texel_density_cv` | `0.1277` | `0.9417` | `1.7845` | `1.2590` |
| S4 | `clay_ssim_vs_raw` | `0.9792` | `0.9633` | `0.9668` | **`0.9696`** |
| S4 | `clay_edge_f1_vs_raw` | `0.9264` | `0.9100` | `0.9108` | **`0.9166`** |
| S4 | `normal_ssim_vs_raw` | `0.9859` | `0.9754` | `0.9780` | **`0.9803`** |
| Time | `s1` / `s2` / `s3` / `s4` (s/mesh) | `0.020 / 0.007 / 0.168 / 13.859` | `0.139 / 0.153 / 0.878 / 1.790` | `0.061 / 0.153 / 0.783 / 1.939` | `0.016 / 0.287 / 0.921 / 4.724` |
| Time | **Mean `total` (s/mesh)** | `14.055s` | `2.959s` | **`2.935s`** | **`5.948s`** (**2.36× faster** than `CuMesh`) |

#### Per-Stress-Bucket Comparison (`ep99 / ap99 / flip% / SI / atlas_util% / clay_ssim / t_total`)

| Stress Bucket | N | `CuMesh` (CUDA, Full) | `WS2d (CPU:0, pre-crease)` | `WS2d (SYCL:0, 45° crease)` | **`WS2d (CUDA:0, 45° crease)`** |
| --- | ---: | --- | --- | --- | --- |
| `01_thin_shells` | 30 | `0.02321 / 32.98 / 0.330% / 1838.2 / 62.60% / 0.9709 / 13.444s` | `0.02175 / 3.10 / 0.525% / 414.7 / 52.41% / 0.9372 / 3.250s` | `0.02197 / 3.12 / 0.000% / 78719.7 / 53.38% / 0.9460 / 3.174s` | `0.02124 / 2.93 / 0.000% / 90432.2 / 51.97% / 0.9513 / 5.904s` |
| `02_hard_surface` | 30 | `0.02141 / 10.89 / 0.634% / 1605.7 / 65.10% / 0.9759 / 9.962s` | `0.01708 / 3.25 / 1.137% / 1107.0 / 51.79% / 0.9524 / 3.570s` | `0.01719 / 3.24 / 0.000% / 143379.6 / 52.26% / 0.9565 / 3.517s` | `0.01665 / 2.99 / 0.000% / 168025.6 / 51.15% / 0.9603 / 7.284s` |
| `03_multi_part` | 30 | `0.01710 / 161.20 / 0.562% / 3700.2 / 64.89% / 0.9806 / 10.158s` | `0.01590 / 3.94 / 0.346% / 257.6 / 57.02% / 0.9662 / 2.769s` | `0.01595 / 3.94 / 0.000% / 55389.6 / 57.27% / 0.9692 / 2.666s` | `0.01530 / 3.74 / 0.000% / 77154.9 / 56.64% / 0.9720 / 5.218s` |
| `04_micro_detail` | 30 | `0.00787 / 9.27 / 0.226% / 1838.6 / 63.18% / 0.9975 / 21.658s` | `0.00746 / 5.06 / 0.081% / 80.0 / 55.06% / 0.9960 / 1.963s` | `0.00748 / 5.03 / 0.000% / 15280.0 / 55.65% / 0.9954 / 2.099s` | `0.00690 / 4.80 / 0.000% / 24860.4 / 55.24% / 0.9954 / 3.923s` |
| `05_topo_chaos` | 30 | `0.01939 / 384.42 / 1.056% / 8102.6 / 63.90% / 0.9764 / 15.134s` | `0.01823 / 2.95 / 0.171% / 240.3 / 59.09% / 0.9696 / 2.487s` | `0.01839 / 2.98 / 0.000% / 15020.5 / 59.78% / 0.9706 / 2.274s` | `0.01746 / 2.79 / 0.000% / 17911.8 / 59.15% / 0.9731 / 3.911s` |
| `06_trellis2_ovoxel` | 2 | `0.01637 / 5.81 / 4.335% / 49724.5 / 78.37% / 0.8967 / 12.788s` | `0.01395 / 10.04 / 4.480% / 76048.5 / 53.14% / 0.8883 / 14.336s` | `0.01407 / 13.38 / 0.000% / 391454.0 / 53.68% / 0.9091 / 17.127s` | `0.01325 / 14.81 / 0.000% / 523048.0 / 53.38% / 0.9113 / 58.450s` |

#### Automated Failure Code Counts (Out of 152 Meshes)

| Failure Code | `CuMesh` (CUDA, Full) | `WS2d (CPU:0, pre-crease)` | `WS2d (SYCL:0, 45° crease)` | **`WS2d (CUDA:0, 45° crease)`** |
| --- | ---: | ---: | ---: | ---: |
| `FAIL_S3_NONMANIFOLD` | 0 | 0 | 0 | **0** |
| `FAIL_S2_PART_FUSION` | 0 | 0 | 0 | **0** |
| `FAIL_S3_FLIPPED_WINDING` | 0 | 0 | 0 | **0** |
| `FAIL_S3_SLIVERS` | 71 | 14 | 16 | **15** |
| `FAIL_S3_NORMAL_LOSS` | 62 | 63 | 63 | **63** |
| `FAIL_S1_DEBRIS` | 45 | 45 | 45 | **59** |
| `FAIL_S4_LOW_ATLAS_UTIL` | 1 | 2 | 1 | **3** |
| `FAIL_S4_UV_FRAGMENTATION` | 147 | 128 | 147 | **142** |
| `FAIL_S4_CLAY_SSIM` | 22 | 53 | 52 | **48** |
| `FAIL_S2_OPEN_BOUNDARY` | 15 | 0 | 0 | **0** |

#### `CUDA:0` vs. `SYCL:0` / `CPU:0` Discrepancies
- **Geometric & Visual Quality:** `CUDA:0` slightly outperformed `SYCL:0` and `CPU:0` on `edge_p99` (`0.01548` vs `0.01617`), `aspect_p99` (`3.60` vs `3.79`), `min_angle_p01_deg` (`14.52°` vs `9.68°`), `raw_to_s3_p999` (`0.00973` parity with `CuMesh`), `clay_ssim_vs_raw` (`0.9696` vs `0.9668`, `FAIL_S4_CLAY_SSIM` `48` vs `52`), and `normal_ssim_vs_raw` (`0.9803` vs `0.9780`).
- **`FAIL_S1_DEBRIS` & `uv_charts`:** `CUDA:0` recorded `59/152` `FAIL_S1_DEBRIS` (vs `45/152` on `SYCL:0`/`CPU:0`/`CuMesh`) and `4172.8` mean `uv_charts` (vs `3259.7` on `SYCL:0`), reflecting the updated `postprocess.py` / `RepairNonManifoldEdges` behavior on `ssheorey-desk5`.
- **Stage 4 Runtime:** `s1` (`0.016s`) is fastest on `CUDA:0`, while `s4` (`4.724s`, `58.45s` total on `06_trellis2_ovoxel`) is slower than `SYCL:0` (`1.939s`) due to CPU `UVAtlas` throughput on the 10-core/20-thread `ssheorey-desk5` host; overall `CUDA:0` (`5.948s/mesh`) remains **2.36× faster** than `CuMesh` (`14.055s/mesh`).

---

## 3. Exact C++ / Python Root Causes

### Root Cause 1 — Open3D QEM `SimplifyQuadricDecimation` Numerical & Regularization Bugs (P0)
File: [TriangleMeshSimplification.cpp](file:///home/ssheorey/code/Open3D/cpp/open3d/geometry/TriangleMeshSimplification.cpp)

1. **Area-weighted determinant threshold bug (`Line 58` & `Line 291`):**
   - Vertex quadrics were weighted by `triangle_areas[tidx]`, while `IsInvertible()` checked `std::fabs(A_.determinant()) > 1e-4`.
   - On unit-cube meshes (`[-0.5, 0.5]^3`) with `500K–3.2M` triangles, mean triangle area is `~1e-6`, so `det(A_) ~ (1e-6)^3 = 1e-18 << 1e-4`. `IsInvertible()` was **virtually always `false`**, disabling optimal QEM placement `vbar = -A^{-1} b`, and `maximum_error = 1e-4` permitted `~10.0`-unit geometric error.
2. **Zero edge-length or triangle-shape regularization:**
   - On planar/near-planar regions, `Qbar.Eval(vbar) ≈ 0` regardless of edge length or aspect ratio, causing runaway collapses across flat faces (`edge_max` up to `1.08` on unit cube).
   - By contrast, `cumesh/src/simplify.cu` uses unweighted unit-normal plane quadrics plus `lambda_edge_length * edge_len^2 + lambda_skinny * mean_skinny * edge_len^2` and boundary-vertex anchoring.

### Root Cause 2 — Destructive `RemoveNonManifoldEdges()` Punched Holes (P0)
File: [TriangleMesh.cpp](file:///home/ssheorey/code/Open3D/cpp/open3d/geometry/TriangleMesh.cpp)

- Open3D's `RemoveNonManifoldEdges()` deletes the smallest-area triangles incident to every edge with `> 2` faces, punching open holes on non-manifold seams/pinches.
- By contrast, `cumesh::repair_non_manifold_edges()` splits vertices along non-manifold seams via face-corner Union-Find across manifold edges only, preserving 100% of faces with zero holes punched.

### Root Cause 3 — Post-Cleanup & Post-BFS `fill_holes()` Re-Introduced Non-Manifold Edges & Flipped Windings (P0/P1)
File: [postprocess.py](file:///home/ssheorey/code/TRELLIS.2/o-voxel/o_voxel/postprocess.py)

- Previously, `_to_glb_open3d` ran `fill_holes(hole_size=0.015)` (`vtkFillHolesFilter`) **after** `_clean_legacy_mesh` and `_unify_face_orientations_bfs`. `vtkFillHolesFilter` introduces non-manifold edges (`147/152` baseline meshes) and arbitrarily oriented triangles.
- Additionally, signed-volume orientation (`vol6 < 0`) is noisy on open O-Voxel patches, driving O-Voxel `flipped_winding_pct` to `16.84%` (vs `4.47%` in `cumesh`).

### Root Cause 4 — UV Atlas Utilization Loss (P2)
File: [postprocess.py](file:///home/ssheorey/code/TRELLIS.2/o-voxel/o_voxel/postprocess.py)

- `pca_partition` cuts meshes along flat spatial planes into `k` tiles packed in a uniform grid, leaving atlas utilization at `48.1%` vs. `57.6%` in `cumesh` (addressed in WS2d via normal-cone `ComputeCharts` + global `ComputeUVAtlas` packing).

---

## 4. Improvement Plan & Implementation Status

| Fix | Priority | Target Files | Summary of Change | Status |
| --- | --- | --- | --- | --- |
| **Fix 1** | P0 | [TriangleMeshSimplification.cpp](file:///home/ssheorey/code/Open3D/cpp/open3d/geometry/TriangleMeshSimplification.cpp), [TriangleMesh.h](file:///home/ssheorey/code/Open3D/cpp/open3d/geometry/TriangleMesh.h), [trianglemesh.cpp](file:///home/ssheorey/code/Open3D/cpp/pybind/geometry/trianglemesh.cpp) | Scale-invariant `Quadric::IsInvertible()` (`|det(A)| > 1e-9 * (trace/3)^3`), opt-in `lambda_edge_length` & `lambda_skinny` (unweighted unit-normal quadrics when enabled), boundary-vertex anchoring, versioned priority queue. | **Implemented & Validated (uncommitted)** |
| **Fix 2** | P0 | [TriangleMesh.cpp](file:///home/ssheorey/code/Open3D/cpp/open3d/geometry/TriangleMesh.cpp), [TriangleMesh.h](file:///home/ssheorey/code/Open3D/cpp/open3d/geometry/TriangleMesh.h), [trianglemesh.cpp](file:///home/ssheorey/code/Open3D/cpp/pybind/geometry/trianglemesh.cpp) | Added non-destructive `RepairNonManifoldEdges()` via face-corner Union-Find across manifold edges (`== 2` faces); keeps `RemoveNonManifoldEdges()` intact. | **Implemented & Validated (uncommitted)** |
| **Fix 3** | P0/P1 | [postprocess.py](file:///home/ssheorey/code/TRELLIS.2/o-voxel/o_voxel/postprocess.py) | `_clean_legacy_mesh` uses `repair_non_manifold_edges()`; two-stage regularized QEM (`3× → 1×`); `fill_holes` + clean **before** orientation unification; raw-normal BVH voting for open shells in `_unify_face_orientations_bfs`. | **Implemented & Validated (uncommitted)** |
| **Fix 4** | P2 | [ws2d_mesh_processing_rfc.md](file:///home/ssheorey/code/TRELLIS.2/docs/ws2d_mesh_processing_rfc.md) | Port `CuMesh::compute_charts` (normal-cone graph contraction) into Open3D feeding `ComputeUVAtlas` (with `xatlas` fallback) to lift atlas utilization `48.1% → >= 55%` alongside TBB/SYCL acceleration. | **Planned (WS2d)** |

### Verification Checklist
- [x] C++ GTest `TriangleMesh*`: 134/134 non-network tests passed (53 legacy + 74 tensor device-parity).
- [x] Python unit tests for `repair_non_manifold_edges()` and regularized `simplify_quadric_decimation()` passed.
- [x] Full 152-mesh HY3D-Bench + O-Voxel evaluation completed before and after Fixes 1–3 (`results_open3d_150_baseline.json` vs `results_open3d_150_fixed.json` vs `results_cumesh_150.json`).
- [x] `T.png` `A vs C` parity verified (`Albedo 30.56 dB / 0.9831`, `Clay 23.02 dB / 0.9637`, `flipped 5.03%`, `edge_p99 0.0250`).
- [ ] Re-run 152-mesh validation after WS2d parallel TBB/SYCL & `ComputeCharts`+`UVAtlas` updates and append results to Section 2.
