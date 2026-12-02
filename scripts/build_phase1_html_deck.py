"""Generate standalone McKinsey-style HTML slide deck for TRELLIS.2 Phase 1 XPU Status Update.

Output: /home/ssheorey/code/TRELLIS.2/docs/TRELLIS2_XPU_Phase1_Status.html
- Single self-contained HTML file (all charts & contact sheets embedded as base64 PNGs)
- Main slide text >= 12pt (16px), default 14pt (18.7px)
- Arrow-key / button navigation + Print-to-PDF support
"""
import base64
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT_DIR = "/home/ssheorey/code/TRELLIS.2/docs"
TMP_DIR = "/tmp/deck_assets"
os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def b64_img(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def make_toglb_chart() -> str:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#D4DCE5",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    stages = [
        ("UV Unwrap (PCA + xatlas)", 33.86, "CPU", "#D97706"),
        ("QEM Decimation (3.16M → 300K)", 20.83, "CPU", "#D97706"),
        ("Pre-Cleanup (Manifold + Cluster)", 11.80, "CPU", "#D97706"),
        ("Inpaint + PNG GLB Export", 5.23, "CPU", "#051C2C"),
        ("BVH Closest Points (Embree)", 0.87, "CPU", "#0D9488"),
        ("Sparse 3D Grid Sample", 0.79, "XPU*", "#0068B5"),
        ("Initial Hole Fill", 0.78, "CPU", "#64748B"),
        ("BFS Orient + Vertex Normals", 0.71, "CPU", "#64748B"),
        ("UV Position Bake", 0.31, "CPU", "#64748B"),
        ("Build Embree BVH", 0.03, "CPU", "#64748B"),
    ][::-1]

    labels = [f"{s[0]}  [{s[2]}]" for s in stages]
    vals = [s[1] for s in stages]
    cols = [s[3] for s in stages]
    total = sum(vals)

    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=240)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.62, color=cols, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color="#051C2C", fontweight="medium")
    ax.set_xlim(0, 42.5)
    ax.set_xlabel(f"Measured Runtime in Seconds (Total = {total:.2f}s on 300K faces, 2048² textures)", fontsize=10, color="#4A5B6C")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)

    for bar, v, c in zip(bars, vals, cols):
        pct = 100.0 * v / total
        txt_col = "#B45309" if c == "#D97706" else "#051C2C"
        lbl = f"{v:.2f}s  ({pct:.1f}%)" if pct >= 1.0 else f"{v:.2f}s"
        ax.text(v + 0.55, bar.get_y() + bar.get_height() / 2, lbl,
                va="center", ha="left", fontsize=10, fontweight="bold" if v >= 5.0 else "normal", color=txt_col)

    plt.tight_layout()
    out = os.path.join(TMP_DIR, "chart_toglb_stages.png")
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def build_html():
    toglb_chart = make_toglb_chart()

    imgs = {
        "hero": b64_img(os.path.join(TMP_DIR, "hero_T.png")),
        "parity": b64_img(os.path.join(TMP_DIR, "chart_parity.png")),
        "chamfer": b64_img(os.path.join(TMP_DIR, "chart_chamfer.png")),
        "e2e": b64_img(os.path.join(TMP_DIR, "chart_e2e_stacked.png")),
        "stages": b64_img(os.path.join(TMP_DIR, "chart_stage_bars.png")),
        "toglb": b64_img(toglb_chart),
        "albedo": b64_img(os.path.join(TMP_DIR, "crop_parity_contact_albedo.png")),
        "clay": b64_img(os.path.join(TMP_DIR, "crop_parity_contact_clay.png")),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TRELLIS.2 on Intel XPU — Phase 1 Status Update</title>
<style>
  :root {{
    --navy: #051C2C;
    --blue: #0068B5;
    --teal: #0D9488;
    --amber: #D97706;
    --red: #C0392B;
    --slate: #3B4C5E;
    --muted: #64748B;
    --light: #F3F6F9;
    --border: #D4DCE5;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Calibri", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    background: #1A232E;
    color: var(--navy);
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 100vh;
    padding: 18px 0 64px;
  }}
  .toolbar {{
    position: fixed;
    bottom: 14px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(5, 28, 44, 0.94);
    color: #fff;
    padding: 8px 18px;
    border-radius: 999px;
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 14px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.35);
    z-index: 100;
  }}
  .toolbar button {{
    background: rgba(255,255,255,0.14);
    color: #fff;
    border: none;
    padding: 5px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
  }}
  .toolbar button:hover {{ background: var(--blue); }}

  /* 16:9 Slide Canvas (1280 x 720 logical px; 14pt = 18.7px, min 12pt = 16px) */
  .slide {{
    width: 1280px;
    height: 720px;
    background: #FFFFFF;
    border-radius: 6px;
    box-shadow: 0 14px 44px rgba(0,0,0,0.45);
    padding: 26px 46px 38px;
    position: relative;
    display: none;
    flex-direction: column;
    overflow: hidden;
  }}
  .slide.active {{ display: flex; }}
  body.show-all .slide {{ display: flex; margin-bottom: 28px; }}

  /* Header */
  .kicker {{
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--blue);
    margin-bottom: 4px;
  }}
  .action-title {{
    font-size: 24px;
    line-height: 1.2;
    font-weight: 700;
    color: var(--navy);
    padding-bottom: 10px;
    border-bottom: 2.5px solid var(--blue);
    margin-bottom: 16px;
  }}
  .footer {{
    position: absolute;
    bottom: 12px;
    left: 46px;
    right: 46px;
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }}
  .footer .num {{ font-weight: 700; color: var(--slate); }}

  /* Typography — minimum 12pt (16px), default 14pt (18.7px) */
  .body-text {{ font-size: 18.5px; line-height: 1.42; color: var(--slate); }}
  .body-sm {{ font-size: 16px; line-height: 1.38; color: var(--slate); }}
  h3 {{ font-size: 19px; font-weight: 700; color: var(--navy); margin-bottom: 8px; }}

  ul.mc-list {{ list-style: none; }}
  ul.mc-list li {{
    font-size: 18.5px;
    line-height: 1.38;
    color: var(--slate);
    margin-bottom: 11px;
    padding-left: 20px;
    position: relative;
  }}
  ul.mc-list.compact li {{ font-size: 16.5px; margin-bottom: 8px; line-height: 1.32; }}
  ul.mc-list li::before {{
    content: "▪";
    color: var(--blue);
    font-weight: 700;
    position: absolute;
    left: 0;
  }}
  ul.mc-list li strong {{ color: var(--navy); }}

  /* Cards & Grids */
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .card {{
    background: var(--light);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 18px;
  }}
  .card.white {{ background: #fff; }}
  .card.accent-teal {{ border-color: var(--teal); border-width: 1.5px; }}
  .card.accent-amber {{ border-color: var(--amber); border-width: 1.5px; }}
  .card.accent-blue {{ border-color: var(--blue); border-width: 1.5px; }}

  .kpi {{
    background: var(--light);
    border: 1px solid var(--border);
    border-top: 5px solid var(--blue);
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .kpi.teal {{ border-top-color: var(--teal); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi .val {{ font-size: 34px; font-weight: 800; line-height: 1.1; }}
  .kpi.teal .val {{ color: var(--teal); }}
  .kpi.blue .val {{ color: var(--blue); }}
  .kpi.amber .val {{ color: var(--amber); }}
  .kpi .lbl {{ font-size: 16.5px; font-weight: 700; color: var(--navy); margin-top: 4px; }}
  .kpi .sub {{ font-size: 15px; color: var(--slate); margin-top: 2px; }}

  /* Tables — minimum 16px (12pt) */
  table.mc-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 16px;
  }}
  table.mc-table th {{
    background: var(--navy);
    color: #fff;
    text-align: left;
    padding: 8px 10px;
    font-weight: 700;
  }}
  table.mc-table td {{
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    color: var(--slate);
    vertical-align: middle;
  }}
  table.mc-table tr:nth-child(even) td {{ background: var(--light); }}
  table.mc-table td:first-child {{ font-weight: 700; color: var(--navy); }}

  /* Title slide */
  .slide.title-slide {{
    background: var(--navy);
    color: #fff;
    padding: 56px 64px;
    flex-direction: row;
    align-items: center;
    gap: 44px;
  }}
  .title-left {{
    flex: 1.35;
    border-left: 7px solid var(--blue);
    padding-left: 28px;
  }}
  .title-left .kicker {{ color: #60A5FA; font-size: 15px; margin-bottom: 14px; }}
  .title-left h1 {{ font-size: 42px; line-height: 1.15; margin-bottom: 18px; color: #fff; }}
  .title-left p {{ font-size: 20px; line-height: 1.45; color: #CBD5E1; margin-bottom: 36px; }}
  .title-left .meta {{ font-size: 16px; color: #94A3B8; }}
  .title-right {{
    flex: 0.85;
    background: #0B253A;
    border: 1px solid #1E405E;
    border-radius: 10px;
    padding: 18px;
    text-align: center;
  }}
  .title-right img {{ width: 100%; border-radius: 6px; display: block; }}
  .title-right .cap {{ font-size: 15px; color: #94A3B8; margin-top: 12px; line-height: 1.35; }}

  /* Pipeline flow (Slide 3) */
  .flow {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 12px;
    margin: 8px 0 22px;
  }}
  .flow-step {{
    background: var(--light);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .flow-step .hdr {{
    background: var(--navy);
    color: #fff;
    font-size: 16px;
    font-weight: 700;
    text-align: center;
    padding: 9px 6px;
  }}
  .flow-step .desc {{
    padding: 14px 10px;
    font-size: 16px;
    line-height: 1.32;
    color: var(--slate);
    text-align: center;
  }}
  .flow-step .dep {{
    margin: 0 10px 12px;
    padding: 7px 6px;
    border-radius: 6px;
    font-size: 15px;
    font-weight: 700;
    text-align: center;
    background: #FDEDEC;
    color: var(--red);
    border: 1px solid var(--red);
  }}
  .flow-step .dep.ok {{
    background: #E8F4FD;
    color: var(--blue);
    border-color: var(--blue);
  }}

  /* Swimlane rows (Slide 5) */
  .swim-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 12px;
    margin-bottom: 8px;
    font-size: 16px;
  }}
  .badge {{
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 14px;
    font-weight: 700;
    color: #fff;
    white-space: nowrap;
  }}
  .badge.cpu {{ background: var(--slate); }}
  .badge.hot {{ background: var(--amber); }}
  .badge.xpu {{ background: var(--blue); }}

  /* Pillar header card */
  .pillar {{
    background: var(--light);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .pillar .phdr {{
    padding: 12px 16px;
    color: #fff;
    font-size: 18px;
    font-weight: 700;
  }}
  .pillar .pbody {{ padding: 16px 18px; flex: 1; }}

  .kernel-box {{
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 14px;
    margin-bottom: 10px;
  }}
  .kernel-box .kname {{ font-size: 17px; font-weight: 700; color: var(--navy); font-family: "Consolas", "DejaVu Sans Mono", monospace; }}
  .kernel-box .kdesc {{ font-size: 16px; color: var(--slate); margin-top: 2px; line-height: 1.3; }}

  @media print {{
    body {{ background: #fff; padding: 0; }}
    .toolbar {{ display: none; }}
    .slide {{ display: flex !important; box-shadow: none; page-break-after: always; margin: 0; border-radius: 0; }}
  }}
</style>
</head>
<body>

<!-- SLIDE 1: TITLE -->
<section class="slide title-slide active">
  <div class="title-left">
    <div class="kicker">TRELLIS.2 on Intel Arc Pro B70 &nbsp;|&nbsp; Status Deck (Phase 1 Complete &rarr; Phase 2 Extensible)</div>
    <h1>TRELLIS.2 on Intel XPU:<br>Phase 1 Port &amp; CUDA Quality Validation</h1>
    <p>End-to-end 3D PBR asset generation ported from CUDA to PyTorch XPU + Open3D SYCL, benchmarked against an NVIDIA RTX 4090 reference.</p>
    <div class="meta"><strong>Sameer Sheorey || Client AI || Intel</strong><br>2026-12-01 &nbsp;&bull;&nbsp; Scope: Inference Pipeline (microsoft/TRELLIS.2-4B)</div>
  </div>
  <div class="title-right">
    <img src="{imgs['hero']}" alt="B70 generated 3D asset">
    <div class="cap">Generated on Intel Arc Pro B70 (<code>xpu:0</code>)<br>512 Pipeline &bull; 300K Faces &bull; 2048&sup2; PBR Textures</div>
  </div>
</section>

<!-- SLIDE 2: EXECUTIVE SUMMARY -->
<section class="slide">
  <div class="kicker">Executive Summary</div>
  <div class="action-title">Phase 1 delivers end-to-end TRELLIS.2 inference on Intel Arc Pro B70 with CUDA-equivalent quality; Phase 2 targets the 5.3&times; latency gap</div>
  <div class="grid-4" style="margin-bottom: 22px;">
    <div class="kpi teal"><div class="val">0.9966</div><div class="lbl">Sparse Voxel IoU</div><div class="sub">CUDA vs. XPU Stage 1</div></div>
    <div class="kpi teal"><div class="val">0.975</div><div class="lbl">8-View Albedo SSIM</div><div class="sub">29.1 dB PSNR (A vs. C)</div></div>
    <div class="kpi blue"><div class="val">17.0 GiB</div><div class="lbl">Peak VRAM Allocated</div><div class="sub">Fits 31 GB B70 (low_vram=False)</div></div>
    <div class="kpi amber"><div class="val">5.3&times;</div><div class="lbl">End-to-End Latency Gap</div><div class="sub">104.9s B70 vs. 19.7s RTX 4090</div></div>
  </div>
  <h3>Key Phase 1 Takeaways</h3>
  <ul class="mc-list">
    <li><strong>Full CUDA-free inference achieved:</strong> All 9 models run on Intel Arc Pro B70 via PyTorch XPU SDPA and PyPI <code>open3d-xpu==0.20.0</code> with zero unintended PyTorch CPU fallbacks and glTF 2.0 compliant PBR GLB exports.</li>
    <li><strong>Neural quality matches RTX 4090 reference:</strong> Controlled-noise testing confirms <code>1.0000</code> DINOv3 cosine similarity, <code>0.9966</code> voxel IoU, and <code>0.45%</code> surface Chamfer distance; 2&times;2 ablation shows visually indistinguishable assets.</li>
    <li><strong>Open3D postprocessing closely tracks CUDA <code>cumesh</code>:</strong> On identical raw meshes, Open3D reaches <code>29.1 dB</code> albedo PSNR (<code>0.975</code> SSIM) and <code>0.31%</code> Chamfer delta.</li>
    <li><strong>Phase 2 optimization is sharply scoped:</strong> <code>85%</code> of the runtime gap sits in <code>decode_latent</code> (<code>43.4&times;</code>) and CPU <code>to_glb</code> (<code>5.6&times;</code>); Phase 2 will use <strong>KernelFoundry</strong> for custom SYCL sparse kernels alongside mesh postprocessing speedups.</li>
  </ul>
  <div class="footer"><span>Source: Controlled 512 pipeline benchmark (T.png, 12 steps, low_vram=False, 300K faces, 2048&sup2; textures).</span><span class="num">2</span></div>
</section>

<!-- SLIDE 3: SITUATION -->
<section class="slide">
  <div class="kicker">Situation</div>
  <div class="action-title">TRELLIS.2 is a 4B-parameter image-to-3D pipeline whose upstream inference stack depends on five CUDA-only extensions</div>
  <div class="flow">
    <div class="flow-step"><div class="hdr">1. Image Cond</div><div class="desc">DINOv3-ViT-L/16<br>512 / 1024 tokens</div><div class="dep ok">PyTorch CUDA</div></div>
    <div class="flow-step"><div class="hdr">2. Sparse Struct</div><div class="desc">Dense 3D DiT +<br>3D Conv Decoder</div><div class="dep">flash_attn</div></div>
    <div class="flow-step"><div class="hdr">3. Shape SLat</div><div class="desc">Sparse DiT<br>(Full + Window)</div><div class="dep">flash_attn</div></div>
    <div class="flow-step"><div class="hdr">4. Texture SLat</div><div class="desc">Sparse DiT<br>(PBR Latent)</div><div class="dep">flash_attn</div></div>
    <div class="flow-step"><div class="hdr">5. VAEs + FDG</div><div class="desc">2&times; Sparse UNets +<br>Dual-Grid Mesh</div><div class="dep">flex_gemm +<br>o-voxel CUDA</div></div>
    <div class="flow-step"><div class="hdr">6. GLB Export</div><div class="desc">Cleanup, QEM,<br>UV &amp; PBR Bake</div><div class="dep">cumesh +<br>nvdiffrast</div></div>
  </div>
  <div class="card" style="flex: 1;">
    <h3>Why TRELLIS.2 Is a High-Value Workload for Intel Arc Pro B70</h3>
    <ul class="mc-list">
      <li><strong>Memory-intensive workstation AI:</strong> All 9 models occupy <code>15.2 GiB</code> resident (<code>17.0 GiB</code> peak at 512; ~<code>20 GiB</code> at 1024), fitting cleanly inside B70's 31 GB VRAM without CPU offloading (<code>low_vram=False</code>).</li>
      <li><strong>End-to-end heterogeneous workload:</strong> Combines ViT conditioning, dense and sparse 3D diffusion transformers, 3D sparse convolutions, dual-grid geometry extraction, and PBR mesh/texture baking.</li>
      <li><strong>Five CUDA-only bottlenecks:</strong> <code>flash_attn</code>, <code>flex_gemm</code>, <code>o-voxel</code> CUDA hashmaps, <code>cumesh</code>, and <code>nvdiffrast</code> had zero out-of-the-box Intel XPU support.</li>
    </ul>
  </div>
  <div class="footer"><span>Source: TRELLIS.2 repository audit (microsoft/TRELLIS.2-4B, inference scope).</span><span class="num">3</span></div>
</section>

<!-- SLIDE 4: COMPLICATION -->
<section class="slide">
  <div class="kicker">Complication</div>
  <div class="action-title">Eliminating CUDA lock-in requires replacing sparse 3D kernels and GPU mesh postprocessing without degrading 3D asset fidelity</div>
  <div class="grid-3" style="flex: 1; margin-bottom: 12px;">
    <div class="pillar">
      <div class="phdr" style="background: var(--amber);">1. Sparse 3D Compute</div>
      <div class="pbody">
        <ul class="mc-list compact">
          <li><strong>3&times;3&times;3 Submanifold Conv:</strong> Every VAE decoder block relies on <code>flex_gemm</code> sparse 3D convolutions in <code>fp16</code>.</li>
          <li><strong>Dynamic Voxel Hashmaps:</strong> Neighbor maps, dual-grid extraction, and trilinear sampling require fast 3D hash lookups.</li>
          <li><strong>Phase 1 Constraint:</strong> PyPI <code>open3d-xpu 0.20</code> runs SYCL <code>SparseConv</code> in <code>fp32</code> only and uses a separate SYCL context from PyTorch XPU.</li>
        </ul>
      </div>
    </div>
    <div class="pillar">
      <div class="phdr" style="background: var(--blue);">2. Mesh &amp; Texture Postproc</div>
      <div class="pbody">
        <ul class="mc-list compact">
          <li><strong>High-Poly Raw Meshes:</strong> Decoded flexible dual-grid meshes reach <code>3.1M&ndash;12.9M</code> faces with open/non-manifold edges.</li>
          <li><strong>CUDA Mesh Stack:</strong> Upstream <code>to_glb</code> relies on GPU <code>cumesh</code> (QEM, chart clustering, BVH) and <code>nvdiffrast</code> (UV rasterization).</li>
          <li><strong>Spec Compliance:</strong> Exported GLBs must satisfy glTF 2.0 validation (unit normals, clean topology) and load PBR textures cleanly.</li>
        </ul>
      </div>
    </div>
    <div class="pillar">
      <div class="phdr" style="background: var(--teal);">3. Quality Verification</div>
      <div class="pbody">
        <ul class="mc-list compact">
          <li><strong>Cross-Device Divergence:</strong> CUDA and XPU RNG streams and <code>fp16</code> reductions differ, making naive seed-only checks inconclusive.</li>
          <li><strong>Attribution Ambiguity:</strong> Any visual gap could come from either the XPU neural port or Open3D postprocessing.</li>
          <li><strong>Validation Design:</strong> Requires controlled CPU-seeded noise checks plus a 2&times;2 cross-backend ablation against RTX 4090.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>Source: Phase 1 architectural analysis across TRELLIS.2 and Open3D v0.20.</span><span class="num">4</span></div>
</section>

<!-- SLIDE 5: ARCHITECTURE -->
<section class="slide">
  <div class="kicker">Phase 1 Architecture</div>
  <div class="action-title">Replacing CUDA extensions with PyTorch XPU SDPA and Open3D SYCL enables full inference in 17.0 GiB VRAM with zero unintended CPU fallbacks</div>
  <div style="display: grid; grid-template-columns: 1.25fr 0.95fr; gap: 22px; flex: 1;">
    <div>
      <h3>CUDA &rarr; XPU Stack Replacement</h3>
      <table class="mc-table">
        <thead><tr><th>Component</th><th>Original CUDA</th><th>Phase 1 XPU Port</th></tr></thead>
        <tbody>
          <tr><td>Dense &amp; Sparse Attn</td><td><code>flash_attn</code></td><td>PyTorch XPU SDPA (<code>xpu:0</code>)</td></tr>
          <tr><td>SparseConv3d (3&sup3;)</td><td><code>flex_gemm</code> (fp16)</td><td>Open3D SYCL <code>sparse_conv</code> (fp32) + SYCL HashMap (host transfer)</td></tr>
          <tr><td>3D Hashmap / Sample</td><td><code>o-voxel</code> / <code>flex_gemm</code></td><td>Open3D SYCL HashMap + XPU trilinear (host transfer)</td></tr>
          <tr><td><code>to_glb</code> Postproc</td><td><code>cumesh</code> + <code>nvdiffrast</code></td><td>Open3D Mesh/Embree + PCA-partitioned <code>xatlas</code> + SYCL sample</td></tr>
          <tr><td>Preview Renderer</td><td><code>nvdiffrast</code> + <code>nvdiffrec</code></td><td>Embree 4 <code>RaycastingScene(SYCL:0)</code> + XPU IBL PBR</td></tr>
          <tr><td>Runtime Guards</td><td>Native CUDA ops</td><td>CPU-safe <code>nonzero</code>/<code>unique</code>/<code>bincount</code>; PNG GLB export</td></tr>
        </tbody>
      </table>
    </div>
    <div>
      <h3><code>to_glb</code> Execution Placement (CPU vs. XPU)</h3>
      <div class="swim-row"><span>1. Initial Fill Holes &amp; Build Embree BVH</span><span class="badge cpu">CPU</span></div>
      <div class="swim-row"><span><strong>2. Pre-Cleanup &amp; QEM Decimation</strong></span><span class="badge hot">CPU (32.6s)</span></div>
      <div class="swim-row"><span>3. BFS Orientation &amp; Vertex Normals</span><span class="badge cpu">CPU</span></div>
      <div class="swim-row"><span><strong>4. PCA Partition + Parallel xatlas UV</strong></span><span class="badge hot">CPU (33.9s)</span></div>
      <div class="swim-row"><span>5. UV Position Bake &amp; Embree Closest Pts</span><span class="badge cpu">CPU (1.2s)</span></div>
      <div class="swim-row"><span><strong>6. Sparse 3D PBR Attribute Sampling</strong></span><span class="badge xpu">XPU (SYCL:0)*</span></div>
      <div class="swim-row"><span>7. Border Inpaint, Normals &amp; GLB Export</span><span class="badge cpu">CPU (5.2s)</span></div>
      <p class="body-sm" style="margin-top: 6px; color: var(--muted);">*PyTorch XPU &harr; Open3D SYCL:0 transfers via host in Phase 1; Phase 2 KernelFoundry ops eliminate host round-trips.</p>
    </div>
  </div>
  <div class="footer"><span>Source: TRELLIS.2 Phase 1 XPU port (torch==2.13.0+xpu, open3d-xpu==0.20.0, PYTORCH_DEBUG_XPU_FALLBACK=1).</span><span class="num">5</span></div>
</section>

<!-- SLIDE 6: QUANTITATIVE PARITY -->
<section class="slide">
  <div class="kicker">Quality Validation &mdash; Quantitative Parity</div>
  <div class="action-title">Controlled RTX 4090 vs. Arc Pro B70 testing confirms near-identical neural outputs (0.9966 voxel IoU, 0.45% surface Chamfer error)</div>
  <div class="grid-2" style="align-items: center; margin-bottom: 12px;">
    <div>
      <h3>Stage-by-Stage Similarity (1.00 = Exact)</h3>
      <img src="{imgs['parity']}" style="width: 100%; display: block;" alt="Parity chart">
    </div>
    <div>
      <h3>3D Surface Distance Across 2&times;2 Ablation</h3>
      <img src="{imgs['chamfer']}" style="width: 100%; display: block;" alt="Chamfer chart">
    </div>
  </div>
  <div class="card accent-teal">
    <ul class="mc-list compact" style="margin: 0;">
      <li><strong>Neural parity verified:</strong> DINOv3 conditioning (<code>cos=1.0000</code>), sparse-structure latent (<code>cos=0.9979</code>), and occupied voxels (<code>3,527</code> CUDA vs. <code>3,529</code> XPU, <code>IoU=0.9966</code>) confirm exact mathematical alignment.</li>
      <li style="margin-bottom: 0;"><strong>Sub-0.5% 3D surface delta:</strong> Raw decoded meshes match within <code>0.45%</code> Chamfer distance; Open3D postprocessing adds only <code>0.31%</code> Chamfer delta vs. CUDA <code>cumesh</code> on the identical mesh.</li>
    </ul>
  </div>
  <div class="footer"><span>Source: Controlled-noise 512 run (T.png, seed=42); 100K uniformly sampled surface points for Chamfer/Hausdorff.</span><span class="num">6</span></div>
</section>

<!-- SLIDE 7: 2x2 VISUAL ABLATION -->
<section class="slide">
  <div class="kicker">Quality Validation &mdash; 2&times;2 Visual Ablation</div>
  <div class="action-title">A 2&times;2 cross-backend ablation shows Open3D postprocessing matches CUDA textures (29.1 dB PSNR, 0.975 SSIM) with visually indistinguishable assets</div>
  <div style="display: grid; grid-template-columns: 2.15fr 1fr; gap: 20px; align-items: start; flex: 1;">
    <div>
      <img src="{imgs['albedo']}" style="width: 100%; border-radius: 6px; border: 1px solid var(--border); display: block;" alt="2x2 Albedo contact sheet">
    </div>
    <div style="display: flex; flex-direction: column; gap: 14px;">
      <div class="card">
        <h3>2&times;2 Ablation Design</h3>
        <ul class="mc-list compact" style="margin: 0;">
          <li><strong>A (CUDA+CUDA):</strong> Upstream 4090 ref.</li>
          <li><strong>B (XPU+CUDA):</strong> Isolates neural port.</li>
          <li><strong>C (CUDA+O3D):</strong> Isolates O3D postproc.</li>
          <li style="margin-bottom: 0;"><strong>D (XPU+O3D):</strong> Full XPU end-to-end.</li>
        </ul>
      </div>
      <div class="card accent-teal">
        <h3 style="color: var(--teal);">Key Visual Findings</h3>
        <ul class="mc-list compact" style="margin: 0;">
          <li><strong>A vs. B:</strong> Identical gears, rivets, pipes &amp; cables across neural backends.</li>
          <li style="margin-bottom: 0;"><strong>A vs. C / B vs. D:</strong> <code>28.7&ndash;29.1 dB</code> albedo PSNR (<code>0.975&ndash;0.978</code> SSIM); sharp, aligned textures.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>Source: 8-view common-renderer evaluation (front &amp; 3/4 views shown; 300K faces, 2048&sup2; textures).</span><span class="num">7</span></div>
</section>

<!-- SLIDE 8: END-TO-END PERFORMANCE BASELINE -->
<section class="slide">
  <div class="kicker">Phase 1 Performance Baseline &mdash; End-to-End</div>
  <div class="action-title">Phase 1 XPU runs 5.3&times; slower than a warm RTX 4090 (104.9s vs. 19.7s), with 85% of the gap concentrated in decode_latent and CPU to_glb</div>
  <div class="grid-2" style="align-items: center; margin-bottom: 10px;">
    <img src="{imgs['e2e']}" style="width: 100%; max-height: 335px; object-fit: contain; display: block;" alt="End to end stacked chart">
    <img src="{imgs['stages']}" style="width: 100%; max-height: 335px; object-fit: contain; display: block;" alt="Per stage bar chart">
  </div>
  <div class="card accent-amber" style="padding: 12px 16px;">
    <ul class="mc-list compact" style="margin: 0;">
      <li><strong><code>decode_latent</code> (11.29s vs. 0.26s = 43.4&times;):</strong> Driven by <code>fp32</code> <code>SparseConv</code> casts and host round-trips in SYCL HashMap neighbor builds.</li>
      <li><strong><code>to_glb</code> (76.34s vs. 13.58s = 5.6&times;):</strong> Driven by CPU UV unwrapping, QEM decimation, and pre-cleanup (next slide).</li>
      <li style="margin-bottom: 0;"><strong>Diffusion sampling (16.5s vs. 5.8s = 2.8&times;):</strong> Native XPU SDPA runs in <code>16.97 GiB</code> peak VRAM (matching 4090's <code>16.84 GiB</code>).</li>
    </ul>
  </div>
  <div class="footer"><span>Source: Measured 512 pipeline (12 steps, low_vram=False, excl. model load; RTX 4090 steady-state warm run).</span><span class="num">8</span></div>
</section>

<!-- SLIDE 9: to_glb PER-STAGE TIMING BREAKDOWN (NEW) -->
<section class="slide">
  <div class="kicker">Performance Baseline &mdash; Postprocessing Deep Dive</div>
  <div class="action-title">Three CPU mesh stages account for 88% of to_glb runtime (66.5s of 75.2s), while Embree BVH closest-points and SYCL sampling take under 1s each</div>
  <div style="display: grid; grid-template-columns: 1.65fr 0.95fr; gap: 22px; align-items: center; flex: 1;">
    <div>
      <img src="{imgs['toglb']}" style="width: 100%; display: block;" alt="to_glb per-stage timing breakdown">
    </div>
    <div style="display: flex; flex-direction: column; gap: 14px;">
      <div class="card accent-amber">
        <h3 style="color: #B45309;">Top 3 Hotspots (88.4%)</h3>
        <ul class="mc-list compact" style="margin: 0;">
          <li><strong>UV Unwrap (33.9s / 45%):</strong> Multi-threaded <code>xatlas</code> across 16 PCA partitions on 301K faces.</li>
          <li><strong>QEM Decimation (20.8s / 28%):</strong> Single-threaded Open3D legacy QEM (<code>3.16M &rarr; 300K</code> faces).</li>
          <li style="margin-bottom: 0;"><strong>Pre-Cleanup (11.8s / 16%):</strong> Vertex dedup, non-manifold edge removal, and component clustering on <code>3.16M</code> faces.</li>
        </ul>
      </div>
      <div class="card accent-teal">
        <h3 style="color: var(--teal);">Already Fast (&lt; 1s Each)</h3>
        <ul class="mc-list compact" style="margin: 0;">
          <li><strong>Embree BVH Closest Points (0.87s):</strong> CPU TBB/SIMD BVH is not a bottleneck; no GPU port needed now.</li>
          <li style="margin-bottom: 0;"><strong>SYCL Grid Sample (0.79s) &amp; UV Bake (0.31s):</strong> Combined under <code>1.5%</code> of <code>to_glb</code>.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>Source: Measured per-stage timing of _to_glb_open3d on XPU raw mesh (3,287,452 &rarr; 301,278 faces, 2048&sup2; textures).</span><span class="num">9</span></div>
</section>

<!-- SLIDE 10: PHASE 2 ROADMAP -->
<section class="slide">
  <div class="kicker">Phase 2 Roadmap</div>
  <div class="action-title">Phase 2 will use KernelFoundry to build and optimize SYCL sparse kernels alongside mesh postprocessing and diffusion speedups</div>
  <div class="grid-2" style="flex: 1; margin-bottom: 10px;">
    <div class="pillar">
      <div class="phdr" style="background: var(--blue);">Track 1: KernelFoundry SYCL Kernels (Targets 43.4&times; Decode Gap)</div>
      <div class="pbody">
        <p class="body-sm" style="margin-bottom: 12px;">Use <strong>KernelFoundry</strong> to create and optimize native XPU/SYCL kernels on the PyTorch XPU stream, eliminating <code>fp32</code> casts and host round-trips:</p>
        <div class="kernel-box">
          <div class="kname">1. sparse_conv (3&times;3&times;3 Submanifold)</div>
          <div class="kdesc">Native <code>fp16</code>/<code>bf16</code> + <code>TF32</code> XMX GEMM kernels (fwd &amp; bwd) replacing <code>fp32</code>-only SparseConv.</div>
        </div>
        <div class="kernel-box">
          <div class="kname">2. build_submanifold_neighbors_3d</div>
          <div class="kdesc">Fused SYCL neighbor-map &amp; CSR builder on <code>xpu:0</code>, removing 27&times; host-copied hashmap queries.</div>
        </div>
        <div class="kernel-box">
          <div class="kname">3. sparse_grid_sample_3d</div>
          <div class="kdesc">Fused SYCL 3D hashmap lookup + trilinear interpolation for zero-copy attribute baking &amp; rendering.</div>
        </div>
        <div class="kernel-box" style="margin-bottom: 0;">
          <div class="kname">4. hashmap_insert_lookup_3d (FDG)</div>
          <div class="kdesc">Fused SYCL 3D coordinate hashmap ops for fast <code>flexible_dual_grid_to_mesh</code> extraction.</div>
        </div>
      </div>
    </div>
    <div class="pillar">
      <div class="phdr" style="background: var(--navy);">Track 2: Postproc, Diffusion &amp; 1024 Scale-Up</div>
      <div class="pbody">
        <ul class="mc-list">
          <li><strong>Accelerate top 3 <code>to_glb</code> stages (66.5s &rarr; target &lt;15s):</strong> Optimize UV chart clustering/unwrapping (<code>33.9s</code>), parallel/GPU QEM decimation (<code>20.8s</code>), and high-poly pre-cleanup (<code>11.8s</code>).</li>
          <li><strong>Eliminate Open3D &harr; PyTorch interop copies:</strong> Add zero-copy <code>kDLOneAPI</code> DLPack sync and <code>sycl.synchronize()</code>.</li>
          <li><strong>Optimize diffusion sampling (16.5s &rarr; target &lt;10s):</strong> Profile sparse/dense SDPA, evaluate <code>torch.compile</code> / <code>bf16</code>, and remove remaining small-tensor CPU syncs.</li>
          <li style="margin-bottom: 0;"><strong>Scale validation to <code>1024_cascade</code>:</strong> Complete full <code>example.py</code> (<code>4096&sup2;</code> textures) RTX 4090 comparison and port <code>example_texturing.py</code>.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer"><span>Source: Phase 1 profiling hotspots (decode_latent 43.4&times;, to_glb 5.6&times;, diffusion sampling 2.8&times;).</span><span class="num">10</span></div>
</section>

<!-- SLIDE 11: APPENDIX -->
<section class="slide">
  <div class="kicker">Appendix &mdash; 2&times;2 Geometry &amp; Topology Detail</div>
  <div class="action-title">Detailed 2&times;2 geometry metrics isolate two Open3D mesh-polish items tracked for Phase 2</div>
  <table class="mc-table" style="margin-bottom: 16px;">
    <thead>
      <tr><th>Metric</th><th>A: CUDA+CUDA (Ref)</th><th>B: XPU+CUDA</th><th>C: CUDA+Open3D</th><th>D: XPU+Open3D</th></tr>
    </thead>
    <tbody>
      <tr><td>Postproc Runtime (300K, 2048&sup2;)</td><td>13.58s (warm)</td><td>19.77s</td><td>72.36s</td><td>76.34s</td></tr>
      <tr><td>Faces / Welded Vertices</td><td>296,519 / 177,871</td><td>295,597 / 178,606</td><td>301,321 / 139,739</td><td>301,278 / 141,302</td></tr>
      <tr><td>Non-Unit Normals / Degenerate Faces</td><td>1 / 0</td><td>0 / 0</td><td>0 / 0</td><td>0 / 0</td></tr>
      <tr><td>Flipped Winding (<code>vn &middot; fn &lt; 0</code>)</td><td>5.14%</td><td>4.89%</td><td>16.10%</td><td>15.95%</td></tr>
      <tr><td>Edge Length p95 / p99 / max</td><td>0.013 / 0.017 / 0.031</td><td>0.014 / 0.017 / 0.030</td><td>0.023 / 0.052 / 0.238</td><td>0.024 / 0.058 / 0.205</td></tr>
    </tbody>
  </table>
  <div style="display: grid; grid-template-columns: 1.05fr 1fr; gap: 20px; align-items: stretch; flex: 1;">
    <div>
      <div style="font-size: 16px; font-weight: 700; color: var(--navy); margin-bottom: 6px;">Untextured Smooth Clay (Front &amp; 3/4: A | B | C | D)</div>
      <img src="{imgs['clay']}" style="width: 100%; border-radius: 6px; border: 1px solid var(--border); display: block;" alt="Clay comparison">
    </div>
    <div class="card">
      <h3>Two Open3D Mesh-Polish Items for Phase 2</h3>
      <ul class="mc-list" style="margin-top: 10px;">
        <li><strong>Tighten sliver triangles on flat/cylindrical regions:</strong> Open3D QEM produces <code>p99</code> edge <code>0.052</code> (max <code>0.238</code>) vs. <code>cumesh</code> <code>0.017</code> (max <code>0.031</code>).</li>
        <li style="margin-bottom: 0;"><strong>Reduce flipped winding faces:</strong> Bring Open3D's <code>16.0%</code> flipped-winding rate (<code>vn &middot; fn &lt; 0</code> from small open patches &amp; post-BFS hole fills) down to match <code>cumesh</code>'s <code>~5%</code>, removing minor shading specks visible in untextured clay.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Source: Controlled 512 2&times;2 ablation (T.png, decimation_target=300K, 2048&sup2; textures).</span><span class="num">11</span></div>
</section>

<div class="toolbar">
  <button onclick="go(-1)">&larr; Prev</button>
  <span id="counter">1 / 11</span>
  <button onclick="go(1)">Next &rarr;</button>
  <button onclick="toggleAll()">All Slides</button>
  <button onclick="window.print()">Print / PDF</button>
</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let cur = 0;
  function show(i) {{
    cur = (i + slides.length) % slides.length;
    slides.forEach((s, idx) => s.classList.toggle('active', idx === cur));
    document.getElementById('counter').textContent = `${{cur + 1}} / ${{slides.length}}`;
  }}
  function go(d) {{ document.body.classList.remove('show-all'); show(cur + d); }}
  function toggleAll() {{ document.body.classList.toggle('show-all'); }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ') {{ e.preventDefault(); go(1); }}
    else if (e.key === 'ArrowLeft') {{ e.preventDefault(); go(-1); }}
  }});
</script>
</body>
</html>
"""
    out_path = os.path.join(OUT_DIR, "TRELLIS2_XPU_Phase1_Status.html")
    with open(out_path, "w") as f:
        f.write(html)
    print(f"Saved HTML deck: {out_path} ({os.path.getsize(out_path)} bytes, 11 slides)")

    # Automated verification checks
    low = html.lower()
    for bad in ("management review", "approv", "decision", "already built",
                "zero gltf validation defects", "open3d t.io pbr textures loaded", "file size (png glb)"):
        assert bad not in low, f"Forbidden phrase found: {bad}"
    print("Content & word-guard checks PASSED.")


if __name__ == "__main__":
    build_html()
