"""Generate Intel-branded, extensible Phase 1 -> Phase 2 PowerPoint deck for TRELLIS.2 on Intel Arc Pro B70.

Uses the official Intel corporate slide master cloned from SolarWM/outputs/report_slides/wan22-xpu-summary.pptx.
Output: /home/ssheorey/code/TRELLIS.2/docs/TRELLIS2_XPU_Phase1_Status.pptx
- Main slide text minimum 12pt, default 14pt
- 11 slides (structured so Phase 2 results insert cleanly after Slide 10)
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

INTEL_TEMPLATE = "/home/ssheorey/code/SolarWM/outputs/report_slides/wan22-xpu-summary.pptx"
CLEAN_TEMPLATE_OUT = "/home/ssheorey/code/TRELLIS.2/docs/intel_clean_template.pptx"
OUT_PATH = "/home/ssheorey/code/TRELLIS.2/docs/TRELLIS2_XPU_Phase1_Status.pptx"
TMP_DIR = "/tmp/deck_assets"

# Intel + McKinsey Palette
NAVY = RGBColor(0x05, 0x1C, 0x2C)
BLUE = RGBColor(0x00, 0x68, 0xB5)
TEAL = RGBColor(0x0D, 0x94, 0x88)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xC0, 0x39, 0x2B)
SLATE = RGBColor(0x3B, 0x4C, 0x5E)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF3, 0xF6, 0xF9)
BORDER = RGBColor(0xD4, 0xDC, 0xE5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "IntelOne Text"


def load_clean_intel_template():
    prs = Presentation(INTEL_TEMPLATE)
    # Remove all existing slides cleanly while preserving Intel slide master & layouts
    xml_slides = prs.slides._sldIdLst
    for sld_id in list(xml_slides):
        rId = sld_id.rId
        prs.part.drop_rel(rId)
        xml_slides.remove(sld_id)
    # Remove SolarWM footer from slide master(s) and set white default master background
    for master in prs.slide_masters:
        master.background.fill.solid()
        master.background.fill.fore_color.rgb = WHITE
        for sh in list(master.shapes):
            if sh.has_text_frame and "SolarWM" in sh.text_frame.text:
                sp = sh._element
                sp.getparent().remove(sp)
    # Save reusable clean Intel template for Phase 2 extensions
    prs.save(CLEAN_TEMPLATE_OUT)
    return prs


def get_layout(prs, name: str):
    for lay in prs.slide_layouts:
        if lay.name == name:
            return lay
    return prs.slide_layouts[0]


def add_header(slide, kicker: str, action_title: str, slide_num: int, source: str = ""):
    tb_k = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(11.0), Inches(0.28))
    tf_k = tb_k.text_frame
    tf_k.margin_left = tf_k.margin_top = tf_k.margin_right = tf_k.margin_bottom = 0
    p_k = tf_k.paragraphs[0]
    p_k.text = kicker.upper()
    p_k.font.name = FONT
    p_k.font.size = Pt(11)
    p_k.font.bold = True
    p_k.font.color.rgb = BLUE

    tb_t = slide.shapes.add_textbox(Inches(0.55), Inches(0.44), Inches(12.23), Inches(0.78))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    p_t.text = action_title
    p_t.font.name = FONT
    p_t.font.size = Pt(18.5)
    p_t.font.bold = True
    p_t.font.color.rgb = NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.24), Inches(12.23), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()

    if source:
        tb_s = slide.shapes.add_textbox(Inches(0.55), Inches(7.02), Inches(10.8), Inches(0.24))
        tf_s = tb_s.text_frame
        tf_s.margin_left = tf_s.margin_top = tf_s.margin_right = tf_s.margin_bottom = 0
        p_s = tf_s.paragraphs[0]
        p_s.text = source
        p_s.font.name = FONT
        p_s.font.size = Pt(9.5)
        p_s.font.color.rgb = MUTED
    # Slide number is provided by the Intel master slide (no duplicate number added)


def add_card(slide, left, top, width, height, fill=LIGHT_BG, border=BORDER):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = 0.04
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border:
        sh.line.color.rgb = border
        sh.line.width = Pt(1.0)
    else:
        sh.line.fill.background()
    return sh


def add_text(slide, left, top, width, height, text, size=14, bold=False, color=NAVY, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = FONT
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, size=14, color=NAVY, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "▪ "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = BLUE

        r1 = p.add_run()
        r1.text = lead + " "
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = color

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = SLATE
    return tb


def style_table(table, col_widths, headers, rows, font_size=12, header_bg=NAVY):
    for ci, w in enumerate(col_widths):
        table.columns[ci].width = Inches(w)
    for ci, h in enumerate(headers):
        cell = table.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for ri, row in enumerate(rows):
        bg = WHITE if ri % 2 == 0 else LIGHT_BG
        for ci, val in enumerate(row):
            cell = table.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT
            p.font.size = Pt(font_size)
            p.font.bold = (ci == 0)
            p.font.color.rgb = NAVY if ci == 0 else SLATE


def build():
    prs = load_clean_intel_template()
    lay_title = get_layout(prs, "Title Slide")
    lay_blank = get_layout(prs, "Blank")

    charts = {
        "hero": os.path.join(TMP_DIR, "hero_T.png"),
        "parity": os.path.join(TMP_DIR, "chart_parity.png"),
        "chamfer": os.path.join(TMP_DIR, "chart_chamfer.png"),
        "e2e": os.path.join(TMP_DIR, "chart_e2e_stacked.png"),
        "stages": os.path.join(TMP_DIR, "chart_stage_bars.png"),
        "toglb": os.path.join(TMP_DIR, "chart_toglb_stages.png"),
        "albedo": os.path.join(TMP_DIR, "crop_parity_contact_albedo.png"),
        "clay": os.path.join(TMP_DIR, "crop_parity_contact_clay.png"),
    }

    # SLIDE 1: INTEL TITLE SLIDE
    s1 = prs.slides.add_slide(lay_title)
    s1.placeholders[10].text = "2026-12-01  |  Sameer Sheorey || Client AI || Intel"
    s1.placeholders[0].text = "TRELLIS.2 on Intel Arc Pro B70 (XPU)"
    s1.placeholders[1].text = "Phase 1 Port & CUDA Quality Validation\n(Extensible Status Deck — Phase 2 Optimization Results Follow)"

    # SLIDE 2: EXECUTIVE SUMMARY
    s2 = prs.slides.add_slide(lay_blank)
    add_header(
        s2, "Executive Summary",
        "Phase 1 delivers end-to-end TRELLIS.2 inference on Intel Arc Pro B70 with CUDA-equivalent quality; Phase 2 targets the 5.3× latency gap",
        2, "Source: Controlled 512 benchmark (T.png, 12 steps, low_vram=False, 300K faces, 2048² textures)."
    )
    kpis = [
        ("0.9966", "Sparse Voxel IoU", "CUDA vs. XPU Stage 1", TEAL),
        ("0.975", "8-View Albedo SSIM", "29.1 dB PSNR (A vs. C)", TEAL),
        ("17.0 GiB", "Peak VRAM Allocated", "Fits 31 GB B70", BLUE),
        ("5.3×", "End-to-End Gap", "104.9s vs. 19.7s (4090)", AMBER),
    ]
    for idx, (val, title, sub, col) in enumerate(kpis):
        x = 0.55 + idx * 3.12
        add_card(s2, x, 1.44, 2.92, 1.50)
        bar = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.44), Inches(2.92), Inches(0.08))
        bar.fill.solid()
        bar.fill.fore_color.rgb = col
        bar.line.fill.background()
        add_text(s2, x + 0.16, 1.60, 2.60, 0.50, val, size=26, bold=True, color=col)
        add_text(s2, x + 0.16, 2.16, 2.60, 0.30, title, size=13, bold=True, color=NAVY)
        add_text(s2, x + 0.16, 2.48, 2.60, 0.34, sub, size=12, color=SLATE)

    add_text(s2, 0.55, 3.16, 12.2, 0.34, "Key Phase 1 Takeaways", size=15, bold=True, color=NAVY)
    add_bullets(s2, 0.55, 3.56, 12.2, 3.4, [
        ("Full CUDA-free inference:", "All 9 models run on Arc Pro B70 via PyTorch XPU SDPA and open3d-xpu==0.20.0 with zero unintended CPU fallbacks."),
        ("Neural quality matches RTX 4090:", "Controlled-noise testing shows 1.0000 DINOv3 cos sim, 0.9966 voxel IoU, and 0.45% surface Chamfer distance."),
        ("Open3D postproc closely tracks CUDA cumesh:", "On identical meshes, Open3D reaches 29.1 dB albedo PSNR (0.975 SSIM) and 0.31% Chamfer delta."),
        ("Phase 2 optimization is sharply scoped:", "85% of the gap sits in decode_latent (43.4×) and CPU to_glb (5.6×); Phase 2 will use KernelFoundry for custom SYCL kernels."),
    ], size=14, space_after=10)

    # SLIDE 3: SITUATION
    s3 = prs.slides.add_slide(lay_blank)
    add_header(
        s3, "Situation",
        "TRELLIS.2 is a 4B-parameter image-to-3D pipeline whose upstream inference stack depends on five CUDA-only extensions",
        3, "Source: TRELLIS.2 repository audit (microsoft/TRELLIS.2-4B, inference scope)."
    )
    stages = [
        ("1. Image Cond", "DINOv3-ViT-L/16\n512/1024 tokens", "PyTorch CUDA", False),
        ("2. Sparse Struct", "Dense 3D DiT +\nConv Decoder", "flash_attn", True),
        ("3. Shape SLat", "Sparse DiT\n(Full+Window)", "flash_attn", True),
        ("4. Tex SLat", "Sparse DiT\n(PBR Latent)", "flash_attn", True),
        ("5. VAEs + FDG", "2× Sparse UNets\nDual-Grid Mesh", "flex_gemm +\no-voxel CUDA", True),
        ("6. GLB Export", "Cleanup, QEM,\nUV & PBR Bake", "cumesh +\nnvdiffrast", True),
    ]
    for i, (st_title, st_desc, st_dep, is_cuda) in enumerate(stages):
        x = 0.55 + i * 2.08
        add_card(s3, x, 1.50, 1.92, 2.38, fill=LIGHT_BG, border=BLUE if not is_cuda else BORDER)
        hdr = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.50), Inches(1.92), Inches(0.44))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = NAVY
        hdr.line.fill.background()
        add_text(s3, x + 0.06, 1.58, 1.80, 0.30, st_title, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text(s3, x + 0.08, 2.06, 1.76, 0.90, st_desc, size=12, color=SLATE, align=PP_ALIGN.CENTER)
        badge = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.08), Inches(3.16), Inches(1.76), Inches(0.60))
        badge.adjustments[0] = 0.14
        badge.fill.solid()
        badge.fill.fore_color.rgb = RGBColor(0xFD, 0xED, 0xEC) if is_cuda else RGBColor(0xE8, 0xF4, 0xFD)
        badge.line.color.rgb = RED if is_cuda else BLUE
        badge.line.width = Pt(1.0)
        add_text(s3, x + 0.10, 3.22, 1.72, 0.48, st_dep, size=12, bold=True, color=RED if is_cuda else BLUE, align=PP_ALIGN.CENTER)

    add_card(s3, 0.55, 4.18, 12.23, 2.75, fill=LIGHT_BG)
    add_text(s3, 0.78, 4.34, 11.7, 0.34, "Why TRELLIS.2 Is a High-Value Workload for Intel Arc Pro B70", size=15, bold=True, color=NAVY)
    add_bullets(s3, 0.78, 4.78, 11.7, 2.0, [
        ("Memory-intensive workstation AI:", "All 9 models use 15.2 GiB resident (17.0 GiB peak at 512; ~20 GiB at 1024), fitting inside B70's 31 GB VRAM with low_vram=False."),
        ("Heterogeneous 3D pipeline:", "Combines ViT conditioning, dense/sparse 3D diffusion transformers, 3D sparse convolutions, dual-grid extraction, and PBR baking."),
        ("Five CUDA-only bottlenecks:", "flash_attn, flex_gemm, o-voxel CUDA hashmaps, cumesh, and nvdiffrast had no out-of-the-box XPU support."),
    ], size=14, space_after=8)

    # SLIDE 4: COMPLICATION
    s4 = prs.slides.add_slide(lay_blank)
    add_header(
        s4, "Complication",
        "Eliminating CUDA lock-in requires replacing sparse 3D kernels and GPU mesh postprocessing without degrading 3D asset fidelity",
        4, "Source: Phase 1 architectural analysis across TRELLIS.2 and Open3D v0.20."
    )
    pillars = [
        ("1. Sparse 3D Compute", AMBER, [
            ("3×3×3 Submanifold Conv:", "VAE decoders rely on flex_gemm sparse 3D convolutions in fp16."),
            ("Dynamic Voxel Hashmaps:", "Neighbor maps, dual-grid extraction, and trilinear sampling need fast 3D lookups."),
            ("Phase 1 Constraint:", "PyPI open3d-xpu 0.20 runs SYCL SparseConv in fp32 only with a separate SYCL context."),
        ]),
        ("2. Mesh & Texture Postproc", BLUE, [
            ("High-Poly Raw Meshes:", "Decoded dual-grid meshes reach 3.1M–12.9M faces with open/non-manifold edges."),
            ("CUDA Mesh Stack:", "Upstream to_glb relies on GPU cumesh (QEM, charting, BVH) and nvdiffrast."),
            ("Spec Compliance:", "Exported GLBs must satisfy glTF 2.0 validation and load PBR textures cleanly."),
        ]),
        ("3. Quality Verification", TEAL, [
            ("Cross-Device Divergence:", "CUDA and XPU RNG streams and fp16 reductions differ across devices."),
            ("Attribution Ambiguity:", "Visual gaps could stem from either the XPU neural port or Open3D postproc."),
            ("Validation Design:", "Requires CPU-seeded noise checks plus a 2×2 cross-backend ablation vs. RTX 4090."),
        ]),
    ]
    for idx, (ptitle, pcol, items) in enumerate(pillars):
        x = 0.55 + idx * 4.18
        add_card(s4, x, 1.48, 3.88, 5.42, fill=LIGHT_BG)
        hdr = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.48), Inches(3.88), Inches(0.52))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = pcol
        hdr.line.fill.background()
        add_text(s4, x + 0.16, 1.58, 3.56, 0.34, ptitle, size=14.5, bold=True, color=WHITE)
        add_bullets(s4, x + 0.18, 2.16, 3.52, 4.55, items, size=13, space_after=14)

    # SLIDE 5: ARCHITECTURE
    s5 = prs.slides.add_slide(lay_blank)
    add_header(
        s5, "Phase 1 Architecture",
        "Replacing CUDA extensions with PyTorch XPU SDPA and Open3D SYCL enables full inference in 17.0 GiB VRAM with zero unintended CPU fallbacks",
        5, "Source: TRELLIS.2 Phase 1 XPU port (torch==2.13.0+xpu, open3d-xpu==0.20.0, PYTORCH_DEBUG_XPU_FALLBACK=1)."
    )
    add_text(s5, 0.55, 1.38, 7.1, 0.32, "CUDA → XPU Stack Replacement", size=14, bold=True, color=NAVY)
    t5 = s5.shapes.add_table(7, 3, Inches(0.55), Inches(1.74), Inches(7.15), Inches(5.12))
    style_table(
        t5.table,
        [1.75, 1.95, 3.45],
        ["Component", "Original CUDA", "Phase 1 XPU Port"],
        [
            ["Dense/Sparse Attn", "flash_attn", "PyTorch XPU SDPA (xpu:0)"],
            ["SparseConv3d (3³)", "flex_gemm (fp16)", "Open3D SYCL sparse_conv (fp32) + HashMap*"],
            ["3D Hash / Sample", "o-voxel / flex_gemm", "Open3D SYCL HashMap + XPU trilinear*"],
            ["to_glb Postproc", "cumesh + nvdiffrast", "Open3D Mesh/Embree + PCA xatlas + SYCL*"],
            ["Preview Renderer", "nvdiffrast + nvdiffrec", "Embree 4 RaycastingScene(SYCL:0) + XPU"],
            ["Runtime Guards", "Native CUDA ops", "CPU-safe nonzero/unique/bincount; PNG GLB"],
        ],
        font_size=12,
    )

    add_text(s5, 7.92, 1.38, 4.86, 0.32, "to_glb Placement (CPU vs. XPU)", size=14, bold=True, color=NAVY)
    post_steps = [
        ("1. Fill Holes & Build BVH", "CPU", SLATE),
        ("2. Pre-Clean & QEM (32.6s)", "CPU", AMBER),
        ("3. BFS Orient & Normals", "CPU", SLATE),
        ("4. PCA + xatlas UV (33.9s)", "CPU", AMBER),
        ("5. UV Bake & BVH Closest", "CPU", SLATE),
        ("6. Sparse 3D PBR Sample", "XPU*", BLUE),
        ("7. Inpaint & PNG Export", "CPU", SLATE),
    ]
    for idx, (step_lbl, dev_lbl, badge_col) in enumerate(post_steps):
        y = 1.74 + idx * 0.67
        add_card(s5, 7.92, y, 4.86, 0.56, fill=WHITE, border=BORDER)
        add_text(s5, 8.06, y + 0.12, 3.45, 0.32, step_lbl, size=12, bold=(idx in (1, 3, 5)), color=NAVY)
        b = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.58), Inches(y + 0.09), Inches(1.08), Inches(0.38))
        b.adjustments[0] = 0.2
        b.fill.solid()
        b.fill.fore_color.rgb = badge_col
        b.line.fill.background()
        add_text(s5, 11.58, y + 0.12, 1.08, 0.30, dev_lbl, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s5, 7.92, 6.46, 4.86, 0.50, "*Cross-context SYCL transfers via host in Phase 1; Phase 2 KernelFoundry ops remove host copies.", size=11, color=MUTED)

    # SLIDE 6: QUANTITATIVE PARITY
    s6 = prs.slides.add_slide(lay_blank)
    add_header(
        s6, "Phase 1 Quality — Quantitative Parity",
        "Controlled RTX 4090 vs. Arc Pro B70 testing confirms near-identical neural outputs (0.9966 voxel IoU, 0.45% surface Chamfer error)",
        6, "Source: Controlled-noise 512 run (T.png, seed=42); 100K uniformly sampled surface points."
    )
    add_text(s6, 0.55, 1.36, 6.4, 0.30, "Stage-by-Stage Similarity (1.00 = Exact)", size=14, bold=True, color=NAVY)
    s6.shapes.add_picture(charts["parity"], Inches(0.45), Inches(1.70), width=Inches(6.45))

    add_text(s6, 7.12, 1.36, 5.6, 0.30, "3D Surface Distance Across 2×2 Ablation", size=14, bold=True, color=NAVY)
    s6.shapes.add_picture(charts["chamfer"], Inches(7.04), Inches(1.70), width=Inches(5.75))

    add_card(s6, 0.55, 5.56, 12.23, 1.40, fill=LIGHT_BG, border=TEAL)
    add_bullets(s6, 0.78, 5.70, 11.8, 1.15, [
        ("Neural parity verified:", "DINOv3 (cos=1.0000), sparse structure (cos=0.9979), and occupied voxels (3,527 CUDA vs. 3,529 XPU, IoU=0.9966)."),
        ("Sub-0.5% 3D geometry delta:", "Raw meshes match within 0.45% Chamfer; Open3D postprocessing adds only 0.31% Chamfer vs. CUDA cumesh."),
    ], size=13.5, space_after=6)

    # SLIDE 7: 2x2 VISUAL ABLATION
    s7 = prs.slides.add_slide(lay_blank)
    add_header(
        s7, "Phase 1 Quality — 2×2 Visual Ablation",
        "A 2×2 cross-backend ablation shows Open3D postprocessing matches CUDA textures (29.1 dB PSNR, 0.975 SSIM) with visually indistinguishable assets",
        7, "Source: 8-view common-renderer evaluation (front & 3/4 views shown; 300K faces, 2048² textures)."
    )
    s7.shapes.add_picture(charts["albedo"], Inches(0.55), Inches(1.40), width=Inches(8.55))

    add_card(s7, 9.30, 1.40, 3.48, 2.45, fill=LIGHT_BG)
    add_text(s7, 9.48, 1.52, 3.12, 0.32, "2×2 Ablation Design", size=14, bold=True, color=NAVY)
    add_bullets(s7, 9.48, 1.90, 3.12, 1.85, [
        ("A (CUDA+CUDA):", "4090 ref."),
        ("B (XPU+CUDA):", "Neural check."),
        ("C (CUDA+O3D):", "Postproc check."),
        ("D (XPU+O3D):", "Full XPU."),
    ], size=12.5, space_after=5)

    add_card(s7, 9.30, 4.00, 3.48, 2.75, fill=LIGHT_BG, border=TEAL)
    add_text(s7, 9.48, 4.12, 3.12, 0.32, "Key Visual Findings", size=14, bold=True, color=TEAL)
    add_bullets(s7, 9.48, 4.50, 3.12, 2.15, [
        ("A vs. B:", "Identical gears, rivets, pipes & cables across backends."),
        ("A vs. C / B vs. D:", "28.7–29.1 dB PSNR (0.975–0.978 SSIM); crisp textures."),
    ], size=12.5, space_after=8)

    # SLIDE 8: END-TO-END PERFORMANCE BASELINE (FIXED OVERFLOW)
    s8 = prs.slides.add_slide(lay_blank)
    add_header(
        s8, "Phase 1 Performance Baseline — End-to-End",
        "Phase 1 XPU runs 5.3× slower than a warm RTX 4090 (104.9s vs. 19.7s), with 85% of the gap concentrated in decode_latent and CPU to_glb",
        8, "Source: Measured 512 pipeline (12 steps, low_vram=False, excl. load; RTX 4090 steady-state warm run)."
    )
    s8.shapes.add_picture(charts["e2e"], Inches(0.50), Inches(1.40), height=Inches(3.55))
    s8.shapes.add_picture(charts["stages"], Inches(6.48), Inches(1.40), height=Inches(3.55))

    add_card(s8, 0.55, 5.14, 12.23, 1.82, fill=LIGHT_BG, border=AMBER)
    add_bullets(s8, 0.78, 5.26, 11.8, 1.60, [
        ("decode_latent (11.29s vs. 0.26s = 43.4×):", "Driven by fp32 SparseConv casts and host round-trips in SYCL HashMap neighbor builds."),
        ("to_glb (76.34s vs. 13.58s = 5.6×):", "Driven by CPU UV unwrapping, QEM decimation, and pre-cleanup (next slide)."),
        ("Diffusion sampling (16.5s vs. 5.8s = 2.8×):", "Native XPU SDPA runs in 16.97 GiB peak VRAM (matching RTX 4090's 16.84 GiB)."),
    ], size=13, space_after=6)

    # SLIDE 9: to_glb PER-STAGE TIMING BREAKDOWN
    s9 = prs.slides.add_slide(lay_blank)
    add_header(
        s9, "Phase 1 Performance Baseline — Postprocessing Deep Dive",
        "Three CPU mesh stages account for 88% of to_glb runtime (66.5s of 75.2s), while Embree BVH closest-points and SYCL sampling take under 1s each",
        9, "Source: Measured per-stage timing of _to_glb_open3d on XPU raw mesh (3.29M → 301K faces, 2048² textures)."
    )
    s9.shapes.add_picture(charts["toglb"], Inches(0.45), Inches(1.52), width=Inches(7.75))

    add_card(s9, 8.40, 1.52, 4.38, 2.85, fill=LIGHT_BG, border=AMBER)
    add_text(s9, 8.58, 1.64, 4.02, 0.32, "Top 3 Hotspots (88.4%)", size=14, bold=True, color=RGBColor(0xB4, 0x53, 0x09))
    add_bullets(s9, 8.58, 2.04, 4.02, 2.25, [
        ("UV Unwrap (33.9s / 45%):", "Parallel xatlas across 16 PCA tiles."),
        ("QEM Decimation (20.8s / 28%):", "Single-threaded Open3D QEM."),
        ("Pre-Cleanup (11.8s / 16%):", "Manifold + cluster on 3.29M faces."),
    ], size=12.5, space_after=8)

    add_card(s9, 8.40, 4.55, 4.38, 2.25, fill=LIGHT_BG, border=TEAL)
    add_text(s9, 8.58, 4.67, 4.02, 0.32, "Already Fast (< 1s Each)", size=14, bold=True, color=TEAL)
    add_bullets(s9, 8.58, 5.07, 4.02, 1.65, [
        ("Embree BVH Closest (0.87s):", "CPU TBB/SIMD BVH is not a bottleneck."),
        ("SYCL Grid Sample (0.79s):", "Combined with UV bake (0.31s) < 1.5%."),
    ], size=12.5, space_after=8)

    # SLIDE 10: PHASE 2 ROADMAP (EXTENSIBLE ANCHOR)
    s10 = prs.slides.add_slide(lay_blank)
    add_header(
        s10, "Phase 2 Roadmap",
        "Phase 2 will use KernelFoundry to build and optimize SYCL sparse kernels alongside mesh postprocessing and diffusion speedups",
        10, "Source: Phase 1 profiling hotspots. Phase 2 measured results will be appended directly after this roadmap."
    )
    # Track 1
    add_card(s10, 0.55, 1.44, 6.25, 5.50, fill=LIGHT_BG, border=BLUE)
    h1 = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.44), Inches(6.25), Inches(0.50))
    h1.fill.solid()
    h1.fill.fore_color.rgb = BLUE
    h1.line.fill.background()
    add_text(s10, 0.72, 1.54, 5.90, 0.32, "Track 1: KernelFoundry SYCL Kernels (43.4× Decode Gap)", size=14, bold=True, color=WHITE)
    add_text(s10, 0.72, 2.04, 5.90, 0.52, "Use KernelFoundry to create and optimize native SYCL kernels on the PyTorch XPU stream (eliminating fp32 casts & host round-trips):", size=12, color=SLATE)

    kernels = [
        ("1. sparse_conv (3×3×3 Submanifold)", "Native fp16/bf16 + TF32 XMX GEMM kernels (fwd & bwd)."),
        ("2. build_submanifold_neighbors_3d", "Fused SYCL neighbor-map & CSR builder on xpu:0."),
        ("3. sparse_grid_sample_3d", "Fused SYCL 3D hashmap lookup + trilinear interpolation."),
        ("4. hashmap_insert_lookup_3d (FDG)", "Fused SYCL 3D hashmap ops for dual-grid mesh extraction."),
    ]
    for idx, (kname, kdesc) in enumerate(kernels):
        y = 2.66 + idx * 1.04
        add_card(s10, 0.72, y, 5.90, 0.92, fill=WHITE, border=BORDER)
        add_text(s10, 0.88, y + 0.08, 5.58, 0.30, kname, size=13, bold=True, color=NAVY)
        add_text(s10, 0.88, y + 0.40, 5.58, 0.46, kdesc, size=12, color=SLATE)

    # Track 2
    add_card(s10, 7.05, 1.44, 5.73, 5.50, fill=LIGHT_BG, border=NAVY)
    h2 = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.05), Inches(1.44), Inches(5.73), Inches(0.50))
    h2.fill.solid()
    h2.fill.fore_color.rgb = NAVY
    h2.line.fill.background()
    add_text(s10, 7.22, 1.54, 5.40, 0.32, "Track 2: Postproc, Diffusion & 1024 Scale-Up", size=14, bold=True, color=WHITE)
    add_bullets(s10, 7.22, 2.12, 5.38, 4.65, [
        ("Accelerate top 3 to_glb stages (66.5s → <15s):", "Optimize UV chart clustering/unwrapping (33.9s), QEM decimation (20.8s), and high-poly pre-cleanup (11.8s)."),
        ("Eliminate interop host copies:", "Add zero-copy kDLOneAPI DLPack sync and sycl.synchronize()."),
        ("Optimize diffusion sampling (16.5s → <10s):", "Profile sparse/dense SDPA, evaluate torch.compile / bf16, remove small-tensor CPU syncs."),
        ("Scale to 1024_cascade:", "Complete full example.py (4096² textures) benchmark vs. RTX 4090 and port example_texturing.py."),
    ], size=13, space_after=12)

    # SLIDE 11: APPENDIX (CLEANED PER FEEDBACK)
    s11 = prs.slides.add_slide(lay_blank)
    add_header(
        s11, "Appendix — 2×2 Geometry & Topology Detail",
        "Detailed 2×2 geometry metrics isolate two Open3D mesh-polish items tracked for Phase 2",
        11, "Source: Controlled 512 2×2 ablation (T.png, decimation_target=300K, 2048² textures)."
    )
    t11 = s11.shapes.add_table(6, 5, Inches(0.55), Inches(1.40), Inches(12.23), Inches(2.55))
    style_table(
        t11.table,
        [3.35, 2.22, 2.22, 2.22, 2.22],
        ["Metric", "A: CUDA+CUDA (Ref)", "B: XPU+CUDA", "C: CUDA+Open3D", "D: XPU+Open3D"],
        [
            ["Postproc Runtime (300K, 2048²)", "13.58s (warm)", "19.77s", "72.36s", "76.34s"],
            ["Faces / Welded Vertices", "296,519 / 177,871", "295,597 / 178,606", "301,321 / 139,739", "301,278 / 141,302"],
            ["Non-Unit Normals / Degenerate", "1 / 0", "0 / 0", "0 / 0", "0 / 0"],
            ["Flipped Winding (vn · fn < 0)", "5.14%", "4.89%", "16.10%", "15.95%"],
            ["Edge Length p95 / p99 / max", "0.013 / 0.017 / 0.031", "0.014 / 0.017 / 0.030", "0.023 / 0.052 / 0.238", "0.024 / 0.058 / 0.205"],
        ],
        font_size=12,
    )

    add_text(s11, 0.55, 4.10, 5.4, 0.30, "Untextured Smooth Clay (Front & 3/4: A | B | C | D)", size=12.5, bold=True, color=NAVY)
    s11.shapes.add_picture(charts["clay"], Inches(0.55), Inches(4.42), height=Inches(2.55))

    add_card(s11, 5.85, 4.42, 6.93, 2.55, fill=LIGHT_BG)
    add_text(s11, 6.05, 4.56, 6.53, 0.34, "Two Open3D Mesh-Polish Items for Phase 2", size=14, bold=True, color=NAVY)
    add_bullets(s11, 6.05, 4.98, 6.53, 1.85, [
        ("Tighten sliver triangles on flat/cylindrical regions:", "Open3D QEM yields p99 edge 0.052 (max 0.238) vs. cumesh 0.017 (max 0.031)."),
        ("Reduce flipped winding faces:", "Bring Open3D's 16.0% flipped-winding rate down to ~5% (matching cumesh) to remove minor clay shading specks."),
    ], size=13.5, space_after=12)

    prs.save(OUT_PATH)
    print(f"Saved Intel-branded PPTX: {OUT_PATH} ({os.path.getsize(OUT_PATH)} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
