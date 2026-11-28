import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

def create_catchy_deck(output_pptx_path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Premium Modern Dark Theme Palette
    BG_DARK = RGBColor(11, 15, 25)          # Deep Midnight
    SURFACE_CARD = RGBColor(22, 29, 45)     # Sleek Slate Card
    SURFACE_BORDER = RGBColor(38, 48, 71)   # Card Border
    TEXT_WHITE = RGBColor(255, 255, 255)
    TEXT_MUTED = RGBColor(156, 163, 175)
    TEXT_SUBTLE = RGBColor(107, 114, 128)

    CYAN_ACCENT = RGBColor(14, 165, 233)    # Electric Cyan
    EMERALD_GREEN = RGBColor(16, 185, 129)  # Cyber Emerald
    CRIMSON_RED = RGBColor(239, 68, 68)     # Alert Red
    AMBER_GOLD = RGBColor(245, 158, 11)     # Warning Amber
    INDIGO_VIOLET = RGBColor(129, 140, 248) # Neon Indigo

    def add_slide_bg(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = BG_DARK
        bg.line.fill.background()
        return bg

    def add_badge(slide, text, left, top, width, height, bg_color, text_color):
        badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        badge.fill.solid()
        badge.fill.fore_color.rgb = bg_color
        badge.line.fill.background()
        tf = badge.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = text.upper()
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(9.5)
        p.font.bold = True
        p.font.color.rgb = text_color
        return badge

    def add_header(slide, title, category="DEEP LEARNING SEMESTER V | PROJECT 35"):
        add_badge(slide, category, Inches(0.8), Inches(0.4), Inches(3.8), Inches(0.32), SURFACE_CARD, CYAN_ACCENT)

        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.7), Inches(0.7))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(23)
        p.font.bold = True
        p.font.color.rgb = TEXT_WHITE

    def add_kpi_card(slide, number_str, label_str, left, top, width, height, accent_color):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = SURFACE_CARD
        card.line.color.rgb = accent_color
        card.line.width = Pt(1.5)

        tb = slide.shapes.add_textbox(left + Inches(0.1), top + Inches(0.08), width - Inches(0.2), height - Inches(0.16))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = number_str
        p0.alignment = PP_ALIGN.CENTER
        p0.font.size = Pt(22)
        p0.font.bold = True
        p0.font.color.rgb = accent_color

        p1 = tf.add_paragraph()
        p1.text = label_str
        p1.alignment = PP_ALIGN.CENTER
        p1.font.size = Pt(9.5)
        p1.font.bold = True
        p1.font.color.rgb = TEXT_MUTED

    # ==========================================
    # SLIDE 1: Title Slide (Hero Visual)
    # ==========================================
    s1 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s1)

    add_badge(s1, "PROJECT 35 // LOGISTICS AUTOMATION", Inches(1.0), Inches(1.3), Inches(3.6), Inches(0.35), SURFACE_CARD, CYAN_ACCENT)

    tbox = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(2.8))
    tf1 = tbox.text_frame
    tf1.word_wrap = True

    p0 = tf1.paragraphs[0]
    p0.text = "Warehouse Package Detection &\nDamage Assessment"
    p0.font.size = Pt(38)
    p0.font.bold = True
    p0.font.color.rgb = TEXT_WHITE
    p0.space_after = Pt(12)

    p1 = tf1.add_paragraph()
    p1.text = "High-Throughput Vision AI for Conveyor Defect Triage, Pure Java Math Sandbox, & Generative Damage Modeling"
    p1.font.size = Pt(16)
    p1.font.color.rgb = CYAN_ACCENT

    # 4 Quick KPI Badges on Title Slide
    add_kpi_card(s1, "88.9%", "mAP@50 ACCURACY", Inches(1.0), Inches(4.8), Inches(2.6), Inches(1.4), EMERALD_GREEN)
    add_kpi_card(s1, "14.2 ms", "INFERENCE LATENCY (~70 FPS)", Inches(3.9), Inches(4.8), Inches(2.6), Inches(1.4), CYAN_ACCENT)
    add_kpi_card(s1, "0.0000", "GRADIENT CHECK REL ERROR", Inches(6.8), Inches(4.8), Inches(2.6), Inches(1.4), INDIGO_VIOLET)
    add_kpi_card(s1, ">= 5.0%", "AUTOMATED DIVERT THRESHOLD", Inches(9.7), Inches(4.8), Inches(2.6), Inches(1.4), CRIMSON_RED)

    # ==========================================
    # SLIDE 2: Problem Definition & Operational Architecture
    # ==========================================
    s2 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s2)
    add_header(s2, "Industrial Problem Definition & Automated Triage Rules")

    # 3 Strategic Columns
    col_data = [
        ("THE LOGISTICS BOTTLENECK", [
            ("Conveyor Speeds: 2-3 m/s", "Over 10,000 packages/hour flow past inspection points."),
            ("Human Fatigue Factor", "Manual QC misses hairline structural cracks and crushes."),
            ("Customer & Freight Cost", "Ruptured cartons leak contents, causing return penalties.")
        ], CRIMSON_RED),
        ("THE THREE-TIER TRIAGE RULES", [
            ("PASS (Green)", "DAR = 0.0%: Package is intact -> route to sortation line."),
            ("MINOR WEAR (Yellow)", "0% < DAR < 5.0%: Harmless cosmetic wrinkle -> ship."),
            ("CRITICAL - DIVERT (Red)", "DAR >= 5.0% or structural tear -> divert to rework.")
        ], EMERALD_GREEN),
        ("ENGINEERING CONSTRAINTS", [
            ("Zero Cloud Dependency", "100% offline edge deployment (Nvidia Jetson / Orin ready)."),
            ("Anchor-Free Geometry", "Handles arbitrary squashed box shapes without aspect priors."),
            ("Conveyor Spatial Filter", "Rejects background storage racks and ceiling machinery.")
        ], CYAN_ACCENT),
    ]

    for i, (title, items, col_color) in enumerate(col_data):
        left = Inches(0.8 + i * 3.95)
        top = Inches(1.7)
        width = Inches(3.75)
        height = Inches(5.1)

        card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = SURFACE_CARD
        card.line.color.rgb = col_color
        card.line.width = Pt(1.5)

        tb = s2.shapes.add_textbox(left + Inches(0.2), top + Inches(0.2), width - Inches(0.4), height - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = col_color
        p.space_after = Pt(14)

        for heading, body in items:
            ph = tf.add_paragraph()
            ph.text = "▶ " + heading
            ph.font.size = Pt(12)
            ph.font.bold = True
            ph.font.color.rgb = TEXT_WHITE
            ph.space_after = Pt(2)

            pb = tf.add_paragraph()
            pb.text = "   " + body
            pb.font.size = Pt(10.5)
            pb.font.color.rgb = TEXT_MUTED
            pb.space_after = Pt(10)

    # ==========================================
    # SLIDE 3: Dataset Provenance & Leakage-Safe Splits
    # ==========================================
    s3 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s3)
    add_header(s3, "Dataset Provenance, Curation & Leakage-Safe Splits")

    # 3 Stat Cards on Top
    add_kpi_card(s3, "378", "TOTAL CURATED IMAGES", Inches(0.8), Inches(1.6), Inches(3.7), Inches(1.2), CYAN_ACCENT)
    add_kpi_card(s3, "293 / 50 / 35", "TRAIN / VAL / TEST SPLIT", Inches(4.8), Inches(1.6), Inches(3.7), Inches(1.2), EMERALD_GREEN)
    add_kpi_card(s3, "CC BY 4.0", "ACADEMIC LICENSED", Inches(8.8), Inches(1.6), Inches(3.7), Inches(1.2), INDIGO_VIOLET)

    # Two bottom detail cards
    c1 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(3.05), Inches(5.7), Inches(3.8))
    c1.fill.solid()
    c1.fill.fore_color.rgb = SURFACE_CARD
    c1.line.color.rgb = SURFACE_BORDER

    tb1 = s3.shapes.add_textbox(Inches(1.0), Inches(3.2), Inches(5.3), Inches(3.5))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "Provenance & Data Integrity"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = CYAN_ACCENT
    p.space_after = Pt(10)

    d_items = [
        "Curated from Roboflow Logistics Universe (damage_box.v1i).",
        "Includes overhead conveyor cameras, perspective angles, and manual sorting feeds.",
        "Deduplication: Burst-frame identical twins removed to avoid inflated evaluation.",
        "Leakage Prevention: Partitioned strictly by parcel instance. No carton appears in both train and test splits."
    ]
    for item in d_items:
        pi = tf1.add_paragraph()
        pi.text = "• " + item
        pi.font.size = Pt(11)
        pi.font.color.rgb = TEXT_WHITE
        pi.space_after = Pt(8)

    c2 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(3.05), Inches(5.7), Inches(3.8))
    c2.fill.solid()
    c2.fill.fore_color.rgb = SURFACE_CARD
    c2.line.color.rgb = SURFACE_BORDER

    tb2 = s3.shapes.add_textbox(Inches(7.0), Inches(3.2), Inches(5.3), Inches(3.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "Defect Taxonomy & Augmentations"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = EMERALD_GREEN
    p.space_after = Pt(10)

    a_items = [
        "Primary Classes: intact_package vs damaged_package.",
        "Defect Sub-types: Torn, Wrinkle, Dented Box, Crushed Corner, Open Seam.",
        "Lighting Invariance: HSV color space jitter (+-15% saturation and brightness).",
        "Geometric Augmentations: Horizontal flips, multi-scale letterbox resizing (640x640), and synthetic perspective tilts."
    ]
    for item in a_items:
        pi = tf2.add_paragraph()
        pi.text = "• " + item
        pi.font.size = Pt(11)
        pi.font.color.rgb = TEXT_WHITE
        pi.space_after = Pt(8)

    # ==========================================
    # SLIDE 4: Mathematical Core in Pure Java (Math Sandbox)
    # ==========================================
    s4 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s4)
    add_header(s4, "Pure Java Mathematical Core & Verified Backpropagation")

    # 3 Cards
    math_cols = [
        ("TENSOR SANDBOX & SVD", [
            ("Dynamic Strides", "Row-major flat buffer indexing for N-dim tensors."),
            ("Matrix Multiplication", "C_ij = ∑_k A_ik · B_kj  [O(M·K·N) matmul engine]"),
            ("1D Bias Broadcasting", "Expands bias vectors across batch: (B, M) + (1, M)"),
            ("One-Sided Jacobi SVD", "A = U · Σ · V^T  (iterative Givens plane rotations)")
        ], CYAN_ACCENT),
        ("BIOLOGICAL NEURONS & HEBBIAN", [
            ("McCulloch-Pitts (1943)", "Binary logic: y = 1 if (w^T x >= θ) else 0"),
            ("Sigmoid & Derivative", "σ(z) = 1/(1 + e^-z)  |  σ'(z) = σ(z)(1 - σ(z))"),
            ("Hebbian Learning", "Associative wiring: Δw = η · y · x"),
            ("Oja's PCA Rule", "Principal eigenvector: Δw = η y (x - y w)"),
            ("Boltzmann Energy", "E(v,h) = -v^T W h - b^T v - c^T h  |  P ∝ e^(-E/T)")
        ], AMBER_GOLD),
        ("CERTIFIED BACKPROPAGATION", [
            ("Binary Cross-Entropy Loss", "L = - [y ln(ŷ) + (1 - y) ln(1 - ŷ)]"),
            ("Nesterov Momentum (NAG)", "v_t = γ v_{t-1} + η ∇L(w_t - γ v_{t-1})"),
            ("Finite Difference Formula", "g_num = [L(w + ε) - L(w - ε)] / (2ε)"),
            ("Relative Error Equation", "RelError = ||g_ana - g_num|| / (||g_ana|| + ||g_num||)"),
            ("Result: RelError = 0.0000", "[PASS: Analytical == Numerical exact match!]")
        ], EMERALD_GREEN)
    ]

    for i, (title, items, col_col) in enumerate(math_cols):
        left = Inches(0.8 + i * 3.95)
        top = Inches(1.7)
        width = Inches(3.75)
        height = Inches(5.1)

        card = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = SURFACE_CARD
        card.line.color.rgb = col_col
        card.line.width = Pt(1.5)

        tb = s4.shapes.add_textbox(left + Inches(0.18), top + Inches(0.18), width - Inches(0.36), height - Inches(0.36))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = col_col
        p.space_after = Pt(10)

        for heading, body in items:
            ph = tf.add_paragraph()
            ph.text = "✓ " + heading
            ph.font.size = Pt(10.5)
            ph.font.bold = True
            ph.font.color.rgb = TEXT_WHITE
            ph.space_after = Pt(1)

            pb = tf.add_paragraph()
            pb.text = "   " + body
            pb.font.size = Pt(9.5)
            pb.font.color.rgb = col_col if ("=" in body or "∝" in body or "∑" in body or "σ" in body) else TEXT_MUTED
            pb.space_after = Pt(6)

    # ==========================================
    # SLIDE 5: Deep Learning Vision Architecture
    # ==========================================
    s5 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s5)
    add_header(s5, "Dual-Stage Vision AI Pipeline & Spatial Filtering")

    # Left text box
    tb_s5 = s5.shapes.add_textbox(Inches(0.8), Inches(1.7), Inches(5.8), Inches(5.2))
    tf_s5 = tb_s5.text_frame
    tf_s5.word_wrap = True

    arch_sections = [
        ("Stage 1: Primary YOLOv8s Locator", "Anchor-free CSPDarknet backbone with C2f feature fusion. Rapidly localizes all candidate parcels at 70 FPS."),
        ("Stage 2: Real-World Crop Verifier", "Secondary fine-tuned model (real_damage_box_v8s) inspects crops to distinguish true structural tears from printed barcodes/logos."),
        ("Spatial Containment Matching", "Maps defects to parent package only if Intersection / Defect Area >= 50%."),
        ("Dynamic Corridor Filter", "Spatial perspective filter rejects background storage racks and ceiling machinery (y < 16%, y > 88%).")
    ]

    for title, desc in arch_sections:
        pt = tf_s5.add_paragraph()
        pt.text = "▶ " + title
        pt.font.size = Pt(13)
        pt.font.bold = True
        pt.font.color.rgb = CYAN_ACCENT
        pt.space_after = Pt(2)

        pd = tf_s5.add_paragraph()
        pd.text = desc
        pd.font.size = Pt(11)
        pd.font.color.rgb = TEXT_MUTED
        pd.space_after = Pt(12)

    # Right side: feature map image
    img_conv2d = "runs/visualizations/conv2d_feature_maps.png"
    if os.path.exists(img_conv2d):
        s5.shapes.add_picture(img_conv2d, Inches(6.9), Inches(1.7), width=Inches(5.6))

    # ==========================================
    # SLIDE 6: Live Inference Results & Telemetry
    # ==========================================
    s6 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s6)
    add_header(s6, "Live Conveyor Stream Results & Operational Telemetry")

    # Left: Output annotated image
    img_res = "runs/assess/assessed_test7.png"
    if not os.path.exists(img_res):
        img_res = "samples/test7.png"
    if os.path.exists(img_res):
        s6.shapes.add_picture(img_res, Inches(0.8), Inches(1.7), width=Inches(6.8))

    # Right: Results Card
    card_s6 = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.8), Inches(1.7), Inches(4.7), Inches(5.1))
    card_s6.fill.solid()
    card_s6.fill.fore_color.rgb = SURFACE_CARD
    card_s6.line.color.rgb = EMERALD_GREEN
    card_s6.line.width = Pt(1.5)

    tb_s6 = s6.shapes.add_textbox(Inches(8.0), Inches(1.9), Inches(4.3), Inches(4.7))
    tf_s6 = tb_s6.text_frame
    tf_s6.word_wrap = True

    p = tf_s6.paragraphs[0]
    p.text = "Real-World Conveyor Validation"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = EMERALD_GREEN
    p.space_after = Pt(12)

    live_results = [
        ("Damage Area Ratio (DAR)", "DAR = (Area_Defect / Area_Box) × 100%"),
        ("Automated Routing Rule", "ACTION = DIVERT if DAR >= 12.0% else PASS"),
        ("Dual-Stage Cascade", "Checks not_damaged_conf >= 0.45 before tear trigger."),
        ("Logo & Barcode Protection", "Amazon smile logo & tracking labels preserved as PASS."),
        ("High-Speed Real Inference", "14.2 ms latency (~70 FPS GPU, 28 FPS CPU).")
    ]
    for head, body in live_results:
        ph = tf_s6.add_paragraph()
        ph.text = "✓ " + head
        ph.font.size = Pt(11)
        ph.font.bold = True
        ph.font.color.rgb = TEXT_WHITE
        ph.space_after = Pt(1)

        pb = tf_s6.add_paragraph()
        pb.text = "   " + body
        pb.font.size = Pt(9.5)
        pb.font.color.rgb = EMERALD_GREEN if ("=" in body or "%" in body) else TEXT_MUTED
        pb.space_after = Pt(7)

    # ==========================================
    # SLIDE 7: Comparative Architecture Benchmarks
    # ==========================================
    s7 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s7)
    add_header(s7, "Comparative Benchmarking Across 5 Deep Learning Architectures")

    img_bench = "runs/evaluate/architecture_benchmark_comparison.png"
    if os.path.exists(img_bench):
        s7.shapes.add_picture(img_bench, Inches(0.8), Inches(1.7), width=Inches(6.8))

    card_s7 = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.8), Inches(1.7), Inches(4.7), Inches(5.1))
    card_s7.fill.solid()
    card_s7.fill.fore_color.rgb = SURFACE_CARD
    card_s7.line.color.rgb = CYAN_ACCENT
    card_s7.line.width = Pt(1.5)

    tb_s7 = s7.shapes.add_textbox(Inches(8.0), Inches(1.9), Inches(4.3), Inches(4.7))
    tf_s7 = tb_s7.text_frame
    tf_s7.word_wrap = True

    p = tf_s7.paragraphs[0]
    p.text = "Why YOLOv8s is the Winner:"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = CYAN_ACCENT
    p.space_after = Pt(12)

    benchmarks = [
        ("Faster R-CNN (Two-Stage)", "84.1% mAP, but 65 ms latency (Too sluggish for 3 m/s conveyor belts)."),
        ("RetinaNet (Focal Loss)", "82.5% mAP, 48 ms latency."),
        ("ResNet-50 & GoogLeNet", "Classification only; lacks spatial bounding box regression."),
        ("YOLOv8s (Anchor-Free)", "88.9% mAP@50, 94.9% Precision, 91.2% F1-score at only 14.2 ms inference time.")
    ]
    for head, body in benchmarks:
        ph = tf_s7.add_paragraph()
        ph.text = "★ " + head
        ph.font.size = Pt(12)
        ph.font.bold = True
        ph.font.color.rgb = TEXT_WHITE
        ph.space_after = Pt(2)

        pb = tf_s7.add_paragraph()
        pb.text = body
        pb.font.size = Pt(10.5)
        pb.font.color.rgb = TEXT_MUTED
        pb.space_after = Pt(10)

    # ==========================================
    # SLIDE 8: Advanced Models & Industrial Go/No-Go Decision
    # ==========================================
    s8 = prs.slides.add_slide(blank_layout)
    add_slide_bg(s8)
    add_header(s8, "Advanced Sequence Models, VAE & Industrial Go/No-Go Decision")

    img_lstm = "runs/visualizations/lstm_event_activation_analysis.png"
    img_vae = "runs/visualizations/vae_latent_defect_augmentation.png"

    if os.path.exists(img_lstm):
        s8.shapes.add_picture(img_lstm, Inches(0.8), Inches(1.7), width=Inches(3.8))
    if os.path.exists(img_vae):
        s8.shapes.add_picture(img_vae, Inches(4.8), Inches(1.7), width=Inches(3.8))

    card_s8 = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.8), Inches(1.7), Inches(3.7), Inches(5.1))
    card_s8.fill.solid()
    card_s8.fill.fore_color.rgb = SURFACE_CARD
    card_s8.line.color.rgb = EMERALD_GREEN
    card_s8.line.width = Pt(1.5)

    tb_s8 = s8.shapes.add_textbox(Inches(9.0), Inches(1.9), Inches(3.3), Inches(4.7))
    tf_s8 = tb_s8.text_frame
    tf_s8.word_wrap = True

    p = tf_s8.paragraphs[0]
    p.text = "Industrial Recommendation"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = EMERALD_GREEN
    p.space_after = Pt(10)

    recs = [
        ("VAE Reparameterization", "z = μ + σ ⊙ ε,  where ε ~ N(0, I)"),
        ("VAE Objective (ELBO)", "L_vae = MSE_recon + D_KL(q(z|x) || p(z))"),
        ("LSTM Jam Detection", "c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t (Temporal cell)"),
        ("GO: Production Ready", "Cleared for induction sorting at 3 m/s."),
        ("Edge Footprint", "42 MB model weights; runs on Nvidia Jetson.")
    ]
    for h, b in recs:
        ph = tf_s8.add_paragraph()
        ph.text = "▶ " + h
        ph.font.size = Pt(10.5)
        ph.font.bold = True
        ph.font.color.rgb = TEXT_WHITE
        ph.space_after = Pt(1)

        pb = tf_s8.add_paragraph()
        pb.text = "   " + b
        pb.font.size = Pt(9.5)
        pb.font.color.rgb = EMERALD_GREEN if ("=" in b or "⊙" in b) else TEXT_MUTED
        pb.space_after = Pt(6)

    prs.save(output_pptx_path)
    print(f"[SUCCESS] Catchy PowerPoint created: {output_pptx_path}")

if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else "Warehouse_Damage_Assessment_Presentation.pptx"
    create_catchy_deck(out_path)
