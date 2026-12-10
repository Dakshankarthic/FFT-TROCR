import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._element.get_or_add_tcPr()
    tcMar = parse_xml(f'''
        <w:tcMar {nsdecls("w")}>
            <w:top w:w="{top}" w:type="dxa"/>
            <w:bottom w:w="{bottom}" w:type="dxa"/>
            <w:left w:w="{left}" w:type="dxa"/>
            <w:right w:w="{right}" w:type="dxa"/>
        </w:tcMar>
    ''')
    tcPr.append(tcMar)

def set_cell_border(cell, **kwargs):
    """
    kwargs: top, bottom, left, right
    values: dict(val='single', sz='4', color='CCCCCC')
    """
    tcPr = cell._element.get_or_add_tcPr()
    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}/>')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge_data = kwargs.get(edge)
        if edge_data:
            b_element = parse_xml(f'<w:{edge} {nsdecls("w")} w:val="{edge_data.get("val", "single")}" w:sz="{edge_data.get("sz", "4")}" w:space="0" w:color="{edge_data.get("color", "CCCCCC")}"/>')
            tcBorders.append(b_element)
    tcPr.append(tcBorders)

def create_augmentation_document(output_path):
    doc = Document()
    
    # Page setup - 1 inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        
    # Styles
    navy = RGBColor(26, 54, 93)      # #1A365D
    slate = RGBColor(74, 85, 104)    # #4A5568
    dark = RGBColor(45, 55, 72)      # #2D3748
    blue = RGBColor(49, 130, 206)    # #3182CE

    # Title
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(4)
    run_title = title_p.add_run("DANCE-TrOCR: Data Augmentation Pipeline")
    run_title.font.name = "Calibri"
    run_title.font.size = Pt(22)
    run_title.font.bold = True
    run_title.font.color.rgb = navy

    # Subtitle
    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_before = Pt(0)
    sub_p.paragraph_format.space_after = Pt(16)
    run_sub = sub_p.add_run("Comprehensive Overview of the 10 Data Augmentation Techniques for Bilingual HTR")
    run_sub.font.name = "Calibri"
    run_sub.font.size = Pt(13)
    run_sub.font.color.rgb = slate

    # Overview Section
    h1 = doc.add_paragraph()
    h1.paragraph_format.space_before = Pt(12)
    h1.paragraph_format.space_after = Pt(6)
    run_h1 = h1.add_run("1. Executive Summary")
    run_h1.font.name = "Calibri"
    run_h1.font.size = Pt(15)
    run_h1.font.bold = True
    run_h1.font.color.rgb = navy

    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.space_after = Pt(10)
    p_intro.paragraph_format.line_spacing = 1.15
    run_p = p_intro.add_run(
        "To mitigate overfitting caused by limited bilingual handwritten annotations (HA-117 dataset) "
        "and improve the generalization of the Vision Transformer (ViT) encoder under real-world conditions, "
        "DANCE-TrOCR implements a heavy, multi-stage physical and photometric data augmentation pipeline. "
        "During training, each cropped handwritten text sample undergoes stochastic transformations simulating "
        "handwriting variability, non-rigid distortion, optical degradations, capture defects, and localized occlusions."
    )
    run_p.font.name = "Calibri"
    run_p.font.size = Pt(10.5)
    run_p.font.color.rgb = dark

    # Summary Table Section
    h2 = doc.add_paragraph()
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(6)
    run_h2 = h2.add_run("2. Summary of the 10 Augmentations")
    run_h2.font.name = "Calibri"
    run_h2.font.size = Pt(15)
    run_h2.font.bold = True
    run_h2.font.color.rgb = navy

    augmentations = [
        ("1", "Random Rotation", "θ ∈ [-15°, +15°]", "75% (p > 0.25)", "Simulates skewed scanning and tilted handwriting alignment."),
        ("2", "Perspective Transform", "max_warp = 0.04 (4-corner displacement)", "50% (p > 0.5)", "Simulates off-axis camera captures and paper warping."),
        ("3", "Elastic Distortion", "α = 12, σ = 3 (smoothed Gaussian displacement field)", "40% (p > 0.6)", "Simulates organic handwriting stroke variations and non-rigid deformations."),
        ("4", "Brightness Jitter", "Factor ∈ [0.5, 1.5]", "70% (p > 0.3)", "Simulates varying exposure and lighting conditions."),
        ("5", "Contrast Jitter", "Factor ∈ [0.5, 1.5]", "70% (p > 0.3)", "Simulates faded ink/pencil, photocopies, and background bleed-through."),
        ("6", "Sharpness Jitter", "Factor ∈ [0.3, 2.5]", "60% (p > 0.4)", "Simulates varying lens focus and resolution fidelity."),
        ("7", "Gaussian Blur", "Kernel radius ∈ [0.3, 1.5]", "40% (p > 0.6)", "Simulates out-of-focus capture and optical defocus blur."),
        ("8", "Random Noise Injection", "Additive uniform noise ∈ [-25, 25]", "40% (p > 0.6)", "Simulates sensor noise, paper grain, and compression artifacts."),
        ("9", "Random Erasing", "Patch size up to 1/6 × 1/6 (Black or White)", "30% (p > 0.7)", "Simulates ink smudges, physical tears, and occluded character parts."),
        ("10", "Color Inversion", "Full RGB Inversion (ImageOps.invert)", "5% (p > 0.95)", "Simulates negative scans and inverted document backgrounds.")
    ]

    table = doc.add_table(rows=len(augmentations) + 1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    col_widths = [Inches(0.4), Inches(1.5), Inches(1.6), Inches(1.0), Inches(2.0)]
    
    # Headers
    headers = ["#", "Augmentation Technique", "Parameters / Range", "Probability", "Simulated Degradation / Purpose"]
    hdr_row = table.rows[0]
    for idx, name in enumerate(headers):
        cell = hdr_row.cells[idx]
        cell.width = col_widths[idx]
        set_cell_background(cell, "1A365D")
        set_cell_margins(cell, top=120, bottom=120, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(name)
        run.font.name = "Calibri"
        run.font.size = Pt(9.5)
        run.font.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)

    # Body
    for r_idx, item in enumerate(augmentations):
        row = table.rows[r_idx + 1]
        bg_color = "F7FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(item):
            cell = row.cells[c_idx]
            cell.width = col_widths[c_idx]
            set_cell_background(cell, bg_color)
            set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
            set_cell_border(cell, 
                            bottom=dict(val='single', sz='4', color='E2E8F0'),
                            top=dict(val='single', sz='4', color='E2E8F0'))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in [0, 3] else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(val)
            run.font.name = "Calibri"
            run.font.size = Pt(9)
            if c_idx == 1:
                run.font.bold = True
                run.font.color.rgb = navy
            else:
                run.font.color.rgb = dark

    # Detailed Breakdown Section
    h3 = doc.add_paragraph()
    h3.paragraph_format.space_before = Pt(20)
    h3.paragraph_format.space_after = Pt(6)
    run_h3 = h3.add_run("3. Detailed Breakdown of Techniques")
    run_h3.font.name = "Calibri"
    run_h3.font.size = Pt(15)
    run_h3.font.bold = True
    run_h3.font.color.rgb = navy

    details = [
        ("3.1 Geometric Distortions", [
            ("Random Rotation (±15°)", "Simulates orientation skew caused by imperfect physical scanning or handwriting slant. Unlike standard OCR pipelines that use gentle ±5° rotations, DANCE-TrOCR uses ±15° to accommodate highly variable form fields."),
            ("Perspective Transformation", "Simulates document capture via smartphones and handheld scanners where the camera plane is not parallel to the paper. Random 4-point homography warping is applied with a maximum corner displacement of 4% of image dimensions."),
            ("Elastic Distortion (α=12, σ=3)", "Applies non-rigid local displacement fields smoothed via 2D Gaussian filters: X_dist(x, y) = X(x + dx, y + dy). This introduces authentic handwriting stroke variations such as natural hand trembling and pen angle changes.")
        ]),
        ("3.2 Photometric & Optical Jitter", [
            ("Brightness Jitter (Factor: 0.5 – 1.5)", "Multiplies luminance channels randomly to simulate shadow casting, poor scanning illumination, and overexposure."),
            ("Contrast Jitter (Factor: 0.5 – 1.5)", "Scales the dynamic tonal range to account for faint pencil strokes, carbon copies, faded ink, and heavy background bleed."),
            ("Sharpness Jitter (Factor: 0.3 – 2.5)", "Applies unsharp masking and smoothing filters to reproduce varying scanner optical transfer functions and sensor resolutions.")
        ]),
        ("3.3 Degradations, Occlusions & Inversions", [
            ("Gaussian Blur (Radius: 0.3 – 1.5)", "Simulates motion blur during document scanning and out-of-focus captures, forcing the ViT encoder to extract global character contours rather than relying on brittle high-frequency features."),
            ("Noise Injection (±25 Intensity)", "Injects additive uniform random noise to mimic document thermal noise, paper fiber grain, and lossy JPEG compression artifacts."),
            ("Random Erasing / Cutout (1/6 size)", "Superimposes random black (0) or white (255) rectangular patches over portions of the text crop. This acts as visual dropout, training the decoder's autoregressive language model to reconstruct occluded or torn characters."),
            ("Color Inversion (ImageOps.invert)", "Inverts RGB pixel channels with a 5% probability to simulate negative microfilm scans, dark-themed background forms, and inverted contrast documents.")
        ])
    ]

    for section_title, items in details:
        sh = doc.add_paragraph()
        sh.paragraph_format.space_before = Pt(10)
        sh.paragraph_format.space_after = Pt(4)
        run_sh = sh.add_run(section_title)
        run_sh.font.name = "Calibri"
        run_sh.font.size = Pt(12)
        run_sh.font.bold = True
        run_sh.font.color.rgb = blue

        for item_title, item_desc in items:
            bp = doc.add_paragraph(style='List Bullet')
            bp.paragraph_format.space_before = Pt(2)
            bp.paragraph_format.space_after = Pt(3)
            bp.paragraph_format.line_spacing = 1.15
            run_bt = bp.add_run(f"{item_title}: ")
            run_bt.font.name = "Calibri"
            run_bt.font.size = Pt(10)
            run_bt.font.bold = True
            run_bt.font.color.rgb = navy
            
            run_bd = bp.add_run(item_desc)
            run_bd.font.name = "Calibri"
            run_bd.font.size = Pt(10)
            run_bd.font.color.rgb = dark

    # Pipeline Flow Section
    h4 = doc.add_paragraph()
    h4.paragraph_format.space_before = Pt(14)
    h4.paragraph_format.space_after = Pt(6)
    run_h4 = h4.add_run("4. Execution Pipeline Flow")
    run_h4.font.name = "Calibri"
    run_h4.font.size = Pt(15)
    run_h4.font.bold = True
    run_h4.font.color.rgb = navy

    p_flow = doc.add_paragraph()
    p_flow.paragraph_format.space_after = Pt(8)
    p_flow.paragraph_format.line_spacing = 1.15
    run_flow_desc = p_flow.add_run(
        "The sequential transformation applied to each training sample follows the formalized pipeline below:"
    )
    run_flow_desc.font.name = "Calibri"
    run_flow_desc.font.size = Pt(10)
    run_flow_desc.font.color.rgb = dark

    p_box = doc.add_paragraph()
    p_box.paragraph_format.space_before = Pt(4)
    p_box.paragraph_format.space_after = Pt(14)
    p_box.paragraph_format.left_indent = Inches(0.2)
    p_box.paragraph_format.right_indent = Inches(0.2)
    run_box = p_box.add_run(
        "Original Cropped Text Image\n"
        "  ➔ [Stage 1] Geometric Transformation (Rotation ➔ Perspective ➔ Elastic Distortion)\n"
        "  ➔ [Stage 2] Photometric Jitter (Brightness ➔ Contrast ➔ Sharpness)\n"
        "  ➔ [Stage 3] Optical Degradation (Gaussian Blur ➔ Random Noise Injection)\n"
        "  ➔ [Stage 4] Occlusion & Inversion (Random Erasing ➔ Color Inversion)\n"
        "  ➔ Final Augmented Sample (Fed to ViT Encoder for Training)"
    )
    run_box.font.name = "Consolas"
    run_box.font.size = Pt(9.5)
    run_box.font.color.rgb = navy

    # Save document
    doc.save(output_path)
    print(f"Successfully generated: {output_path}")

if __name__ == "__main__":
    create_augmentation_document("d:/FFT-TROCR/DANCE_TrOCR_10_Data_Augmentations.docx")
