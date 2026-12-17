"""Build the 2-page hackathon project summary as a paper-style Word document (Google Docs friendly).

Layout: one-column title block and abstract box, then a two-column body with booktabs-style tables and
numbered figures. Figures come from paper/make_summary_figs.py.

usage: python -I paper/build_summary_docx.py OUT.docx      (needs python-docx)
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "SUMMARY_DRAFT.docx"

SERIF, SANS = "Times New Roman", "Arial"
NAVY, BLUE, GREY, RED = RGBColor(0x0B, 0x2F, 0x4A), RGBColor(0x0B, 0x4F, 0x7C), RGBColor(0x55, 0x55, 0x55), RGBColor(0xB0, 0, 0x20)
BODY = 9.5
MARG_LR, GAP = 0.65, 0.25
COLW = (8.5 - 2 * MARG_LR - GAP) / 2

# ------------------------------------------------------------------ content -----------------------------------------
TITLE = "Finding Focus in Fewer Than 20 Images: Fast, Fair Autofocus and Autostigmation for SEM"
AUTHORS = [("[Kohen G.]", "1"), ("[jclmb7 full name]", "1"), ("[Kyle full name]", "1")]
AFFIL = ["[Affiliation, e.g. Department of Materials Science and Engineering, North Carolina State University]"]
ABSTRACT = ("Focusing and stigmating a scanning electron microscope means tuning three coupled knobs while every test "
            "image costs dose and time. We present an untrained Bayesian search that reaches the expert's setting in "
            "about **15 images**, and compare it with a gradient-boosted probe-jump model, the benchmark's RL agent, "
            "classical controllers and random search on SEM-FASTGym, after removing two shortcuts hidden in the "
            "benchmark. The search succeeds on **89.5%** of held-out starts (**76.9%** with brightness divided out), "
            "against **71.7%** for the RL agent in 18 images and **≤2.8%** for random picks, and transfers without "
            "retraining to DeepFocus and a new MoS₂ STEM series.")
KEYWORDS = "autofocus · autostigmation · Bayesian search · SEM · data leakage · autonomous microscopy"

BODY_SECTIONS = [
    ("1  Introduction", [
        ("Motivation.", "Every SEM measurement assumes a focused beam with astigmatism cancelled: defocus blurs all "
         "edges, while astigmatism blurs along one axis and distorts sizes and shapes. Tuning is hard because the three "
         "knobs (focus, stigmator X, stigmator Y) are coupled, and sharpness is flat far from focus and can show a "
         "second peak. Each test image costs **electron dose** (charging, contamination, damage) and **time**, during "
         "which the stage **drifts**, so the number of images is the true cost. Earlier work infers focus and "
         "astigmatism from two defocused images (MAPFoSt [1]), learns corrections from image pairs (DeepFocus [2]) or "
         "uses Bayesian optimisation (BEACON [3]); commercial autofocus, however, remains a **closed black box** whose "
         "image counts and failure modes cannot be compared. Automating this step openly is a prerequisite for "
         "unattended and autonomous microscopy."),
        ("Problem and goal.", "Tune the three parameters to reach the sharpest image, the expert's setting, in the "
         "**fewest images**. SEM-FASTGym [4] provides **40 recorded volumes** (25,346 images, 388×388 px, Hitachi "
         "SU7000, 7 recording days), each a cube of settings around the expert optimum of **7³** (13 volumes), **9³** "
         "(25) or **11³** (2) points. Its simulator pads every cube with **two steps of simulated images** made by "
         "blurring the nearest edge frame. Success means stopping exactly at the expert setting; every image counts, "
         "including the start and the return to the chosen setting."),
    ]),
    ("2  Our approaches", [
        ("Bayesian search (no training).", "The search images the start and two focus probes (±2 steps) and scores "
         "each image by its weakest-direction gradient energy, a sharpness measure that also exposes astigmatism. A "
         "Bayesian belief over the 3-D landscape gives each setting's probability of being the sharpest; the next "
         "image is the most promising setting next to the best so far, and the search **stops when no setting has "
         "more than a 5% chance of being sharper** (Fig. 1a,b). Nothing is trained: only a stop threshold, a step "
         "size and a preference for nearby settings are set by hand."),
        ("Probe-jump with gradient boosting (v4).", "The controller images the start and six probes (±2 steps on "
         "each knob). A **gradient-boosted tree model**, an ensemble of small decision trees each correcting the "
         "errors of the previous ones, trained on spectral features of the probes, predicts the optimum and the "
         "controller **jumps** there; a ring of six neighbours is then imaged, and it moves only if a neighbour is "
         "sharper and a learned ranker agrees (Fig. 1c,d)."),
    ]),
]
FIG1 = ("summary_fig1_paths.png", "**Figure 1 | Example searches on held-out volume 20.** Start 3 steps from the "
        "optimum. Background: sharpness of every recorded setting (brightest over the hidden knob). (a,b) Bayesian "
        "search, 14 images; (c,d) probe-jump v4, 15 images (illustration with the model trained on all volumes); one "
        "v4 probe falls outside the recorded grid and returns no image under our rules.")
RESULTS_INTRO = ("Table 1 lists the benchmark's controllers under its released rules; Table 2 and Fig. 2 compare "
                 "our top models under **fair rules** (recorded images only, no start on a grid edge, 30 held-out "
                 "volumes, 1,794 starts).")
TABLE1 = ("**Table 1 | Benchmark controllers** (released rules, 25-image limit, 50 starts per volume; mean ± SD over 40 volumes).",
          [("Controller", "Success (%)", "Images"),
           ("RL agent (PPO, 3 seeds)", "75.0 ± 26.5", "17.7 ± 2.4"),
           ("Imitation (DAgger + aug.)", "56.3 ± 22.4", "10.7 ± 3.0"),
           ("Coordinate sweep", "49.2 ± 28.1", "18.0"),
           ("Hill climbing", "37.2 ± 18.7", "22.9 ± 1.5"),
           ("BEACON [3]", "28.3 ± 23.2", "21.7 ± 1.1"),
           ("Random sampling", "8.3 ± 6.7", "11.0"),
           ("MAPFoSt [1]", "6.8 ± 16.8", "8.0 ± 1.9")])
TABLE2 = ("**Table 2 | Our top models under fair rules** (30 held-out volumes, 1,794 starts; mean ± SD over volumes).",
          [("Model", "Success (%)", "Images"),
           ("**Bayesian search**, brightness in", "**89.5 ± 26.5**", "**15.0 ± 2.1**"),
           ("**Bayesian search**, brightness out", "76.9 ± 40.8", "15.1 ± 2.6"),
           ("Probe-jump v4, recorded images", "74.7 ± 33.8", "17.1 ± 1.1"),
           ("RL agent, recorded images", "71.7 ± 25.5", "18.2 ± 2.7"),
           ("Random pick of 15 settings", "≤ 2.8", "15")])
RESULTS = [
    ("Beating the benchmark.", "The Bayesian search **beats the RL agent** while using about **three fewer "
     "images**: by 17 points with brightness left in (paired bootstrap, significant) and by 3 points with brightness "
     "divided out (within the noise). Against v4 it leads by 15 points with brightness in and ties with brightness "
     "out, using **two fewer images** in both cases (significant). Both models are **far above random**, while the "
     "classical controllers spend nearly all 25 images and still stop on the right setting less than half the time."),
    ("Other data, minor adjustments.", "On **DeepFocus** [2] (47 fields, a different SEM) the search reached focus in "
     "**79.7%** of starts in 12 images against about 20% for random; with step and stop set on its 40 training fields "
     "it scored **97–100%** on the 7 test fields. We also acquired a new **STEM** test set, 343 HAADF images of "
     "**MoS₂** on a 7³ focus–stigmator grid: with settings fixed before the data arrived, the search scored "
     "**93.6%** in 16.5 images, against 38% for v4 trained on FASTGym."),
]
FIG2 = ("summary_fig2_results.png", "**Figure 2 | Accuracy against images under fair rules.** Mean ± SD over 30 "
        "held-out volumes; open marker: brightness divided out. Random: best case for a random pick of 15 settings.")
DISCUSSION = [
    ("Simulated padding.", "The blurred copies around each cube are easy to recognise (a trained model detects them "
     "perfectly) and reveal where the edge is and which way the optimum lies. Retraining the jump model without them "
     "cost it **18 points**; v4 scores about 88% with them and **74.7%** on recorded images only. We therefore used "
     "recorded images only and removed starts on the grid edge."),
    ("Recording order.", "Volumes 1–13 were recorded in **raster order**, line by line through the cube; volumes "
     "14–40 were recorded **radially**, starting at the in-focus setting and moving outward. Because brightness drifts "
     "during recording, the radial volumes carry a brightness imprint that points to the centre. Dividing the "
     "sharpness score by the **mean brightness squared** removed it and lowered our success from 89.5% to **76.9%**, "
     "mostly on volumes 14–40 (82.8% → 63.1% in an earlier run), while raster volumes improved (72.6% → 89.6%): part "
     "of the benchmark's accuracy came from the imprint. Future datasets should record the grid in **random order** "
     "with a repeated reference image."),
]
FUTURE = ("Run the controller on a **live SEM** to measure noise, drift, seconds and dose per success; extend it from "
          "one-shot autofocus to **continuous tracking** during long acquisitions, warm-starting from the last answer; "
          "test a training-free **depth-from-defocus** estimator that is immune to brightness drift; and re-score all "
          "methods on a randomised-order recording.")
CONCLUSION = ("An untrained Bayesian search finds the expert focus and stigmation in about **15 images**, beats the "
              "RL agent and random search, and matches a trained gradient-boosting model with fewer images. Our best "
              "model was applied to **three datasets** (SEM-FASTGym, DeepFocus and a new MoS₂ STEM series) without "
              "retraining; removing the benchmark's hidden shortcuts was essential to measure this fairly.")
BACKMATTER = [
    ("Code availability.", "[GitHub link at a fixed commit], with a README and run commands."),
    ("Acknowledgements.", "We thank [Kevin full name] for acquiring the STEM images and [Matt full name] for sample "
     "preparation. Built during the hackathon with team code (v4, depth from defocus); Claude assisted with coding."),
]
REFS = ["Binding, J., Mikula, S. & Denk, W. Low-dosage maximum-a-posteriori focusing and stigmation. "
        "*Microsc. Microanal.* (2013). doi:10.1017/S1431927612013852",
        "Schubert, P. J., Saxena, R. & Kornfeld, J. DeepFocus: fast focus and astigmatism correction for electron "
        "microscopy. *Nat. Commun.* (2024). doi:10.1038/s41467-024-45042-3",
        "Pattison, A. J. et al. BEACON: automated aberration correction for STEM using Bayesian optimization. "
        "*npj Comput. Mater.* **11**, 274 (2025). doi:10.1038/s41524-025-01766-4",
        "Zhang, Howe & Hattrick-Simpers. SEM-FASTGym Dataset v1.0 (2026). doi:10.5281/zenodo.25042491"]

# ------------------------------------------------------------------ helpers -----------------------------------------
TOKEN = re.compile(r"(\*\*.+?\*\*|(?<![\w*])\*(?!\s)[^*]+?(?<!\s)\*(?![\w*])|\[[^\]]*(?:name|link|Affiliation|Kohen)[^\]]*\])")


def runs(par, text, size=BODY, font=SERIF, color=None, bold=False, italic=False):
    for piece in TOKEN.split(text):
        if not piece:
            continue
        b, i, c = bold, italic, color
        if piece.startswith("**") and piece.endswith("**"):
            piece, b = piece[2:-2], True
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            piece, i = piece[1:-1], True
        elif piece.startswith("[") and piece.endswith("]"):
            c = RED
        r = par.add_run(piece)
        r.bold, r.italic = b or None, i or None
        r.font.size, r.font.name = Pt(size), font
        r._element.rPr.rFonts.set(qn("w:hAnsi"), font); r._element.rPr.rFonts.set(qn("w:cs"), font)
        if c is not None:
            r.font.color.rgb = c
    return par


def para(doc, text="", size=BODY, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=3, font=SERIF, lead=None, **kw):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), 1.0
    if lead:
        runs(p, lead + " ", size=size, font=font, bold=True, italic=True)
    if text:
        runs(p, text, size=size, font=font, **kw)
    return p


def heading(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(7), Pt(2.5), True
    num, _, title = text.partition("  ")
    r = p.add_run(num + "   "); r.bold = True; r.font.size = Pt(10); r.font.name = SANS; r.font.color.rgb = BLUE
    r = p.add_run(title.upper()); r.bold = True; r.font.size = Pt(9); r.font.name = SANS; r.font.color.rgb = NAVY
    r.font._element.rPr.append(_spacing(10))
    _border(p, "bottom", "B8C4CE", 4, 1)
    return p


def _spacing(v):
    el = OxmlElement("w:spacing"); el.set(qn("w:val"), str(v)); return el


def _border(p, side, color, sz, space):
    ppr = p._element.get_or_add_pPr()
    bdr = ppr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = OxmlElement("w:pBdr"); ppr.append(bdr)
    el = OxmlElement(f"w:{side}")
    for k, v in (("w:val", "single"), ("w:sz", str(sz)), ("w:space", str(space)), ("w:color", color)):
        el.set(qn(k), v)
    bdr.append(el)


def cell_borders(cell, **sides):
    tcpr = cell._element.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        if side in sides:
            sz, color = sides[side]
            el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:color"), color)
        else:
            el.set(qn("w:val"), "nil")
        b.append(el)
    tcpr.append(b)


def shade(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcpr.append(s)


def cell_margins(table, top=40, bottom=40, left=60, right=60):
    tblpr = table._element.tblPr
    m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{k}"); el.set(qn("w:w"), str(v)); el.set(qn("w:type"), "dxa"); m.append(el)
    tblpr.append(m)


def booktabs(doc, caption, rows, widths):
    para(doc, caption, size=8, align=WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2, font=SANS).paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    cell_margins(t, top=15, bottom=15, left=40, right=40)
    for ri, row in enumerate(rows):
        for ci, txt in enumerate(row):
            c = t.cell(ri, ci); c.width = Inches(widths[ci])
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.keep_with_next = ri < len(rows) - 1
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            runs(p, txt, size=8, font=SANS, bold=(ri == 0))
            sides = {}
            if ri == 0:
                sides = {"top": (12, "1A1A1A"), "bottom": (6, "1A1A1A")}
                shade(c, "EEF3F8")
            if ri == len(rows) - 1:
                sides["bottom"] = (12, "1A1A1A")
            cell_borders(c, **sides)
    for ci, col in enumerate(t.columns):
        col.width = Inches(widths[ci])
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(0); sp.paragraph_format.line_spacing = Pt(5)


def figure(doc, name, caption, width):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before, p.paragraph_format.space_after, p.paragraph_format.keep_with_next = Pt(4), Pt(1), True
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    para(doc, caption, size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=5, font=SANS)


def columns(section, n, gap=GAP):
    sp = section._sectPr
    cols = sp.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sp.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(int(gap * 1440)))


# ------------------------------------------------------------------ document ----------------------------------------
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = SERIF, Pt(BODY)
st.element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(MARG_LR)
sec.top_margin, sec.bottom_margin = Inches(0.55), Inches(0.6)
sec.header_distance, sec.footer_distance = Inches(0.3), Inches(0.3)

# running header and footer
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, text in (("begin", None), ("instr", "PAGE"), ("end", None)):
    run = fp.add_run(); run.font.size = Pt(8); run.font.name = SANS
    if kind == "instr":
        el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
    else:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
    run._element.append(el)

# title block
p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=5)
BLACK = RGBColor(0, 0, 0)
r = p.add_run(TITLE); r.bold = True; r.font.size = Pt(15.5); r.font.name = SANS; r.font.color.rgb = BLACK
p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
for k, (name, sup) in enumerate(AUTHORS):
    n = p.add_run(name); n.font.size = Pt(10); n.font.name = SERIF; n.font.color.rgb = BLACK
    s = p.add_run(sup); s.font.superscript = True; s.font.size = Pt(10); s.font.color.rgb = BLACK
    if k < len(AUTHORS) - 1:
        runs(p, ", ", size=10, color=BLACK)
for k, a in enumerate(AFFIL, 1):
    p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    s = p.add_run(str(k)); s.font.superscript = True; s.font.size = Pt(8)
    runs(p, a, size=8, italic=True)

# abstract box
t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
cell_margins(t, top=70, bottom=70, left=140, right=140)
c = t.cell(0, 0); c.width = Inches(8.5 - 2 * MARG_LR); shade(c, "F1F5F9")
cell_borders(c, left=(24, "0B4F7C"))
p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after = Pt(3)
runs(p, "Abstract  ", size=9, font=SANS, bold=True, color=NAVY); runs(p, ABSTRACT, size=9)
p = c.add_paragraph(); p.paragraph_format.space_after = Pt(0)
runs(p, "Keywords  ", size=8, font=SANS, bold=True, color=NAVY); runs(p, KEYWORDS, size=8, font=SANS, color=GREY)
para(doc, "", after=0).paragraph_format.line_spacing = Pt(4)

# two-column body
body = doc.add_section(WD_SECTION.CONTINUOUS)
columns(body, 2)
for head, paras in BODY_SECTIONS:
    heading(doc, head)
    for lead, text in paras:
        para(doc, text, lead=lead)
figure(doc, FIG1[0], FIG1[1], COLW)
heading(doc, "3  Results")
para(doc, RESULTS_INTRO)
para(doc, RESULTS[0][1], lead=RESULTS[0][0])
booktabs(doc, TABLE1[0], TABLE1[1], [1.65, 0.95, 0.85])
booktabs(doc, TABLE2[0], TABLE2[1], [1.75, 0.9, 0.8])
for lead, text in RESULTS[1:]:
    para(doc, text, lead=lead)
figure(doc, FIG2[0], FIG2[1], COLW)
heading(doc, "4  Discussion: dataset issues")
for lead, text in DISCUSSION:
    para(doc, text, lead=lead)
heading(doc, "5  Future efforts")
para(doc, FUTURE)
heading(doc, "6  Conclusion")
para(doc, CONCLUSION)
for lead, text in BACKMATTER:
    para(doc, text, size=8, lead=lead, font=SERIF, before=2, after=2)
heading(doc, "R  References")
for k, ref in enumerate(REFS, 1):
    p = para(doc, "", size=7.5, align=WD_ALIGN_PARAGRAPH.LEFT, after=1.5)
    p.paragraph_format.left_indent = Inches(0.18); p.paragraph_format.first_line_indent = Inches(-0.18)
    runs(p, f"[{k}]  ", size=7.5, bold=True); runs(p, ref, size=7.5)

doc.core_properties.title = TITLE
doc.core_properties.subject = "ML for Microscopy Hackathon 3, Challenge 3.25: project summary"
doc.save(OUT)
print("saved", OUT)
