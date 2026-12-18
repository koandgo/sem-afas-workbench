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
TITLE = "Hocus-Focus: Fast and Fair Autofocus and Autostigmation for SEM"
AUTHORS = [("[Kohen G.]", "1"), ("[jclmb7 full name]", "1"), ("[Kyle full name]", "1")]
AFFIL = ["[Affiliation, e.g. Department of Materials Science and Engineering, North Carolina State University]"]
ABSTRACT = ("Focusing and stigmating a scanning electron microscope means tuning three coupled knobs while every test "
            "image costs dose and time. We present **Hocus-Focus**, an untrained Bayesian optimisation search that reaches "
            "the expert's setting in about **15 images**, and compare it on SEM-FASTGym with the benchmark's RL agent, "
            "classical controllers and random search, every method on the "
            "same starts. Under the benchmark's own rules Hocus-Focus succeeds on **92.7%** of starts in 14 images, against "
            "**75.0%** for the RL agent in 18. After removing two shortcuts hidden in the benchmark it still succeeds on "
            "**89.5%** of test starts, against **71.7%** for the RL agent and **4.7%** for random search using all "
            "25 images, and it transfers without retraining to DeepFocus and a new MoS₂ STEM series.")
KEYWORDS = "autofocus · autostigmation · Bayesian optimisation · SEM · data leakage · autonomous microscopy"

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
        ("Hocus-Focus (no training).", "Hocus-Focus images the start and two focus probes (±2 steps) and scores each image "
         "by its weakest-direction gradient energy, a sharpness measure that also exposes astigmatism. A Bayesian "
         "belief over the 3-D landscape gives each setting's probability of being the sharpest; the next image is the "
         "most promising setting next to the best so far, and the search **stops when no setting has more than a 5% "
         "chance of being sharper** (Fig. 1). Nothing is trained: a stop threshold and a step size, tuned once on "
         "DeepFocus training images, and a preference for nearby settings are set by hand. Tuning them on the data being "
         "tested changes little: on SEM-FASTGym itself +0.5 points in Table 1 (+0.8 images), and on DeepFocus none. A related method, BEACON [3], also uses Bayesian "
         "optimisation, to correct STEM aberrations: it maximises the normalised image variance within user-set bounds, "
         "starting from random settings and running for a fixed number of images (it converged on defocus and "
         "two-fold astigmatism after 20–57). Hocus-Focus differs mainly in starting from fixed probes, moving only next "
         "to its best image, and deciding for itself when to stop."),
    ]),
]
FIG1 = ("summary_fig1_paths.png", "**Figure 1 | One start on volume 28, same start for both methods.** Volume 28 "
        "is a test sample: not used to tune Hocus-Focus, and held out from the RL model shown. Background: sharpness of "
        "each recorded setting (best over the hidden knob), fair rules. (a,b) Hocus-Focus ends on the expert's setting in "
        "13 images; its upper probe is off the recorded grid and returns no image. (c,d) The RL agent uses all 25 "
        "images without stopping.")
RESULTS_INTRO = ("Every row of each table uses **the same starts**. Table 1 uses the benchmark's **own released rules** "
                 "(simulated border frames, edge starts, 25-image limit, 50 starts per volume); Fig. 2 and Table 2 use "
                 "**fair rules** (recorded images only, no edge starts, 30 test volumes).")
TABLE1 = ("**Table 1 | Same rules and starts as the benchmark** (released rules, 25-image limit, 2,000 starts; mean ± SD over "
          "40 volumes). ±1 step: within one step on every knob; —: not saved.",
          [("Controller", "Exact (%)", "±1 step (%)", "Images"),
           ("**Hocus-Focus (ours)**", "**92.7 ± 22.1**", "**95.5 ± 16.0**", "**14.0 ± 1.4**"),
           ("RL agent (PPO, 3 seeds)", "75.0 ± 26.5", "80.9 ± 19.6", "17.7 ± 2.4"),
           ("Imitation (DAgger + aug.)", "56.3 ± 22.4", "—", "10.7 ± 3.0"),
           ("Coordinate sweep", "49.2 ± 28.1", "74.2 ± 24.3", "18.0"),
           ("Hill climbing", "37.2 ± 18.7", "43.1 ± 16.4", "22.9 ± 1.5"),
           ("BEACON [3]", "28.3 ± 23.2", "53.8 ± 34.8", "21.7 ± 1.1"),
           ("Random sampling", "8.3 ± 6.7", "62.9 ± 17.0", "≥ 25"),
           ("MAPFoSt [1]", "6.8 ± 16.8", "66.9 ± 23.7", "8.0 ± 1.9")])
TABLE2 = ("**Table 2 | Fair rules** (30 test volumes, the same 1,794 non-edge starts for every row; mean ± SD over volumes). "
          "Off-grid requests return no image for every method.",
          [("Model", "Exact (%)", "±1 step (%)", "Images"),
           ("**Hocus-Focus (ours)**", "**89.5 ± 26.5**", "**93.2 ± 20.2**", "**15.0 ± 2.1**"),
           ("RL agent", "71.7 ± 25.5", "78.5 ± 19.9", "18.2 ± 2.7"),
           ("Random search", "4.7 ± 1.8", "61.9 ± 13.5", "≥ 25")])
TABLE3 = ("**Table 2 | Other microscopes, no retraining** (fair rules, 25 images). MoS₂ is one series: images ± SD over "
          "runs; RL uses its SEM-FASTGym models. DeepFocus has no grid: an RL move gets the nearest recorded image within "
          "half a step, else it is refused.",
          [("Model", "Exact (%)", "±1 step (%)", "Images"),
           ("*MoS₂ STEM (125 starts)*", "", "", ""),
           ("**Hocus-Focus (ours)**", "**93.6**", "**100.0**", "**16.5 ± 4.3**"),
           ("RL agent", "6.4", "24.8", "24.0 ± 2.3"),
           ("Random search", "7.7", "86.9", "≥ 25"),
           ("*DeepFocus (530 starts)*", "", "", ""),
           ("**Hocus-Focus (ours)**", "**89.4 ± 18.1**", "—", "**14.9 ± 1.5**"),
           ("RL agent", "1.3 ± 4.9", "—", "24.1 ± 1.0")])
RESULTS = [
    ("Beating the benchmark.", "On the benchmark's own rules, Hocus-Focus **beats the RL agent** by 17.7 points "
     "(paired bootstrap, significant; better on 38 of 40 volumes) with **3.7 fewer images**, and BEACON by 64 points. "
     "Under **fair rules** (Fig. 2; 1,794 starts on the 30 test volumes) Hocus-Focus barely changes: **89.5%** exact "
     "(−3.2 points from Table 1), 93.2% within one step (−2.3) in 15.0 images (+1.0). The RL agent falls by as much, to "
     "71.7% exact (−3.3) and 78.5% within one step (−2.4) in 18.2 images (+0.5), and random search to 4.7% (−3.6), so "
     "Hocus-Focus still leads the RL agent by 17.8 points with **3.3 fewer images** (significant). The classical controllers spend nearly all 25 "
     "images yet stop on the right setting less than half the time."),
    ("Other microscopes.", "Table 2 runs the methods, untouched, on two more datasets. **DeepFocus** [2] (another SEM): "
     "47 fields of 111–121 images (up to 2048×1536 px), the focused setting plus 10 random stigmator settings, each with "
     "a defocus sweep. With stop and step tuned on the 40 SEM-FASTGym samples, not on DeepFocus, Hocus-Focus reached focus "
     "in **89.4%** of starts in 15 images; tuned on DeepFocus itself it gets 88.9% in 14, so tuning to the instrument "
     "would bring minor gains at most. The RL agent, though its moves can reach "
     "focus from 41% of starts, succeeded on 1.3%. Our new **STEM** set: 343 HAADF images of **MoS₂** (512×512 px) on a 7³ grid "
     "spanning ±250 nm. Hocus-Focus scored **93.6%**, always within one step, while the RL agent falls to 6.4%."),
]
FIG2 = ("summary_fig2_results.png", "**Figure 2 | Accuracy against images under fair rules.** Mean ± SD over 30 "
        "test volumes, same starts for every method.")
DISCUSSION = [
    ("Simulated padding.", "The blurred copies around each cube are easy to recognise (a trained model detects them "
     "perfectly) and reveal which way the optimum lies. Our fair rules use recorded images only, no edge starts."),
    ("Recording order.", "Volumes 14–40 were recorded **radially**, outward from focus, so brightness "
     "drift leaves an imprint pointing to the centre (volumes 1–13, in **raster order**, have none). Dividing the score "
     "by the **mean brightness squared** removes it and lowers accuracy on the radial volumes for ours and the RL "
     "agent alike. Future datasets should record in **random order**."),
    ("Near-ties.", "On 8 of 40 volumes a neighbour is within 5% of the expert's sharpness; on volume 35 one is "
     "sharper, and Hocus-Focus stops there every time (0% exact, 100% ±1); hence the ±1-step column."),
]
FUTURE = ("Run the controller on a **live SEM** to measure time and dose per success; extend it from "
          "one-shot autofocus to **continuous tracking** during long acquisitions; "
          "test a training-free **depth-from-defocus** estimator; and, as Hocus-Focus needs no training, tune it to a sample "
          "with that sample's earlier **sharpness maps** as prior.")
CONCLUSION = ("Hocus-Focus, an untrained Bayesian optimisation search, finds the expert focus and stigmation in about "
              "**15 images**. On the same starts it beats the RL agent, BEACON, classical controllers and random search, and "
              "carries to **three datasets** without retraining. "
              "Removing the benchmark's hidden shortcuts was essential to measure this fairly.")

BACKMATTER = [
    ("Code availability.", "[GitHub link at a fixed commit], with a README, run commands and a launchable site to "
     "explore the other models we built and watch each method's search play out."),
    ("Acknowledgements.", "We thank Kevin Roccapriore (Atom Q) for the STEM images and Matt Boebinger (Oak Ridge "
     "National Laboratory) for the samples. Built with team code (depth from defocus); Claude assisted with coding."),
]
REFS = ["Binding, J., Mikula, S. & Denk, W. Low-dosage maximum-a-posteriori focusing and stigmation. "
        "*Microsc. Microanal.* (2013). doi:10.1017/S1431927612013852",
        "Schubert, P. J., Saxena, R. & Kornfeld, J. DeepFocus: fast focus and astigmatism correction for electron "
        "microscopy. *Nat. Commun.* (2024). doi:10.1038/s41467-024-45042-3",
        "Pattison, A. J. et al. BEACON – automated aberration correction for scanning transmission electron "
        "microscopy using Bayesian optimization. *npj Comput. Mater.* **11**, 274 (2025). doi:10.1038/s41524-025-01766-4",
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
    for r in p.runs: r.font.color.rgb = BLACK                      # affiliation in black, placeholder or not

# abstract box
t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
cell_margins(t, top=70, bottom=70, left=140, right=140)
c = t.cell(0, 0); c.width = Inches(8.5 - 2 * MARG_LR); shade(c, "F1F5F9")
cell_borders(c, left=(24, "0B4F7C"))
p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.space_after = Pt(3)
runs(p, "Abstract  ", size=9, font=SANS, bold=True, color=NAVY); runs(p, ABSTRACT, size=9)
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
booktabs(doc, TABLE1[0], TABLE1[1], [1.3, 0.75, 0.75, 0.65])
for lead, text in RESULTS[1:]:
    para(doc, text, lead=lead)
booktabs(doc, TABLE3[0], TABLE3[1], [1.3, 0.75, 0.75, 0.65])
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


def rotate_backups(out: Path):
    """Keep two backups of the working draft in paper/drafts/: backup1 = the previous version, backup2 = the one before.
    Rotates only when this build's inputs (this script and the figures) differ from the last build, so rebuilding the
    same draft never pushes a real backup out. The .pdf next to the .docx (exported after each build) rotates with it."""
    import hashlib
    import shutil
    drafts = out.parent / "drafts"
    drafts.mkdir(exist_ok=True)
    h = hashlib.sha256(Path(__file__).read_bytes())
    for f in sorted(FIG.glob("summary_fig*.png")):
        h.update(f.read_bytes())
    stamp, now = drafts / ".last_build", h.hexdigest()
    if stamp.is_file() and stamp.read_text().strip() == now:
        print("inputs unchanged since the last build: backups left as they are")
        return
    for ext in (".docx", ".pdf"):
        b1, b2 = drafts / f"{out.stem}_backup1{ext}", drafts / f"{out.stem}_backup2{ext}"
        cur = out.with_suffix(ext)
        if b1.is_file():
            shutil.copy2(b1, b2)
        if cur.is_file():
            shutil.copy2(cur, b1)
    stamp.write_text(now)
    print("backups rotated: previous draft -> drafts/backup1, older -> drafts/backup2")


# rotate_backups(OUT)   # off: the user keeps one docx and edits it directly in Word (2026-12-17)
doc.save(OUT)
print("saved", OUT)
