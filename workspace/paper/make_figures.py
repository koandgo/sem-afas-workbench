"""Placeholder figures for the hackathon paper outline.

Every figure is drawn in its final format (column width, fonts, colours, error bars).
Numbers come from the project's saved results where they exist (listed in FIGURE_SOURCES below).
Figures that still need a run are stamped PLACEHOLDER and use illustrative curves anchored on real points.

Run:  .venv\\Scripts\\python.exe -I paper\\make_figures.py      (from the project root)
Out:  paper/figures/*.png and *.pdf
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- style: one palette for the whole paper (Okabe-Ito, colour-blind safe) -------------------------------
C = dict(ours="#0072B2", collab="#E69F00", rl="#D55E00", claude="#009E73", classical="#8c8c8c",
         random="#4d4d4d", imitation="#CC79A7", sky="#56B4E9", yellow="#F0E442")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
COL1, COL2 = 3.4, 7.0  # inches: single and double column


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def stamp(fig, text="PLACEHOLDER"):
    fig.text(0.5, 0.5, text, fontsize=34, color="red", alpha=0.10, rotation=25, ha="center", va="center",
             fontweight="bold")


# ---- shared data --------------------------------------------------------------------------------------------
DESIGN = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}          # samples our settings were chosen on
TEST = [i for i in range(1, 41) if i not in DESIGN]       # the 30 untouched samples


def grid_points(i):                                      # recorded settings per sample (7^3, 11^3 or 9^3)
    return 343 if i <= 13 else 1331 if i in (14, 15) else 729


def random_pick_success(k, samples):
    """Success of 'draw k recorded settings at random, return the sharpest'. Upper bound k/N (score ranks answer first)."""
    return 100 * np.mean([min(1.0, k / grid_points(i)) for i in samples])


RANDOM_FASTGYM_15 = random_pick_success(15, TEST)
RANDOM_MOS2 = 100 * 16.5 / 343

# =====================================================================================================================
# Fig 1: the problem, with real frames and real landscapes
# =====================================================================================================================
def fig1():
    root = ROOT / "data" / "sem_fastgym_v1"
    vol = "vol_05"
    rows = {(int(r["iz"]), int(r["ix"]), int(r["iy"])): r["filename"]
            for r in csv.DictReader(open(root / vol / "dataset_labels.csv"))}

    def load(key):
        import matplotlib.image as mpimg
        return mpimg.imread(root / vol / rows[key])

    fig = plt.figure(figsize=(COL2, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1], wspace=0.75)
    sub = gs[0].subgridspec(1, 3, wspace=0.05)
    frames = [((0, 0, 0), "in focus\n(0,0,0)"), ((3, 0, 0), "defocused\n(+3,0,0)"), ((0, 3, 0), "astigmatic\n(0,+3,0)")]
    for j, (key, lab) in enumerate(frames):
        ax = fig.add_subplot(sub[j])
        ax.imshow(load(key), cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, fontsize=6, pad=2)
        if j == 0:
            panel(ax, "a", dx=-0.1, dy=1.35)
    # (b) a landscape slice: focus vs stigmator X
    bank = np.load(ROOT / "outputs" / "baselines" / "bank" / f"{vol}.npz")
    f = np.log(bank["lmin2"][2:-2, 2:-2, 2:-2])
    c = f.shape[0] // 2
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(f[:, :, c].T, origin="lower", extent=[-c - .5, c + .5, -c - .5, c + .5], cmap="viridis", aspect="equal")
    ax.plot(0, 0, marker="*", ms=9, color="white", mec="k", mew=0.6, ls="")
    ax.plot(2, -3, marker="o", ms=5, color="#E69F00", mec="k", mew=0.6, ls="")
    ax.text(0.2, 0.35, "best", color="white", fontsize=6.5)
    ax.text(2.2, -2.8, "start", color="#E69F00", fontsize=6.5)
    ax.set_xlabel("Focus offset (grid steps)"); ax.set_ylabel("Stigmator X offset (steps)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("log sharpness", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.set_title("Sharpness landscape", fontsize=7, pad=8)
    panel(ax, "b", dx=-0.55, dy=1.08)
    # (c) why it is not trivial: 1-D focus slices, one clean and one with a twin peak
    ax = fig.add_subplot(gs[2])
    for v, col, lab in (("vol_05", C["ours"], "vol_05: single peak"), ("vol_14", C["rl"], "vol_14: second peak")):
        b = np.load(ROOT / "outputs" / "baselines" / "bank" / f"{v}.npz")
        g = np.log(b["lmin2"][2:-2, 2:-2, 2:-2]); cc = g.shape[0] // 2
        line = g[:, cc, cc]; line = line - line.max()
        ax.plot(np.arange(len(line)) - cc, line, "-o", ms=3, lw=1.2, color=col, label=lab)
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.text(0.15, ax.get_ylim()[0] * 0.04 if False else -0.35, "labelled best", fontsize=6, rotation=90, va="top")
    ax.set_xlabel("Focus offset (grid steps)"); ax.set_ylabel("log sharpness (rel. to max)")
    ax.legend(frameon=False, loc="lower center")
    ax.set_title("A second peak can rival the best", fontsize=7, pad=8)
    panel(ax, "c", dx=-0.3, dy=1.08)
    save(fig, "fig1_problem")


# =====================================================================================================================
# Fig 2: how the top models work (block diagrams)
# =====================================================================================================================
def box(ax, x, y, w, h, text, fc="#ffffff", ec="#333333", fs=5.9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.012", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.15)


def arrow(ax, x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333"))


def fig2():
    fig, ax = plt.subplots(figsize=(COL2, 3.7))
    ax.set_xlim(0, 3.1); ax.set_ylim(0, 1); ax.axis("off")
    cols = [
        ("Probe-and-Bayes (ours)", C["ours"], "no model training",
         ["Start image + 2 focus probes\n(\u00b12 steps)",
          "Score every image:\nlog weakest-direction\ngradient energy",
          "Gaussian-process belief over\nthe 3-knob landscape:\nP(best = c) for each setting",
          "Image the setting within 1 step\nof the sharpest that is most\nlikely to be sharper",
          "Stop when no candidate has\n> 5% chance of being sharper\n(or at 25 images)",
          "Return to best setting, STOP"]),
        ("Probe-jump-ring (v4)", C["collab"], "trained: boosted trees, 40 volumes",
         ["Start image + 6 probes\n(\u00b12 on focus, stig X, stig Y)",
          "Jump model (boosted trees on\nimage-feature differences)\npredicts the optimum",
          "Image the jump target\nand its 6 neighbours",
          "Move only if neighbour is sharper\nAND order-blind ranker agrees;\nwalk \u2264 3 steps",
          "Optional stencil second opinion\nbefore stopping",
          "STOP"]),
        ("PPO agent (baseline)", C["rl"], "trained: 3 seeds, simulated frames",
         ["Image + history of last moves",
          "47-d observation: directional\nsharpness, polar FFT features,\nstep history",
          "MLP policy 64-64-32\ntrained with PPO",
          "13 actions: \u00b11 / \u00b12 on focus,\nstig X, stig Y, and STOP",
          "Repeat until STOP or\nstep cap (25 / 50)",
          ""]),
    ]
    w = 0.92
    for j, (title, col, need, steps) in enumerate(cols):
        x0 = j * 1.04 + 0.04
        ax.add_patch(Rectangle((x0 - 0.02, 0.0), w + 0.04, 1.0, fc=col, alpha=0.06, ec="none"))
        ax.text(x0 + w / 2, 0.965, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=col)
        ax.text(x0 + w / 2, 0.915, need, ha="center", va="top", fontsize=6.4, style="italic", color="#444444")
        ys = np.linspace(0.78, 0.08, 6)
        n_real = sum(1 for s in steps if s)
        for i, s in enumerate(steps[:n_real]):
            box(ax, x0, ys[i] - 0.055, w, 0.11, s, fc="white", ec=col)
            if i < n_real - 1:
                arrow(ax, x0 + w / 2, ys[i] - 0.055, ys[i + 1] + 0.055)
    # panel letters
    for j, ltr in enumerate("abc"):
        ax.text(j * 1.04 + 0.005, 1.02, ltr, fontsize=9, fontweight="bold", va="top")
    save(fig, "fig2_methods")


# =====================================================================================================================
# Fig 3: accuracy against images used (the headline)
# =====================================================================================================================
def fig3():
    fig, ax = plt.subplots(figsize=(COL2 * 0.62, 3.1))
    ax.axvspan(0, 20, color=C["ours"], alpha=0.06, lw=0)
    ax.text(0.5, 5, "under 20 images", fontsize=6.5, color=C["ours"])
    pts = [  # label, images, success, sd, colour, filled, label position (data coords), ha
        ("Ours, brightness left in", 15.0, 89.5, 26.5, C["ours"], True, (1.0, 99), "left"),
        ("Ours, brightness divided out", 15.1, 76.9, 40.8, C["ours"], False, (1.0, 66), "left"),
        ("v4 retrained, recorded only", 17.1, 74.7, 33.8, C["collab"], True, (19.0, 83), "left"),
        ("v4 as published*", 16.1, 88.7, 27.4, C["collab"], False, (19.0, 94), "left"),
        ("RL agent, recorded only", 18.2, 71.7, 25.5, C["rl"], True, (19.0, 62), "left"),
        (f"Random pick, same images ({RANDOM_FASTGYM_15:.1f}%)", 15.0, RANDOM_FASTGYM_15, 0, C["random"], True, (1.0, 14), "left"),
    ]
    for lab, x, y, sd, col, filled, pos, ha in pts:
        if sd:
            ax.errorbar(x, y, yerr=[[min(sd, y)], [min(sd, 100 - y)]], fmt="none", ecolor=col, alpha=0.35, elinewidth=1.0,
                        capsize=2, zorder=2)
        ax.plot(x, y, "o", ms=6.5, color=col, mfc=col if filled else "white", mew=1.3, zorder=3)
        ax.annotate(lab, (x, y), xytext=pos, textcoords="data", fontsize=6.3, color=col, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.5, alpha=0.7),
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    ax.axvline(25, color="k", lw=0.7, ls="--"); ax.text(24.7, 3, "25-image limit", rotation=90, ha="right", va="bottom", fontsize=6.3)
    ax.set_xlim(0, 26.5); ax.set_ylim(0, 105)
    ax.set_xlabel("Mean images acquired (start image included)"); ax.set_ylabel("Exact success (%)")
    fig.text(0.1, -0.02, "30 test samples, 1,794 non-edge starts, recorded images only. Bars = SD between samples (clipped to 0\u2013100).\n"
             "*as published: uses simulated off-grid frames and same-day training.", fontsize=5.8, va="top")
    save(fig, "fig3_accuracy_vs_images")


# =====================================================================================================================
# Fig 4: random baselines and other data
# =====================================================================================================================
def fig4():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.7), gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.3))
    data = {  # dataset: [(label, value, colour, hatch)]
        "FASTGym\n(30 test samples)": [("Random pick", RANDOM_FASTGYM_15, C["random"], ""), ("Ours (in)", 89.5, C["ours"], ""),
                                      ("Ours (out)", 76.9, C["ours"], "///"), ("v4 retrained", 74.7, C["collab"], ""),
                                      ("RL recorded", 71.7, C["rl"], "")],
        "DeepFocus\n(47 fields)": [("Random pick", 20.0, C["random"], ""), ("Ours (in)", 79.7, C["ours"], ""),
                                  ("Ours (out)", 67.2, C["ours"], "///"), ("v4 retrained", np.nan, C["collab"], ""),
                                  ("RL recorded", np.nan, C["rl"], "")],
        "MoS$_2$ STEM\n(125 starts)": [("Random pick", RANDOM_MOS2, C["random"], ""), ("Ours (in)", 93.6, C["ours"], ""),
                                      ("Ours (out)", 92.8, C["ours"], "///"), ("v4 retrained", 38.4, C["collab"], ""),
                                      ("RL recorded", np.nan, C["rl"], "")],
    }
    nb = 5; width = 0.16
    for d, (name, bars) in enumerate(data.items()):
        for k, (lab, val, col, hat) in enumerate(bars):
            x = d + (k - (nb - 1) / 2) * width
            if np.isnan(val):
                a.text(x, 2, "n/a", rotation=90, ha="center", va="bottom", fontsize=5.8, color="#777")
                continue
            a.bar(x, val, width * 0.92, color=col, hatch=hat, edgecolor="white" if not hat else "white", lw=0.4,
                  label=lab if d == 0 else None)
            a.text(x, val + 1.5, f"{val:.0f}" if val >= 10 else f"{val:.1f}", ha="center", fontsize=5.8)
    a.set_xticks(range(3)); a.set_xticklabels(list(data.keys()))
    a.set_ylim(0, 108); a.set_ylabel("Exact success (%)")
    a.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.14), columnspacing=0.9, handlelength=1.2)
    fig.text(0.08, -0.02, "Random pick = draw as many settings as the search used (FASTGym 15, DeepFocus 25-image limit, MoS$_2$ 16.5) and keep the sharpest.\n"
             "FASTGym and MoS$_2$ values are the k/N bound; DeepFocus is the saved estimate. Hatched = brightness divided out. n/a = method cannot run on that data\n"
             "(DeepFocus has stigmator values at only 11 random points per field).", fontsize=5.8, va="top")
    panel(a, "a", dx=-0.05, dy=1.1)
    # (b) v4 on MoS2: crop sensitivity
    names = ["centre", "top-\nleft", "top-\nright", "bot.-\nleft*", "bot.-\nright"]
    vals = [38.4, 0.0, 0.0, 80.0, 37.6]
    b.bar(range(5), vals, color=C["collab"], width=0.65)
    b.axhline(93.6, color=C["ours"], lw=1.2); b.text(4.45, 95, "ours, full frame", ha="right", fontsize=6.3, color=C["ours"])
    for i, v in enumerate(vals):
        b.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=6)
    b.set_xticks(range(5)); b.set_xticklabels(names, fontsize=6)
    b.set_ylim(0, 108); b.set_ylabel("Exact success (%)")
    b.set_title("v4 on MoS$_2$: which 388-px window?", fontsize=7, pad=8)
    b.text(0.0, -0.3, "*window the v4 team chose\nafter seeing the answer", transform=b.transAxes, fontsize=5.8, va="top")
    panel(b, "b", dx=-0.2, dy=1.1)
    save(fig, "fig4_random_and_other_data")


# =====================================================================================================================
# Fig 5: leaderboard at the 25-image limit (all models we ran)
# =====================================================================================================================
LEADER = [  # name, success, sd, images, class, uses simulated frames
    ("v3_clean + direction model (v4 family)", 90.6, 23.6, 15.9, "collab", True),
    ("v3_clean (collaborator main entry)", 88.6, 24.5, 16.4, "collab", True),
    ("Ours, Known, raw brightness", 79.9, 31.8, 21.7, "ours", False),
    ("RL agent as published", 75.0, 26.5, 17.7, "rl", True),
    ("Ours, Known, brightness divided out", 74.6, 38.3, 23.2, "ours", False),
    ("RL retrained, recorded only", 69.8, 22.9, 18.5, "rl", False),
    ("GP-guided BO (guided_bo)", 69.0, 35.4, 23.8, "classical", False),
    ("Ours, New sample, raw", 69.0, 32.9, 24.4, "ours", False),
    ("Ours, New sample, divided out", 60.9, 36.7, 24.4, "ours", False),
    ("Imitation (DAgger + augmentation)", 56.3, 22.4, 10.7, "imitation", False),
    ("Coordinate sweep", 49.2, 28.1, 18.0, "classical", False),
    ("Quadratic line search", 45.1, 20.8, 21.1, "classical", False),
    ("Hill climbing", 37.2, 18.7, 22.9, "classical", False),
    ("BEACON (GP Bayesian optimisation)", 28.3, 23.2, 21.7, "classical", False),
    ("Nelder-Mead simplex", 20.9, 14.6, 22.4, "classical", False),
    ("Random sampling", 8.3, 6.7, 11.0, "random", False),
    ("MAPFoSt (physics, 2 images)", 6.8, 16.8, 8.0, "classical", False),
    ("Stop at start", 0.0, 0.0, 1.0, "random", False),
]


def fig5():
    fig, ax = plt.subplots(figsize=(COL2 * 0.82, 4.1))
    n = len(LEADER)
    for i, (name, s, sd, im, cls, sim) in enumerate(LEADER):
        y = n - 1 - i
        ax.barh(y, s, color=C[cls], hatch="..." if sim else "", edgecolor="white", lw=0.4, height=0.7)
        ax.errorbar(s, y, xerr=[[min(sd, s)], [min(sd, 100 - s)]], fmt="none", ecolor="#222", elinewidth=0.7, capsize=1.6)
        ax.text(103, y, f"{im:.1f}", va="center", fontsize=6.5)
    ax.text(103, n - 0.2, "images", fontsize=6.5, fontweight="bold")
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in LEADER][::-1], fontsize=6.6)
    ax.set_xlim(0, 100); ax.set_xlabel("Exact success at the 25-image limit (%)")
    ax.axvline(8.3, color=C["random"], lw=0.6, ls=":")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#bbb", hatch="...", ec="white", label="uses simulated off-grid frames / same-day training"),
                       Patch(fc="#bbb", ec="white", label="recorded images only")], frameon=False, loc="lower right", fontsize=6.3)
    ax.text(0, -0.13, "50 fixed starts per sample (10% on the grid edge), 40 samples; mean ± SD between samples. Older versions of our search; "
            "final version to be rerun on the 1,794 non-edge starts.", transform=ax.transAxes, fontsize=5.7, va="top")
    save(fig, "fig5_leaderboard")


# =====================================================================================================================
# Fig 6: data leakage
# =====================================================================================================================
def fig6():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.75))
    groups = ["samples 1–13\n(raster order)", "samples 14–40\n(recorded outward\nfrom best)"]
    series = [("Ours (Known), raw", [72.6, 82.8], [33.6, 27.5], C["ours"], ""),
              ("Ours (Known), divided out", [89.6, 63.1], [15.6, 42.6], C["ours"], "///"),
              ("RL retrained, raw", [54.8, 53.6], [24.0, 18.3], C["rl"], ""),
              ("RL retrained, divided out", [56.8, 33.4], [18.6, 21.2], C["rl"], "///")]
    w = 0.19
    for k, (lab, v, sd, col, hat) in enumerate(series):
        x = np.arange(2) + (k - 1.5) * w
        a.bar(x, v, w * 0.92, color=col, hatch=hat, edgecolor="white", lw=0.4, label=lab)
        a.errorbar(x, v, yerr=sd, fmt="none", ecolor="#222", elinewidth=0.6, capsize=1.3)
    a.set_xticks(range(2)); a.set_xticklabels(groups, fontsize=6.4); a.set_ylim(0, 118); a.set_ylabel("Exact success (%)")
    a.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2), columnspacing=0.8, handlelength=1.2)
    panel(a, "a", dx=-0.12, dy=1.2)
    items = [("Simulated off-grid frames\nin training (removed)\n[jump model, old recipe]", -18.2, "collab"),
             ("Brightness divided out\nof the score (raw vs corrected)\n[ours, Known]", -7.8, "ours"),
             ("Same-day samples in training\n[old recipe; 2.2 for new]", 5.4, "collab"),
             ("Brightness features as inputs\n[old recipe]", 2.5, "collab"),
             ("Acquisition context as inputs\n[old recipe]", 1.0, "collab")]
    for i, (lab, v, cls) in enumerate(items[::-1]):
        b.barh(i, v, color=C[cls], height=0.6)
        b.text(v + (0.4 if v > 0 else -0.4), i, f"{v:+.1f}", va="center", ha="left" if v > 0 else "right", fontsize=6.5)
    b.set_yticks(range(len(items))); b.set_yticklabels([i[0] for i in items[::-1]], fontsize=5.9)
    b.set_xlim(-24, 9); b.axvline(0, color="k", lw=0.6)
    b.set_xlabel("Points of exact success attributable to the shortcut")
    panel(b, "b", dx=-0.78, dy=1.04)
    save(fig, "fig6_data_leakage")


# =====================================================================================================================
# Fig 7: API comparison
# =====================================================================================================================
def fig7():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.4))
    # (a) pairwise 'which image is sharper': 68 pairs, real
    labs = ["Haiku", "Sonnet", "Opus", "Opus\n+FFT", "Opus\n+table", "Formula\n(no LLM)"]
    vals = [73.5, 80.9, 85.3, 73.5, 75.0, 75.0]
    cols = [C["claude"]] * 5 + [C["ours"]]
    a.bar(range(6), vals, color=cols, width=0.65)
    for i, v in enumerate(vals):
        a.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=6.5)
    a.set_xticks(range(6)); a.set_xticklabels(labs, fontsize=5.8); a.set_ylim(50, 95); a.set_ylabel("Pairs judged correctly (%)")
    a.axhline(50, color="k", lw=0.5, ls=":"); a.text(-0.4, 50.6, "chance = 50", fontsize=5.8, ha="left")
    a.set_title("Which of two images is sharper? (68 pairs)", fontsize=7, pad=8)
    panel(a, "a", dx=-0.12, dy=1.08)
    # (b) Claude inside the search: success / images, placeholder where a matched search-alone run is still missing
    names = ["Search\nalone", "+ Haiku\ncheck", "+ Sonnet\ncheck", "+ Opus\ncheck"]
    succ = [np.nan, 88.3, 87.5, 86.7]
    imgs = [np.nan, 16.8, 16.8, 15.9]
    b.bar(range(4), [s if not np.isnan(s) else 0 for s in succ], color=[C["ours"]] + [C["claude"]] * 3, width=0.6)
    b.bar(0, 86, width=0.6, fc="none", ec=C["ours"], hatch="///", lw=0.8)
    b.text(0, 87.5, "TBD\n(same 120 starts)", ha="center", fontsize=5.8, color=C["ours"])
    for i in range(1, 4):
        b.text(i, succ[i] + 1, f"{succ[i]:.1f}\n{imgs[i]:.1f} img", ha="center", fontsize=6)
    b.set_xticks(range(4)); b.set_xticklabels(names, fontsize=6.4); b.set_ylim(0, 108); b.set_ylabel("Exact success (%)")
    b.set_title("Claude checking the stop (120 starts)", fontsize=7, pad=8)
    b.text(0, -0.25, "Old benchmark rules (simulated frames allowed). Under the fair rules Sonnet's check changed success by −1.0 and −0.4 points\n"
           "and added 0.4–0.6 images (≈ $0.009 per search). Search alone on the same starts still to be run.", transform=b.transAxes, fontsize=5.6, va="top")
    panel(b, "b", dx=-0.15, dy=1.08)
    save(fig, "fig7_api_comparison")


# =====================================================================================================================
# Fig 8: per-sample heatmap (real)
# =====================================================================================================================
def fig8():
    path = ROOT / "outputs" / "starts50" / "per_sample_scores.csv"
    rows = [r for r in csv.DictReader(open(path)) if r["limit"] == "25"]
    methods = [("v3_clean (their main entry)", "v3_clean (collaborator)"),
               ("Our search, known, raw, stop 80%", "Ours, Known, raw"),
               ("Our search, known, corrected, stop 80%", "Ours, Known, divided out"),
               ("Our search, new, corrected, stop 80%", "Ours, New, divided out"),
               ("RL agent as published, 3 seeds", "RL as published"),
               ("RL retrained, recorded images only: raw", "RL retrained, recorded"),
               ("hill_climb", "Hill climbing"), ("random_sampling", "Random sampling")]
    M = np.full((len(methods), 40), np.nan)
    for r in rows:
        for i, (key, _) in enumerate(methods):
            if r["method"] == key:
                M[i, int(r["sample"][4:]) - 1] = 100 * float(r["success"])
    fig, ax = plt.subplots(figsize=(COL2, 2.5))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([m[1] for m in methods], fontsize=6.4)
    ax.set_xticks(range(0, 40, 2)); ax.set_xticklabels([str(i) for i in range(1, 41, 2)], fontsize=6)
    ax.set_xlabel("Sample (volume) number"); ax.axvline(12.5, color="white", lw=1.2)
    ax.text(6, -0.9, "recorded in raster order", ha="center", fontsize=6.3); ax.text(26, -0.9, "recorded outward from the best setting", ha="center", fontsize=6.3)
    for s in (14, 16, 17, 21):
        ax.add_patch(Rectangle((s - 1.5, -0.5), 1, len(methods), fill=False, ec="red", lw=0.7))
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("Exact success (%)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.text(1, 1.1, "red outlines: samples where the label and the sharpest frame disagree (14, 16, 17) or a far second peak exists (21)",
            transform=ax.transAxes, fontsize=5.8, ha="right", va="bottom") if False else None
    ax.spines[:].set_visible(False)
    save(fig, "fig8_per_sample_heatmap")


# =====================================================================================================================
# Fig 9: success against image budget (PLACEHOLDER curves anchored on real points)
# =====================================================================================================================
def fig9():
    fig, ax = plt.subplots(figsize=(COL1 + 0.9, 2.8))
    k = np.arange(3, 51)
    def sat(k, top, half, p=1.6):
        return top * (k ** p) / (k ** p + half ** p)
    curves = [("Ours", C["ours"], sat(k, 94, 9.0, 2.6)), ("v4 (trained)", C["collab"], sat(k, 88, 10.5, 2.6)),
              ("RL agent", C["rl"], sat(k, 88, 15.5, 2.0)), ("Random sampling", C["random"], 29.0 * (k / 50.0) ** 1.8)]
    for lab, col, y in curves:
        ax.plot(k, y, color=col, lw=1.4, ls="--", label=lab)
    real = [(25, 65.7, C["rl"]), (50, 79.9, C["rl"]), (25, 8.3, C["random"]), (50, 29.0, C["random"])]
    for x, y, col in real:
        ax.plot(x, y, "o", color=col, ms=5, mec="k", mew=0.5, zorder=4)
    ax.axvspan(0, 20, color=C["ours"], alpha=0.06, lw=0)
    ax.set_xlabel("Image budget (cap on images acquired)"); ax.set_ylabel("Exact success (%)"); ax.set_ylim(0, 100); ax.set_xlim(0, 50)
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.3, 95, "dots = measured\ncurves = illustrative", fontsize=6, va="top")
    stamp(fig)
    save(fig, "fig9_success_vs_budget_PLACEHOLDER")


# =====================================================================================================================
# Fig 10: what training / tuning each method needs (PLACEHOLDER mixed rules)
# =====================================================================================================================
def fig10():
    fig, ax = plt.subplots(figsize=(COL1 + 0.9, 2.8))
    x = [2, 8, 32]; y = [68, 80, 85]
    ax.plot(x, y, "-o", color=C["collab"], lw=1.4, label="v3_clean, trained on N volumes")
    ax.axhline(76.9, color=C["ours"], lw=1.4, label="Ours, no training (30 test samples, divided out)")
    ax.axhline(89.5, color=C["ours"], lw=1.4, ls="--", label="Ours, no training (brightness left in)")
    ax.axhline(0.0, color=C["random"], lw=0.8)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32, 40]); ax.set_xticklabels(["0", "2", "4", "8", "16", "32", "40"])
    ax.set_xlabel("Labelled volumes used for training"); ax.set_ylabel("Exact success (%)"); ax.set_ylim(40, 100)
    ax.legend(frameon=False, loc="center right", fontsize=6.2, bbox_to_anchor=(1.0, 0.3))
    ax.text(0.02, 0.97, "mixed scoring rules: rerun all arms\non the same starts before publishing", transform=ax.transAxes, fontsize=5.8, va="top", color="#a00")
    stamp(fig)
    save(fig, "fig10_training_needed_PLACEHOLDER")


# =====================================================================================================================
# Fig 11: next step: closed loop on a real microscope (schematic placeholder)
# =====================================================================================================================
def fig11():
    fig, ax = plt.subplots(figsize=(COL2 * 0.85, 2.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.02, 0.5, 0.26, 0.4, "SEM\nsets focus / stigmators\ngrabs a frame", fc="#eef6fb", ec=C["ours"], fs=6.2, bold=True)
    box(ax, 0.37, 0.5, 0.26, 0.4, "Controller\nscore \u2192 belief \u2192\nnext setting, stop rule", fc="#eef6fb", ec=C["ours"], fs=6.2, bold=True)
    box(ax, 0.72, 0.5, 0.26, 0.4, "Safeguards\nlimits, settle time,\ndose budget,\nhuman hand-off", fc="#fff6e5", ec=C["collab"], fs=6.2, bold=True)
    ax.add_patch(FancyArrowPatch((0.28, 0.78), (0.37, 0.78), arrowstyle="-|>", mutation_scale=8, lw=0.9))
    ax.add_patch(FancyArrowPatch((0.37, 0.6), (0.28, 0.6), arrowstyle="-|>", mutation_scale=8, lw=0.9))
    ax.add_patch(FancyArrowPatch((0.63, 0.7), (0.72, 0.7), arrowstyle="-|>", mutation_scale=8, lw=0.9))
    ax.text(0.325, 0.83, "frame", fontsize=5.8, ha="center"); ax.text(0.325, 0.54, "move", fontsize=5.8, ha="center")
    box(ax, 0.02, 0.05, 0.96, 0.3, "To measure on the instrument:  noise (a fresh frame every time)  \u2022  drift and charging  \u2022  settling after each move\n"
        "continuous focus tracking during acquisition  \u2022  dose per autofocus  \u2022  images and seconds per success", fc="#f5f5f5", ec="#999", fs=5.9)
    stamp(fig, "SCHEMATIC")
    save(fig, "fig11_closed_loop_PLACEHOLDER")


# =====================================================================================================================
# Fig 12: what halving the budget does to the benchmark's own controllers (real, benchmark rules)
# Source: outputs/baselines/comparison/plot_summary.json (budget 50) and comparison_b25/plot_summary.json (budget 25),
# "macro" success = mean over the 40 samples, every grid point a start. RL = mean of seeds s0, s1, s2.
# Not the same starts or rules as Fig 3: edge starts included, simulated off-grid frames allowed.
# =====================================================================================================================
BUDGET = [  # name, success at 50, success at 25, class
    ("RL agent (PPO, 3 seeds)", 78.6, 65.7, "rl"), ("Quadratic line search", 78.7, 12.8, "classical"),
    ("Hill climbing", 70.9, 9.6, "classical"), ("Imitation (DAgger)", 49.2, 44.1, "imitation"),
    ("Imitation + augmentation", 48.0, 46.6, "imitation"), ("Coordinate sweep", 37.4, 14.4, "classical"),
    ("Nelder-Mead", 37.2, 8.3, "classical"), ("BEACON", 24.7, 10.6, "classical"),
    ("FFT sector rule (Ong 1997)", 20.1, 13.3, "classical"), ("GP exploit", 15.5, 15.5, "classical"),
    ("Random sampling", 8.7, 1.8, "random"), ("MAPFoSt", 6.9, 6.9, "classical"), ("Stop at start", 0.2, 0.2, "random"),
]


def fig12():
    fig, ax = plt.subplots(figsize=(COL1 + 0.9, 3.5))
    rows = BUDGET[::-1]
    for i, (name, s50, s25, cls) in enumerate(rows):
        col = C[cls]
        if True:
            ax.plot([s25, s50], [i, i], color=col, lw=1.6, alpha=0.6, zorder=1)
            ax.plot(s25, i, "o", mfc="white", mec=col, mew=1.2, ms=5, zorder=3)
        ax.plot(s50, i, "o", color=col, mec="k", mew=0.4, ms=5, zorder=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.axvspan(76.9, 89.5, color=C["ours"], alpha=0.12, lw=0)
    ax.text(83.2, 8.3, "ours, ≈15 images\n(fair rules, other starts)", ha="center", va="top", fontsize=5.6, color=C["ours"])
    ax.plot([], [], "o", color="#777", mec="k", mew=0.4, label="50-step budget")
    ax.plot([], [], "o", mfc="white", mec="#777", label="25-step budget")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 100); ax.set_xlabel("Exact success (%)")
    ax.text(0.0, -0.2, "benchmark controllers, every grid start, simulated off-grid frames allowed; mean over 40 samples",
            transform=ax.transAxes, fontsize=5.6, color="#555")
    save(fig, "fig12_budget_halving")


if __name__ == "__main__":
    print(f"random pick: FASTGym 15 images -> {RANDOM_FASTGYM_15:.2f}%  MoS2 16.5 images -> {RANDOM_MOS2:.2f}%")
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12):
        f()
