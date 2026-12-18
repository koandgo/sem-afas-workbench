"""Figures for the 2-page hackathon summary.

Fig S1: search paths of BO-Focus (our Bayesian search) and probe-jump v4 on one start of test volume 20 (grid plots).
Fig S2: accuracy against images used, fair rules (same numbers as paper Fig 3, redrawn for one column).

Data: outputs/summary_paths_vol20.json (recorded by the team playground wrappers, code unedited) and
outputs/summary_sharpness_vol20.npy (sharpness score of every recorded setting).
Run:  .venv\\Scripts\\python.exe -I paper\\make_summary_figs.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
C = dict(ours="#0072B2", collab="#E69F00", rl="#D55E00", random="#4d4d4d", star="#F0E442")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.linewidth": 0.6,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
COL = 3.35  # one column of the two-column layout, inches


def fig_paths(with_rl=False, out="summary_fig1_paths", paths=None, sharp=None, rl=None, outdir=None):
    run = json.load(open(paths or ROOT / "outputs" / "summary_paths_vol20.json"))[0]
    rows = [("bayes", "BO-Focus", C["ours"]), ("v4", "Probe-jump v4", C["collab"])]
    if with_rl:
        # RL agent as published (seed 0, fold 0 model: vol_20 is in its validation fold), off-grid moves refused,
        # same start; every action but STOP takes one image (outputs/summary_rl_path_vol20.json)
        r = json.load(open(rl or ROOT / "outputs" / "summary_rl_path_vol20.json"))["block_s0"]
        path = r["path"][:-1] if r["actions"][-1] == 0 else r["path"]
        run["rl"] = {"images": len(path), "steps": [[path[0], "start", True]] + [[q, "check", True] for q in path[1:]]}
        rows.append(("rl", "RL agent (seed 0)", C["rl"]))
    S = np.log(np.load(sharp or ROOT / "outputs" / "summary_sharpness_vol20.npy"))
    opt = run["label"]
    n = S.shape[0]
    fig, axes = plt.subplots(len(rows), 2, figsize=(COL, 3.35 if len(rows) == 2 else 4.6), sharex=True, sharey=True)
    planes = [(1, "stigmator X", 2), (2, "stigmator Y", 1)]   # (axis shown, label, axis projected out)
    for row, (key, name, col) in enumerate(rows):
        steps = run[key]["steps"]
        for c, (ax_i, lab, proj) in enumerate(planes):
            ax = axes[row, c]
            img = S.max(axis=proj)                               # best sharpness over the hidden knob
            img = img if ax_i == 1 else img                      # rows = focus, cols = shown stigmator
            ax.imshow(img, origin="lower", cmap="Greys_r", extent=(-.5, n - .5, -.5, n - .5), aspect="equal",
                      vmin=np.percentile(S, 5), vmax=S.max())
            pts = np.array([[s[0][ax_i], s[0][0]] for s in steps], float)
            ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=0.9, alpha=0.9, zorder=2)
            # an arrowhead at the middle of every move, pointing the way the search went
            # (moves along the hidden knob have no length in this view and get no arrow)
            for p0, p1 in zip(pts[:-1], pts[1:]):
                d = p1 - p0
                L = np.hypot(*d)
                if L < 1e-9:
                    continue
                mid, u = (p0 + p1) / 2, d / L
                ax.annotate("", xy=mid + 0.22 * u, xytext=mid - 0.22 * u, zorder=2.5,
                            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=col, lw=0.9,
                                            shrinkA=0, shrinkB=0, mutation_scale=7))
            for k, (at, kind, rec) in enumerate(steps):
                x, y = at[ax_i], at[0]
                mk = {"start": "s", "probe": "^", "jump": "D", "check": "o", "return": "o"}[kind]
                if kind == "return":
                    continue
                ax.plot(x, y, mk, ms=4.2 if kind != "check" else 3.2, mfc=col if rec else "white", mec="k" if rec else col,
                        mew=0.5 if rec else 0.9, zorder=3, clip_on=False)
            ax.plot(opt[ax_i], opt[0], "*", ms=9, mfc=C["star"], mec="k", mew=0.5, zorder=4)
            ax.set_xlim(-.5, n - .5 + (0.9 if key == "v4" and ax_i == 1 else 0)); ax.set_ylim(-.5, n - .5)
            ax.set_xticks(range(0, n, 2)); ax.set_yticks(range(0, n, 2))
            if row == len(rows) - 1:
                ax.set_xlabel(f"{lab} (step)")
            if c == 0:
                ax.set_ylabel("focus (step)")
            ax.set_title(f"{name}: {run[key]['images']} images, exact", fontsize=6.6, pad=2, color=col, fontweight="bold") if c == 0 else None
            ax.text(0.03, 0.96, "abcdef"[row * 2 + c], transform=ax.transAxes, fontsize=8, fontweight="bold", color="white", va="top")
    for ax in axes.flat:
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
    h = [Line2D([], [], marker="s", ls="", color="#777", mec="k", mew=.5, label="start"),
         Line2D([], [], marker="^", ls="", color="#777", mec="k", mew=.5, label="probe"),
         Line2D([], [], marker="D", ls="", color="#777", mec="k", mew=.5, label="jump"),
         Line2D([], [], marker="o", ls="", color="#777", mec="k", mew=.5, ms=3.5, label="check" if not with_rl else "check / RL move"),
         Line2D([], [], marker="^", ls="", mfc="white", mec="#777", label="not recorded"),
         Line2D([], [], marker="*", ls="", mfc=C["star"], mec="k", mew=.5, ms=8, label="expert optimum")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.115 if len(rows) == 2 else -0.075), columnspacing=0.8,
               handletextpad=0.2)
    fig.subplots_adjust(wspace=0.08, hspace=0.18)
    D = Path(outdir) if outdir else OUT
    fig.savefig(D / f"{out}.png"); fig.savefig(D / f"{out}.pdf"); plt.close(fig)
    print("wrote", out)


def fig_results():
    # fair rules: 30 held-out volumes, the same 1,794 non-edge starts for every row
    # (outputs/h2h/results.txt; random search and RL: outputs/h2h/fair_random_rl.txt)
    rows = [("BO-Focus", 15.0, 2.1, 89.5, 26.5, C["ours"], "o"),
            ("Probe-jump v4", 17.1, 1.1, 74.7, 33.8, C["collab"], "D"),
            ("RL agent", 18.2, 2.7, 71.7, 25.5, C["rl"], "s"),
            ("Random search", 25.0, 0, 4.7, 1.8, C["random"], "v")]
    fig, ax = plt.subplots(figsize=(COL, 1.5))
    ax.axvspan(0, 20, color=C["ours"], alpha=0.06, lw=0)
    ax.axvline(25, color="#999", lw=0.6, ls=":")
    ax.text(25.35, 30, "25-image limit", rotation=90, fontsize=5.8, color="#666", va="bottom")
    ax.text(0.6, 3, "under 20 images", fontsize=6, color=C["ours"])
    off = {"BO-Focus": (-3.2, 0, "right"), "Probe-jump v4": (0.8, 7, "left"), "RL agent": (0.9, -9, "left"),
           "Random search": (-0.8, 4, "right")}
    for lab, x, sx, y, sy, col, mk in rows:
        ax.errorbar(x, y, xerr=sx, yerr=min(sy, 100 - y), fmt=mk, ms=5, color=col, mfc=col, mec=col,
                    elinewidth=0.6, capsize=1.5, zorder=3, clip_on=False)
        dx, dy, ha = off[lab]
        ax.text(x + dx, y + dy, lab, fontsize=6.2, color=col, va="center", ha=ha,
                fontweight="bold" if lab == "BO-Focus" else None)
    ax.set_xlim(0, 27); ax.set_ylim(0, 100)
    ax.set_xlabel("Images acquired (mean ± SD over volumes)"); ax.set_ylabel("Exact success (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "summary_fig2_results.png"); fig.savefig(OUT / "summary_fig2_results.pdf"); plt.close(fig)
    print("wrote summary_fig2_results")


if __name__ == "__main__":
    fig_paths()
    fig_results()
