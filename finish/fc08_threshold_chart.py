"""Chart of the stop-threshold sweep (numbers from logs/fc02.log, all 40 volumes, every start).

    python finish/fc08_threshold_chart.py      writes finish/threshold_sweep.png (seconds)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAU = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
SWEEP = {  # training set of the direction model: (exact success %, mean images)
    "trained on all volumes": ([87.2, 86.6, 85.9, 84.6, 82.7, 80.8, 78.4], [16.55, 14.12, 13.16, 12.46, 12.08, 11.76, 11.25]),
    "trained on raster volumes only": ([87.2, 86.1, 83.5, 80.8, 78.1, 76.3, 71.2], [16.78, 14.80, 13.86, 12.90, 12.30, 11.93, 11.24]),
}
COL = {"trained on all volumes": "#257de0", "trained on raster volumes only": "#f47230"}
V3 = (85.2, 17.85)
RL = 78.9
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
for ax, idx, title, ylab in ((axes[0], 0, "Exact success", "% of episodes"), (axes[1], 1, "Mean images per episode", "images")):
    for name, series in SWEEP.items():
        ax.plot(TAU, series[idx], color=COL[name], lw=2, marker="o", ms=5, mec="white", mew=1, label=name, zorder=3)
    ax.axhline(V3[idx], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(0.3, V3[idx], "v3_clean (checks all six)", ha="right", va="bottom", fontsize=9, color=MUTED)
    if idx == 0:
        ax.axhline(RL, color=MUTED, lw=1, ls=(0, (1, 2)), zorder=2)
        ax.text(0.003, RL, "best baseline (RL agent)", ha="left", va="bottom", fontsize=9, color=MUTED)
        ax.set_ylim(70, 89)
    else:
        ax.set_ylim(10, 19)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("stop threshold (0 = never stop early)")
    ax.set_ylabel(ylab)
    ax.set_xticks(TAU)
    ax.set_xticklabels(["0", "0.02", "0.05", "0.1", "0.15", "0.2", "0.3"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.02), fontsize=9)
fig.suptitle("Direction-model finish: stopping earlier saves images and costs success", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.01, "All 40 volumes, every start (25,346 episodes), 50-image budget, table replay. Thresholds seen on the scoring volumes.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
out = Path(__file__).resolve().parent / "threshold_sweep.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
