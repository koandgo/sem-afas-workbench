"""Score DeepFocus probe results: does each single-image sharpness measure find the focused setting?

Reads outputs/deepfocus_probe/scores.npz (from local/deepfocus_probe.py). All comparisons are within one series
(one field of view), because the specimen differs between series. Per measure and series:

  top1   : the best-scoring image of the series is one of the two focused recordings
  rank   : mean rank (1 = best) of the two focused recordings among all images of the series
  rho    : Spearman correlation of the score with minus the offset distance
           d = sqrt((dz/20000)^2 + (dx/5000)^2 + (dy/5000)^2)   (each axis scaled by its sampled half range)
  sweep0 : on defocus sweeps (same stigmators, defocus changed by pert) whose best focus lies inside the sweep,
           the highest-scoring frame is the sampled frame nearest the true best focus
  sweep1 : same, within one sampled frame of it
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
Z = np.load(REPO / "outputs" / "deepfocus_probe" / "scores.npz")
series = Z["series"]
dz, dx, dy, base_dz, pert, kind = (Z[k] for k in ("dz", "dx", "dy", "base_dz", "pert", "kind"))
dist = np.sqrt((dz / 20000) ** 2 + (dx / 5000) ** 2 + (dy / 5000) ** 2)
SOURCES = ["defocus_series", "defocus_series_v2", "neural_tissue", "tin_on_carbon"]
src_of = np.array([s.split("/")[0] for s in series])


def metrics(view: str, name: str):
    x = Z[f"{view}/{name}"]
    out = defaultdict(lambda: defaultdict(list))
    for s in np.unique(series):
        m = series == s
        v, k, d = x[m], kind[m], dist[m]
        order = (-v).argsort().argsort() + 1
        foc = k != "img"
        o = out[s.split("/")[0]]
        o["top1"].append(float(foc[np.argmax(v)]))
        o["rank"].append(float(order[foc].mean()))
        o["rho"].append(float(spearmanr(v, -d)[0]))
        # defocus sweeps: group by (base_dz, dx, dy); only sweeps with a full +/-10 um range
        keys = defaultdict(list)
        for i in np.nonzero(m & (kind == "img"))[0]:
            keys[(base_dz[i], dx[i], dy[i])].append(i)
        for (b, _, _), idx in keys.items():
            if len(idx) < 11 or abs(b) > 10000:
                continue
            idx = sorted(idx, key=lambda i: pert[i])
            p = np.array([pert[i] for i in idx])
            want = int(np.argmin(np.abs(p + b)))
            got = int(np.argmax(x[idx]))
            o["sweep0"].append(float(got == want))
            o["sweep1"].append(float(abs(got - want) <= 1))
    return out


def summarize(view: str):
    names = [k.split("/", 1)[1] for k in Z.files if k.startswith(view + "/")]
    table = {}
    for n in names:
        mt = metrics(view, n)
        table[n] = {
            src: {k: float(np.mean(v)) for k, v in mt[src].items()} | {"n_sweeps": len(mt[src].get("sweep0", []))}
            for src in SOURCES
            if src in mt
        }
    return table


def show(view: str, table, focus=("lmin2", "lmin2_mean", "lmin2_var", "mean"), top=10):
    print(f"\n===== view: {view} =====")
    n_series = {s: len({x for x in series if x.startswith(s + "/")}) for s in SOURCES}
    print("series per source:", n_series)

    def overall(n, key):
        vals = [table[n][s][key] for s in SOURCES if s in table[n] and key in table[n][s]]
        return float(np.mean(vals)) if vals else float("nan")

    ranked = sorted(table, key=lambda n: -overall(n, "rho"))
    chosen = ranked[:top] + [f for f in focus if f in table and f not in ranked[:top]]
    hdr = f"{'measure':14s} | " + " | ".join(f"{s[:13]:>13s}" for s in SOURCES)
    for key, label in (("top1", "top1 (fraction of series)"), ("rank", "mean rank of focused (1=best, of ~112)"), ("rho", "Spearman rho vs -distance"), ("sweep1", "defocus sweep within 1 frame of best focus")):
        print(f"\n-- {label}")
        print(hdr)
        for n in chosen:
            cells = [f"{table[n][s][key]:13.2f}" if s in table[n] and key in table[n][s] else f"{'-':>13s}" for s in SOURCES]
            print(f"{n:14s} | " + " | ".join(cells))
    n = [table["lmin2"][s].get("n_sweeps", 0) for s in SOURCES]
    print("\nsweeps scored per source:", dict(zip(SOURCES, n)))


def brightness_check(view: str):
    """Does mean brightness alone track distance from focus? (the cue that inflated the FASTGym scores)"""
    x = Z[f"{view}/mean"]
    rows = []
    for s in np.unique(series):
        m = series == s
        rows.append((s, float(spearmanr(x[m], dist[m])[0])))
    print(f"\n-- brightness vs distance (Spearman rho of mean grey level with offset distance), view {view}")
    for s, r in rows:
        print(f"  {s:24s} {r:+.2f}")


if __name__ == "__main__":
    for view in ("scaled", "native"):
        t = summarize(view)
        show(view, t)
        brightness_check(view)


def argmax_offsets(view: str, names=("lmin2", "lmin2_mean", "hmin2", "lmin_med5")):
    """Offset of the single best-scoring image per series (a search that stopped there would end here)."""
    print(f"\n-- offset of the best-scoring image, view {view}: median |dz| nm / |dx| / |dy| (1e-3) and worst series")
    for n in names:
        x = Z[f"{view}/{n}"]
        rows = []
        for s in np.unique(series):
            m = np.nonzero(series == s)[0]
            i = m[np.argmax(x[m])]
            rows.append((abs(dz[i]), abs(dx[i]), abs(dy[i])))
        a = np.array(rows)
        print(f"  {n:12s} median {np.median(a[:,0]):6.0f} / {np.median(a[:,1]):4.0f} / {np.median(a[:,2]):4.0f}   worst {a[:,0].max():6.0f} / {a[:,1].max():4.0f} / {a[:,2].max():4.0f}")


def figure(view: str = "scaled"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    x = Z[f"{view}/lmin2"]
    for j, src in enumerate(SOURCES):
        s = f"{src}/0"
        m = series == s
        a = ax[0, j]
        sc = a.scatter(dist[m & (kind == "img")], x[m & (kind == "img")], c=np.arange((m & (kind == "img")).sum()), s=14, cmap="viridis")
        a.scatter(dist[m & (kind != "img")], x[m & (kind != "img")], c="red", s=60, marker="*", label="focused recordings")
        a.set_yscale("log")
        a.set_title(f"{src}/0")
        a.set_xlabel("offset distance d")
        a.set_ylabel("raw lmin2" if j == 0 else "")
        if j == 0:
            a.legend(loc="lower left")
        # defocus sweeps
        a = ax[1, j]
        keys = {}
        for i in np.nonzero(m & (kind == "img"))[0]:
            keys.setdefault((base_dz[i], dx[i], dy[i]), []).append(i)
        for (b, ax_, ay_), idx in keys.items():
            if len(idx) < 11:
                continue
            idx = sorted(idx, key=lambda i: pert[i])
            p = np.array([pert[i] for i in idx]) / 1000
            y = x[idx] / x[idx].max()
            line = a.plot(p, y, "-o", ms=3, lw=1)[0]
            if abs(b) <= 10000:
                a.axvline(-b / 1000, color=line.get_color(), ls=":", lw=1)
        a.set_xlabel("defocus change p (um)  [dotted = true best focus]")
        a.set_ylabel("lmin2 / sweep max" if j == 0 else "")
        a.set_title("defocus sweeps (each colour = one stigmator setting)" if j == 0 else "")
        if src == "tin_on_carbon":
            a.text(0.5, 0.5, "only 3 frames per setting", transform=a.transAxes, ha="center")
    fig.suptitle(f"DeepFocus probe: RL-agent sharpness signal lmin2 ({view} view). Top: score vs distance from focus, colour = acquisition order. Bottom: defocus sweeps.")
    fig.tight_layout()
    out = REPO / "outputs" / "deepfocus_probe" / f"probe_{view}.png"
    fig.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    for view in ("scaled", "native"):
        argmax_offsets(view)
    figure("scaled")
