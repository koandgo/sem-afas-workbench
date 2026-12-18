"""Scores outputs/xgboost_test/preds_*.npz: mean +- SD between the 40 samples, paired XGBoost-minus-HGB difference, plots."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/xgboost_test"
KEYS = [f"{lib}|{kind}" for kind in ("clean", "bright") for lib in ("hgb", "xgb")]
NAME = {"hgb|clean": "Current model (HGB), brightness out", "xgb|clean": "XGBoost, brightness out",
        "hgb|bright": "Current model (HGB), brightness in", "xgb|bright": "XGBoost, brightness in"}

vols, starts, pred = [], [], {k: [] for k in KEYS}
for f in sorted(glob.glob(str(OUT / "preds_*.npz"))):
    z = np.load(f)
    vols += list(z["vols"]); starts.append(z["starts"])
    for k in KEYS:
        pred[k].append(z[k])
vols = np.array(vols); S = np.vstack(starts).astype(float); pred = {k: np.vstack(v) for k, v in pred.items()}
names = sorted(set(vols)); print(len(names), "samples,", len(vols), "starts")
rng = np.random.default_rng(0)
dist = np.abs(S).max(1)


def per_sample(k):
    e = np.abs(np.rint(pred[k]) - S)
    cols = dict(exact=(e.max(1) == 0).astype(float), within1=(e.max(1) <= 1).astype(float), mae=np.abs(pred[k] - S).mean(1))
    return {c: np.array([x[vols == v].mean() for v in names]) for c, x in cols.items()}


M = {k: per_sample(k) for k in KEYS}
rows, summary = [], {}
print(f"{'':40s} {'lands exactly':>16s} {'within 1 step':>16s} {'mean abs error':>16s}")
for k in KEYS:
    m = M[k]; summary[k] = {c: (float(v.mean()), float(v.std())) for c, v in m.items()}
    print(f"{NAME[k]:40s} {100*m['exact'].mean():6.1f} ± {100*m['exact'].std():4.1f}   {100*m['within1'].mean():6.1f} ± {100*m['within1'].std():4.1f}   {m['mae'].mean():6.3f} ± {m['mae'].std():5.3f}")
print("\n(SD is the spread between the per-sample averages, not an interval for the mean)")
print("\nXGBoost minus current model, paired over the same samples (mean difference, 95% range from resampling samples):")
diff = {}
for kind in ("clean", "bright"):
    for c in ("exact", "within1", "mae"):
        d = M[f"xgb|{kind}"][c] - M[f"hgb|{kind}"][c]
        b = d[rng.integers(len(d), size=(10000, len(d)))].mean(1)
        scale = 1 if c == "mae" else 100
        diff[f"{kind}|{c}"] = (float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int((d > 0).sum()), int((d < 0).sum()))
        print(f"  brightness {'out' if kind=='clean' else 'in ':3s} {c:8s} {scale*d.mean():+7.2f} ({scale*np.percentile(b,2.5):+.2f} to {scale*np.percentile(b,97.5):+.2f})  XGB better on {(d>0).sum() if c!='mae' else (d<0).sum()} samples, worse on {(d<0).sum() if c!='mae' else (d>0).sum()}")
print("\nBrightness in minus out (same library):")
for lib in ("hgb", "xgb"):
    for c in ("exact", "within1"):
        d = M[f"{lib}|bright"][c] - M[f"{lib}|clean"][c]; b = d[rng.integers(len(d), size=(10000, len(d)))].mean(1)
        print(f"  {lib} {c:8s} {100*d.mean():+6.2f} ({100*np.percentile(b,2.5):+.2f} to {100*np.percentile(b,97.5):+.2f})")
print("\nby true start distance (largest offset on any knob), within 1 step / exact, pooled over starts:")
for d0 in range(0, 5):
    m = dist == d0
    if m.any():
        print(f"  {d0} steps (n={m.sum():4d}): " + " | ".join(f"{k.split('|')[0]} {k.split('|')[1][:2]} {100*(np.abs(np.rint(pred[k][m])-S[m]).max(1)<=1).mean():.0f}/{100*(np.abs(np.rint(pred[k][m])-S[m]).max(1)==0).mean():.0f}" for k in KEYS))
json.dump(dict(summary=summary, diff=diff, n_samples=len(names), n_starts=int(len(vols))), open(OUT / "results.json", "w"), indent=1)

col = {"hgb": "#1f77b4", "xgb": "#d62728"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
x = np.arange(2); w = 0.2
for i, k in enumerate(KEYS):
    lib, kind = k.split("|")
    ax[0].bar(np.arange(2) + (i - 1.5) * w, [100 * summary[k]["exact"][0], 100 * summary[k]["within1"][0]], w, yerr=[100 * summary[k]["exact"][1], 100 * summary[k]["within1"][1]],
              color=col[lib], alpha=1.0 if kind == "clean" else 0.5, capsize=2, label=NAME[k], error_kw=dict(lw=0.8))
ax[0].set_xticks(x); ax[0].set_xticklabels(["lands exactly", "within 1 step"]); ax[0].set_ylabel("% of starts (mean ± SD between 40 samples)"); ax[0].set_ylim(0, 105)
ax[0].legend(fontsize=7, loc="upper left"); ax[0].set_title("Jump accuracy, recorded images only, days held out")
for kind, c in (("clean", "#2ca02c"), ("bright", "#9467bd")):
    d = 100 * (M[f"xgb|{kind}"]["within1"] - M[f"hgb|{kind}"]["within1"])
    ax[1].scatter(np.arange(len(d)), np.sort(d), s=14, color=c, label=f"brightness {'out' if kind=='clean' else 'in'}")
ax[1].axhline(0, c="k", lw=0.6); ax[1].set_xlabel("samples, sorted"); ax[1].set_ylabel("XGBoost minus current model, within-1 (points)"); ax[1].set_title("Difference per sample"); ax[1].legend(fontsize=8)
ds = [d0 for d0 in range(5) if (dist == d0).any()]
for k in ("hgb|clean", "xgb|clean"):
    ax[2].plot(ds, [np.abs(pred[k][dist == d0]).max(1).mean() for d0 in ds], "o-", color=col[k.split("|")[0]], label=NAME[k])
ax[2].plot(ds, ds, "k:", label="perfect"); ax[2].set_xlabel("true largest offset of the start (steps)"); ax[2].set_ylabel("predicted largest offset (steps)"); ax[2].set_title("Does either model under-reach far starts?"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_xgb_vs_hgb.png", dpi=130)
