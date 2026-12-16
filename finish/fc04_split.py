"""Table of the fc02 results split by recording order: vol_01..13 (raster) against vol_14..40 (optimum outward).

    python finish/fc04_split.py        (about 1 min the first time: it replays v3_clean for the reference row)
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "v3_clean"))
import env
from fc02_skip import simulate, DUMP, OUT

ref = OUT / "v3_ref.npz"
if not ref.exists():
    t0, d = time.time(), {}
    for j, vid in enumerate(env.ALL_VOLS):
        z = np.load(DUMP / f"{vid}.npz")
        d[vid + "|ok"], d[vid + "|n"] = simulate(env.table(vid), z["s"], z["u"], z["P"], None, 0.0, order="v3")
        if j % 8 == 7:
            el = time.time() - t0
            print(f"  v3_clean reference: {j + 1}/40 volumes, ~{el / (j + 1) * (39 - j):.0f}s left", flush=True)
    np.savez(ref, **d)
z = np.load(ref)
R = {("v3_clean", -1.0): {v: {"ok": z[v + "|ok"], "n": z[v + "|n"]} for v in env.ALL_VOLS}}
for f in range(5):
    z = np.load(OUT / f"fc02_fold{f}.npz")
    for k in z.files:
        vid, tag, tau, what = k.split("|")
        R.setdefault((tag, float(tau)), {}).setdefault(vid, {})[what] = z[k]
G = {"vol 01-13 (raster)": [v for v in env.ALL_VOLS if int(v[-2:]) <= 13], "vol 14-40 (outward)": [v for v in env.ALL_VOLS if int(v[-2:]) >= 14], "all 40": env.ALL_VOLS}
print("exact success / mean images, every start.  'all' = direction model trained on every training volume, 'raster' = on vol 01-13 only")
print(f"  {'method':10s} {'tau':>5s}   " + "   ".join(f"{g:>20s}" for g in G))
for (tag, tau), V in sorted(R.items(), key=lambda kv: (kv[0][0] != "v3_clean", kv[0])):
    if tau > 0.1001:
        continue
    cells = []
    for g, vs in G.items():
        ok = np.concatenate([V[v]["ok"] for v in vs]); n = np.concatenate([V[v]["n"] for v in vs])
        cells.append(f"{100 * ok.mean():5.1f}% / {n.mean():5.2f}".rjust(20))
    print(f"  {tag:10s} {'' if tau < 0 else f'{tau:.2f}':>5s}   " + "   ".join(cells))
print(f"  episodes: " + ", ".join(f"{g}: {sum(len(R[('v3_clean', -1.0)][v]['ok']) for v in vs)}" for g, vs in G.items()))
