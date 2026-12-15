"""Stage-2 design comparison on TRAINING volumes only: fit on 25 volumes, test on the 7 calibration volumes (in-distribution rows)."""
import sys, time
import numpy as np
import ctrl as C
from ctrl import env, s1, s2
tv = sorted(env.FOLDS[0]["train"])
d1 = s1.get(tv)
rest = [v for v in tv if d1["fold_of_vol"][v] != 0]
cal = [v for v in tv if d1["fold_of_vol"][v] == 0]
VAR = {"abs+ctx": dict(abs=True, ctx=True, leaf=20, leaves=31), "diff+ctx": dict(abs=False, ctx=True, leaf=20, leaves=31),
       "diff": dict(abs=False, ctx=False, leaf=20, leaves=31), "diff,leaf100,15": dict(abs=False, ctx=False, leaf=100, leaves=15),
       "diff+ctx,leaf100,15": dict(abs=False, ctx=True, leaf=100, leaves=15)}
for nm in (sys.argv[1:] or list(VAR)):
    s2.CFG.update(VAR[nm]); t0 = time.time()
    X, Y = s2.gen(rest, d1["oof"]); m = s2.fit(X, Y, it=60, verbose=False)
    Xc, Yc = s2.gen(cal, d1["oof"], seed=7)
    r, p = s2.predict(m, Xc)
    at = np.abs(Yc).max(1) == 0; e = np.rint(r) - Yc; z = (e == 0).all(1)
    out = f"{nm:22s} [{time.time() - t0:.0f}s] cols {X.shape[1]} exact {100 * z.mean():.1f} per-axis {(100 * (e == 0).mean(0)).round(1)} | at-opt: "
    for thr in (0.5, 0.8, 0.95):
        sel = p >= thr
        out += f"thr {thr}: recall {100 * (sel & at).sum() / at.sum():.0f} precision {100 * (sel & at).sum() / max(sel.sum(), 1):.1f}  "
    print(out, flush=True)
    for k in (0, 4):
        mk = Xc[:, -1] == k
        print(f"      k={k}: exact {100 * z[mk].mean():.1f}  within1 {100 * (np.abs(e[mk]).max(1) <= 1).mean():.1f}", flush=True)
