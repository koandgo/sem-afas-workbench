"""How close does ONE learned jump land, as a function of how many starting images we take?

    python probe_sets.py        (about 5-10 min on 8 idle cores; prints one line per probe set as it finishes)

Every probe stays within +/-2 of the start, so it can never leave the area.  Train on fold-0 training volumes,
test on the 8 held-out volumes, all starts.  Round 2 = repeat the same probe set around the landing point.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env
from base_gbm import DIFF

Z, X, Y = np.eye(3, dtype=int) * 2
SETS = {
    "1 probe  (+z)": [Z],
    "2 probes (+-z)": [Z, -Z],
    "4 probes (+-z, +x, +y)": [Z, -Z, X, Y],
    "6 probes (+-z, +-x, +-y)": [Z, -Z, X, -X, Y, -Y],
    "6 probes (+-z, each with +x and +y)": [Z, -Z, Z + X, -Z + X, Z + Y, -Z + Y],
    "8 probes (cube corners)": [np.array([a, b, c]) for a in (2, -2) for b in (2, -2) for c in (2, -2)],
}


def build(vols, probes, pts=None):
    Xs, Ys, V = [], [], []
    for v in vols:
        t = env.table(v)
        s = t.starts() if pts is None else pts[v]
        f0 = t.F[t.rows(s)]
        cols = [f0] + [t.F[t.rows(s + p)][:, DIFF] - f0[:, DIFF] for p in probes] + [np.tile(t.context(), (len(s), 1))]
        Xs.append(np.hstack(cols)); Ys.append(s.astype(float)); V += [v] * len(s)
    return np.vstack(Xs), np.vstack(Ys), np.array(V)


def fit(Xa, Ya):
    return [HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(Xa, Ya[:, a]) for a in range(3)]


def pred(m, Xa):
    return np.stack([mm.predict(Xa) for mm in m], 1)


def show(tag, land, n_img):
    c = np.abs(land).max(1)
    print(f"    {tag}: {n_img} images   exact {100 * (c == 0).mean():5.1f}%   within-1 {100 * (c <= 1).mean():5.1f}%   within-2 {100 * (c <= 2).mean():5.1f}%", flush=True)


tr, te = env.FOLDS[0]["train"], env.FOLDS[0]["val"]
for name, probes in SETS.items():
    t0 = time.time()
    Xtr, Ytr, _ = build(tr, probes)
    m = fit(Xtr, Ytr)
    Xte, Yte, V = build(te, probes)
    land = (Yte - np.rint(pred(m, Xte))).astype(int)
    print(f"{name}   [{time.time() - t0:.0f}s]", flush=True)
    show("after jump 1", land, len(probes) + 2)
    # round 2: probe again around the landing (landing image is already counted above)
    land2 = land.copy()
    for v in te:
        t = env.table(v)
        i = np.where(V == v)[0]
        ok = (np.abs(land[i]) <= np.array(t.half)).all(1)          # probes around it stay in the area
        if ok.any():
            X2, Y2, _ = build([v], probes, {v: land[i][ok]})
            land2[i[ok]] = (Y2 - np.rint(pred(m, X2))).astype(int)
    show("after jump 2", land2, 2 * len(probes) + 3)
    pv = "  ".join(f"{v[-2:]}:{100 * (np.abs(land2[V == v]).max(1) <= 1).mean():.0f}" for v in te)
    print(f"    within-1 after jump 2 by held-out volume  {pv}", flush=True)
