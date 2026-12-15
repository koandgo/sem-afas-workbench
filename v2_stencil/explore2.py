"""Which stencil around the stage-1 landing is best per image? Inner GroupKFold on TRAINING volumes, OOF landings.
   python v2_stencil/explore2.py   (est. 6-10 min; one line per stencil)"""
import sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from common import *

tr = sorted(env.FOLDS[0]["train"])
d = stage1(tr)
E = np.eye(3, dtype=int)
ST = {
    "none": [],
    "+1z": [E[0]], "+2z": [2 * E[0]],
    "+-1z": [E[0], -E[0]], "+-2z": [2 * E[0], -2 * E[0]],
    "+-1z,+-2z": [E[0], -E[0], 2 * E[0], -2 * E[0]],
    "+-1 all": [E[0], -E[0], E[1], -E[1], E[2], -E[2]],
    "+-1z,+1x,+1y": [E[0], -E[0], E[1], E[2]],
}
names = sys.argv[1:] or list(ST)


def data(sten, resid=True, aug=True):
    X, Y, G, W = [], [], [], []
    k = 0
    for gi, v in enumerate(tr):
        t = env.table(v)
        s = t.starts(); o = d["oof"][k:k + len(s)]; k += len(s)
        L = s - np.rint(o).astype(int); r = o - np.rint(o)
        parts = [(L, r, 1.0)]
        if aug:
            g = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
            parts.append((g, np.full((len(g), 3), np.nan), 0.5))
        for L, r, w in parts:
            ok = t.in_area(L)
            for p in sten:
                ok &= t.in_area(L + p)
            L, r = L[ok], r[ok]
            fc = t.F[t.rows(L)]
            cols = [fc] + [t.F[t.rows(L + p)][:, DIFF] - fc[:, DIFF] for p in sten] + [np.tile(t.context(), (len(L), 1))]
            if resid:
                cols.append(r)
            X.append(np.hstack(cols)); Y.append(L); G.append(np.full(len(L), gi)); W.append(np.full(len(L), w))
    return np.vstack(X), np.vstack(Y), np.concatenate(G), np.concatenate(W)


for nm in names:
    t0 = time.time()
    X, Y, G, W = data(ST[nm])
    real = W == 1.0
    P = np.zeros(Y.shape)
    for a, b in GroupKFold(4).split(X, groups=G):
        for ax in range(3):
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0)
            P[b, ax] = m.fit(X[a], np.clip(Y[a, ax], -3, 3), sample_weight=W[a]).predict(X[b])
    land = Y - np.rint(P).astype(int)
    c0 = np.abs(Y[real]).max(1); c = np.abs(land[real]).max(1)
    ax_ok = (land[real] == 0).mean(0)
    print(f"{nm:14s} imgs+{len(ST[nm])}  before: exact {100*(c0==0).mean():.1f} w1 {100*(c0<=1).mean():.1f} | after reader: exact {100*(c==0).mean():.1f} w1 {100*(c<=1).mean():.1f} "
          f"per-axis z/x/y {100*ax_ok[0]:.1f}/{100*ax_ok[1]:.1f}/{100*ax_ok[2]:.1f}  n={real.sum()} [{time.time()-t0:.0f}s]", flush=True)
