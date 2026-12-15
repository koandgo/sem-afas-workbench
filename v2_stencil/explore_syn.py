"""Stencil comparison independent of stage 1: centres = every point within Chebyshev 3 of the optimum (training volumes),
   inner GroupKFold by volume.  python v2_stencil/explore_syn.py [names]  (est. ~1 min per stencil)"""
import sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from common import *

tr = sorted(env.FOLDS[0]["train"])
E = np.eye(3, dtype=int)
ST = {
    "none": [],
    "+1z": [E[0]], "+2z": [2 * E[0]],
    "+-1z": [E[0], -E[0]], "+-2z": [2 * E[0], -2 * E[0]],
    "+-1z,+-2z": [E[0], -E[0], 2 * E[0], -2 * E[0]],
    "+-1 all": [E[0], -E[0], E[1], -E[1], E[2], -E[2]],
    "+-2z,+-1x,+-1y": [2 * E[0], -2 * E[0], E[1], -E[1], E[2], -E[2]],
}
names = sys.argv[1:] or list(ST)
R = 3
g = np.array([[a, b, c] for a in range(-R, R + 1) for b in range(-R, R + 1) for c in range(-R, R + 1)])


def data(sten):
    X, Y, G = [], [], []
    for gi, v in enumerate(tr):
        t = env.table(v)
        fc = t.F[t.rows(g)]
        X.append(np.hstack([fc] + [t.F[t.rows(g + p)][:, DIFF] - fc[:, DIFF] for p in sten] + [np.tile(t.context(), (len(g), 1))]))
        Y.append(g); G.append(np.full(len(g), gi))
    return np.vstack(X), np.vstack(Y), np.concatenate(G)


for nm in names:
    t0 = time.time()
    X, Y, G = data(ST[nm])
    P = np.zeros(Y.shape)
    for a, b in GroupKFold(4).split(X, groups=G):
        for ax in range(3):
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0)
            P[b, ax] = m.fit(X[a], Y[a, ax]).predict(X[b])
    land = Y - np.rint(P).astype(int)
    c0 = np.abs(Y).max(1); c = np.abs(land).max(1)
    out = []
    for k in (0, 1, 2, 3):
        s = c0 == k
        ax_ok = 100 * (land[s] == 0).mean(0)
        out.append(f"d{k}: ex {100*(c[s]==0).mean():.1f} w1 {100*(c[s]<=1).mean():.1f} (z{ax_ok[0]:.0f} x{ax_ok[1]:.0f} y{ax_ok[2]:.0f})")
    print(f"{nm:15s} +{len(ST[nm])}img | " + " | ".join(out) + f" [{time.time()-t0:.0f}s]", flush=True)
