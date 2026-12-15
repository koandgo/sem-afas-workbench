"""Fast stencil/readout comparison with small sharpness-centred features. Inner GroupKFold(4) over training volumes,
centres = all points within Chebyshev 2 of the optimum.  python v2_stencil/ex3.py   (est. 3-5 min)"""
import sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from common import *
from feat import SL

tr = sorted(env.FOLDS[0]["train"])
E = np.eye(3, dtype=int)
ST = {
    "z1": [E[0], -E[0]],
    "z2": [2 * E[0], -2 * E[0]],
    "all1": [E[0], -E[0], E[1], -E[1], E[2], -E[2]],
    "tetra": [np.array(p) for p in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))],
    "z1+x+y": [E[0], -E[0], E[1], E[2]],
    "z1,xy diag": [E[0], -E[0], E[1] + E[2], -E[1] - E[2]],
}
SC = np.r_[np.arange(SL["harm"].start, SL["harm"].stop), 132, 133, 135, 136]       # ellipse, kc, logvar, noise ratio, total
SMALL = np.r_[np.arange(0, 20), SC]
R = 2
g = np.array([[a, b, c] for a in range(-R, R + 1) for b in range(-R, R + 1) for c in range(-R, R + 1)])
c0 = np.tile(np.abs(g).max(1), len(tr))
G = np.repeat(np.arange(len(tr)), len(g))
Y = np.vstack([g] * len(tr))
wl = np.array([0.35, 0.54, 0.11])           # landing mix after stage 1 (d=0,1,2)


def rep(tag, land, t0):
    c = np.abs(land).max(1)
    ex = [100 * (c[c0 == k] == 0).mean() for k in range(3)]
    w1 = [100 * (c[c0 == k] <= 1).mean() for k in range(3)]
    ax = 100 * (land[c0 == 1] == 0).mean(0)
    print(f"{tag:34s} exact d0/d1/d2 {ex[0]:5.1f} {ex[1]:5.1f} {ex[2]:5.1f}  landing-mix {np.dot(wl, ex):5.1f} | within1 d1/d2 {w1[1]:5.1f} {w1[2]:5.1f} | d1 per-axis z{ax[0]:.0f} x{ax[1]:.0f} y{ax[2]:.0f} [{time.time()-t0:.0f}s]", flush=True)


for nm in (sys.argv[1:] or list(ST)):
    sten = ST[nm]
    t0 = time.time()
    Fc = np.vstack([env.table(v).F[env.table(v).rows(g)] for v in tr])
    Fs = [np.vstack([env.table(v).F[env.table(v).rows(g + p)] for v in tr]) for p in sten]
    ctx = np.vstack([np.tile(env.table(v).context(), (len(g), 1)) for v in tr])
    if nm == "all1":
        lv = np.stack([f[:, LV] - Fc[:, LV] for f in Fs], 1)       # (n,6)
        # raw sharpness: argmax over the 7 imaged points
        best = np.argmax(np.hstack([np.zeros((len(lv), 1)), lv]), 1)
        mv = np.vstack([np.zeros(3, int)] + sten)[best]
        rep("all1 argmax sharpness (7 pts)", Y + mv, t0)
        # per-axis parabola vertex
        v = np.zeros(Y.shape)
        for a in range(3):
            p, m = lv[:, 2 * a], lv[:, 2 * a + 1]
            den = p + m
            v[:, a] = np.where(den < -1e-9, 0.5 * (m - p) / np.where(den < -1e-9, den, 1), np.sign(p - m) * 2)
        rep("all1 parabola vertex", Y + np.clip(np.rint(v), -2, 2).astype(int), t0)
    for fs_name, cols in (("sharp+ellipse", SC), ("radial+sharp+ellipse", SMALL)):
        X = np.hstack([Fc[:, SMALL]] + [f[:, cols] - Fc[:, cols] for f in Fs] + [ctx])
        P = np.zeros(Y.shape)
        for a, b in GroupKFold(4).split(X, groups=G):
            for ax in range(3):
                P[b, ax] = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0).fit(X[a], Y[a, ax]).predict(X[b])
        rep(f"{nm} GBM {fs_name} ({X.shape[1]}f)", Y - np.rint(P).astype(int), t0)
