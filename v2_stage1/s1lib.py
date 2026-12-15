"""Stage-1 feature builders and model helpers (v2_stage1)."""
import os, sys, hashlib
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env

FULL = np.r_[0:132, 132, 133]                 # log spectrum (radial+polar), ellipse harmonics, kc, log variance
COMPACT = np.r_[0:20, 116:132, 132, 133]      # radial, ellipse harmonics, kc, log variance
Z, X, Y = np.eye(3, dtype=int)
GEOM = {
    "cross2": [2 * Z, -2 * Z, 2 * X, -2 * X, 2 * Y, -2 * Y],
    "z2s1": [2 * Z, -2 * Z, X, -X, Y, -Y],
    "z1s2": [Z, -Z, 2 * X, -2 * X, 2 * Y, -2 * Y],
    "cross1": [Z, -Z, X, -X, Y, -Y],
    "cross2+zdiag": [2 * Z, -2 * Z, 2 * X, -2 * X, 2 * Y, -2 * Y, 2 * Z + 2 * X + 2 * Y, -2 * Z + 2 * X + 2 * Y],
    "cross2+z1": [2 * Z, -2 * Z, 2 * X, -2 * X, 2 * Y, -2 * Y, Z, -Z],
    "zx_zy": [2 * Z, -2 * Z, 2 * Z + 2 * X, -2 * Z + 2 * X, 2 * Z + 2 * Y, -2 * Z + 2 * Y],
    "skew": [2 * Z, -2 * Z, 2 * Z + 2 * X, -2 * Z - 2 * X, 2 * Z + 2 * Y, -2 * Z - 2 * Y],
}


def feats(f0, fp, ctx, mode="base", cols=FULL):
    """f0 (n,137) start image; fp list of (n,137) probe images in probe order (opposite pairs adjacent: 0/1, 2/3, 4/5).
    mode: base  = start + probe-minus-start differences
          pairs = base + opposite-pair differences and second differences (curvature)
          norm  = pairs + everything relative to the sharpest of the images (legal per-episode normalisation)"""
    if mode == "hyb":        # full-resolution probe differences + compact pair / curvature / sharpest-relative extras
        out = [f0] + [p[:, FULL] - f0[:, FULL] for p in fp]
        cols, mode = COMPACT, "norm"
    else:
        out = [f0] + [p[:, cols] - f0[:, cols] for p in fp]
    if mode in ("pairs", "norm"):
        for a in range(0, len(fp) - 1, 2):
            out.append(fp[a][:, cols] - fp[a + 1][:, cols])
            out.append(fp[a][:, cols] + fp[a + 1][:, cols] - 2 * f0[:, cols])
    if mode == "norm":
        allf = np.stack([f0] + list(fp), 1)                       # (n, k+1, 137)
        lv = allf[:, :, 133]
        best = lv.argmax(1)
        fb = allf[np.arange(len(f0)), best]
        out += [best[:, None].astype(float), lv - lv.max(1, keepdims=True), f0[:, cols] - fb[:, cols], fb[:, COMPACT]]
        # parabola vertex of log variance along each axis (opposite pairs)
        for a in range(0, min(len(fp), 6), 2):
            num = fp[a][:, 133] - fp[a + 1][:, 133]
            den = fp[a][:, 133] + fp[a + 1][:, 133] - 2 * f0[:, 133]
            out.append((num / np.where(np.abs(den) < 1e-3, -1e-3, den))[:, None])
    out.append(ctx)
    return np.hstack(out).astype(np.float32)


def build(vols, probes, mode="base", cols=FULL, pts=None):
    Xs, Ys, G = [], [], []
    for gi, v in enumerate(vols):
        t = env.table(v)
        s = t.starts() if pts is None else pts[v]
        f0 = t.F[t.rows(s)]
        fp = [t.F[t.rows(s + p)] for p in probes]
        Xs.append(feats(f0, fp, np.tile(t.context(), (len(s), 1)), mode, cols))
        Ys.append(s.astype(float)); G.append(np.full(len(s), gi))
    return np.vstack(Xs), np.vstack(Ys), np.concatenate(G)


def fit_reg(Xa, Ya, it=200, lr=0.1, leaves=31, seed=0, w=None, l2=1.0, **kw):
    return [HistGradientBoostingRegressor(max_iter=it, learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2,
                                          random_state=seed, **kw).fit(Xa, Ya[:, a], sample_weight=w) for a in range(3)]


def pred(m, Xa):
    return np.stack([mm.predict(Xa) for mm in m], 1)


def score(land):
    c = np.abs(land).max(1)
    return (c == 0).mean() * 100, (c <= 1).mean() * 100, (c <= 2).mean() * 100


def vols_key(vols):
    return hashlib.sha1(",".join(sorted(vols)).encode()).hexdigest()[:12]
