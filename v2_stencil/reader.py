"""Stencil reader: (centre image, stencil-minus-centre differences, context) -> per-axis class of the centre's offset
from the optimum, clipped to [-2, 2].  Trained on every point within Chebyshev 3 of the optimum of the training volumes
(independent of stage 1).  Stop threshold calibrated on held-out TRAINING volumes at out-of-fold stage-1 landings."""
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from common import *
from feat import SL

E = np.eye(3, dtype=int)
STENCILS = {"z1": [E[0], -E[0]], "z2": [2 * E[0], -2 * E[0]], "z12": [E[0], -E[0], 2 * E[0], -2 * E[0]],
            "all1": [E[0], -E[0], E[1], -E[1], E[2], -E[2]]}
CD = np.r_[np.arange(SL["radial"].start, SL["radial"].stop), np.arange(SL["harm"].start, SL["harm"].stop), SL["scalar"].start, SL["scalar"].start + 1]
R, CLIP = 3, 2
GRID = np.array([[a, b, c] for a in range(-R, R + 1) for b in range(-R, R + 1) for c in range(-R, R + 1)])
CLASSES = np.arange(-CLIP, CLIP + 1)


def xr(fc, fs, ctx):
    """fc (n,137) centre; fs list of (n,137) stencil images (pairs +,- consecutive); ctx (n,3)."""
    cols = [fc] + [f[:, CD] - fc[:, CD] for f in fs]
    cols += [fs[i][:, CD] - fs[i + 1][:, CD] for i in range(0, len(fs) - 1, 2)]       # antisymmetric part of each +/- pair
    return np.hstack(cols + [ctx])


def centre_X(t, pts, sten):
    return xr(t.F[t.rows(pts)], [t.F[t.rows(pts + p)] for p in sten], np.tile(t.context(), (len(pts), 1)))


def fit_reader(vols, sten, it=120, verbose=True):
    X = np.vstack([centre_X(env.table(v), GRID, sten) for v in vols])
    Y = np.clip(np.vstack([GRID for _ in vols]), -CLIP, CLIP)
    ms = []
    for ax in range(3):
        t0 = time.time()
        ms.append(HistGradientBoostingClassifier(max_iter=it, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0).fit(X, Y[:, ax]))
        if verbose:
            print(f"[reader] axis {ax} fitted on {X.shape} in {time.time() - t0:.0f}s", flush=True)
    return ms


def proba(ms, X):
    """(n, 3, 5) class probabilities over offsets -2..2."""
    return np.stack([m.predict_proba(X) for m in ms], 1)


def _models(vols, name, tag, verbose):
    f = CACHE / f"rd_{name}_{tag}_{key(vols)}.joblib"
    if f.exists():
        d = joblib.load(f)
        if d["vols"] == vols:
            return d["models"]
    m = fit_reader(vols, STENCILS[name], verbose=verbose)
    joblib.dump({"vols": vols, "models": m}, f)
    return m


def split(train_vols):
    train_vols = sorted(train_vols)
    cal = train_vols[::4]
    return train_vols, [v for v in train_vols if v not in cal], cal


def prefit(train_vols, name, verbose=True):
    """Fit + cache the calibration-split reader and the final reader; print accuracy on the held-out training volumes."""
    train_vols, fitv, cal = split(train_vols)
    mc = _models(fitv, name, "cal", verbose)
    Pr = np.concatenate([proba(mc, centre_X(env.table(v), GRID, STENCILS[name])) for v in cal])
    Y = np.vstack([GRID for _ in cal]); c0 = np.abs(Y).max(1)
    land = Y - CLASSES[Pr.argmax(2)]; c = np.abs(land).max(1)
    for k in range(3):
        s = c0 == k
        print(f"[reader {name}] held-out train vols, centres at distance {k}: exact after read {100 * (c[s] == 0).mean():.1f}%  within1 {100 * (c[s] <= 1).mean():.1f}%  per-axis {np.round(100 * (land[s] == 0).mean(0), 1)}  n={s.sum()}", flush=True)
    _models(train_vols, name, "full", verbose)


def reader(train_vols, name, verbose=True):
    """Final reader on all train vols + calibration table (precision of 'confident' reads at out-of-fold stage-1 landings
    of held-out training volumes, using a reader that did not see those volumes)."""
    train_vols, fitv, cal = split(train_vols)
    sten = STENCILS[name]
    s1 = stage1(train_vols, verbose)
    mc = _models(fitv, name, "cal", verbose)
    Pr, Ys, k = [], [], 0
    for v in train_vols:
        t = env.table(v); s = t.starts(); o = s1["oof"][k:k + len(s)]; k += len(s)
        if v not in cal:
            continue
        L = s - np.rint(o).astype(int)
        ok = t.in_area(L)
        for p in sten:
            ok &= t.in_area(L + p)
        L = L[ok]
        Pr.append(proba(mc, centre_X(t, L, sten))); Ys.append(L)
    Pr, Ys = np.concatenate(Pr), np.concatenate(Ys)
    pred = CLASSES[Pr.argmax(2)]
    conf = Pr.max(2).prod(1)
    hit = (pred == Ys).all(1)
    tab = []
    for thr in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        m = conf >= thr
        tab.append((thr, float(m.mean()), float(hit[m].mean()) if m.any() else 1.0))
        if verbose:
            print(f"[reader {name}] calib thr {thr:.2f}: coverage {100 * tab[-1][1]:.1f}%  precision {100 * tab[-1][2]:.1f}%  (n={len(hit)}, landing exact before {100 * (np.abs(Ys).max(1) == 0).mean():.1f}%)", flush=True)
    return {"vols": train_vols, "models": _models(train_vols, name, "full", verbose), "calib": tab, "name": name}


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        prefit(env.FOLDS[0]["train"], nm)
