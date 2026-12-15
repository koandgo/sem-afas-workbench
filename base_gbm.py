"""Reference jump-and-finish controller (deliberately simple; a working example of the contract in env.py).

    python base_gbm.py            # fold 0, every start, offline tables

Round 1: start image + one probe at focus +2 (always inside the open-world margin) -> model 1 predicts the start's
         offset from the optimum -> jump there (that image is also new information).
Round 2+: model 2 sees the current image and its differences to the two previous images (with the known moves between
         them) and predicts the current offset.  Predicted offset (0, 0, 0) -> stop; otherwise jump again (max 4 jumps).
Model 2 is trained on landings produced by model 1 predictions made out-of-fold over the training volumes.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env
from feat import LOGDIFF, SL

HARM = np.r_[SL["harm"]]
DIFF = np.r_[LOGDIFF, HARM, SL["scalar"].start, SL["scalar"].start + 1]     # log spectrum, ellipse, kc, log variance
PROBE = np.array([2, 0, 0])


def x_pair(cur, others, rel, ctx):
    """cur (n, d); others list of (n, d); rel list of (n, 3) offsets of each other image from cur; ctx (n, 3)."""
    return np.hstack([cur] + [o[:, DIFF] - cur[:, DIFF] for o in others] + list(rel) + [ctx])


def fit3(X, Y, **kw):
    return [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=0, **kw).fit(X, Y[:, a]) for a in range(3)]


def pred3(models, X):
    return np.stack([m.predict(X) for m in models], 1)


def stage1_data(vols):
    X, Y, G = [], [], []
    for gi, v in enumerate(vols):
        t = env.table(v)
        s = t.starts()
        f0, f1 = t.F[t.rows(s)], t.F[t.rows(s + PROBE)]
        X.append(x_pair(f0, [f1], [np.tile(PROBE, (len(s), 1))], np.tile(t.context(), (len(s), 1))))
        Y.append(s.astype(float)); G.append(np.full(len(s), gi))
    return np.vstack(X), np.vstack(Y), np.concatenate(G)


def stage2_data(vols, oof):
    """Landing = start - round(out-of-fold model-1 prediction); inputs = landing image vs (probe, start)."""
    X, Y, k = [], [], 0
    for v in vols:
        t = env.table(v)
        s = t.starts()
        land = s - np.rint(oof[k:k + len(s)]).astype(int); k += len(s)
        ok = t.in_area(land)
        s, land = s[ok], land[ok]
        fc, fp, fs = t.F[t.rows(land)], t.F[t.rows(s + PROBE)], t.F[t.rows(s)]
        X.append(x_pair(fc, [fp, fs], [s + PROBE - land, s - land], np.tile(t.context(), (len(s), 1))))
        Y.append(land.astype(float))
    return np.vstack(X), np.vstack(Y)


def make_controller(train_vols):
    X1, Y1, G = stage1_data(train_vols)
    oof = np.zeros_like(Y1)
    for tr, te in GroupKFold(4).split(X1, groups=G):
        oof[te] = pred3(fit3(X1[tr], Y1[tr]), X1[te])
    m1 = fit3(X1, Y1)
    m2 = fit3(*stage2_data(train_vols, oof))

    def ctrl(ep):
        ctx = ep.context()[None]
        hist = [(np.array(ep.pos), ep.feat)]
        hist.append((PROBE.copy(), ep.move_to(*PROBE)))
        u = pred3(m1, x_pair(hist[0][1][None], [hist[1][1][None]], [PROBE[None]], ctx))[0]
        target = hist[0][0] - np.rint(u).astype(int)
        for _ in range(4):
            hist.append((target.copy(), ep.move_to(*target)))
            (pc, fc), (p1, f1), (p2, f2) = hist[-1], hist[-2], hist[-3]
            u = pred3(m2, x_pair(fc[None], [f1[None], f2[None]], [(p1 - pc)[None], (p2 - pc)[None]], ctx))[0]
            step = np.rint(u).astype(int)
            if not step.any():
                break
            target = pc - step
        ep.stop()

    return ctrl


if __name__ == "__main__":
    folds = [int(a) for a in sys.argv[1:]] or [0]
    s = env.evaluate(make_controller, folds=folds)
    print({k: v for k, v in s.items() if k != "per_volume"})
    for v, r in s["per_volume"].items():
        print(v, f"{100 * r['exact_success']:.0f}%", f"{r['mean_steps']:.2f}")
