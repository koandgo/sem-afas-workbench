"""v2_stencil shared pieces: stage-1 cross model (+ out-of-fold landings on the training volumes), cached per train set."""
import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import env
from base_gbm import DIFF

CACHE = HERE / "cache"
Zs, Xs, Ys = np.eye(3, dtype=int) * 2
CROSS = [Zs, -Zs, Xs, -Xs, Ys, -Ys]
LV = 133                                    # log normalised variance (sharpness)


def key(train_vols):
    return hashlib.md5(",".join(sorted(train_vols)).encode()).hexdigest()[:10]


def x1(f0, probes, ctx):
    """f0 (n,137); probes list of 6 (n,137) in CROSS order; ctx (n,3)."""
    return np.hstack([f0] + [p[:, DIFF] - f0[:, DIFF] for p in probes] + [ctx])


def build1(vols):
    X, Y, G = [], [], []
    for gi, v in enumerate(vols):
        t = env.table(v)
        s = t.starts()
        f0 = t.F[t.rows(s)]
        X.append(x1(f0, [t.F[t.rows(s + p)] for p in CROSS], np.tile(t.context(), (len(s), 1))))
        Y.append(s.astype(float)); G.append(np.full(len(s), gi))
    return np.vstack(X), np.vstack(Y), np.concatenate(G)


def fit3(X, Y, it=200):
    return [HistGradientBoostingRegressor(max_iter=it, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, Y[:, a]) for a in range(Y.shape[1])]


def pred3(m, X):
    return np.stack([mm.predict(X) for mm in m], 1)


def stage1(train_vols, verbose=True):
    """Stage-1 cross model on all starts of the training volumes (cached; key = hash of the sorted volume list)."""
    train_vols = sorted(train_vols)
    f = CACHE / f"stage1full_{key(train_vols)}.joblib"
    if f.exists():
        d = joblib.load(f)
        if d["vols"] == train_vols:
            return d
    t0 = time.time()
    X, Y, G = build1(train_vols)
    if verbose:
        print(f"[stage1] training on {X.shape} (est. 2-4 min on 8 idle cores)", flush=True)
    m = []
    for a in range(3):
        m += fit3(X, Y[:, a:a + 1])
        if verbose:
            print(f"[stage1] axis {a + 1}/3 done {time.time() - t0:.0f}s", flush=True)
    d = {"vols": train_vols, "models": m}
    joblib.dump(d, f)
    return d


if __name__ == "__main__":
    stage1(env.FOLDS[0]["train"])
