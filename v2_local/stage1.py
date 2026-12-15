"""Stage 1: 6-probe cross (step 2) + one learned jump.  Trains once per training-volume list and caches."""
import os, sys, time, hashlib, pickle
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import env
from feat import LOGDIFF, SL

HARM = np.r_[SL["harm"]]
DIFF = np.r_[LOGDIFF, HARM, SL["scalar"].start, SL["scalar"].start + 1]
Z, X, Y = np.eye(3, dtype=int) * 2
PROBES = [Z, -Z, X, -X, Y, -Y]
CACHE = HERE / "cache"
NFOLD = 4
FAST = bool(os.environ.get("V2_FAST"))


def key(train_vols):
    return hashlib.sha1(",".join(sorted(train_vols)).encode()).hexdigest()[:12]


def x1(f0, fprobes, ctx):
    return np.hstack([f0] + [fp[:, DIFF] - f0[:, DIFF] for fp in fprobes] + [ctx])


def build(vols):
    Xs, Ys, G = [], [], []
    for gi, v in enumerate(vols):
        t = env.table(v)
        s = t.starts()
        f0 = t.F[t.rows(s)]
        Xs.append(x1(f0, [t.F[t.rows(s + p)] for p in PROBES], np.tile(t.context(), (len(s), 1))))
        Ys.append(s.astype(float)); G.append(np.full(len(s), gi))
    return np.vstack(Xs).astype(np.float32), np.vstack(Ys), np.concatenate(G)


def fit(Xa, Ya, it=200, lr=0.1):
    return [HistGradientBoostingRegressor(max_iter=it, learning_rate=lr, max_leaf_nodes=31, l2_regularization=1.0).fit(Xa, Ya[:, a]) for a in range(3)]


def raw(mm, Xa):
    """Fast path for single rows: skip sklearn's input checks and OpenMP start-up (identical trees, identical output)."""
    if len(Xa) > 8:
        return None
    return mm._raw_predict(np.asarray(Xa, np.float64), n_threads=1).ravel()


def pred(m, Xa):
    if len(Xa) <= 8:
        return np.stack([raw(mm, Xa) for mm in m], 1)
    return np.stack([mm.predict(Xa) for mm in m], 1)


def get(train_vols, verbose=True):
    """-> dict(vols, full, folds=[models], fold_of_vol={vid: j}, oof={vid: (n_starts,3) predictions})"""
    vols = sorted(train_vols)
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"stage1_{key(vols)}{'_fast' if FAST else ''}.pkl"
    if p.exists():
        d = pickle.loads(p.read_bytes())
        if d["vols"] == vols:
            return d
    t0 = time.time()
    Xa, Ya, G = build(vols)
    if verbose: print(f"[stage1] data {Xa.shape}  (est. 10-20 min total for 4 OOF fits + full fit)", flush=True)
    oof = np.zeros_like(Ya); folds = []; fold_of = {}
    for j, (tr, te) in enumerate(GroupKFold(NFOLD).split(Xa, groups=G)):
        m = fit(Xa[tr], Ya[tr], it=20 if FAST else 120, lr=0.15)
        oof[te] = pred(m, Xa[te]); folds.append(m)
        for g in np.unique(G[te]): fold_of[vols[g]] = j
        c = np.abs(Ya[te] - np.rint(oof[te])).max(1)
        if verbose: print(f"[stage1] oof fold {j + 1}/{NFOLD} done {time.time() - t0:.0f}s  exact {100 * (c == 0).mean():.1f} w1 {100 * (c <= 1).mean():.1f} w2 {100 * (c <= 2).mean():.1f}", flush=True)
    full = fit(Xa, Ya, it=20 if FAST else 200, lr=0.15 if FAST else 0.1)
    if verbose: print(f"[stage1] full fit done {time.time() - t0:.0f}s", flush=True)
    d = {"vols": vols, "full": full, "folds": folds, "fold_of_vol": fold_of,
         "oof": {v: oof[G == gi] for gi, v in enumerate(vols)}}
    p.write_bytes(pickle.dumps(d))
    return d


if __name__ == "__main__":
    for v in env.ALL_VOLS[:40:5]:
        print(v, env.table(v).half, len(env.table(v).starts()), flush=True)
    get(list(env.FOLDS[0]["train"]))
