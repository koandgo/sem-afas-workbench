"""v2_climb shared pieces: stage-1 cross model, cache helpers, inner folds (training volumes only)."""
import hashlib, os, pickle, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import env
from feat import LOGDIFF, SL

CACHE = HERE / "cache"
DIFF = np.r_[LOGDIFF, np.r_[SL["harm"]], SL["scalar"].start, SL["scalar"].start + 1]
EZ, EX, EY = np.eye(3, dtype=int)
CROSS = [2 * EZ, -2 * EZ, 2 * EX, -2 * EX, 2 * EY, -2 * EY]
LNV, KC = 133, 132


def key(vols):
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def inner_folds(train_vols, k=4):
    sv = sorted(train_vols)
    return [(sorted(set(sv) - set(sv[i::k])), sv[i::k]) for i in range(k)]


def cached(name, vols, fn):
    p = CACHE / f"{name}_{key(vols)}.pkl"
    if p.exists():
        d = pickle.loads(p.read_bytes())
        if d["vols"] == sorted(vols):
            return d["obj"]
    obj = fn()
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps({"vols": sorted(vols), "obj": obj}))
    os.replace(tmp, p)
    return obj


def hgb(n=200, lr=0.1, **kw):
    return HistGradientBoostingRegressor(max_iter=n, learning_rate=lr, max_leaf_nodes=31, l2_regularization=1.0, random_state=0, **kw)


def pred3(m, X):
    return np.stack([mm.predict(X) for mm in m], 1)


def x_set(f0, others, ctx):
    return np.hstack([f0] + [o[:, DIFF] - f0[:, DIFF] for o in others] + [ctx])


def s1_data(vols):
    Xs, Ys = [], []
    for v in vols:
        t = env.table(v)
        s = t.starts()
        Xs.append(x_set(t.F[t.rows(s)], [t.F[t.rows(s + p)] for p in CROSS], np.tile(t.context(), (len(s), 1))))
        Ys.append(s.astype(float))
    return np.vstack(Xs), np.vstack(Ys)


def s1_model(vols):
    def fn():
        t0 = time.time()
        X, Y = s1_data(vols)
        ms = []
        for a in range(3):
            ms.append(hgb().fit(X, Y[:, a]))
            print(f"  stage1 [{len(vols)} vols, {len(X)} rows] axis {a} done {time.time() - t0:.0f}s", flush=True)
        return ms
    return cached("s1", vols, fn)
