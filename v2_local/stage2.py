"""Stage 2: near-optimum model that reuses every image of the episode.

Row layout (one row = one decision at the current image):
  current image features | start image diff + start offset rel. to current | 6 cross probes (reduced diffs)
  | H=4 history slots (previous stage-2 images, most recent first: full diff + rel. offset, NaN when absent) | context | k
Heads: 3 regressors (current offset from optimum per axis) + classifier P(current position is the optimum).
Training rows come from simulated finishing trajectories on training volumes: first point = out-of-fold stage-1
landing (70%) or a synthetic near-optimum point (30%), later points = jumps to (noisy) optimum / focus probes / unit steps.
"""
import os, sys, time, pickle
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import env
import stage1 as s1
from feat import SL

DIFF = s1.DIFF
RED = np.r_[SL["radial"], SL["harm"], SL["scalar"].start, SL["scalar"].start + 1]
H = 4
TRAJ = 5
FAST = bool(os.environ.get("V2_FAST"))
IT = 25 if FAST else 100
CFG = {"abs": False, "ctx": True, "leaf": 20, "leaves": 31}
ND = len(DIFF)


def rows(cur, fS, relS, fprobes, hist, ctx, k):
    """cur (n,d); fS (n,d); relS (n,3); fprobes list of 6 (n,d); hist list of H entries (feat (n,d) | None, rel (n,3) | None)."""
    n = len(cur)
    cols = ([cur] if CFG["abs"] else []) + [fS[:, RED] - cur[:, RED], relS]
    cols += [fp[:, RED] - cur[:, RED] for fp in fprobes]
    for j, (f, r) in enumerate(hist):
        sel = DIFF if j == 0 else RED          # full detail only for the most recent previous image
        if f is None:
            cols.append(np.full((n, len(sel) + 3), np.nan, np.float32))
        else:
            cols += [f[:, sel] - cur[:, sel], r]
    cols += ([ctx] if CFG["ctx"] else []) + [np.full((n, 1), k, np.float32)]
    return np.hstack(cols).astype(np.float32)


def gen(vols, oof, seed=0, n_emit=2):
    rng = np.random.default_rng(seed)
    Xs, Ys = [], []
    for v in vols:
        t = env.table(v)
        s = t.starts(); n = len(s)
        land = s - np.rint(oof[v]).astype(int)
        syn = rng.choice(7, (n, 3), p=[.03, .09, .2, .36, .2, .09, .03]) - 3
        use_syn = (rng.random(n) < 0.3) | ~t.in_area(land)
        P = [np.where(use_syn[:, None], syn, land)]
        for k in range(1, TRAJ):
            prev = P[-1]
            a = rng.choice(5, (n, 3), p=[.01, .09, .8, .09, .01]) - 2
            b = prev.copy(); b[:, 0] += rng.choice([-1, 1], n)
            c = prev.copy(); ax = rng.integers(0, 3, n); c[np.arange(n), ax] += rng.choice([-1, 1], n)
            u = rng.random(n)[:, None]
            nxt = np.where(u < 0.45, a, np.where(u < 0.75, b, c))
            P.append(np.clip(nxt, -t.ext, t.ext))
        F = [t.F[t.rows(p)] for p in P]
        fS = t.F[t.rows(s)]; fpr = [t.F[t.rows(s + p)] for p in s1.PROBES]
        ctx = np.tile(t.context(), (n, 1))
        # which k to emit per trajectory: k=0 always + (n_emit-1) random later ones
        emit = np.zeros((n, TRAJ), bool); emit[:, 0] = True
        for i in range(n):
            emit[i, rng.choice(np.arange(1, TRAJ), n_emit - 1, replace=False)] = True
        for k in range(TRAJ):
            m = emit[:, k]
            hist = [(F[k - j][m], (P[k - j] - P[k])[m].astype(np.float32)) if k - j >= 0 else (None, None) for j in range(1, H + 1)]
            Xs.append(rows(F[k][m], fS[m], (s - P[k])[m].astype(np.float32), [f[m] for f in fpr], hist, ctx[m], k))
            Ys.append(P[k][m])
    return np.vstack(Xs), np.vstack(Ys).astype(float)


def fit(X, Y, it=IT, verbose=True, tag=""):
    t0 = time.time()
    kw = dict(max_iter=it, learning_rate=0.15, max_leaf_nodes=CFG["leaves"], min_samples_leaf=CFG["leaf"], l2_regularization=1.0, max_bins=63)
    reg = []
    for a in range(3):
        reg.append(HistGradientBoostingRegressor(**kw).fit(X, Y[:, a]))
        if verbose: print(f"[stage2{tag}] regressor {a + 1}/3 done {time.time() - t0:.0f}s", flush=True)
    clf = HistGradientBoostingClassifier(**kw).fit(X, (np.abs(Y).max(1) == 0).astype(int))
    if verbose: print(f"[stage2{tag}] at-optimum classifier done {time.time() - t0:.0f}s", flush=True)
    return {"reg": reg, "clf": clf}


def predict(m, X):
    if len(X) <= 8:
        return s1.pred(m["reg"], X), 1.0 / (1.0 + np.exp(-s1.raw(m["clf"], X)))
    return np.stack([r.predict(X) for r in m["reg"]], 1), m["clf"].predict_proba(X)[:, 1]


def get(vols, oof, tag, verbose=True):
    vols = sorted(vols)
    p = s1.CACHE / f"stage2_{tag}_{s1.key(vols)}{'_fast' if FAST else ''}.pkl"
    if p.exists():
        d = pickle.loads(p.read_bytes())
        if d["vols"] == vols:
            return d["m"]
    X, Y = gen(vols, oof)
    if verbose: print(f"[stage2 {tag}] data {X.shape}, at-opt frac {np.mean(np.abs(Y).max(1) == 0):.2f} (est. 5-10 min)", flush=True)
    m = fit(X, Y, verbose=verbose, tag=" " + tag)
    p.write_bytes(pickle.dumps({"vols": vols, "m": m}))
    return m
