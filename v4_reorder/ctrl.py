"""v4_reorder controller: v3_clean's probe and jump, with a guided final check.

    python run.py v4_reorder                       (from the repo root; see README)

Same inputs as v3_clean: feat.py columns 0..133 of the images taken in this episode, and the moves made.  No
brightness-level features (134 to 136), no magnification or DAC step, no lattice-edge use.

Method:
  Stage 1 (8 images): exactly v3_clean's.  Start image + six probes at +/-2 on each knob; three regressors predict the
          start's offset from the six probe-minus-start differences; jump there.
  Stage 2: keep a current best B (initially the landing) and test its six one-step neighbours one at a time until all
          six have been rejected, then return to B and stop.  Three changes from v3_clean:
    1. ORDER.  The first neighbour is chosen by the jump's rounding remainder, as in v3_clean.  After that, a
       "direction model" (one classifier per direction) rates how likely the optimum is on each untested side of B,
       from the neighbour-minus-B differences of the neighbours already imaged; the highest-rated side is imaged next.
       Nothing is skipped: the model only orders the checks.  A neighbour that was already imaged is compared first, at
       no cost.
    2. RANKER.  v3_clean's order-blind recipe, but each training pair is weighted 1 / (1 + d)^2, d = the anchor's
       distance from the optimum in single-knob steps, so the last step counts most.
    3. MOVE RULE.  Move to the neighbour if (it is sharper AND the ranker gives P > 0.2), as v3_clean, OR if the ranker
       alone gives P > 0.97.

Measured (finish/fc13_combo.log, table replay): 88.0% exact / 16.46 images on all 40 volumes with the 5 official folds
(v3_clean: 85.2% / 17.85).  Not yet measured with each acquisition day held out.  The weighting power (2) and the two
thresholds were looked at on all 40 volumes; they agree between the choosing and the scoring days (finish/README.md).
The direction model trained on raster-recorded volumes only gives the same result when it only orders the checks
(finish/fc02_skip.py), so the ordering gain is not recording order.
"""
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import joblib
import numpy as np
import env

_spec = importlib.util.spec_from_file_location("v3_clean_ctrl", HERE.parent / "v3_clean" / "ctrl.py")
V3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V3)                # stage 1 and the ranker's pair recipe are v3_clean's

CACHE = HERE / "cache"
E = np.eye(3, dtype=int)
DIRS = np.array([sg * E[ax] for ax in range(3) for sg in (1, -1)])       # +focus, -focus, +stig x, -stig x, +stig y, -stig y
LV, ND = V3.LV, 134
PTHR, PHI = 0.2, 0.97                       # move if (sharper and P > PTHR) or P > PHI
RANK_POWER = 2                              # ranker pair weight 1 / (1 + distance) ** RANK_POWER
G5 = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
W_L1 = {0: 0.31, 1: 0.35 / 6, 2: 0.19 / 18}  # where the jump lands (finish/fc01_patterns.py); the rest shared equally
K_SUB = 24


def keep(d):
    """Columns direction model d sees: the five other neighbours (its own is not imaged yet when it is asked)."""
    return np.r_[0:d * ND, (d + 1) * ND:6 * ND]


# ------------------------------------------------------------------------------------------------------ training data
def rank_data(vols):
    """v3_clean's ranker pairs (ctrl.rank_data) with a weight per pair."""
    X, Y, W = [], [], []
    for v in vols:
        t = env.table(v)
        rA = t.rows(V3.GT)
        FA, lA = t.F[rA], np.abs(V3.GT).sum(1)
        w = 1 / (1 + lA) ** RANK_POWER
        for d in V3.DS:
            B = V3.GT + d
            rB = t.rows(B)
            lB = np.abs(B).sum(1)
            ok = (rB >= 0) & (lB != lA)
            if int(v[-2:]) >= 14:                                   # shell-ordered: only pairs inside one shell
                ok &= np.abs(B).max(1) == np.abs(V3.GT).max(1)
            ok &= t.recorded[np.maximum(rB, 0)]                     # no synthetic margin frames in training
            if ok.any():
                X.append(V3.rank_x(FA[ok], t.F[rB[ok]], np.tile(d, (int(ok.sum()), 1)))); Y.append((lB < lA)[ok]); W.append(w[ok])
    return np.vstack(X), np.concatenate(Y).astype(int), np.concatenate(W)


def dir_data(vols):
    """States for the direction models: B within 2 steps of the optimum, a random subset of its neighbours imaged."""
    rng = np.random.default_rng(0)
    X, B, M, W = [], [], [], []
    for v in vols:
        t = env.table(v)
        rb = t.rows(G5)
        D = np.full((6, len(G5), ND), np.nan, np.float32)
        for d in range(6):
            rn = t.rows(G5 + DIRS[d])
            ok = (rb >= 0) & (rn >= 0)
            D[d, ok] = t.F[rn[ok]][:, :ND] - t.F[rb[ok]][:, :ND]
        w = np.array([W_L1.get(int(k), 0.15 / 100) for k in np.abs(G5).sum(1)])
        for _ in range(K_SUB):
            mask = rng.random((len(G5), 6)) < rng.random((len(G5), 1))         # each state: its own share of neighbours imaged
            x = np.where(mask.T[:, :, None], D, np.nan)
            X.append(x.transpose(1, 0, 2).reshape(len(G5), 6 * ND)); B.append(G5); M.append(mask); W.append(w)
    return np.vstack(X), np.vstack(B), np.vstack(M), np.concatenate(W)


def fit_models(train_vols, verbose=True):
    """Train (or load from cache/) the jump regressors, the ranker and the six direction models."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    tr = sorted(train_vols)
    f = CACHE / f"models_{hashlib.md5(','.join(tr).encode()).hexdigest()[:10]}.joblib"
    if f.exists():
        m = joblib.load(f)
        if m["train_vols"] == tr:
            return m
    CACHE.mkdir(exist_ok=True)
    t0, part = time.time(), [0]
    cost = [1, 1, 1, 1.5] + [2] * 6                      # rough relative cost of the 10 parts, for the time-left estimate

    def say(msg):
        part[0] += 1
        el = time.time() - t0
        if verbose:
            print(f"[v4_reorder] part {part[0]}/10: {msg}; {el:.0f}s elapsed, ~{el / sum(cost[:part[0]]) * sum(cost[part[0]:]):.0f}s left", flush=True)

    if verbose:
        print(f"[v4_reorder] training on {len(tr)} volumes: 3 jump models, the ranker, 6 direction models "
              f"(about 10-15 min on 8 cores; 10 parts)", flush=True)
    X, Y = V3.jump_data(tr)
    jump = []
    for ax in range(3):
        jump.append(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                  random_state=0).fit(X, Y[:, ax]))
        say(f"jump model for knob {ax + 1} ready ({len(Y)} starts)")
    X, Y, W = rank_data(tr)
    if len(Y) > V3.RANK_MAXROWS:
        idx = np.sort(np.random.default_rng(0).choice(len(Y), V3.RANK_MAXROWS, replace=False))
        X, Y, W = X[idx], Y[idx], W[idx]
    rank = HistGradientBoostingClassifier(max_iter=V3.RANK_IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=0, early_stopping=False).fit(X, Y, sample_weight=W)
    say(f"ranker ready ({len(Y)} pairs)")
    X, B, M, W = dir_data(tr)
    dirs = []
    for d in range(6):
        ax, sg = d // 2, (1 if d % 2 == 0 else -1)
        y = (-B[:, ax] * sg > 0).astype(int)                                   # the optimum is on this side of B
        use = ~M[:, d]                                                         # only states where this side is not imaged yet
        dirs.append(HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                   random_state=0, early_stopping=False).fit(X[use][:, keep(d)], y[use], sample_weight=W[use]))
        say(f"direction model {d + 1}/6 ready ({int(use.sum())} states)")
    m = {"jump": jump, "rank": rank, "dirs": dirs, "train_vols": tr}
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump(m, tmp)
    os.replace(tmp, f)
    return m


# ------------------------------------------------------------------------------------------------------ the episode
def controller(models):
    jump, rank, dirs = models["jump"], models["rank"], models["dirs"]

    def ctrl(ep):
        feats = {(0, 0, 0): ep.feat}                     # position relative to the start -> features
        here = [(0, 0, 0)]

        def look(p):
            if p not in feats:
                feats[p] = ep.move_to(*p)
                here[0] = p
            return feats[p]

        try:
            for p in V3.CROSS:
                look(tuple(int(c) for c in p))
            f0 = feats[(0, 0, 0)]
            X = np.hstack([feats[tuple(int(c) for c in p)][V3.DIFF] - f0[V3.DIFF] for p in V3.CROSS]).astype(np.float32)[None]
            u = np.array([m.predict(X)[0] for m in jump])          # predicted offset of the start from the optimum
            b = tuple(int(q) for q in -np.rint(u))
            look(b)
            hint = (-u) - np.array(b)
            rejected, first = set(), True
            while True:
                cand = [(d, (b[0] + int(DIRS[d][0]), b[1] + int(DIRS[d][1]), b[2] + int(DIRS[d][2]))) for d in range(6)]
                cand = [(d, p) for d, p in cand if p not in rejected]
                if not cand or ep.steps_remaining <= 1:
                    break
                free = [(d, p) for d, p in cand if p in feats]
                if free:                                 # already imaged (an old B, a probe): compare at no cost
                    d, p = free[0]
                elif first:                              # first check: the jump's rounding remainder, as v3_clean
                    d, p = max(cand, key=lambda q: abs(hint[q[0] // 2]) + (10 if (hint[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                    first = False
                else:                                    # the untested side the direction model rates highest
                    fb = feats[b][:ND]
                    x = np.full((6, ND), np.nan, np.float32)
                    for k in range(6):
                        q = (b[0] + int(DIRS[k][0]), b[1] + int(DIRS[k][1]), b[2] + int(DIRS[k][2]))
                        if q in feats:
                            x[k] = feats[q][:ND] - fb
                    xx = x.reshape(1, 6 * ND)
                    rate = {k: dirs[k].predict_proba(xx[:, keep(k)])[0, 1] for k, _ in cand}
                    d, p = max(cand, key=lambda q: rate[q[0]])
                fp, fb = look(p), feats[b]
                pr = np.float32(rank.predict_proba(V3.rank_x(fb[None], fp[None], DIRS[d][None]))[0, 1])
                if (fp[LV] > fb[LV] and pr > PTHR) or pr > PHI:
                    rejected.add(b)
                    hint = hint - DIRS[d]
                    b = p
                else:
                    rejected.add(p)
            if here[0] != b:
                ep.move_to(*b)
            ep.stop()
        except env.Done:
            return
    return ctrl


def make_controller(train_vols, verbose=True):
    return controller(fit_models(train_vols, verbose))
