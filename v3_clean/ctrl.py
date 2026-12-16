"""v3_clean controller: the trustworthy entry. No brightness-level features, no acquisition context, no lattice-edge use.

    python run.py v3_clean                         (from the repo root; see README)

Method (same rules as night/live.py and night/j22_final.py finish "b"; this file is a self-contained copy):
  Stage 1 (8 images): start image + six probes, two steps each way on focus, stigmator x and stigmator y.  Three
          gradient-boosted regressors (one per knob) predict the start's offset from the optimum from the six
          probe-minus-start feature differences ONLY (nothing about the start image on its own).  Jump there.
  Stage 2: ring search around B (initially the landing).  B's +/-1 neighbours are imaged one at a time, in the order
          suggested by the jump's rounding residual.  A neighbour replaces B only if it is BOTH sharper (log normalised
          variance, feature 133) AND the ranker gives P(neighbour is closer to the optimum) > 0.2.  When all six
          neighbours of B have been rejected, return to B and stop.

Inputs: feat.py columns 0..133 of the images taken in this episode, and the moves made.  Features 134 (mean brightness)
and 136 (total power) and 135 are never used; neither are magnification or DAC step.

Ranker: one gradient-boosted classifier.  Input = neighbour-minus-current feature differences (134 numbers) and the
move (3 integers).  Trained "order-blind": in the shell-ordered volumes (vol_14..vol_40, recorded from the optimum
outward) only on pairs inside one acquisition shell, where recording order says nothing about distance.  Pairs that
touch a synthetic margin frame are left out of training.

Measured (night/REPORT.md, J22 and J31): 85.2% exact / 17.85 images on all 40 volumes with the 5 official folds;
83.0% / 18.74 with each acquisition day held out; 87.0% on 200 episodes through the official simulator.
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import hashlib
import joblib
import numpy as np
import env

CACHE = HERE / "cache"
E = np.eye(3, dtype=int)
LV = 133                                   # log normalised variance (sharpness)
DIFF = np.r_[0:134]                        # log spectrum, ellipse, cut-off, log normalised variance
Z2, X2, Y2 = 2 * E
CROSS = [Z2, -Z2, X2, -X2, Y2, -Y2]
PTHR = 0.2                                 # ranker threshold, from the overnight sweeps (night/REPORT.md)

# ranker training pairs: anchor within Chebyshev 3 of the optimum, partner at one of 24 relative offsets
GT = np.array([[a, b, c] for a in range(-3, 4) for b in range(-3, 4) for c in range(-3, 4)])
AX6 = [sg * E[ax] for ax in range(3) for sg in (1, -1)]
DIAG12 = [np.array(a * E[i] + b * E[j], int) for i in range(3) for j in range(i + 1, 3) for a in (1, -1) for b in (1, -1)]
DS = AX6 + DIAG12 + [2 * d for d in AX6]
RANK_IT, RANK_MAXROWS = 200, 250000


def _say(msg, t0):
    print(f"[v3_clean] {msg}  ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------ training data
def jump_data(vols):
    """Rows = every start whose six probes stay inside the area. X = six probe-minus-start differences, Y = start offset."""
    X, Y = [], []
    for v in vols:
        t = env.table(v)
        s = t.starts()
        s = s[np.all([t.rows(s + p) >= 0 for p in CROSS], 0)]
        f0 = t.F[t.rows(s)]
        X.append(np.hstack([t.F[t.rows(s + p)][:, DIFF] - f0[:, DIFF] for p in CROSS]).astype(np.float32))
        Y.append(s.astype(np.float32))
    return np.vstack(X), np.vstack(Y)


def rank_x(fa, fb, d):
    """fa, fb (n,137) features of current and partner image; d (n,3) move partner - current."""
    return np.hstack([fb[:, DIFF] - fa[:, DIFF], np.asarray(d, np.float32)]).astype(np.float32)


def rank_data(vols):
    X, Y = [], []
    for v in vols:
        t = env.table(v)
        rA = t.rows(GT)
        FA, lA = t.F[rA], np.abs(GT).sum(1)
        for d in DS:
            B = GT + d
            rB = t.rows(B)
            lB = np.abs(B).sum(1)
            ok = (rB >= 0) & (lB != lA)
            if int(v[-2:]) >= 14:                                   # shell-ordered: only pairs inside one shell
                ok &= np.abs(B).max(1) == np.abs(GT).max(1)
            ok &= t.recorded[np.maximum(rB, 0)]                     # no synthetic margin frames in training
            if ok.any():
                X.append(rank_x(FA[ok], t.F[rB[ok]], np.tile(d, (int(ok.sum()), 1))))
                Y.append((lB < lA)[ok])
    return np.vstack(X), np.concatenate(Y).astype(int)


def fit_models(train_vols, verbose=True):
    """Train (or load from cache/) the three jump regressors and the ranker for one set of training volumes."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    tr = sorted(train_vols)
    f = CACHE / f"models_{hashlib.md5(','.join(tr).encode()).hexdigest()[:10]}.joblib"
    if f.exists():
        m = joblib.load(f)
        if m["train_vols"] == tr:
            return m
    CACHE.mkdir(exist_ok=True)
    t0 = time.time()
    if verbose:
        _say(f"training on {len(tr)} volumes: 3 jump models then the ranker (about 1-2 min each on 8 cores; 4 parts)", t0)
    X, Y = jump_data(tr)
    jump = []
    for ax in range(3):
        jump.append(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                  random_state=0).fit(X, Y[:, ax]))
        if verbose:
            _say(f"part {ax + 1}/4: jump model for knob {ax + 1} ready ({len(Y)} starts)", t0)
    del X, Y
    X, Y = rank_data(tr)
    if len(Y) > RANK_MAXROWS:
        idx = np.sort(np.random.default_rng(0).choice(len(Y), RANK_MAXROWS, replace=False))
        X, Y = X[idx], Y[idx]
    rank = HistGradientBoostingClassifier(max_iter=RANK_IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=0, early_stopping=False).fit(X, Y)
    if verbose:
        _say(f"part 4/4: ranker ready ({len(Y)} pairs)", t0)
    m = {"jump": jump, "rank": rank, "train_vols": tr}
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump(m, tmp)
    os.replace(tmp, f)
    return m


# ------------------------------------------------------------------------------------------------------ the episode
def controller(models):
    jump, rank = models["jump"], models["rank"]

    def ctrl(ep):
        feats = {(0, 0, 0): ep.feat}                     # position relative to the start -> features
        here = [(0, 0, 0)]

        def look(p):
            if p not in feats:
                feats[p] = ep.move_to(*p)
                here[0] = p
            return feats[p]

        try:
            for p in CROSS:
                look(tuple(int(c) for c in p))
            f0 = feats[(0, 0, 0)]
            X = np.hstack([feats[tuple(int(c) for c in p)][DIFF] - f0[DIFF] for p in CROSS]).astype(np.float32)[None]
            u = np.array([m.predict(X)[0] for m in jump])          # predicted offset of the start from the optimum
            b = tuple(int(q) for q in -np.rint(u))
            look(b)
            hint = (-u) - np.array(b)
            rejected = set()
            while True:
                pref, opp = [], []
                for ax in np.argsort(-np.abs(hint)):
                    sg = 1 if hint[ax] >= 0 else -1
                    pref.append((ax, sg)); opp.append((ax, -sg))
                todo = [(ax, sg, (b[0] + sg * E[ax][0], b[1] + sg * E[ax][1], b[2] + sg * E[ax][2])) for ax, sg in pref + opp]
                todo = [q for q in todo if q[2] not in rejected]
                if ep.steps_remaining <= 1 or not todo:
                    break
                ax, sg, p = todo[0]
                fp, fb = look(p), feats[b]
                ok = fp[LV] > fb[LV]
                if ok:
                    ok = rank.predict_proba(rank_x(fb[None], fp[None], (sg * E[ax])[None]))[0, 1] > PTHR
                if ok:
                    rejected.add(b)
                    hint = hint - (np.array(p) - np.array(b))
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
