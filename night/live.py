"""The "new" controller (no stencil) as live code: real models called on the images of the current episode.

    make_controller(train_vols) -> ctrl(ep)      ep is env.TableEp or env.OfficialEp (see ../env.py)

Method: start image, six probes (two steps each way on focus, stigmator x, stigmator y), a jump to the predicted
optimum, then the six-neighbour ring: move to a neighbour only if it is sharper (log normalised variance) AND the
order-blind difference-only ranker gives it more than 0.2. Same rules as j22_final finish "b"; the search itself is
nlib.ring, driven here through an adapter, so replay and live run share one implementation.

Inputs used: features of images taken in this episode (feat.py columns 0..133 only: no brightness level, no
acquisition context) and the moves made. Nothing else.

Models (cached in cache/live_<key>.joblib, keyed by the training volumes):
  jump    3 gradient-boosted regressors, one per knob; input = the six probe-minus-start feature differences
  ranker  1 gradient-boosted classifier; input = neighbour-minus-current feature difference and the step taken;
          trained order-blind (in shell-ordered volumes only on pairs inside one acquisition shell)
"""
import os
import time
import joblib
import numpy as np
import nlib as L
from nlib import env
import j06_ranker as J6

PAT = [tuple(int(c) for c in p) for p in L.PATTERNS["cross2"]]
CFG = {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.2, "need_sharper": True}
TIMES = {"jump": [], "rank": []}                      # seconds per model call, filled while a controller runs


def model_file(train_vols):
    return L.CACHE / f"live_{L._key(sorted(train_vols), 200)}.joblib"


def fit_models(train_vols, verbose=False):
    """Train (or load) the jump and the ranker for one set of training volumes."""
    tr = sorted(train_vols)
    f = model_file(tr)
    if f.exists():
        return joblib.load(f)
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    jump = []
    for ax in range(3):
        L.s1_fit_task(("cross2", "diffonly", tr, [], ax, 200, False))          # trains and caches, or finds the overnight model
        jump.append(joblib.load(L.CACHE / f"s1_cross2_diffonly_{L._key(tr, 200, False)}_{ax}.joblib"))
        if verbose:
            print(f"    jump model {ax + 1}/3 ready ({time.time() - t0:.0f}s)", flush=True)
    X, Y = J6.pair_data(tr, "diff_ob")
    if len(Y) > J6.MAXROWS:                                                    # same subsample as j06_ranker.fit_task
        idx = np.sort(np.random.default_rng(0).choice(len(Y), J6.MAXROWS, replace=False))
        X, Y = X[idx], Y[idx]
    rank = HistGradientBoostingClassifier(max_iter=J6.IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=0, early_stopping=False).fit(X, Y)
    if verbose:
        print(f"    ranker ready ({time.time() - t0:.0f}s)", flush=True)
    m = {"jump": jump, "rank": rank, "train_vols": tr}
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump(m, tmp); os.replace(tmp, f)
    return m


class _Grow:
    def __init__(self):
        self.v = []

    def __getitem__(self, i):
        return self.v[i]


class _Ranker:
    """Looks like the replay's table pp[row, knob, direction], but calls the model on this episode's images."""

    def __init__(self, live, model):
        self.live, self.m, self.memo = live, model, {}

    def __getitem__(self, key):
        rb, ax, si = key
        if key not in self.memo:
            lv = self.live
            b = lv.pos[rb]
            d = (1 if si == 0 else -1) * L.E[ax]
            fa, fb = lv.feats[b], lv.feats[(b[0] + int(d[0]), b[1] + int(d[1]), b[2] + int(d[2]))]
            t0 = time.perf_counter()
            self.memo[key] = float(self.m.predict_proba(J6.feats(fa[None], fb[None], d[None], "diff"))[0, 1])
            TIMES["rank"].append(time.perf_counter() - t0)
        return self.memo[key]


class Live:
    """Adapter so nlib.ring drives a real episode. Positions are relative to the episode's start."""

    def __init__(self, ep, rank):
        self.ep, self.lv = ep, _Grow()
        self.V = type("V", (), {})()
        self.V.crit, self.V.aux = {"lv": self.lv}, {"pp_rank": _Ranker(self, rank)}
        self.imgs, self.feats, self.pos, self.abs = {}, {}, [], (0, 0, 0)
        self._add((0, 0, 0), ep.feat)

    def _add(self, p, f):
        self.imgs[p] = len(self.pos); self.pos.append(p); self.lv.v.append(float(f[L.LV])); self.feats[p] = f

    left = property(lambda self: self.ep.steps_remaining)
    steps = property(lambda self: self.ep.steps)

    def move(self, p):
        try:
            f = self.ep.move_to(*p)
        except env.Done:
            raise L.Done
        self.abs = p
        self._add(p, f)
        return self.imgs[p]

    def look(self, p):
        return self.imgs[p] if p in self.imgs else self.move(p)

    def stop(self):
        self.ep.stop()


def controller(models):
    jump, rank = models["jump"], models["rank"]

    def ctrl(ep):
        lv = Live(ep, rank)
        try:
            for p in PAT:
                lv.move(p)
            f0 = lv.feats[(0, 0, 0)]
            X = np.hstack([lv.feats[p][L.DIFF] - f0[L.DIFF] for p in PAT]).astype(np.float32)[None]
            t0 = time.perf_counter()
            u = np.array([m.predict(X)[0] for m in jump])                      # predicted offset of the start from the optimum
            TIMES["jump"].append(time.perf_counter() - t0)
            c = tuple(int(q) for q in -np.rint(u))
            lv.look(c)
            L.ring(lv, c, (-u) - np.array(c), CFG)
        except L.Done:
            return
    return ctrl


def make_controller(train_vols):
    return controller(fit_models(train_vols))
