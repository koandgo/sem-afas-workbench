"""v4: the simple entry.  v3_clean's probe and jump, then the reorder finish, and nothing else.

    from v4 import ctrl; c = ctrl.make_controller(train_vols)       # same interface as v3_clean (env.py)
    c = ctrl.load_final()                                           # the model trained on all 40 volumes (night2/out/j2)

What it is, exactly: the episode code of v4_reorder/ctrl.py (imported, not copied; that file belongs to another chat
and is not edited) run with change 1 of its three changes only:
    1. kept     a direction model orders the six neighbour checks (nothing is skipped; it only chooses the order)
    2. dropped  near-weighted ranker  -> v3_clean's plain order-blind ranker (v3_clean/ctrl.fit_models)
    3. dropped  ranker-alone override -> v4_reorder.PHI is set to 2.0 here, so P > PHI never happens
Walk limit (night2 J4/J6, default R = 3): the finish never checks or accepts a neighbour more than 3 steps (largest offset
on any knob) from the landing.  controller(models, walk_limit=None) gives the old behaviour exactly.  The episode code is
therefore a copy of v4_reorder's (below), not an import; everything else (models, cache lookup) is unchanged.
Move rule: the neighbour is sharper (feature 133) AND the ranker gives P > 0.2 (v3_clean's).  Direction models:
finish/fc02_skip.fit_dir_models, training set "all" (the same recipe and seed as v4_reorder.dir_data).
Inputs: feat.py columns 0..133 of images taken in this episode and the moves made.  No brightness features 134-136,
no magnification or DAC step, no volume id, no absolute position.  Same models and episodes as J1's controller B
(night2/out/j1): 87.2% exact / 16.55 images (cv5), 84.9% / 16.98 (days held out), 75.8% / 19.08 (raster -> outward).

Model files are looked up (read only) in v3_clean/cache, finish/cache and night2/out/j1/cache by the md5 key of the
sorted training volumes; anything missing is trained and written to v4/cache (about 15 min on 8 cores).
"""
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))
import joblib
import numpy as np


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V4R = _load("v4_reorder_ctrl_for_v4", ROOT / "v4_reorder" / "ctrl.py")      # its own private copy of the module
V4R.PHI = 2.0                                                                 # change 3 off: P never exceeds 2
V3 = V4R.V3                                                                   # v3_clean/ctrl.py (jump, plain ranker)
sys.path.insert(0, str(ROOT / "v3_clean"))
FC02 = _load("fc02_skip_for_v4", ROOT / "finish" / "fc02_skip.py")
CACHE = HERE / "cache"
LOOK = {"models": [ROOT / "v3_clean" / "cache", ROOT / "night2" / "out" / "j1" / "cache", CACHE],
        "dir_all": [ROOT / "finish" / "cache", ROOT / "night2" / "out" / "j1" / "cache", CACHE]}
FINAL = ROOT / "night2" / "out" / "j2" / "final_model" / "v4_all40.joblib"


def key(vols):
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def _find(kind, tr):
    for d in LOOK[kind]:
        f = d / f"{kind}_{key(tr)}.joblib"
        if f.exists():
            return f
    return None


def fit_models(train_vols, verbose=True, out=None):
    """Jump regressors + plain ranker (v3_clean recipe) and six direction models (fc02 recipe) for these training volumes.
    Cached files are read where they exist; missing parts are trained and written to `out` (default v4/cache)."""
    tr = sorted(train_vols)
    out = Path(out) if out else CACHE
    t0 = time.time()
    f = _find("models", tr)
    if f is None:
        old = V3.CACHE
        V3.CACHE = out                                    # v3_clean.fit_models writes only here
        try:
            m3 = V3.fit_models(tr, verbose)
        finally:
            V3.CACHE = old
    else:
        m3 = joblib.load(f)
    assert m3["train_vols"] == tr
    f = _find("dir_all", tr)
    if f is None:
        old = FC02.CACHE
        FC02.CACHE = out                                  # fc02.fit_dir_models writes only here
        out.mkdir(parents=True, exist_ok=True)
        try:
            dirs = FC02.fit_dir_models(tr, "all", t0, (lambda msg: print(f"[v4] {msg}; {time.time() - t0:.0f}s elapsed", flush=True))
                                       if verbose else (lambda msg: None))
        finally:
            FC02.CACHE = old
    else:
        dirs = joblib.load(f)
    return {"jump": m3["jump"], "rank": m3["rank"], "dirs": dirs, "train_vols": tr}


WALK_LIMIT = 3          # J4: the finish never checks or accepts a position more than 3 steps (largest offset on any knob)
                        # from the landing; such neighbours count as unavailable (no image is spent on them)


def controller(models, walk_limit=WALK_LIMIT):
    """The episode.  A copy of v4_reorder/ctrl.controller (that file is not edited) with PHI off and one addition:
    `walk_limit` R.  A neighbour p of the current best is a candidate only if max_k |p_k - landing_k| <= R (J4's rule,
    night2/j3_stop.py `inbox`).  walk_limit=None is v4_reorder's code line for line (the old v4 behaviour)."""
    jump, rank, dirs = models["jump"], models["rank"], models["dirs"]
    DIRS, keep, LV, ND, PTHR, env = V4R.DIRS, V4R.keep, V4R.LV, V4R.ND, V4R.PTHR, V4R.env
    PHI = V4R.PHI                                        # 2.0 (set above): the ranker-alone override never fires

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
            land = b
            look(b)
            hint = (-u) - np.array(b)
            rejected, first = set(), True
            while True:
                cand = [(d, (b[0] + int(DIRS[d][0]), b[1] + int(DIRS[d][1]), b[2] + int(DIRS[d][2]))) for d in range(6)]
                cand = [(d, p) for d, p in cand if p not in rejected]
                if walk_limit is not None:
                    cand = [(d, p) for d, p in cand if max(abs(p[k] - land[k]) for k in range(3)) <= walk_limit]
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


def make_controller(train_vols, verbose=True, walk_limit=WALK_LIMIT):
    return controller(fit_models(train_vols, verbose), walk_limit)


def load_final(path=FINAL, walk_limit=WALK_LIMIT):
    """Controller from the model trained on all 40 volumes (night2/j2_final.py writes it)."""
    m = joblib.load(path)
    return controller(m, walk_limit)
