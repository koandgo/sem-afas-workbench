"""v4 "fast" setting: policy C (night2 P2/P3) in front of the same reorder finish with the walk limit.

    from v4 import ctrl_fast; c = ctrl_fast.make_controller(train_vols)      # cv5 folds only (see below)

Episode (images counted as env.py):
  1-3  start, focus +2, focus -2 (relative to the start)
  4    stage 1: three regressors predict the start's offset u from the two probes (feature differences 0..133 to the
       reference image, plus each image's move from the reference); jump to start - rint(u)  (rint(u) = 0: stay)
  5-6  stage 2 (reference = landing L1): its estimate u gives the side of each stigmator probe: L1 + 2 * s * e_ax,
       s = -1 if rint(u_ax) > 0 else +1 (ax = stig x, stig y)
  7    stage 3 (reference L1, all six images): jump L2 = L1 - rint(u)
  8    stage 4 (reference L2, all seven images): jump L3 = L2 - rint(u)
  A jump that rounds to zero ends the policy ("stay") at the current reference.  Then v4's finish (ctrl.py) starts at the
  last landing with the hint rint(u) - u of the estimate that produced that landing (of stage 1 if nothing moved),
  every policy image counts as already imaged, and the walk limit R = 3 is measured from that landing.
Stage models: P2's recipe (night2/p2_stages.py), rebuilt as files by night2/j6a_fast_train.py for the five cv5 folds
(night2/out/j6/fast_models/stage_f<f>_k<k>.joblib), checked to give P2's held-out predictions exactly (fold 1 stages
1-3 needed P2's exact training rows, see night2/out/j6/section_a.md).  Verified (night2/j6a_realcode.py --fast): equal
to P3's "C + reorder, walk limit 3" on all 25,346 cv5 episodes (85.80% / 14.71) and to the official simulator on 200.  There is no
all-40 version (P2's inner out-of-fold scheme would have to be rerun on all 40 volumes).  Finish models: v4/ctrl.py's.
"""
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V4 = _load("v4_ctrl_for_fast", HERE / "ctrl.py")
V4R, V3 = V4.V4R, V4.V3
FAST = ROOT / "night2" / "out" / "j6" / "fast_models"
ND = 134
E = np.eye(3, dtype=int)
INIT = [(0, 0, 0), (2, 0, 0), (-2, 0, 0)]
ACTS = ["jump", "stig", "jump", "jump"]


def load_stages(train_vols):
    tr = sorted(train_vols)
    out = []
    for k in range(4):
        hit = None
        for f in sorted(FAST.glob(f"stage_f*_k{k}.joblib")):
            m = joblib.load(f)
            if m["train_vols"] == tr:
                hit = m; break
        if hit is None:
            raise FileNotFoundError(f"no stage-{k} model for these training volumes in {FAST} (cv5 folds only)")
        out.append(hit["models"])
    return out


def controller(models, stages, walk_limit=V4.WALK_LIMIT):
    jump, rank, dirs = models["jump"], models["rank"], models["dirs"]
    DIRS, keep, LV, PTHR, env = V4R.DIRS, V4R.keep, V4R.LV, V4R.PTHR, V4R.env

    def ctrl(ep):
        feats = {(0, 0, 0): ep.feat}
        here = [(0, 0, 0)]

        def look(p):
            if p not in feats:
                feats[p] = ep.move_to(*p)
                here[0] = p
            return feats[p]

        try:
            # ---------------- policy C
            imgs = list(INIT)
            for p in imgs:
                look(p)
            r, hint = 0, None
            for k, act in enumerate(ACTS):
                ref = np.array(imgs[r])
                fr = feats[imgs[r]][:ND]
                X = np.hstack([np.r_[(feats[imgs[j]][:ND] - fr).astype(np.float32), (np.array(imgs[j]) - ref).astype(np.float32)]
                               for j in range(len(imgs)) if j != r]).astype(np.float32)[None]
                u = np.array([m.predict(X)[0] for m in stages[k]])
                if k == 0:
                    hint = np.rint(u) - u
                if act == "jump":
                    step = np.rint(u).astype(int)
                    if (step == 0).all():
                        break
                    p = tuple(int(c) for c in ref - step)
                    imgs.append(p); look(p)
                    r = len(imgs) - 1
                    hint = np.rint(u) - u
                else:
                    for ax in (1, 2):
                        sg = -1 if np.rint(u[ax]) > 0 else 1
                        p = tuple(int(c) for c in ref + 2 * sg * E[ax])
                        imgs.append(p); look(p)
            b = imgs[r]
            land = b
            # ---------------- the finish (v4/ctrl.py's, from this landing)
            rejected, first = set(), True
            while True:
                cand = [(d, (b[0] + int(DIRS[d][0]), b[1] + int(DIRS[d][1]), b[2] + int(DIRS[d][2]))) for d in range(6)]
                cand = [(d, p) for d, p in cand if p not in rejected]
                if walk_limit is not None:
                    cand = [(d, p) for d, p in cand if max(abs(p[q] - land[q]) for q in range(3)) <= walk_limit]
                if not cand or ep.steps_remaining <= 1:
                    break
                free = [(d, p) for d, p in cand if p in feats]
                if free:
                    d, p = free[0]
                elif first:
                    d, p = max(cand, key=lambda q: abs(hint[q[0] // 2]) + (10 if (hint[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                    first = False
                else:
                    fb = feats[b][:ND]
                    x = np.full((6, ND), np.nan, np.float32)
                    for kk in range(6):
                        q = (b[0] + int(DIRS[kk][0]), b[1] + int(DIRS[kk][1]), b[2] + int(DIRS[kk][2]))
                        if q in feats:
                            x[kk] = feats[q][:ND] - fb
                    xx = x.reshape(1, 6 * ND)
                    rate = {kk: dirs[kk].predict_proba(xx[:, keep(kk)])[0, 1] for kk, _ in cand}
                    d, p = max(cand, key=lambda q: rate[q[0]])
                fp, fb = look(p), feats[b]
                pr = np.float32(rank.predict_proba(V3.rank_x(fb[None], fp[None], DIRS[d][None]))[0, 1])
                if fp[LV] > fb[LV] and pr > PTHR:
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


def make_controller(train_vols, verbose=True, walk_limit=V4.WALK_LIMIT):
    return controller(V4.fit_models(train_vols, verbose), load_stages(train_vols), walk_limit)
