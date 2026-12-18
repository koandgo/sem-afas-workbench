"""Their v4 entry under the shared rules, for a head-to-head with our Bayesian search.

    .venv/Scripts/python.exe local/v4_fair.py train DAY       # DAY = one of their 7 recording days (03-29 ... 10-31), or all40
    .venv/Scripts/python.exe local/v4_fair.py fastgym DAY     # that day's samples, our non-edge starts, 25 images
    .venv/Scripts/python.exe local/v4_fair.py mos2            # MoS2 STEM series with the all-40 model
    .venv/Scripts/python.exe local/v4_fair.py deepfocus       # DeepFocus fields with the all-40 model

Their code (local/v4_run = jmgerac/night-survey; v4/ctrl.py, v3_clean, finish/fc02) is imported, not edited.  What changes,
and nothing else:
 1. No simulated off-grid frames anywhere.  Their features are set to missing in every table, in training and in runs.
 2. The jump model is trained only on starts whose six probes are all recorded (their recipe otherwise).  In a run, if a
    probe is refused the jump has no inputs, so it is skipped and the finish starts from the sharpest image so far by their
    own sharpness (feature 133).  The same if the jump lands on an unrecorded setting.  So the model never learns what a
    refusal means, and can't read edges from it.
 3. A refused setting costs one image and returns nothing; the run goes on (their replay ended it, or served a fake frame).
 4. Going back to the chosen image costs one image only if the last recorded image isn't it (the rule our search uses).
 5. Training uses only samples recorded on other days (their 7 recording days, each held out in turn).  MoS2 and DeepFocus
    use the model trained on all 40 FASTGym samples.
Their ranker and direction models keep their recipe; with the simulated frames missing they can't tell an edge from a
neighbour that hasn't been imaged.  Their features 0-133 don't change when an image is multiplied by a constant, so the
'brightness left in' and 'divided out' runs of v4 are the same run.
"""
import csv, importlib.util, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE / "v4_run"
sys.path[:0] = [str(REPO)]
import numpy as np
import env

OUT = HERE.parent / "outputs" / "v4_fair"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)

_init = env.Table.__init__
def _table_init(self, vid):                                   # 1: simulated margin frames -> missing
    _init(self, vid)
    self.F = self.F.copy()
    self.F[~self.recorded] = np.nan
env.Table.__init__ = _table_init

spec = importlib.util.spec_from_file_location("v4_ctrl", REPO / "v4" / "ctrl.py")
V4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V4)
V3, V4R = V4.V3, V4.V4R
V4.LOOK = {"models": [CACHE], "dir_all": [CACHE]}             # never pick up a model trained with simulated frames
_jump_data = V3.jump_data
def _jump_data_recorded(vols):                                # 2: only starts whose six probes are recorded
    X, Y = _jump_data(vols)
    ok = np.isfinite(X).all(1)
    return X[ok], Y[ok]
V3.jump_data = _jump_data_recorded

DAYS = {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": range(14, 16), "08-27": range(16, 18),
        "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}      # their night2/g2_pixrank.py
ALL = [f"vol_{i:02d}" for i in range(1, 41)]
LIMIT = 25


def train_vols(day):
    return ALL if day == "all40" else [v for v in ALL if int(v[-2:]) not in DAYS[day]]


def models(day):
    return V4.fit_models(train_vols(day), verbose=True, out=CACHE)


class Ep:
    """Recorded images only.  F: features per row; rows(offsets) -> row or -1; offsets are from the labelled best."""

    def __init__(self, F, rows, start, lim=LIMIT):
        self.F, self.rows, self.s, self.lim = F, rows, tuple(start), lim
        self.steps, self.abs, self.refused = 1, tuple(start), 0
        self.feat = F[rows(self.s)]
        self.nan = np.full(F.shape[1], np.nan, np.float32)

    @property
    def steps_remaining(self):
        return max(0, self.lim - self.steps)

    def move_to(self, rz, rx, ry):
        if self.steps >= self.lim:
            raise env.Done
        t = (self.s[0] + int(rz), self.s[1] + int(rx), self.s[2] + int(ry))
        self.steps += 1
        r = self.rows(t)
        if r < 0 or not np.isfinite(self.F[r][V3.LV]):
            self.refused += 1
            return self.nan
        self.abs = t
        return self.F[r]

    def stop(self):
        pass


def controller(m, walk_limit=V4.WALK_LIMIT):
    """v4/ctrl.controller line for line, with the refusal handling of points 2-4 above (marked 'fair')."""
    jump, rank, dirs = m["jump"], m["rank"], m["dirs"]
    DIRS, keep, LV, ND, PTHR, PHI = V4R.DIRS, V4R.keep, V4R.LV, V4R.ND, V4R.PTHR, V4R.PHI

    def ctrl(ep):
        feats = {(0, 0, 0): ep.feat}
        here = [(0, 0, 0)]
        info = {"jumped": 0, "landed_refused": 0}

        def look(p):
            if p not in feats:
                feats[p] = ep.move_to(*p)
                if np.isfinite(feats[p][LV]):              # fair: only a recorded image moves 'here'
                    here[0] = p
            return feats[p]

        def sharpest():
            return max((q for q in feats if np.isfinite(feats[q][LV])), key=lambda q: feats[q][LV])

        try:
            for p in V3.CROSS:
                look(tuple(int(c) for c in p))
            f0 = feats[(0, 0, 0)]
            X = np.hstack([feats[tuple(int(c) for c in p)][V3.DIFF] - f0[V3.DIFF] for p in V3.CROSS]).astype(np.float32)[None]
            first = True
            if np.isfinite(X).all():
                u = np.array([j.predict(X)[0] for j in jump])
                b = tuple(int(q) for q in -np.rint(u))
                land = b
                look(b)
                hint = (-u) - np.array(b)
                info["jumped"] = 1
                if not np.isfinite(feats[b][LV]):          # fair: landed on an unrecorded setting
                    info["landed_refused"] = 1
                    b = land = sharpest(); hint = np.zeros(3); first = False
            else:                                          # fair: a probe was refused, no jump
                b = land = sharpest(); hint = np.zeros(3); first = False
            rejected = set()
            while True:
                cand = [(d, (b[0] + int(DIRS[d][0]), b[1] + int(DIRS[d][1]), b[2] + int(DIRS[d][2]))) for d in range(6)]
                cand = [(d, p) for d, p in cand if p not in rejected]
                if walk_limit is not None:
                    cand = [(d, p) for d, p in cand if max(abs(p[k] - land[k]) for k in range(3)) <= walk_limit]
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
        except env.Done:
            pass
        return b, info
    return ctrl


def run(F, rows, starts, ctrl):
    """One run per start: answer = the image the controller chose and returned to."""
    res = []
    for s in starts:
        ep = Ep(F, rows, s)
        b, info = ctrl(ep)
        ans = tuple(ep.s[k] + b[k] for k in range(3))
        res.append(dict(start=[int(c) for c in s], right=int(ans == (0, 0, 0)), images=int(ep.steps), refused=int(ep.refused),
                        answer=[int(c) for c in ans], **info))
    return res


def fastgym(day):
    c = controller(models(day))
    starts = {}
    for r in csv.DictReader(open(HERE.parent / "outputs" / "fixed_starts_inner.csv", encoding="utf-8")):
        starts.setdefault(r["volume_id"], []).append((int(r["iz"]), int(r["ix"]), int(r["iy"])))
    out = {}
    for i in DAYS[day]:
        v = f"vol_{i:02d}"
        t = env.table(v)
        S = [tuple(a - h for a, h in zip(ix, t.half)) for ix in starts[v]]
        out[v] = run(t.F, lambda o, t=t: int(t.rows([o])[0]), S, c)
        print(f"{v}: {100 * np.mean([r['right'] for r in out[v]]):.1f}% in {np.mean([r['images'] for r in out[v]]):.1f}", flush=True)
    json.dump(out, open(OUT / f"fastgym_{day}.json", "w"))


def lattice(off, F):
    """rows() for a set of recorded offsets (anything else is refused)."""
    idx = {tuple(int(c) for c in o): i for i, o in enumerate(off)}
    return lambda o: idx.get(tuple(int(c) for c in o), -1)


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    if mode == "train":
        m = models(sys.argv[2])
        print("trained", sys.argv[2], f"[{time.time() - t0:.0f}s]")
    elif mode == "fastgym":
        fastgym(sys.argv[2])
        print(f"[{time.time() - t0:.0f}s]")
    elif mode == "mos2":
        z = np.load(HERE.parent / "outputs" / "mos2" / "v4_features.npz")
        off, F = z["off"].astype(int), z["F"].astype(np.float32)
        c = controller(models("all40"))
        inner = [tuple(o) for o in off if np.abs(o).max() <= 2]
        res = {"inner": run(F, lattice(off, F), inner, c), "all": run(F, lattice(off, F), [tuple(o) for o in off], c)}
        json.dump(res, open(OUT / "mos2.json", "w"))
        for k, r in res.items():
            print(k, f"{100 * np.mean([x['right'] for x in r]):.1f}% in {np.mean([x['images'] for x in r]):.1f}, "
                     f"jumped {100 * np.mean([x['jumped'] for x in r]):.0f}%")
