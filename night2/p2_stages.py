"""P2, stage 1: every image is a measurement and a move.  Distance from the optimum after each image.

    python night2/p2_stages.py                    cv5, policies A B C (D if given with --policies), 7 worker processes
    python night2/p2_stages.py --scheme lso       days held out (for P3)
    python night2/p2_stages.py --report           tables from the saved episode arrays (seconds)
    python night2/p2_stages.py --smoke            fold 0 only, 50 boosting rounds (checks the plumbing)

Stage models.  At every stage the controller holds a reference position c (the start, later its latest landing) and
a list of images taken so far at known relative positions.  Three gradient-boosted regressors (one per knob, same
settings as v3_clean's jump) predict c's offset from the optimum from, for every earlier image j (fixed acquisition
order): F[j, 0:134] - F[c, 0:134] and the move p_j - c (the controller's own moves).  Nothing else: no columns
134-136, no context, no absolute position, no synthetic flag.  One model per policy and stage.

Realistic landings (as night/j08_zfirst.py, extended to many stages).  For each outer split, the training volumes are
split 4 ways by volume.  The stage-k inner model for group g trains on the other three groups' trajectories and moves
group g's trajectories one stage on; so every training trajectory at stage k was produced by models that never saw
that volume.  The outer stage-k model trains on all training trajectories and moves the held-out volumes' episodes.

Policies (images counted as env.py: start = image 1, an image at a position already imaged is free):
  A  start, focus +2, focus -2; jump (image 4); re-estimate from all images; jump; ... up to image 8.
  B  start, focus +2; jump (image 3); then as A up to image 8.
  C  as A to the first landing L1 (image 4); then two stigmator probes at L1, one per stigmator, 2 steps toward the
     stage-2 estimate (sign of -u; + when it rounds to 0) (images 5, 6); jump (7); re-estimate, jump (8).
  D  (own policy, added after the fold-0 smoke run showed A and B stall and C's stigmator probes are what helps):
     B's first jump L1 (image 3); two stigmator probes at L1 chosen as in C (images 4, 5); jump (6); jumps (7, 8).
A jump that rounds to zero is a "stay": no image, the episode keeps that position from then on.  A jump or probe
outside the allowed area ends the episode (left area).
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
OUT = HERE / "out" / "p2"
CACHE = OUT / "cache"
ND = 134
E = np.eye(3, dtype=int)
Z2 = 2 * E[0]
MAXIMG = 8
VER = "p2v1"
DAYS = {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": range(14, 16), "08-27": range(16, 18),
        "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}
DATE_OF = {f"vol_{i:02d}": d for d, r in DAYS.items() for i in r}
CHOOSING = ("03-29", "08-24", "10-08", "10-31")

# policy = initial probe offsets (relative to the start) + list of stage actions.  Stage k's reference is the start
# for k = 1, else the latest landing.
POLICIES = {
    "A": dict(init=[Z2, -Z2], acts=["jump"] * 5),
    "B": dict(init=[Z2], acts=["jump"] * 6),
    "C": dict(init=[Z2, -Z2], acts=["jump", "stig", "jump", "jump"]),
    "D": dict(init=[Z2], acts=["jump", "stig", "jump", "jump", "jump"]),
}
SHARE = {("C", 0): ("A", 0), ("C", 1): ("A", 1), ("D", 0): ("B", 0), ("D", 1): ("B", 1)}      # C's first two stages are A's (same inputs, same trajectories)
NAMES = {"A": "A: start, focus +-2, then jump after every image",
         "B": "B: start, focus +2, then jump after every image",
         "C": "C: A's first jump, two stigmator probes at the landing, then jumps",
         "D": "D: B's first jump (image 3), two stigmator probes at the landing, then jumps (landing at image 6)"}


def key(*a):
    return hashlib.md5(repr(a).encode()).hexdigest()[:10]


def splits(scheme):
    import env
    if "+" in scheme:
        return [x for sc in scheme.split("+") for x in splits(sc)]
    if scheme == "r2o":                                   # raster-trained, outward-tested (J1's r2o)
        return [("r2o", [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)])]
    if scheme == "cv5":
        return [(f"f{i}", sorted(f["train"]), sorted(f["val"])) for i, f in enumerate(env.FOLDS)]
    if scheme == "lso":
        return [(d, sorted(v for v in env.ALL_VOLS if DATE_OF[v] != d), sorted(v for v in env.ALL_VOLS if DATE_OF[v] == d)) for d in DAYS]
    raise ValueError(scheme)


# ------------------------------------------------------------------------------------------------ worker: one fit
def stage_X(t, imgs, r):
    """imgs (n, m, 3) absolute positions in acquisition order; r = index of the reference image.
    Returns X (n, (m-1)*(134+3)): for each j != r, F[j,:134]-F[r,:134] and p_j - p_r."""
    ref = imgs[:, r]
    fr = t.F[t.rows(ref)][:, :ND]
    cols = []
    for j in range(imgs.shape[1]):
        if j == r:
            continue
        rows = t.rows(imgs[:, j])
        d = np.full((len(ref), ND), np.nan, np.float32)
        ok = rows >= 0
        d[ok] = t.F[rows[ok]][:, :ND] - fr[ok]
        cols += [d, (imgs[:, j] - ref).astype(np.float32)]
    return np.hstack(cols).astype(np.float32)


def fit_task(task):
    """task: dict(tag, it, r, train={vol: (imgs, active)}, pred={vol: (imgs, active)}).  Returns (tag, {vol: u (n,3)})."""
    import env
    from sklearn.ensemble import HistGradientBoostingRegressor
    f = CACHE / f"{task['tag']}.npz"
    if f.exists():
        z = np.load(f)
        return task["tag"], {v: z[v] for v in z.files}, 0.0
    t0 = time.time()
    X, Y = [], []
    for v, (imgs, act) in task["train"].items():
        t = env.table(v)
        X.append(stage_X(t, imgs[act], task["r"])); Y.append(imgs[act, task["r"]].astype(np.float32))
    X, Y = np.vstack(X), np.vstack(Y)
    ms = [HistGradientBoostingRegressor(max_iter=task["it"], learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                        random_state=0).fit(X, Y[:, ax]) for ax in range(3)]
    out = {}
    for v, (imgs, act) in task["pred"].items():
        t = env.table(v)
        u = np.full((len(imgs), 3), np.nan)
        if act.any():
            Xp = stage_X(t, imgs[act], task["r"])
            u[act] = np.stack([m.predict(Xp) for m in ms], 1)
        out[v] = u
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **out); os.replace(tmp, f)
    return task["tag"], out, time.time() - t0


# ------------------------------------------------------------------------------------------------ trajectories
class Traj:
    """Episodes of one volume under one policy, advanced stage by stage."""

    def __init__(self, t, s, pol):
        self.t, self.n = t, len(s)
        init = [s] + [s + p for p in POLICIES[pol]["init"]]
        self.imgs = np.stack(init, 1).astype(int)                     # (n, m, 3)
        self.taken = np.ones((self.n, len(init)), bool)               # image actually requested (not a dummy)
        self.landing = np.zeros((self.n, len(init)), bool)            # image is a landing
        self.r = 0
        self.active = np.ones(self.n, bool)
        self.left = np.zeros(self.n, bool)
        self.stay = np.full(self.n, -1)                               # stage at which the estimate said "stay"
        self.U = []                                                   # stage predictions (n, 3) each
        self.refs = []                                                # reference index per stage

    def _append(self, pos, mask, is_landing):
        newcol = np.where(mask[:, None], pos, self.imgs[:, self.r])
        self.imgs = np.concatenate([self.imgs, newcol[:, None]], 1)
        self.taken = np.concatenate([self.taken, mask[:, None]], 1)
        self.landing = np.concatenate([self.landing, (mask & is_landing)[:, None]], 1)
        out = mask & ~self.t.in_area(newcol)
        self.left |= out
        self.active &= ~out

    def advance(self, u, act):
        self.U.append(u); self.refs.append(self.r)
        a = self.active.copy()
        ref = self.imgs[:, self.r]
        if act == "jump":
            step = np.zeros((self.n, 3), int)
            step[a] = np.rint(u[a]).astype(int)
            st = a & (step == 0).all(1)
            self.stay[st] = len(self.U) - 1
            self.active &= ~st
            mv = a & ~st
            self._append(ref - step, mv, True)
            self.r = self.imgs.shape[1] - 1
        elif act == "stig":
            for ax in (1, 2):
                sg = np.where(np.rint(np.nan_to_num(u[:, ax])) > 0, -1, 1)   # toward the estimate; + when it rounds to 0
                self._append(ref + 2 * sg[:, None] * E[ax], self.active.copy(), False)
            # reference stays the landing


def events(tr):
    """Per episode and image budget k = 0..MAXIMG (index k): held landing (99 if none yet or left), images charged,
    left-area flag, any charged image synthetic (evaluation only)."""
    n, m = tr.imgs.shape[:2]
    held = np.full((n, MAXIMG + 1, 3), 99, int)
    used = np.zeros((n, MAXIMG + 1), int)
    left = np.zeros((n, MAXIMG + 1), bool)
    synth = np.zeros((n, MAXIMG + 1), bool)
    rows = tr.t.rows(tr.imgs.reshape(-1, 3)).reshape(n, m)
    rec = np.where(rows >= 0, tr.t.recorded[np.maximum(rows, 0)], False)
    for i in range(n):
        seen, cnt, cur, lf, sy = set(), 0, None, False, False
        for j in range(m):
            if not tr.taken[i, j]:
                continue
            p = tuple(tr.imgs[i, j])
            if p not in seen:
                if cnt + 1 > MAXIMG:
                    break
                cnt += 1; seen.add(p)
                if rows[i, j] < 0:
                    lf = True
                elif not rec[i, j]:
                    sy = True
            if tr.landing[i, j] and not lf:
                cur = p
            held[i, cnt:] = cur if (cur is not None and not lf) else (99, 99, 99)
            left[i, cnt:], synth[i, cnt:], used[i, cnt:] = lf, sy, cnt
    return held, used, left, synth


# ------------------------------------------------------------------------------------------------ driver
def run(scheme, pols, it, workers, smoke):
    import env
    from multiprocessing import Pool
    t0 = time.time()
    sp = splits(scheme)
    if smoke:
        sp = sp[:1]
    OUT.mkdir(parents=True, exist_ok=True)
    # state: for every (policy, split, group): {vol: Traj}; group "o" = outer (held-out volumes), 0..3 = inner OOF
    groups = {}
    for name, tr, va in sp:
        groups[name] = {g: [v for j, v in enumerate(tr) if j % 4 == g] for g in range(4)}
        groups[name]["o"] = va
    T = {}
    for pol in pols:
        for name, tr, va in sp:
            for g, vs in groups[name].items():
                for v in vs:
                    t = env.table(v)
                    T[(pol, name, g, v)] = Traj(t, t.starts(), pol)
    nst = {p: len(POLICIES[p]["acts"]) for p in pols}
    total_tasks = sum(n for p, n in nst.items() if True) * len(sp) * 5
    total_tasks -= sum(1 for p in pols for k in range(nst[p]) if (p, k) in SHARE and SHARE[(p, k)][0] in pols) * len(sp) * 5
    print(f"[p2 {scheme}] policies {pols}, {len(sp)} splits, stages {nst}; {total_tasks} fit tasks (3 knobs each) on {workers} "
          f"processes; estimate {total_tasks * 3 * 9 / workers / 60 * it / 200:.0f} min", flush=True)
    done, tsum = 0, 0.0
    with Pool(workers) as pool:
        for k in range(max(nst.values())):
            tasks = []
            for pol in pols:
                if k >= nst[pol] or ((pol, k) in SHARE and SHARE[(pol, k)][0] in pols):
                    continue
                for name, tr, va in sp:
                    r = T[(pol, name, 0, groups[name][0][0])].r
                    for g in list(range(4)) + ["o"]:
                        trv = tr if g == "o" else [v for v in tr if v not in groups[name][g]]
                        assert not set(trv) & set(groups[name][g]), "leakage"
                        tasks.append(dict(tag=f"{VER}_{scheme}_{pol}_k{k}_{name}_g{g}_it{it}{'_smoke' if smoke else ''}", it=it, r=r,
                                          pol=pol, name=name, g=g,
                                          train={v: (T[(pol, name, gg, v)].imgs, T[(pol, name, gg, v)].active)
                                                 for gg in range(4) for v in groups[name][gg] if v in trv},
                                          pred={v: (T[(pol, name, g, v)].imgs, T[(pol, name, g, v)].active) for v in groups[name][g]}))
            meta = {x["tag"]: x for x in tasks}
            for tag, out, dt in pool.imap_unordered(fit_task, tasks):
                x = meta[tag]
                for v, u in out.items():
                    T[(x["pol"], x["name"], x["g"], v)].advance(u, POLICIES[x["pol"]]["acts"][k])
                    for p2 in pols:                                          # shared stage: copy into the dependent policy
                        if (p2, k) in SHARE and SHARE[(p2, k)][0] == x["pol"]:
                            T[(p2, x["name"], x["g"], v)].advance(u, POLICIES[p2]["acts"][k])
                done += 1; tsum += dt
                el = time.time() - t0
                print(f"[p2 {scheme}] stage {k + 1}: {tag} done ({dt:.0f}s); {done}/{total_tasks} tasks, {el:.0f}s elapsed, "
                      f"~{el / done * (total_tasks - done):.0f}s left", flush=True)
            # progress: held-out within-1 of the latest landing per policy
            for pol in pols:
                if k < nst[pol]:
                    ch = np.concatenate([np.where(T[(pol, n_, 'o', v)].active | (T[(pol, n_, 'o', v)].stay >= 0),
                                                  np.abs(T[(pol, n_, 'o', v)].imgs[:, T[(pol, n_, 'o', v)].r]).max(1), 99)
                                         for n_, _, va in sp for v in va])
                    print(f"[p2 {scheme}] after stage {k + 1}, policy {pol} (held-out): reference exact {100 * (ch == 0).mean():.1f}%, "
                          f"within 1 {100 * (ch <= 1).mean():.1f}%, within 2 {100 * (ch <= 2).mean():.1f}%", flush=True)
    # save per-episode arrays (held-out volumes only)
    for sc in scheme.split("+"):
      names = {n_ for n_, _, _ in splits(sc)}
      for pol in pols:
        d = {}
        for name, tr, va in [x for x in sp if x[0] in names]:
            for v in va:
                tj = T[(pol, name, "o", v)]
                held, used, left, synth = events(tj)
                d[f"{v}|s"] = tj.t.starts(); d[f"{v}|imgs"] = tj.imgs; d[f"{v}|taken"] = tj.taken; d[f"{v}|landing"] = tj.landing
                d[f"{v}|U"] = np.stack(tj.U, 1); d[f"{v}|refs"] = np.array(tj.refs); d[f"{v}|stay"] = tj.stay; d[f"{v}|left"] = tj.left
                d[f"{v}|held"] = held; d[f"{v}|used"] = used; d[f"{v}|leftk"] = left; d[f"{v}|synth"] = synth
        np.savez_compressed(OUT / f"p2_{sc}_{pol}{'_smoke' if smoke else ''}.npz", **d)
    print(f"[p2 {scheme}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="cv5")
    ap.add_argument("--policies", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--it", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    if a.report:
        import p2_report
        p2_report.main(a.scheme)
    else:
        run(a.scheme, a.policies, 50 if a.smoke else a.it, a.workers, a.smoke)
