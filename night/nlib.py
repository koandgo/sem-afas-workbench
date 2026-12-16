"""Overnight survey: shared library (data, clean feature sets, cached training, fast replay, stats, markdown helpers).

CLEAN PROTOCOL (the default for every experiment; see REPORT.md "Dataset quirks"):
  * no brightness-level features: f134 (mean/255) and f136 (log total power) are never model inputs or criteria;
  * no acquisition context (magnification / DAC step) as a model input (it fingerprints sessions and lattice size);
  * no policy that infers the lattice edge / absolute position.
The "legacy" arm reproduces v2_stencil exactly (it uses all of the above) and exists only as the reference/audit.
"""
import os
import sys
import time
import json
import hashlib
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import env  # noqa: E402

OUT = HERE / "out"
CACHE = HERE / "cache"
for _d in (OUT, CACHE, OUT / "s1", OUT / "pairtables"):
    _d.mkdir(parents=True, exist_ok=True)

E = np.eye(3, dtype=int)
LV = 133
DIFF = np.r_[0:134]                     # same as base_gbm.DIFF: log spectrum, ellipse, kc, log normalised variance
ALLF = np.arange(137)
BRIGHT = [134, 136]                     # brightness-level features (not gain invariant) -> excluded when clean
F0 = {"legacy": ALLF, "nobright": np.setdiff1d(ALLF, BRIGHT), "noctx": ALLF, "clean": np.setdiff1d(ALLF, BRIGHT)}
CTX = {"legacy": True, "nobright": True, "noctx": False, "clean": False}
# extra clean arms for the jump model (J11): what the model is told about the START image itself
F0.update({"diffonly": np.array([], int), "shape": np.r_[116:134], "shapelite": np.r_[116:132]})
CTX.update({"diffonly": False, "shape": False, "shapelite": False})
SMALL_LEG = np.r_[np.arange(0, 20), np.arange(116, 132), 132, 133, 135, 136]
SMALL_CLEAN = np.r_[np.arange(0, 20), np.arange(116, 132), 132, 133, 135]
WEAK8 = ["vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_36", "vol_38"]

DATES = {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": range(14, 16), "08-27": range(16, 18),
         "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}
DATE_OF = {f"vol_{i:02d}": d for d, r in DATES.items() for i in r}


def splits(scheme):
    """List of (name, train_vols, val_vols). cv5 = official folds; lso = leave one acquisition date out."""
    if scheme == "cv5":
        return [(f"f{i}", sorted(f["train"]), sorted(f["val"])) for i, f in enumerate(env.FOLDS)]
    if scheme == "lso":
        return [(d, sorted(v for v in env.ALL_VOLS if DATE_OF[v] != d), sorted(v for v in env.ALL_VOLS if DATE_OF[v] == d)) for d in DATES]
    if scheme == "xp":      # cross-protocol: vol_01-13 were recorded in raster order, vol_14-40 from the optimum outward
        ra, sh = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
        return [("raster", ra, sh), ("shell", sh, ra)]
    raise ValueError(scheme)


def split_of(scheme):
    return {v: (n, tr) for n, tr, va in splits(scheme) for v in va}


Z2, X2, Y2 = 2 * E
PATTERNS = {
    "cross2": [Z2, -Z2, X2, -X2, Y2, -Y2],
    "z2": [Z2, -Z2],
    "zp": [Z2],
    "xy2": [X2, -X2, Y2, -Y2],
    "xy2_zp": [Z2, X2, -X2, Y2, -Y2],
    "z2_xp_yp": [Z2, -Z2, X2, Y2],
    "z2_xm_ym": [Z2, -Z2, -X2, -Y2],
    "zp_xp_yp": [Z2, X2, Y2],
    "z2_x2_yp": [Z2, -Z2, X2, -X2, Y2],
    "cross1": [E[0], -E[0], E[1], -E[1], E[2], -E[2]],
    "cross3": [3 * E[0], -3 * E[0], 3 * E[1], -3 * E[1], 3 * E[2], -3 * E[2]],
    "z2_xy3": [Z2, -Z2, 3 * E[1], -3 * E[1], 3 * E[2], -3 * E[2]],
    "z2_xy1": [Z2, -Z2, E[1], -E[1], E[2], -E[2]],
    "z3_xy2": [3 * E[0], -3 * E[0], X2, -X2, Y2, -Y2],
    "z2_dd": [Z2, -Z2, X2 + Y2, -X2 - Y2],
    "z2_d4": [Z2, -Z2, X2 + Y2, -X2 - Y2, X2 - Y2, -X2 + Y2],
    "tetra": [Z2 + X2 + Y2, Z2 - X2 - Y2, -Z2 + X2 - Y2, -Z2 - X2 + Y2],
    "zp_dd": [Z2, X2 + Y2, -X2 - Y2],
    "cross2_dd": [Z2, -Z2, X2, -X2, Y2, -Y2, X2 + Y2, -X2 - Y2],
}
PATTERNS = {k: [np.asarray(p, int) for p in v] for k, v in PATTERNS.items()}


# ----------------------------------------------------------------------------------------------- progress / parallel
class Prog:
    """Progress lines with elapsed time and ETA (every step shows how much is left)."""

    def __init__(self, total, tag):
        self.n, self.total, self.tag, self.t0 = 0, total, tag, time.time()

    def tick(self, msg=""):
        self.n += 1
        el = time.time() - self.t0
        left = el / self.n * (self.total - self.n)
        print(f"[{self.tag}] {self.n}/{self.total} {msg}  elapsed {el:.0f}s  ~{left:.0f}s left", flush=True)


def pmap(fn, tasks, workers, tag):
    """Unordered parallel map with progress. fn must be a module-level function; returns list of results."""
    from multiprocessing import Pool
    tasks = list(tasks)
    pr, res = Prog(len(tasks), tag), []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            res.append(fn(t)); pr.tick()
        return res
    with Pool(min(workers, len(tasks))) as p:
        for r in p.imap_unordered(fn, tasks):
            res.append(r); pr.tick()
    return res


def ncpu():
    return max(1, (os.cpu_count() or 2))


# ----------------------------------------------------------------------------------------------- stage 1 (the jump)
def s1_legal(t, starts, pattern):
    return np.all([t.rows(starts + p) >= 0 for p in pattern], 0)


def s1_X(t, starts, pattern, arm):
    f0 = t.F[t.rows(starts)]
    cols = [f0[:, F0[arm]]]
    for p in pattern:
        cols.append(t.F[t.rows(starts + p)][:, DIFF] - f0[:, DIFF])
    if CTX[arm]:
        cols.append(np.tile(t.context(), (len(starts), 1)))
    return np.hstack(cols).astype(np.float32)


def s1_data(vols, pattern, arm, interior_only=False):
    X, Y, G = [], [], []
    for v in vols:
        t = env.table(v)
        s = t.starts()
        ok = s1_legal(t, s, pattern)
        if interior_only:                      # no probe lands on a synthetic margin frame
            ok &= np.all([t.recorded[np.maximum(t.rows(s + p), 0)] & (t.rows(s + p) >= 0) for p in pattern], 0)
        s = s[ok]
        X.append(s1_X(t, s, pattern, arm)); Y.append(s.astype(np.float32)); G += [v] * len(s)
    return np.vstack(X), np.vstack(Y), np.array(G)


def hgb_reg(it=200):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=it, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)


def _key(*a):
    return hashlib.md5(json.dumps(a, sort_keys=True, default=str).encode()).hexdigest()[:12]


def s1_fit_task(task):
    """task = (pattern_name, arm, train_vols, val_vols, axis, it, interior_only). Trains one axis, returns predictions on
    val_vols for ALL starts (illegal starts get NaN). Model cached in night/cache (never in v2_stencil/cache)."""
    import joblib
    pname, arm, tr, va, ax, it, interior = task
    pat = PATTERNS[pname]
    f = CACHE / f"s1_{pname}_{arm}_{_key(tr, it, interior)}_{ax}.joblib"
    if f.exists():
        m = joblib.load(f)
    else:
        X, Y, _ = s1_data(tr, pat, arm, interior)
        m = hgb_reg(it).fit(X, Y[:, ax])
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        joblib.dump(m, tmp); os.replace(tmp, f)
    out = {}
    for v in va:
        t = env.table(v)
        s = t.starts()
        ok = s1_legal(t, s, pat)
        u = np.full(len(s), np.nan, np.float64)
        if ok.any():
            u[ok] = m.predict(s1_X(t, s[ok], pat, arm))
        out[v] = u
    return (pname, arm, ax, out)


def s1_file(scheme, pname, arm, tag=""):
    return OUT / "s1" / f"{scheme}__{pname}__{arm}{tag}.npz"


def s1_run(scheme, pnames, arms, it=200, interior=False, workers=None, tag=""):
    """Train + predict held-out for every (pattern, arm) under a split scheme. Saves out/s1/<scheme>__<pattern>__<arm>.npz
    with <vol>_u (n_starts, 3) = predicted offset of the start from the optimum (NaN where a probe leaves the area)."""
    todo = [(p, a) for p in pnames for a in arms if not s1_file(scheme, p, a, tag).exists()]
    tasks = [(p, a, tr, va, ax, it, interior) for p, a in todo for _, tr, va in splits(scheme) for ax in range(3)]
    if not tasks:
        return
    res = pmap(s1_fit_task, tasks, workers or max(1, ncpu() // 2), f"s1 {scheme}{tag}")
    for p, a in todo:
        d = {}
        for pn, ar, ax, out in res:
            if (pn, ar) == (p, a):
                for v, u in out.items():
                    d.setdefault(v, np.full((len(u), 3), np.nan, np.float64))[:, ax] = u
        np.savez(s1_file(scheme, p, a, tag), **{f"{v}_u": u for v, u in d.items()})


def s1_load(scheme, pname, arm, tag=""):
    z = np.load(s1_file(scheme, pname, arm, tag))
    return {k[:-2]: z[k] for k in z.files}


def landing(v, u):
    """Absolute landing position per start (optimum = 0): start - round(u). NaN rows -> (99,99,99)."""
    s = env.table(v).starts()
    ok = ~np.isnan(u).any(1)
    land = np.full(s.shape, 99, int)
    land[ok] = s[ok] - np.rint(u[ok]).astype(int)
    return land, ok


# ----------------------------------------------------------------------------------------------- pair / tri classifiers
RTR = 3
GT = np.array([[a, b, c] for a in range(-RTR, RTR + 1) for b in range(-RTR, RTR + 1) for c in range(-RTR, RTR + 1)])


def xp(fb, fp, sign, ctx, arm):
    sm = SMALL_LEG if arm in ("legacy", "noctx") else SMALL_CLEAN
    cols = [fb[:, sm], fp[:, sm] - fb[:, sm], np.asarray(sign, float)[:, None]]
    if CTX[arm]:
        cols.append(ctx)
    return np.hstack(cols)


def pair_data(vols, ax, arm):
    """Adjacent pairs (B, B + s*e_ax) for B within Chebyshev RTR of the optimum. y2 = step moved toward the optimum on
    this axis; y3 = 0 toward, 1 B is AT the optimum coordinate on this axis, 2 optimum is on the other side."""
    X, Y2, Y3 = [], [], []
    for v in vols:
        t = env.table(v)
        fb = t.F[t.rows(GT)]
        ctx = np.tile(t.context(), (len(GT), 1))
        for sg in (1, -1):
            X.append(xp(fb, t.F[t.rows(GT + sg * E[ax])], np.full(len(GT), sg), ctx, arm))
            b = GT[:, ax]
            tow = np.abs(b + sg) < np.abs(b)
            Y2.append(tow.astype(int)); Y3.append(np.where(tow, 0, np.where(b == 0, 1, 2)))
    return np.vstack(X), np.concatenate(Y2), np.concatenate(Y3)


def pair_fit_task(task):
    """task = (arm, split_name, train_vols, val_vols, ax). Fits binary + 3-class models, returns per-val-volume tables
    pp[row, sidx] and tri[row, sidx, 3] for this axis (sidx 0 = +1 step, 1 = -1 step); NaN where the neighbour is outside."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    arm, sname, tr, va, ax = task
    X, Y2, Y3 = pair_data(tr, ax, arm)
    kw = dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    m2 = HistGradientBoostingClassifier(**kw).fit(X, Y2)
    m3 = HistGradientBoostingClassifier(**kw).fit(X, Y3)
    out = {}
    for v in va:
        t = env.table(v)
        n = len(t.off)
        pp = np.full((n, 2), np.nan, np.float32); tri = np.full((n, 2, 3), np.nan, np.float32)
        ctx = np.tile(t.context(), (n, 1))
        for si, sg in enumerate((1, -1)):
            r = t.rows(t.off + sg * E[ax])
            ok = r >= 0
            Xv = xp(t.F[ok], t.F[r[ok]], np.full(ok.sum(), sg), ctx[ok], arm)
            pp[ok, si] = m2.predict_proba(Xv)[:, 1]
            tri[ok, si] = m3.predict_proba(Xv)
        out[v] = (pp, tri)
    return (arm, ax, out)


def aux_file(scheme, arm, v):
    return OUT / "pairtables" / f"{scheme}__{arm}__{v}.npz"


def pair_run(scheme, arms, workers=None):
    """Tabulate pair/tri probabilities for every table row of every volume (held-out models). out/pairtables/<scheme>__<arm>__<vol>.npz
    with pp (N, 3, 2) and tri (N, 3, 2, 3)."""
    arms = [a for a in arms if not all(aux_file(scheme, a, v).exists() for v in env.ALL_VOLS)]
    tasks = [(a, n, tr, va, ax) for a in arms for n, tr, va in splits(scheme) for ax in range(3)]
    if not tasks:
        return
    res = pmap(pair_fit_task, tasks, workers or max(1, ncpu() // 2), f"pair {scheme}")
    for a in arms:
        for v in env.ALL_VOLS:
            n = len(env.table(v).off)
            pp = np.full((n, 3, 2), np.nan, np.float32); tri = np.full((n, 3, 2, 3), np.nan, np.float32)
            for ar, ax, out in res:
                if ar == a and v in out:
                    pp[:, ax], tri[:, ax] = out[v]
            np.savez(aux_file(scheme, a, v), pp=pp, tri=tri)


def legacy_pair_tables():
    """pp tables from the CACHED v2_stencil pair models (read-only) so the reference run reproduces the repo exactly."""
    import joblib
    cdir = ROOT / "v2_stencil" / "cache"
    for i, f in enumerate(env.FOLDS):
        tr = sorted(f["train"])
        k = hashlib.md5(",".join(tr).encode()).hexdigest()[:10]
        if all(aux_file("cv5", "cached", v).exists() for v in f["val"]):
            continue
        pm = joblib.load(cdir / f"pair_{k}.joblib")["models"]
        for v in f["val"]:
            t = env.table(v)
            n = len(t.off)
            pp = np.full((n, 3, 2), np.nan, np.float32)
            ctx = np.tile(t.context(), (n, 1))
            for ax in range(3):
                for si, sg in enumerate((1, -1)):
                    r = t.rows(t.off + sg * E[ax])
                    ok = r >= 0
                    pp[ok, ax, si] = pm[ax].predict_proba(xp(t.F[ok], t.F[r[ok]], np.full(ok.sum(), sg), ctx[ok], "legacy"))[:, 1]
            np.savez(aux_file("cv5", "cached", v), pp=pp)
        print(f"[legacy pair] fold {i} tabulated", flush=True)


def legacy_s1():
    """Held-out stage-1 predictions from the CACHED v2_stencil models (read-only)."""
    import joblib
    f_out = s1_file("cv5", "cross2", "cached")
    if f_out.exists():
        return
    cdir = ROOT / "v2_stencil" / "cache"
    d = {}
    for i, f in enumerate(env.FOLDS):
        tr = sorted(f["train"])
        k = hashlib.md5(",".join(tr).encode()).hexdigest()[:10]
        ms = joblib.load(cdir / f"stage1full_{k}.joblib")["models"]
        for v in f["val"]:
            t = env.table(v)
            X = s1_X(t, t.starts(), PATTERNS["cross2"], "legacy")
            d[f"{v}_u"] = np.stack([m.predict(X) for m in ms], 1)
        print(f"[legacy s1] fold {i} predicted", flush=True)
    np.savez(f_out, **d)


# ----------------------------------------------------------------------------------------------- fast episode replay
class Done(Exception):
    pass


OUTC = {"success": 0, "wrong_stop": 1, "left_area": 2, "truncated": 3}


class Vol:
    """One volume prepared for replay. crit: dict name -> per-row score array (higher = better).
    The controller logic below only ever uses image-derived quantities (scores, classifier outputs for image pairs) and
    positions RELATIVE to where it is; absolute coordinates are just the lookup key of the memoised model outputs."""

    def __init__(self, v, aux=None, crit=None):
        self.v, self.t = v, env.table(v)
        self.lut, self.ext = self.t.lut, self.t.ext
        self.crit = {"lv": self.t.F[:, LV].astype(float), "QUIRK_f136": self.t.F[:, 136].astype(float), "QUIRK_f134": self.t.F[:, 134].astype(float)}
        if crit:
            self.crit.update(crit)
        self.aux = aux or {}

    def row(self, p):
        e = self.ext
        if abs(p[0]) > e[0] or abs(p[1]) > e[1] or abs(p[2]) > e[2]:
            return -1
        return self.lut[p[0] + e[0], p[1] + e[1], p[2] + e[2]]


class Ep:
    def __init__(self, V, start, max_steps=50):
        self.V, self.abs, self.max_steps, self.steps, self.outcome = V, tuple(int(c) for c in start), max_steps, 1, None
        self.imgs = {self.abs: V.row(self.abs)}        # every position imaged so far -> table row
        self.opt_imaged = self.abs == (0, 0, 0)

    @property
    def left(self):
        return self.max_steps - self.steps

    def move(self, p):
        if self.steps >= self.max_steps:
            self.outcome = "truncated"; raise Done
        self.abs = p
        self.steps += 1
        r = self.V.row(p)
        if r < 0:
            self.outcome = "left_area"; raise Done
        self.imgs[p] = r
        if p == (0, 0, 0):
            self.opt_imaged = True
        return r

    def look(self, p):
        return self.imgs[p] if p in self.imgs else self.move(p)

    def stop(self):
        if self.outcome is None:
            self.outcome = "success" if self.abs == (0, 0, 0) else "wrong_stop"


def _finalize(ep, b):
    if ep.abs != b:
        ep.move(b)
    ep.stop()


DIAG2 = [tuple(int(c) for c in (a * E[i] + b * E[j])) for i in range(3) for j in range(i + 1, 3) for a in (1, -1) for b in (1, -1)]
DIAG3 = [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]


def ring(ep, b, hint, cfg):
    """Neighbour-ring finisher (generalises v2_stencil.climb_pair). cfg keys:
      crit       name of the score in V.crit used for 'sharper' (default lv)
      need_sharper  True: a neighbour must score higher to be accepted
      pair, thr  name of a pp table in V.aux (P(step went toward the optimum)); accept needs pp > thr.  None = no veto
      skip_tau   if set: after a REJECTED neighbour, skip the opposite neighbour when the tri model's
                 P(optimum is on the other side) < skip_tau   (one-sided ring; uses V.aux['tri'])
      diag       0 none | 2 two-axis diagonals | 3 also three-axis corners: tested when the ring is exhausted,
                 best 'diag_k' candidates first (ranked by the scores of their component neighbours); accept if sharper
      order      'hint' (stage-1 rounding residual, as v2_stencil) | 'fixed'
    Returns diagnostics dict."""
    V = ep.V
    crit = V.crit[cfg.get("crit", "lv")]
    pp = V.aux.get(cfg.get("pair")) if cfg.get("pair") else None
    thr, need = cfg.get("thr", 0.2), cfg.get("need_sharper", True)
    tri, tau = V.aux.get("tri"), cfg.get("skip_tau")
    diag, dk = cfg.get("diag", 0), cfg.get("diag_k", 2)
    hint = np.asarray(hint, float).copy()
    rejected, skipped, diagdone = set(), {}, set()
    first_opt = ep.steps if b == (0, 0, 0) else -1
    moves = 0
    while True:
        rb = ep.imgs[b]
        order = np.argsort(-np.abs(hint)) if cfg.get("order", "hint") == "hint" else range(3)
        pref, opp = [], []
        for ax in order:
            sg = 1 if hint[ax] >= 0 else -1
            pref.append((ax, sg)); opp.append((ax, -sg))
        sk = skipped.get(b, ())
        todo = [(ax, sg, (b[0] + sg * E[ax][0], b[1] + sg * E[ax][1], b[2] + sg * E[ax][2])) for ax, sg in pref + opp]
        todo = [q for q in todo if q[2] not in rejected and q[2] not in sk]
        if ep.left <= 1:
            break
        if not todo:
            if diag and b not in diagdone:
                diagdone.add(b)
                cands = [tuple(int(c) for c in np.add(b, d)) for d in (DIAG2 + (DIAG3 if diag == 3 else []))]
                cands = [p for p in cands if p not in rejected]

                def prio(p):      # mean score of the already-imaged axis neighbours this diagonal combines
                    s = [crit[ep.imgs[q]] for q in ((p[0], b[1], b[2]), (b[0], p[1], b[2]), (b[0], b[1], p[2])) if q != b and q in ep.imgs]
                    return np.mean(s) if s else -1e9
                cands.sort(key=prio, reverse=True)
                moved = False
                for p in cands[:dk]:
                    if ep.left <= 1:
                        break
                    rp = ep.look(p)
                    okd = crit[rp] > crit[rb]
                    dpp = V.aux.get(cfg.get("diag_pair")) if cfg.get("diag_pair") else None
                    if okd and dpp is not None:                # diagonal move also needs the ranker's agreement
                        dd = (p[0] - b[0], p[1] - b[1], p[2] - b[2])
                        okd = dd in DIAG2 and dpp[rb, DIAG2.index(dd)] > cfg.get("diag_thr", thr)
                    if okd:
                        rejected.add(b); hint = hint - (np.array(p) - np.array(b)); b = p; moves += 1; moved = True
                        if b == (0, 0, 0) and first_opt < 0:
                            first_opt = ep.steps
                        break
                    rejected.add(p)
                if moved:
                    continue
            break
        ax, sg, p = todo[0]
        si = 0 if sg == 1 else 1
        rp = ep.look(p)
        ok = (crit[rp] > crit[rb]) if need else True
        if ok and pp is not None:
            ok = pp[rb, ax, si] > thr
        if ok:
            rejected.add(b); hint = hint - (np.array(p) - np.array(b)); b = p; moves += 1
            if b == (0, 0, 0) and first_opt < 0:
                first_opt = ep.steps
        else:
            rejected.add(p)
            if tau is not None and tri is not None and tri[rb, ax, si, 2] < tau:
                skipped.setdefault(b, set()).add((b[0] - sg * E[ax][0], b[1] - sg * E[ax][1], b[2] - sg * E[ax][2]))
    if cfg.get("no_final"):                                # caller continues from b (no return move, no stop)
        return {"first_opt": first_opt, "moves": moves, "b": b, "hint": hint}
    _finalize(ep, b)
    return {"first_opt": first_opt, "moves": moves}


def episode(V, start, pattern, u, cfg, max_steps=50):
    """Stage 1 (probes + jump) then the finisher named in cfg['fin'] ('ring' | 'none'). u = predicted start offset."""
    ep = Ep(V, start, max_steps)
    info = {"first_opt": -1, "moves": 0}
    land = (99, 99, 99)
    try:
        for p in pattern:
            ep.move((ep_start0(start, p)))
        c = tuple(int(q) for q in (np.asarray(start) - np.rint(u)).astype(int))
        land = c
        ep.look(c)
        resid = (-u) - (np.array(c) - np.asarray(start))
        tau = cfg.get("conf_tau")
        if cfg.get("fin", "ring") == "none" or (tau is not None and np.abs(resid).max() < tau):
            _finalize(ep, c)
        else:
            info = ring(ep, c, resid, cfg)
    except Done:
        pass
    ep.stop()
    return (OUTC[ep.outcome], ep.steps, ep.abs, land, info["first_opt"], info["moves"], int(ep.opt_imaged))


def ep_start0(start, p):
    return (int(start[0] + p[0]), int(start[1] + p[1]), int(start[2] + p[2]))


def load_aux(scheme, arm, v, names=("pp", "tri")):
    f = aux_file(scheme, arm, v)
    if not f.exists():
        return {}
    z = np.load(f)
    return {k: z[k] for k in names if k in z.files}


def replay_task(task):
    """task = (vol, [(cfg_name, scheme, pattern, s1arm, s1tag, auxarm, cfg, max_steps), ...], extra_crit_file or None).
    Returns {cfg_name: array (n_starts, 12) int16: outcome, steps, final xyz, landing xyz, first_opt, moves, opt_imaged, 0}."""
    v, cfgs, critf = task
    crit = None
    if critf and Path(critf.format(v=v)).exists():
        z = np.load(critf.format(v=v))
        crit = {k: z[k].astype(float) for k in z.files}
    t = env.table(v)
    starts = t.starts()
    out, vcache, ucache = {}, {}, {}
    for name, scheme, pname, s1arm, s1tag, auxarm, cfg, ms in cfgs:
        ak = (scheme, auxarm)
        if ak not in vcache:
            aux = load_aux("cv5" if auxarm == "cached" else scheme, auxarm, v) if auxarm else {}
            vcache[ak] = Vol(v, aux, crit)
        V = vcache[ak]
        if crit:                                        # extra tables: keys starting with pp_ / tri_ are pair tables, others per-row scores
            for k_, a_ in crit.items():
                if k_.startswith(("pp_", "tri_")):
                    V.aux[k_] = a_
        uk = (scheme, pname, s1arm, s1tag)
        if uk not in ucache:
            ucache[uk] = s1_load(scheme, pname, s1arm, s1tag)[v]
        U = ucache[uk]
        pat = PATTERNS[pname]
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            u = U[i]
            if np.isnan(u).any():                       # a probe leaves the area: episode dies at that probe
                k = next(j for j, p in enumerate(pat) if V.row(ep_start0(s, p)) < 0)
                R[i] = (OUTC["left_area"], 2 + k, *ep_start0(s, pat[k]), 99, 99, 99, -1, 0, 0, 0)
                continue
            o, st, fin, land, fo, mv, oi = episode(V, s, pat, u, cfg, ms)
            R[i] = (o, st, *fin, *land, fo, mv, oi, 0)
        out[name] = R
    return v, out


def replay(cfgs, critf=None, workers=None, tag="replay"):
    """cfgs: list of (cfg_name, scheme, pattern, s1arm, s1tag, auxarm, cfg, max_steps). Returns {cfg_name: {vol: R}}."""
    res = pmap(replay_task, [(v, cfgs, critf) for v in env.ALL_VOLS], workers or max(1, ncpu() - 2), tag)
    out = {}
    for v, d in res:
        for k, R in d.items():
            out.setdefault(k, {})[v] = R
    return out


# ----------------------------------------------------------------------------------------------- statistics
def summ(Rv):
    """Rv: {vol: R}. Episode-weighted headline numbers (the benchmark's metric) plus macro and groups."""
    A = np.vstack(list(Rv.values()))
    succ = A[:, 0] == 0
    per = {v: float((R[:, 0] == 0).mean()) for v, R in Rv.items()}
    w = np.concatenate([Rv[v][:, 0] == 0 for v in Rv if v in WEAK8]) if any(v in WEAK8 for v in Rv) else np.array([np.nan])
    o = np.concatenate([Rv[v][:, 0] == 0 for v in Rv if v not in WEAK8]) if any(v not in WEAK8 for v in Rv) else np.array([np.nan])
    fin = np.abs(A[:, 2:5]).max(1)
    return {"n": len(A), "exact": float(succ.mean()), "macro": float(np.mean(list(per.values()))), "images": float(A[:, 1].mean()),
            "within1": float((fin <= 1).mean()), "wrong": float((A[:, 0] == 1).mean()), "left": float((A[:, 0] == 2).mean()),
            "trunc": float((A[:, 0] == 3).mean()), "weak8": float(np.mean(w)), "other32": float(np.mean(o)), "per_volume": per,
            "img_per_vol": {v: float(R[:, 1].mean()) for v, R in Rv.items()}}


def boot_diff(Ra, Rb, n=2000, seed=0):
    """Paired cluster bootstrap over volumes of (exact_a - exact_b) and (images_a - images_b), episode-weighted.
    Returns (d_exact, lo, hi, d_images, lo, hi, n_vols_better, n_vols_worse)."""
    vols = sorted(Ra)
    na = np.array([len(Ra[v]) for v in vols], float)
    da = np.array([((Ra[v][:, 0] == 0).sum() - (Rb[v][:, 0] == 0).sum()) for v in vols], float)
    di = np.array([(Ra[v][:, 1].sum() - Rb[v][:, 1].sum()) for v in vols], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vols), (n, len(vols)))
    be, bi = da[idx].sum(1) / na[idx].sum(1), di[idx].sum(1) / na[idx].sum(1)
    pv = np.array([(Ra[v][:, 0] == 0).mean() - (Rb[v][:, 0] == 0).mean() for v in vols])
    return (da.sum() / na.sum(), *np.percentile(be, [2.5, 97.5]), di.sum() / na.sum(), *np.percentile(bi, [2.5, 97.5]),
            int((pv > 0.005).sum()), int((pv < -0.005).sum()))


def landing_stats(U, vols=None):
    """U: {vol: u}. Landing error tables for a stage-1 prediction set (legal starts only) + fraction of illegal starts."""
    L, S, ok_all = [], [], []
    for v in (vols or sorted(U)):
        land, ok = landing(v, U[v])
        s = env.table(v).starts()
        L.append(land[ok]); S.append(s[ok]); ok_all.append(ok)
    L, S, ok_all = np.vstack(L), np.vstack(S), np.concatenate(ok_all)
    c = np.abs(L).max(1)
    return {"legal": float(ok_all.mean()), "exact": float((c == 0).mean()), "w1": float((c <= 1).mean()), "w2": float((c <= 2).mean()),
            "l1le1": float((np.abs(L).sum(1) <= 1).mean()),
            "ax_exact": [float((L[:, a] == 0).mean()) for a in range(3)], "ax_mae": [float(np.abs(L[:, a]).mean()) for a in range(3)],
            "ax_bias": [float(L[:, a].mean()) for a in range(3)], "n": int(len(L))}


# ----------------------------------------------------------------------------------------------- markdown helpers
def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def md_table(headers, rows):
    s = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def write_section(job, theme, title, body, quirks=None):
    """Each job writes its report fragment here; nreport.py assembles REPORT.md after every job."""
    d = OUT / job
    d.mkdir(parents=True, exist_ok=True)
    (d / "section.md").write_text(f"<!-- theme: {theme} -->\n### {title}\n\n{body}\n", encoding="utf-8")
    if quirks:
        (d / "quirks.md").write_text(quirks + "\n", encoding="utf-8")


def save_json(job, name, obj):
    d = OUT / job
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def e2e_row(name, S, extra=()):
    return [name, pct(S["exact"]), pct(S["macro"]), pct(S["weak8"]), pct(S["other32"]), f"{S['images']:.2f}", pct(S["within1"]), pct(S["left"], 2), *extra]


E2E_HEAD = ["Controller", "Exact success", "Mean over volumes", "Weak 8 volumes", "Other 32", "Mean images", "Stops within 1 step", "Left area"]
