"""J5: a second jump from the neighbour images the reorder finish takes anyway (lso headline; r2o, cv5).

    python night2/j5_rejump.py --smoke                 reference on one cv5 volume must equal J1's B (all budgets); timings
    python night2/j5_rejump.py --inner                 stage A: inner (out-of-fold) jump models for the "all" variant
    python night2/j5_rejump.py --fit                   stage B: re-jump regressors for every part (both variants)
    python night2/j5_rejump.py --run SET [SET ...] [--budgets 50] [--splits lso]    simulate (14 processes)
    python night2/j5_rejump.py --report                tables (j5_report.py)

Reuses J1's dumps (night2/out/j1/dump/<split>/<vol>.npz: s, u, P) and J1's direction models; nothing of J1 is retrained.

Re-jump model (one HistGradientBoostingRegressor per knob, feature columns 0..133 only).  It predicts the offset of the
current position c from the optimum; the controller's estimate of the optimum is c - round(prediction).
  nb   input = for each of the six neighbours of c, neighbour-minus-c differences if imaged, else NaN (= the direction
       model's layout, fc02_skip).  Training rows: every recorded position within 4 steps (each knob) of the optimum of
       each training volume, 6 random subsets of neighbours each (each row its own share imaged, at least one), weighted
       per knob by w(|offset|) = 0.43, 0.44, 0.115, 0.013, 0.005 for 0..4 (the mean of the per-knob landing error
       distributions J1 measured under lso and r2o, floor 0.005).  Synthetic margin frames are never used as neighbours
       (as rank_data), and c is a recorded frame.
  all  nb's input plus the start and the six probe images as differences to c, and the controller's own move c - start.
       Training rows: every start of each training volume, landing L = start - round(u) where u comes from a jump model
       that never saw that volume (inner split: by day under lso, by volume j % 4 under cv5 and r2o, as night/j08), and
       c = L (60%) or L displaced by one or two random unit steps (40%, for the "moved twice" trigger); c recorded and
       within 4 steps of the optimum; 2 random neighbour subsets per start.  Natural (unweighted) landing distribution.
Policy (settings "<nb|all>_<trigger>[_R3]"):
  m2, m3, m6   at the landing, once m neighbours of it are known worse (checked and rejected, free ones included) and no
               move has been accepted, ask the model once.
  mv2          ask once, right after the finish's second accepted move, at the new best.
  mv1          (extra, declared before any full run) the same after the first accepted move.
  If the rounded prediction is 2 or more steps on any knob, jump to c - round(prediction) (one image; free if already
  imaged) and restart the finish there (first check follows the re-jump's rounding remainder; rejected set cleared);
  at most one re-jump per episode.  A jump outside the area fails the episode.  _R3 = J4's walk limit (no check more
  than 3 steps from the most recent jump landing).
Episode arrays: J1's 12 columns, then 12 asked (0/1), 13 fired (0/1), 14 L1 distance of c from the optimum when asked,
15 L1 distance of the re-jump target (99 = outside the area), 16-18 offset of c when asked.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import hashlib
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean")); sys.path.insert(0, str(ROOT / "finish"))
import j1_baseline as J1                                       # noqa: E402

OUT = HERE / "out" / "j5"
CACHE = OUT / "cache"
J1OUT = HERE / "out" / "j1"
BUDGETS = [50, 25, 20, 15, 12, 10]
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING, DAYS = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING, J1.DAYS
CHOOSE_VOLS = [v for v in ALL if DAY_OF[v] in CHOOSING]
ND, LV = 134, 133
E3 = np.eye(3, dtype=int)
DIRS = np.array([sg * E3[ax] for ax in range(3) for sg in (1, -1)])
WK = np.array([0.43, 0.44, 0.115, 0.013, 0.005])
G9 = np.array([[a, b, c] for a in range(-4, 5) for b in range(-4, 5) for c in range(-4, 5)])
HGB = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
T0 = time.time()


def key(vols):
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def say(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def parse(name):
    o = dict(var=None, trig=None, m=0, R=None)
    s = name
    m = re.search(r"_R(\d)$", s)
    if m:
        o["R"] = int(m.group(1)); s = s[:m.start()]
    if s == "ref":
        return o
    var, trig = s.split("_")
    assert var in ("nb", "all") and re.fullmatch(r"m[236]|mv[12]", trig), name
    o["var"], o["trig"] = var, trig
    o["m"] = int(trig[2:]) if trig.startswith("mv") else int(trig[1:])
    return o


# ================================================================================================ stage A: inner jumps
def inner_groups(pname, tr):
    """Groups of the part's training volumes for the out-of-fold landings of the 'all' variant."""
    sp = pname.split(":")[0]
    if sp == "lso":
        days = sorted({DAY_OF[v] for v in tr})
        return [[v for v in tr if DAY_OF[v] == d] for d in days]
    tr = sorted(tr)
    return [[v for j, v in enumerate(tr) if j % 4 == g] for g in range(4)]


def inner_sets():
    """Unique inner training sets over all parts: list of (key, vols)."""
    d = {}
    for pname, tr, va in J1.parts():
        for g in inner_groups(pname, tr):
            vi = sorted(set(tr) - set(g))
            d[key(vi)] = vi
    return sorted(d.items())


def jump_file(vols):
    return CACHE / f"jump_{key(vols)}.joblib"


def fit_jump(vols):
    import joblib
    import ctrl as C
    from sklearn.ensemble import HistGradientBoostingRegressor
    f = jump_file(vols)
    if f.exists():
        return 0.0
    t0 = time.time()
    X, Y = C.jump_data(sorted(vols))
    ms = [HistGradientBoostingRegressor(**HGB).fit(X, Y[:, ax]) for ax in range(3)]
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump({"jump": ms, "train_vols": sorted(vols)}, tmp)
    os.replace(tmp, f)
    return time.time() - t0


def run_inner(workers, threads):
    CACHE.mkdir(parents=True, exist_ok=True)
    S = [(k, v) for k, v in inner_sets() if not jump_file(v).exists()]
    say(f"stage A: {len(S)} inner jump models to fit ({len(inner_sets()) - len(S)} cached), {workers} processes x {threads} threads; "
        f"estimate ~{len(S) * 3 * 25 * 2 / threads / workers / 60 * 1.0 + 1:.0f} min")
    os.environ["OMP_NUM_THREADS"] = str(threads)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(fit_jump, v): k for k, v in S}
        for j, f in enumerate(as_completed(fut), 1):
            dt = f.result()
            el = time.time() - t0
            say(f"  inner jump {fut[f]} fitted in {dt:.0f}s; {j}/{len(S)}; {el / 60:.1f} min elapsed, ~{el / j * (len(S) - j) / 60:.1f} min left")


def oof_u(pname, tr):
    """u (jump prediction) for every start of every training volume, from inner models that never saw that volume."""
    import joblib
    import env
    import ctrl as C
    U = {}
    for g in inner_groups(pname, tr):
        m = joblib.load(jump_file(sorted(set(tr) - set(g))))
        assert not set(m["train_vols"]) & set(g)
        for v in g:
            t = env.table(v)
            s = t.starts()
            f0 = t.F[t.rows(s)]
            X = np.hstack([t.F[t.rows(s + p)][:, C.DIFF] - f0[:, C.DIFF] for p in C.CROSS]).astype(np.float32)
            U[v] = np.stack([mm.predict(X) for mm in m["jump"]], 1)
    return U


# ================================================================================================ stage B: re-jump models
def nb_diffs(t, C_):
    """(n, 6, ND) neighbour-minus-centre differences; NaN where the neighbour is outside the area or synthetic."""
    rc = t.rows(C_)
    D = np.full((len(C_), 6, ND), np.nan, np.float32)
    for d in range(6):
        rn = t.rows(C_ + DIRS[d])
        ok = (rc >= 0) & (rn >= 0)
        ok[ok] &= t.recorded[rn[ok]]
        D[ok, d] = t.F[rn[ok]][:, :ND] - t.F[rc[ok]][:, :ND]
    return D


def rand_mask(rng, n):
    mask = rng.random((n, 6)) < rng.random((n, 1))
    none = ~mask.any(1)
    mask[np.where(none)[0], rng.integers(0, 6, none.sum())] = True
    return mask


def rows_nb(vols, rng, K=6):
    import env
    X, Y, W = [], [], []
    for v in vols:
        t = env.table(v)
        r = t.rows(G9)
        C_ = G9[(r >= 0) & t.recorded[np.maximum(r, 0)]]
        D = nb_diffs(t, C_)
        w = np.prod(WK[np.abs(C_)], 1)
        for _ in range(K):
            m = rand_mask(rng, len(C_))
            X.append(np.where(m[:, :, None], D, np.nan).reshape(len(C_), 6 * ND)); Y.append(C_); W.append(w)
    return np.vstack(X), np.vstack(Y).astype(np.float32), np.concatenate(W)


def all_extra(t, s, c):
    """start and six probes minus c (7 * ND), and the move c - s (3)."""
    import ctrl as C
    fc = t.F[t.rows(c)][:, :ND]
    parts = [t.F[t.rows(s)][:, :ND] - fc] + [t.F[t.rows(s + p)][:, :ND] - fc for p in C.CROSS]
    return np.hstack(parts + [(c - s).astype(np.float32)]).astype(np.float32)


def rows_all(vols, U, rng, K=2):
    import env
    X, Y = [], []
    for v in vols:
        t = env.table(v)
        s = t.starts()
        L = s - np.rint(U[v]).astype(int)
        for _ in range(K):
            c = L.copy()
            disp = rng.random(len(c)) < 0.4
            for _step in range(2):
                mv = DIRS[rng.integers(0, 6, len(c))]
                c[disp] += mv[disp]
                disp &= rng.random(len(c)) < 0.5            # second step for about half of the displaced
            r = t.rows(c)
            ok = (r >= 0)
            ok[ok] &= t.recorded[r[ok]]
            ok &= np.abs(c).max(1) <= 4
            cc, ss = c[ok], s[ok]
            D = nb_diffs(t, cc)
            m = rand_mask(rng, len(cc))
            X.append(np.hstack([np.where(m[:, :, None], D, np.nan).reshape(len(cc), 6 * ND), all_extra(t, ss, cc)]))
            Y.append(cc)
    return np.vstack(X), np.vstack(Y).astype(np.float32)


def rj_file(var, tr):
    return CACHE / f"rj_{var}_{key(tr)}.joblib"


def fit_rj(pname, var, tr):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    f = rj_file(var, tr)
    if f.exists():
        return 0.0, 0
    t0 = time.time()
    rng = np.random.default_rng(0)
    if var == "nb":
        X, Y, W = rows_nb(sorted(tr), rng)
    else:
        X, Y = rows_all(sorted(tr), oof_u(pname, tr), rng); W = None
    ms = [HistGradientBoostingRegressor(**HGB).fit(X, Y[:, ax], sample_weight=W) for ax in range(3)]
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump({"m": ms, "train_vols": sorted(tr), "var": var, "n_rows": len(Y)}, tmp)
    os.replace(tmp, f)
    return time.time() - t0, len(Y)


def run_fit(workers, threads, vars_=("nb", "all")):
    CACHE.mkdir(parents=True, exist_ok=True)
    T = [(p, var, tr) for var in vars_ for p, tr, va in J1.parts() if not rj_file(var, tr).exists()]
    say(f"stage B: {len(T)} re-jump models (3 knobs each), {workers} processes x {threads} threads; estimate ~{len(T) * 1.5 / workers + 1:.0f} min")
    os.environ["OMP_NUM_THREADS"] = str(threads)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(fit_rj, p, var, tr): (p, var) for p, var, tr in T}
        for j, f in enumerate(as_completed(fut), 1):
            dt, nr = f.result()
            el = time.time() - t0
            say(f"  re-jump {fut[f][1]} for {fut[f][0]} fitted on {nr} rows in {dt:.0f}s; {j}/{len(T)}; {el / 60:.1f} min elapsed, ~{el / j * (len(T) - j) / 60:.1f} min left")


# ================================================================================================ simulate
def simulate(t, s, u, P, models, opt, rj=None, pthr=0.2, max_steps=50, info=None):
    """j3_stop.simulate (J1's copy of fc02_skip, order "model", no stop rule) plus the re-jump and J4's walk limit.
    With opt = parse('ref') it is J1's B (checked in --smoke and in the report on every episode at budget 50)."""
    import ctrl as C
    from fc02_skip import keep
    lv, F = t.F[:, LV], t.F
    n_ep = len(s)
    b = [tuple(s[i] - np.rint(u[i]).astype(int)) for i in range(n_ep)]
    land = [np.array(q) for q in b]
    seen = [{tuple(s[i])} | {tuple(s[i] + p) for p in C.CROSS} for i in range(n_ep)]
    n = np.full(n_ep, 7); ok = np.zeros(n_ep, int); here = list(b)
    hint = [(-u[i]) - (np.array(b[i]) - s[i]) for i in range(n_ep)]
    rej = [set() for _ in range(n_ep)]
    held = [{q} for q in b]
    first = np.ones(n_ep, bool)
    nopt = np.full(n_ep, -1)
    moves = np.zeros(n_ep, int)
    asked = np.zeros(n_ep, bool); fired = np.zeros(n_ep, bool)
    d_from = np.full(n_ep, -1); d_to = np.full(n_ep, -1); c_ask = np.zeros((n_ep, 3), int)
    R, var, trig, mreq = opt["R"], opt["var"], opt["trig"], opt["m"]
    act = []
    for i in range(n_ep):
        if b[i] not in seen[i]:
            n[i] += 1; seen[i].add(b[i]); here[i] = b[i]
        if t.in_area([b[i]])[0]:
            act.append(i)
            if b[i] == (0, 0, 0):
                nopt[i] = n[i]
    n8 = n.copy()
    row = lambda p: t.rows([p])[0]
    inbox = (lambda i, p: True) if R is None else (lambda i, p: np.abs(np.array(p) - land[i]).max() <= R)

    def test(i, d, p):
        rb, rp = row(b[i]), row(p)
        if lv[rp] > lv[rb] and P[rb, d] > pthr:
            rej[i].add(b[i]); hint[i] = hint[i] - DIRS[d]; b[i] = p; held[i].add(p); moves[i] += 1
            if p == (0, 0, 0) and nopt[i] < 0:
                nopt[i] = n[i]
        else:
            rej[i].add(p)

    while act:
        X = np.full((len(act), 6, ND), np.nan, np.float32)
        for k, i in enumerate(act):
            fb = F[row(b[i]), :ND]
            for d in range(6):
                p = tuple(np.array(b[i]) + DIRS[d])
                if p in seen[i] and t.in_area([p])[0]:
                    X[k, d] = F[row(p), :ND] - fb
        # ---------------- re-jump: ask once when the trigger holds
        if var is not None:
            ask = []
            for k, i in enumerate(act):
                if asked[i] or max_steps - n[i] <= 1:
                    continue
                if trig.startswith("mv"):
                    go = moves[i] >= mreq
                else:
                    go = moves[i] == 0 and sum(tuple(np.array(b[i]) + DIRS[e]) in rej[i] for e in range(6)) >= mreq
                if go:
                    ask.append(k)
            if ask:
                xx = X[ask].reshape(len(ask), 6 * ND)
                if var == "all":
                    ii = [act[k] for k in ask]
                    cc = np.array([b[i] for i in ii]); ss = s[ii]
                    xx = np.hstack([xx, all_extra(t, ss, cc)])
                pr = np.stack([m.predict(xx) for m in rj["m"]], 1)
                for j, k in enumerate(ask):
                    i = act[k]
                    asked[i] = True
                    c = np.array(b[i]); c_ask[i] = c; d_from[i] = np.abs(c).sum()
                    r = np.rint(pr[j]).astype(int)
                    if np.abs(r).max() < 2:
                        continue
                    tgt = tuple(c - r)
                    fired[i] = True
                    d_to[i] = np.abs(np.array(tgt)).sum() if t.in_area([tgt])[0] else 99
                    if tgt not in seen[i]:
                        n[i] += 1; seen[i].add(tgt); here[i] = tgt
                        if not t.in_area([tgt])[0]:
                            b[i] = None; continue
                    b[i] = tgt; held[i].add(tgt); land[i] = np.array(tgt)
                    hint[i] = (-pr[j]) + r.astype(float)
                    rej[i] = set(); first[i] = True
                    if tgt == (0, 0, 0) and nopt[i] < 0:
                        nopt[i] = n[i]
                    fb = F[row(tgt), :ND]
                    X[k] = np.nan
                    for d in range(6):
                        p = tuple(np.array(tgt) + DIRS[d])
                        if p in seen[i] and t.in_area([p])[0]:
                            X[k, d] = F[row(p), :ND] - fb
                gone = {act[k] for k in ask if b[act[k]] is None}
                if gone:
                    keepk = [k for k, i in enumerate(act) if i not in gone]
                    act = [act[k] for k in keepk]; X = X[keepk]
                    if not act:
                        break
        cand = []
        for k, i in enumerate(act):
            c = []
            for d in range(6):
                p = tuple(np.array(b[i]) + DIRS[d])
                if p not in rej[i] and inbox(i, p):
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not first[i] and not any(p in seen[i] for _, p in cand[k])]
        Q = np.zeros((len(act), 6))
        if need and models is not None:
            xx = X[need].reshape(len(need), 6 * ND)
            for d in range(6):
                Q[need, d] = models[d].predict_proba(xx[:, keep(d)])[:, 1]
        nxt = []
        for k, i in enumerate(act):
            c = cand[k]
            if not c or max_steps - n[i] <= 1:
                continue
            free = [(d, p) for d, p in c if p in seen[i]]
            if free:
                test(i, *free[0]); nxt.append(i); continue
            if first[i]:
                h = hint[i]
                d, p = max(c, key=lambda q: abs(h[q[0] // 2]) + (10 if (h[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                first[i] = False
            else:
                d, p = max(c, key=lambda q: Q[k, q[0]])
            n[i] += 1; seen[i].add(p); here[i] = p
            if not t.in_area([p])[0]:
                b[i] = None; continue
            test(i, d, p); nxt.append(i)
        act = nxt
    for i in range(n_ep):
        if b[i] is None:
            continue
        if here[i] != b[i]:
            n[i] += 1
        ok[i] = int(b[i] == (0, 0, 0))
    if info is not None:
        info.update(b=list(b), seen=seen, held=held, nopt=nopt, n8=n8, asked=asked, fired=fired, d_from=d_from, d_to=d_to, c_ask=c_ask)
    return ok, n


def episode_array(ok, n, info, land0):
    a = J1.episode_array(ok, n, info, land0)
    return np.column_stack([a, info["asked"], info["fired"], info["d_from"], info["d_to"], info["c_ask"]]).astype(np.int16)


# ================================================================================================ units
def units(splits=None):
    U = []
    for name, tr, va in J1.parts():
        sp = name.split(":")[0]
        if splits and sp not in splits:
            continue
        for v in va:
            U.append((sp, name, tr, v))
    return U


_MC = {}


def load_dir(tr):
    import joblib
    k = key(tr)
    if ("dir", k) not in _MC:
        for d in (ROOT / "finish" / "cache", J1OUT / "cache"):
            f = d / f"dir_all_{k}.joblib"
            if f.exists():
                _MC[("dir", k)] = joblib.load(f); break
        else:
            raise FileNotFoundError(f"direction models for key {k}")
    return _MC[("dir", k)]


def load_rj(var, tr):
    import joblib
    k = (var, key(tr))
    if k not in _MC:
        m = joblib.load(rj_file(var, tr))
        assert m["train_vols"] == sorted(tr)
        _MC[k] = m
    return _MC[k]


def unit_path(sp, v, st):
    return OUT / "parts" / sp / v / f"{st}.npz"


def run_unit(sp, tr, v, sets, budgets):
    import env
    t0 = time.time()
    z = np.load(J1OUT / "dump" / sp / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    assert str(z["train_key"]) == key(tr), (sp, v)
    dirm = load_dir(tr)
    t = env.table(v)
    land = s - np.rint(u).astype(int)
    for st in sets:
        f = unit_path(sp, v, st)
        old = dict(np.load(f)) if f.exists() else {}
        todo = [B for B in budgets if str(B) not in old]
        if not todo:
            continue
        opt = parse(st)
        rj = load_rj(opt["var"], tr) if opt["var"] else None
        for B in todo:
            info = {}
            ok, n = simulate(t, s, u, P, dirm, opt, rj, max_steps=B, info=info)
            old[str(B)] = episode_array(ok, n, info, land) if B == 50 else np.column_stack([ok, n]).astype(np.int16)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **old)
    return time.time() - t0


def run(sets, budgets, splits, workers=14):
    import env
    U = [x for x in units(splits) if x[0] != "r2o" or x[3] in OUTWARD]
    size = {v: len(env.table(v).starts()) for v in ALL}
    U.sort(key=lambda x: -size[x[3]])
    tot = sum(size[x[3]] for x in U)
    say(f"{len(U)} units x {len(sets)} settings x budgets {budgets}; {workers} processes. "
        f"Estimate ~{0.012 * len(sets) * len(budgets) * tot / workers / 60 + 0.5:.0f} min")
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_unit, sp, tr, v, sets, budgets): (sp, v) for sp, _, tr, v in U}
        for f in as_completed(fut):
            sp, v = fut[f]
            dt = f.result()
            done += size[v]
            el = time.time() - t0
            say(f"  {sp} {v} done in {dt:.0f}s; {100 * done / tot:.0f}% of episodes; {el / 60:.1f} min elapsed, ~{el / done * (tot - done) / 60:.1f} min left")
    say(f"run done in {(time.time() - t0) / 60:.1f} min")


def smoke():
    import env
    name, tr, va = J1.parts()[0]
    v = va[0]
    z = np.load(J1OUT / "dump" / "cv5" / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    dirm = load_dir(tr)
    t = env.table(v)
    land = s - np.rint(u).astype(int)
    ref = np.load(J1OUT / "cv5.npz")
    for B in BUDGETS:
        info = {}
        ok, n = simulate(t, s, u, P, dirm, parse("ref"), max_steps=B, info=info)
        a = J1.episode_array(ok, n, info, land) if B == 50 else np.column_stack([ok, n]).astype(np.int16)
        assert np.array_equal(a, ref[f"B|{B}|{v}"]), (v, B)
        say(f"ref {v} budget {B}: equal to J1 B ({100 * ok.mean():.1f}% / {n.mean():.2f})")
    for st in ("nb_m2", "nb_m3", "nb_m6", "nb_mv2", "all_m3", "all_mv2", "nb_m3_R3"):
        opt = parse(st)
        if not rj_file(opt["var"], tr).exists():
            say(f"{st}: model not fitted yet, skipped"); continue
        t1 = time.time(); info = {}
        ok, n = simulate(t, s, u, P, dirm, opt, load_rj(opt["var"], tr), info=info)
        say(f"{st:9s} {v}: {100 * ok.mean():.1f}% / {n.mean():.2f}; asked {100 * info['asked'].mean():.0f}%, fired {100 * info['fired'].mean():.1f}%  ({time.time() - t1:.1f}s, {len(s)} episodes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--fit", nargs="*")
    ap.add_argument("--run", nargs="*")
    ap.add_argument("--budgets", nargs="*", type=int, default=BUDGETS)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.inner:
        run_inner(a.workers, a.threads)
    if a.fit is not None:
        run_fit(a.workers, a.threads, a.fit or ("nb", "all"))
    if a.smoke:
        smoke()
    if a.run is not None:
        for st in a.run:
            parse(st)
        run(a.run, a.budgets, a.splits, a.workers)
    if a.report:
        import j5_report
        j5_report.report()


if __name__ == "__main__":
    main()
