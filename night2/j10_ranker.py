"""J10: does a level-free ranker generalise better?  Reorder finish + walk limit 3 (J4's ref_R3), only the ranker changes.

    python night2/j10_ranker.py --go lso              fit the rankers for the lso parts, then replay all lso units
    python night2/j10_ranker.py --go r2o cv5          same for r2o and cv5
    python night2/j10_ranker.py --smoke               R0 on one lso volume must equal J4's ref_R3 on every column
    python night2/j10_ranker.py --report              tables from the saved parts

The current ranker (v3_clean/ctrl.rank_x) is ALREADY differences-only: neighbour-minus-current on columns 0..133 plus
the move (3 integers); nothing absolute.  So R1 = R0 and only these are run:
    R0  the current ranker (J1's dumped P table), must reproduce J4's ref_R3 on every episode
    R2  R0's input plus current-minus-start and neighbour-minus-start (cols 0..133; start = the episode's own start image)
    R3  R0's input with each difference divided by the episode's probe spread: per column, the std of that column over
        the start + six probe images; floored at 0.1 x the median spread of that column over all training starts
Same model class and settings as ctrl.fit_models (HistGB, 200 iterations, lr 0.1, 31 leaves, l2 1.0, unweighted), same
training pairs (ctrl.rank_data: anchors within 3 of the optimum x 24 partners, one shell only in vol_14-40, no synthetic
partners), same 250,000-pair subsample.  For training, each pair gets a start drawn at random from its volume's starts.
Threshold 0.2.  Never columns 134-136, context, recording order, position or margin flags.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean")); sys.path.insert(0, str(ROOT / "finish"))
import j1_baseline as J1                                       # noqa: E402
import j3_stop as S3                                           # noqa: E402

OUT = HERE / "out" / "j10"
CACHE = OUT / "cache"
J1OUT = HERE / "out" / "j1"
BUDGETS = [50, 25, 20, 15, 12, 10]
VARS = ["R0", "R2", "R3"]
FIT_VARS = ["R2", "R3"]
ND = 134
WALK = 3
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING
CHOOSE_VOLS = [v for v in ALL if DAY_OF[v] in CHOOSING]
SCORE_VOLS = [v for v in ALL if DAY_OF[v] not in CHOOSING]


# ------------------------------------------------------------------------------------------------ episode context
def episode_ctx(t, s):
    """f0 (n,134) start features; sd (n,134) per-column std over start + six probes (raw, not floored)."""
    import ctrl as C
    F = t.F[:, :ND]
    rows = [t.rows(s)] + [t.rows(s + p) for p in C.CROSS]
    assert all((r >= 0).all() for r in rows)
    stack = np.stack([F[r] for r in rows], 0)
    return F[rows[0]].astype(np.float32), stack.std(0).astype(np.float32)


def feats(var, fa, fb, d, f0=None, sd=None, floor=None):
    diff = fb - fa
    if var == "R2":
        return np.hstack([diff, fa - f0, fb - f0, d]).astype(np.float32)
    if var == "R3":
        return np.hstack([diff / np.maximum(sd, floor), d]).astype(np.float32)
    raise ValueError(var)


# ------------------------------------------------------------------------------------------------ training
def rank_data(vols, var):
    """ctrl.rank_data pairs (same order, so the same 250k subsample), each with a random start of its volume."""
    import env
    import ctrl as C
    X, Y, SDall = [], [], []
    ctx = {}
    for v in vols:
        t = env.table(v)
        f0, sd = episode_ctx(t, t.starts())
        ctx[v] = (f0, sd); SDall.append(sd)
    floor = (0.1 * np.median(np.vstack(SDall), 0)).astype(np.float32)
    floor = np.maximum(floor, 1e-6)
    for v in vols:
        t = env.table(v)
        f0, sd = ctx[v]
        rng = np.random.default_rng(int(v[-2:]))
        rA = t.rows(C.GT)
        FA, lA = t.F[rA][:, :ND], np.abs(C.GT).sum(1)
        for d in C.DS:
            B = C.GT + d
            rB = t.rows(B)
            lB = np.abs(B).sum(1)
            ok = (rB >= 0) & (lB != lA)
            if int(v[-2:]) >= 14:
                ok &= np.abs(B).max(1) == np.abs(C.GT).max(1)
            ok &= t.recorded[np.maximum(rB, 0)]
            if ok.any():
                k = int(ok.sum())
                j = rng.integers(0, len(f0), k)
                X.append(feats(var, FA[ok], t.F[rB[ok]][:, :ND], np.tile(d, (k, 1)), f0[j], sd[j], floor))
                Y.append((lB < lA)[ok])
    return np.vstack(X), np.concatenate(Y).astype(int), floor


def rank_path(var, tr):
    return CACHE / f"rank_{var}_{J1.key(tr)}.joblib"


def fit_one(var, tr):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    import ctrl as C
    f = rank_path(var, tr)
    if f.exists():
        return 0.0
    t0 = time.time()
    X, Y, floor = rank_data(sorted(tr), var)
    if len(Y) > C.RANK_MAXROWS:
        idx = np.sort(np.random.default_rng(0).choice(len(Y), C.RANK_MAXROWS, replace=False))
        X, Y = X[idx], Y[idx]
    m = HistGradientBoostingClassifier(max_iter=C.RANK_IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                       random_state=0, early_stopping=False).fit(X, Y)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump({"model": m, "floor": floor, "train_vols": sorted(tr), "n": len(Y)}, tmp)
    os.replace(tmp, f)
    return time.time() - t0


def fit_worker(args):
    var, tr, threads = args
    os.environ["OMP_NUM_THREADS"] = str(threads)
    return fit_one(var, tr)


# ------------------------------------------------------------------------------------------------ simulate
def simulate(t, s, u, rankfn, models, max_steps=50, info=None, pthr=0.2):
    """j3_stop.simulate with opt = ref_R3 (no stop rule, walk limit 3), ranker checks batched per lockstep round so an
    episode-dependent ranker can be used.  rankfn(list of (i, rb, rp, d)) -> array of P."""
    import ctrl as C
    from fc02_skip import DIRS, LV, keep
    from fc02_skip import ND as NDD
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
    inbox = lambda i, p: np.abs(np.array(p) - land[i]).max() <= WALK

    while act:
        X = np.full((len(act), 6, NDD), np.nan, np.float32)
        cand = []
        for k, i in enumerate(act):
            fb = F[row(b[i]), :NDD]
            c = []
            for d in range(6):
                p = tuple(np.array(b[i]) + DIRS[d])
                if p in seen[i] and t.in_area([p])[0]:
                    X[k, d] = F[row(p), :NDD] - fb
                if p not in rej[i] and inbox(i, p):
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not any(p in seen[i] for _, p in cand[k])]
        Q = np.zeros((len(act), 6))
        if need and models is not None:
            xx = X[need].reshape(len(need), 6 * NDD)
            for d in range(6):
                Q[need, d] = models[d].predict_proba(xx[:, keep(d)])[:, 1]
        nxt, pend = [], []
        for k, i in enumerate(act):
            c = cand[k]
            if not c or max_steps - n[i] <= 1:
                continue
            free = [(d, p) for d, p in c if p in seen[i]]
            if free:
                pend.append((i, *free[0])); nxt.append(i); continue
            if first[i]:
                h = hint[i]
                d, p = max(c, key=lambda q: abs(h[q[0] // 2]) + (10 if (h[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                first[i] = False
            else:
                d, p = max(c, key=lambda q: Q[k, q[0]])
            n[i] += 1; seen[i].add(p); here[i] = p
            if not t.in_area([p])[0]:
                b[i] = None; continue
            pend.append((i, d, p)); nxt.append(i)
        # ranker only where the neighbour is sharper (the move rule is sharper AND P > pthr)
        q = [(i, row(b[i]), row(p), d) for i, d, p in pend if lv[row(p)] > lv[row(b[i])]]
        Pq = rankfn(q) if q else []
        mv = {qq[0]: pp > pthr for qq, pp in zip(q, Pq)}
        for i, d, p in pend:
            if mv.get(i, False):
                rej[i].add(b[i]); hint[i] = hint[i] - DIRS[d]; b[i] = p; held[i].add(p)
                if p == (0, 0, 0) and nopt[i] < 0:
                    nopt[i] = n[i]
            else:
                rej[i].add(p)
        act = nxt
    for i in range(n_ep):
        if b[i] is None:
            continue
        if here[i] != b[i]:
            n[i] += 1
        ok[i] = int(b[i] == (0, 0, 0))
    if info is not None:
        info.update(b=list(b), seen=seen, held=held, nopt=nopt, n8=n8)
    return ok, n


def make_rankfn(var, t, s, Pdump, rk):
    if var == "R0":
        return lambda q: np.array([Pdump[rb, d] for _, rb, _, d in q])
    from fc02_skip import DIRS
    F = t.F[:, :ND]
    f0, sd = episode_ctx(t, s)
    m, floor = rk["model"], rk["floor"]

    def fn(q):
        I = np.array([x[0] for x in q]); RB = np.array([x[1] for x in q]); RP = np.array([x[2] for x in q])
        D = np.array([DIRS[x[3]] for x in q])
        return m.predict_proba(feats(var, F[RB], F[RP], D, f0[I], sd[I], floor))[:, 1]
    return fn


# ------------------------------------------------------------------------------------------------ units
def units(splits):
    U = []
    for name, tr, va in J1.parts():
        sp = name.split(":")[0]
        if sp in splits:
            U += [(sp, tr, v) for v in va]
    return U


def unit_path(sp, v, var):
    return OUT / "parts" / sp / v / f"{var}.npz"


def run_unit(sp, tr, v):
    import joblib
    import env
    t0 = time.time()
    z = np.load(J1OUT / "dump" / sp / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    assert str(z["train_key"]) == J1.key(tr), (sp, v)
    dirm = S3.load_dir(tr)
    t = env.table(v)
    land = s - np.rint(u).astype(int)
    out = {}
    for var in VARS:
        f = unit_path(sp, v, var)
        if f.exists():
            continue
        rk = None if var == "R0" else joblib.load(rank_path(var, tr))
        fn = make_rankfn(var, t, s, P, rk)
        res = {}
        for B in BUDGETS:
            info = {}
            ok, n = simulate(t, s, u, fn, dirm, max_steps=B, info=info)
            res[str(B)] = J1.episode_array(ok, n, info, land) if B == 50 else np.column_stack([ok, n]).astype(np.int16)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **res)
        out[var] = (100 * res["50"][:, 0].mean(), res["50"][:, 1].mean())
    return time.time() - t0, out


def go(splits, fit_conc=7, fit_threads=2, workers=14):
    import env
    t0 = time.time()
    # ---- fits
    trs = {J1.key(tr): tr for name, tr, va in J1.parts() if name.split(":")[0] in splits}
    jobs = [(var, tr, fit_threads) for tr in trs.values() for var in FIT_VARS if not rank_path(var, tr).exists()]
    print(f"[fit] {len(jobs)} ranker fits ({', '.join(splits)}), {fit_conc} at a time x {fit_threads} threads. "
          f"Estimate ~3-5 min per fit -> ~{-(-len(jobs) // fit_conc) * 4} min", flush=True)
    done = 0
    with ProcessPoolExecutor(fit_conc) as ex:
        fut = {ex.submit(fit_worker, j): j for j in jobs}
        for f in as_completed(fut):
            var, tr, _ = fut[f]
            dt = f.result(); done += 1
            el = time.time() - t0
            print(f"[fit] {done}/{len(jobs)}: {var} key {J1.key(tr)} trained in {dt:.0f}s; {el / 60:.1f} min elapsed, "
                  f"~{el / done * (len(jobs) - done) / 60:.1f} min left in fitting", flush=True)
    # ---- replays
    U = [x for x in units(splits) if any(not unit_path(x[0], x[2], var).exists() for var in VARS)]
    size = {v: len(env.table(v).starts()) for v in ALL}
    U.sort(key=lambda x: -size[x[2]])
    tot = sum(size[x[2]] for x in U) or 1
    t1 = time.time(); dn = 0
    print(f"[replay] {len(U)} units x {len(VARS)} rankers x {len(BUDGETS)} budgets, {workers} processes", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_unit, sp, tr, v): (sp, v) for sp, tr, v in U}
        for f in as_completed(fut):
            sp, v = fut[f]
            dt, o = f.result(); dn += size[v]
            el = time.time() - t1
            print(f"[replay] {sp} {v} in {dt:.0f}s: " + ", ".join(f"{k} {a:.1f}%/{b:.2f}" for k, (a, b) in o.items())
                  + f"; {100 * dn / tot:.0f}% of episodes; {el / 60:.1f} min, ~{el / dn * (tot - dn) / 60:.1f} min left", flush=True)
    print(f"[go {' '.join(splits)}] all done in {(time.time() - t0) / 60:.1f} min", flush=True)


def smoke():
    """R0 on one lso volume (all budgets) must equal J4's ref_R3; then time R3 there if its ranker exists."""
    import env
    name, tr, va = next(p for p in J1.parts() if p[0] == "lso:04-03")
    v = "vol_09"
    t0 = time.time()
    z = np.load(J1OUT / "dump" / "lso" / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    dirm = S3.load_dir(tr); t = env.table(v); land = s - np.rint(u).astype(int)
    ref = np.load(S3.unit_path("lso", v, "ref_R3"))
    fn = make_rankfn("R0", t, s, P, None)
    for B in BUDGETS:
        info = {}
        ok, n = simulate(t, s, u, fn, dirm, max_steps=B, info=info)
        a = J1.episode_array(ok, n, info, land) if B == 50 else np.column_stack([ok, n]).astype(np.int16)
        assert np.array_equal(a, ref[str(B)]), (v, B)
        print(f"  R0 {v} budget {B}: equal to J4 ref_R3 ({100 * ok.mean():.1f}% / {n.mean():.2f}); {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ report
def load():
    R, Bd = {}, {}
    for sp in ("cv5", "lso", "r2o"):
        for var in VARS:
            for v in ALL:
                f = unit_path("cv5" if (sp == "r2o" and v in RASTER) else sp, v, var)
                if not f.exists():
                    continue
                z = np.load(f)
                R.setdefault(sp, {}).setdefault(var, {})[v] = z["50"]
                for B in BUDGETS[1:]:
                    Bd.setdefault(sp, {}).setdefault(var, {}).setdefault(B, {})[v] = z[str(B)]
    return R, Bd


def stats(V, BV, vols):
    A = np.vstack([V[v] for v in vols])
    fin = np.abs(A[:, 2:5]).max(1)
    o = dict(exact=100 * A[:, 0].mean(), img=A[:, 1].mean(), p90=np.percentile(A[:, 1], 90), w1=100 * (fin <= 1).mean(), w2=100 * (fin <= 2).mean())
    for B in (10, 12, 15, 20, 25):
        o[f"b{B}"] = 100 * np.concatenate([BV[B][v][:, 0] for v in vols]).mean()
    return o


def report():
    R, Bd = load()
    L = []
    # check R0 == J4 ref_R3, every episode, every budget
    for sp in R:
        if "R0" not in R[sp]:
            continue
        same = tot = 0
        for v in R[sp]["R0"]:
            f = S3.unit_path("cv5" if (sp == "r2o" and v in RASTER) else sp, v, "ref_R3")
            if f.exists():
                z = np.load(f); tot += 1
                same += np.array_equal(z["50"], R[sp]["R0"][v]) and all(np.array_equal(z[str(B)], Bd[sp]["R0"][B][v]) for B in BUDGETS[1:])
        L.append(f"R0 vs J4 ref_R3 ({sp}): {same}/{tot} volumes identical on every column and budget")
    L += ["", "| split | ranker | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days | scoring days* |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    full = {sp: [var for var in VARS if var in R.get(sp, {}) and len(R[sp][var]) == 40] for sp in ("lso", "r2o", "cv5")}
    for sp in ("lso", "r2o", "cv5"):
        for var in full[sp]:
            o = stats(R[sp][var], Bd[sp][var], ALL)
            g = {k: stats(R[sp][var], Bd[sp][var], vs) for k, vs in (("r", RASTER), ("o", OUTWARD), ("c", CHOOSE_VOLS), ("s", SCORE_VOLS))}
            L.append(f"| {sp} | {var} | {o['exact']:.2f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
                     + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25)) + " | "
                     + " | ".join(f"{g[k]['exact']:.1f}% / {g[k]['img']:.2f}" for k in "rocs") + " |")
    L += ["", "| split | ranker | vs R0 points (95%) | images (95%) | choosing days: points (95%) | scoring days*: points | volumes losing > 5 points | rule |",
          "|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for sp in ("lso", "r2o", "cv5"):
        for var in full[sp]:
            if var == "R0" or "R0" not in full[sp]:
                continue
            b = J1.boot(R[sp][var], R[sp]["R0"], ALL)
            bc = J1.boot(R[sp][var], R[sp]["R0"], CHOOSE_VOLS)
            bs = J1.boot(R[sp][var], R[sp]["R0"], SCORE_VOLS)
            dv = S3.vol_loss(R[sp][var], R[sp]["R0"], ALL)
            los = ", ".join(f"{v[-2:]}{'*' if v in SCORE_VOLS else ''} {d:+.1f}" for v, d in sorted(dv.items(), key=lambda x: x[1]) if d < -5) or "none"
            okk = b[0] > 0 and min(dv.values()) >= -5
            if sp in ("lso", "r2o"):
                verdict.setdefault(var, {})[sp] = okk
            L.append(f"| {sp} | {var} | {b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f}) | {b[3]:+.2f} ({b[4]:+.2f} to {b[5]:+.2f}) | "
                     f"{bc[0]:+.2f} ({bc[1]:+.2f} to {bc[2]:+.2f}) | {bs[0]:+.2f} | {los} | {'' if sp == 'cv5' else ('gain' if okk else 'no')} |")
    L.append("")
    for var, d in verdict.items():
        L.append(f"- {var}: " + ", ".join(f"{sp} {'gain, no volume < -5' if x else 'NO'}" for sp, x in d.items())
                 + f" -> {'PASS' if len(d) == 2 and all(d.values()) else ('FAIL' if not all(d.values()) else 'incomplete')}")
    # per volume (choosing days and scoring days, lso)
    if "lso" in R and all(v in R["lso"] for v in VARS):
        L += ["", "Per volume, lso, exact % (R0 / R2 / R3); * = scoring day:"]
        L.append(" · ".join(f"{v[-2:]}{'*' if v in SCORE_VOLS else ''} " + "/".join(f"{100 * R['lso'][var][v][:, 0].mean():.0f}" for var in VARS) for v in ALL))
    txt = "\n".join(L)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    for sp in R:
        d = {}
        for var in R[sp]:
            for v in R[sp][var]:
                d[f"{var}|50|{v}"] = R[sp][var][v]
                for B in BUDGETS[1:]:
                    d[f"{var}|{B}|{v}"] = Bd[sp][var][B][v]
        np.savez_compressed(OUT / f"{sp}.npz", **d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", nargs="+")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fit-conc", type=int, default=7)
    ap.add_argument("--fit-threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.smoke:
        smoke()
    if a.go:
        go(a.go, a.fit_conc, a.fit_threads, a.workers)
    if a.report:
        report()


if __name__ == "__main__":
    main()
