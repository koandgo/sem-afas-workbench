"""J3: early-stopping rules on the reorder finish, under lso (headline), r2o and cv5.  Also the engine for J4 (walk limit).

    python night2/j3_stop.py --smoke                  one cv5 volume, reference must equal J1's B on every column
    python night2/j3_stop.py --run SET [SET ...]      all units (split, volume) for these settings, 14 processes
    python night2/j3_stop.py --report                 section tables from the saved parts (seconds)

Reuses J1's dumps (night2/out/j1/dump/<split>/<vol>.npz) and direction models (finish/cache for cv5, night2/out/j1/cache
otherwise); nothing is retrained.  r2o rows for vol_01-13 are the cv5 results (J1's convention).
Budgets 10/12/15/20/25 are TRUE reruns (max_steps = budget).

Stop rules (pre-declared before any run; the controller checks the side the direction model rates highest, Q = its rating):
  ref        never stop early (= J1's B)
  abs<t>     stop when Q < t                                  t = 0.02, 0.05
  rel<c>     stop when Q < c * r, r = the rating the model gave the side most recently checked AND rejected at the current
             best (reset when the controller moves; no stop before one rated rejection at this position)
             c = 0.05, 0.10, 0.20
  ...m<k>    stop only once at least k of the six neighbours of the current best are known worse (checked and rejected
             there, or the previous best)                      k = 2, 3
  fp_...     before stopping, the focus pair (focus +1 and -1) of the current best must be checked: when the rule says stop
             and a focus side is unchecked, check it (higher-rated one first) instead
  jg<h>_...  rule 6, declared after the first results: when the rule says stop and the jump's remaining estimate of the
             optimum (its continuous prediction relative to the current best) points more than h steps toward an
             unchecked side, check that side instead.     jg20_abs05, jg35_abs05, jg20_fp_abs05
  ...R<r>    (J4) the finish never checks or accepts a position more than r steps (largest offset on any knob) from the
             landing; such neighbours count as unavailable
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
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

OUT = HERE / "out" / "j3"
J1OUT = HERE / "out" / "j1"
BUDGETS = [50, 25, 20, 15, 12, 10]
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING
CHOOSE_VOLS = [v for v in ALL if DAY_OF[v] in CHOOSING]
J3_SETS = ["ref", "abs02", "abs05", "rel05", "rel10", "rel20", "abs05m2", "abs05m3", "rel20m3", "fp_abs02", "fp_abs05", "fp_rel20"]


def parse(name):
    """Setting name -> dict(tau, rel, minc, fp, R)."""
    o = dict(tau=0.0, rel=0.0, minc=0, fp=False, R=None, jg=None)
    s = name
    m = re.match(r"jg(\d+)_", s)
    if m:
        o["jg"] = int(m.group(1)) / 100; s = s[m.end():]
    if s.startswith("fp_"):
        o["fp"] = True; s = s[3:]
    m = re.search(r"_?R(\d)$", s)
    if m:
        o["R"] = int(m.group(1)); s = s[:m.start()]
    m = re.search(r"m(\d)$", s)
    if m:
        o["minc"] = int(m.group(1)); s = s[:m.start()]
    if s.startswith("abs"):
        o["tau"] = int(s[3:]) / 100
    elif s.startswith("rel"):
        o["rel"] = int(s[3:]) / 100
    elif s != "ref":
        raise ValueError(name)
    return o


# ------------------------------------------------------------------------------------------------ simulate
def simulate(t, s, u, P, models, opt, pthr=0.2, max_steps=50, info=None):
    """J1's copy of fc02_skip.simulate (order="model") with the stop rules above.  With opt = parse('ref') it is J1's B
    (checked in --smoke on every column).  Ratings Q are also computed at the first check (it still follows the jump's
    rounding remainder) so that the rel rule has a reference after it; this does not change any choice."""
    import ctrl as C
    from fc02_skip import DIRS, ND, LV, keep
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
    rlast = [None] * n_ep                                    # rating of the last rated check rejected at the current best
    R, tau, relc, minc, fp, jg = opt["R"], opt["tau"], opt["rel"], opt["minc"], opt["fp"], opt["jg"]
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

    def test(i, d, p, q=None):
        rb, rp = row(b[i]), row(p)
        if lv[rp] > lv[rb] and P[rb, d] > pthr:
            rej[i].add(b[i]); hint[i] = hint[i] - DIRS[d]; b[i] = p; held[i].add(p); rlast[i] = None
            if p == (0, 0, 0) and nopt[i] < 0:
                nopt[i] = n[i]
        else:
            rej[i].add(p)
            if q is not None:
                rlast[i] = q

    while act:
        X = np.full((len(act), 6, ND), np.nan, np.float32)
        cand = []
        for k, i in enumerate(act):
            fb = F[row(b[i]), :ND]
            c = []
            for d in range(6):
                p = tuple(np.array(b[i]) + DIRS[d])
                if p in seen[i] and t.in_area([p])[0]:
                    X[k, d] = F[row(p), :ND] - fb
                if p not in rej[i] and inbox(i, p):
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not any(p in seen[i] for _, p in cand[k])]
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
                q = Q[k, d]
                stop = (q < tau) or (relc > 0 and rlast[i] is not None and q < relc * rlast[i])
                if stop and minc:
                    known = sum(tuple(np.array(b[i]) + DIRS[e]) in rej[i] for e in range(6))
                    stop = known >= minc
                if stop and fp:
                    fc = [(e, pp) for e, pp in c if e < 2]
                    if fc:
                        d, p = max(fc, key=lambda z: Q[k, z[0]]); stop = False
                if stop and jg is not None:          # rule 6: the jump still points at an unchecked side
                    toward = [(sgn * hint[i][e // 2], e, pp) for e, pp in c for sgn in [1 if e % 2 == 0 else -1]]
                    toward = [z for z in toward if z[0] > jg]
                    if toward:
                        _, d, p = max(toward); stop = False
                if stop:
                    continue
            n[i] += 1; seen[i].add(p); here[i] = p
            if not t.in_area([p])[0]:
                b[i] = None; continue
            test(i, d, p, Q[k, d]); nxt.append(i)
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


# ------------------------------------------------------------------------------------------------ units
def units():
    """(split, part name, training volumes, volume) for every scored volume; r2o only for vol_14-40."""
    U = []
    for name, tr, va in J1.parts():
        sp = name.split(":")[0]
        for v in va:
            U.append((sp, name, tr, v))
    return U


_MC = {}


def load_dir(tr):
    import joblib
    k = J1.key(tr)
    if k not in _MC:
        for d in (ROOT / "finish" / "cache", J1OUT / "cache"):
            f = d / f"dir_all_{k}.joblib"
            if f.exists():
                _MC[k] = joblib.load(f); break
        else:
            raise FileNotFoundError(f"direction models for key {k}")
    return _MC[k]


def unit_path(sp, v, st):
    return OUT / "parts" / sp / v / f"{st}.npz"


def run_unit(sp, tr, v, sets):
    import env
    t0 = time.time()
    z = np.load(J1OUT / "dump" / sp / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    assert str(z["train_key"]) == J1.key(tr), (sp, v)
    dirm = load_dir(tr)
    t = env.table(v)
    land = s - np.rint(u).astype(int)
    for st in sets:
        f = unit_path(sp, v, st)
        if f.exists():
            continue
        opt = parse(st)
        res = {}
        for B in BUDGETS:
            info = {}
            ok, n = simulate(t, s, u, P, dirm, opt, max_steps=B, info=info)
            res[str(B)] = J1.episode_array(ok, n, info, land) if B == 50 else np.column_stack([ok, n]).astype(np.int16)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **res)
    return time.time() - t0


def run(sets, workers=14):
    U = [x for x in units() if any(not unit_path(x[0], x[3], st).exists() for st in sets)]
    # big outward volumes first
    import env
    size = {v: len(env.table(v).starts()) for v in ALL}
    U.sort(key=lambda x: -size[x[3]])
    tot = sum(size[x[3]] for x in U)
    print(f"{len(U)} units x {len(sets)} settings x {len(BUDGETS)} budgets; {workers} processes. "
          f"Estimate ~{0.6 * len(sets) * len(U) * 6 * 2.0 / workers / 60:.0f} min", flush=True)
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_unit, sp, tr, v, sets): (sp, v) for sp, _, tr, v in U}
        for f in as_completed(fut):
            sp, v = fut[f]
            dt = f.result()
            done += size[v]
            el = time.time() - t0
            print(f"  {sp} {v} done in {dt:.0f}s; {100 * done / tot:.0f}% of episodes; {el / 60:.1f} min elapsed, "
                  f"~{el / done * (tot - done) / 60:.1f} min left", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)


def smoke():
    """Reference on one cv5 volume of fold 0 must equal J1's saved B on every column and budget; one rule as a timing."""
    name, tr, va = J1.parts()[0]
    v = va[0]
    t0 = time.time()
    import env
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
        print(f"  ref {v} budget {B}: equal to J1 B ({100 * ok.mean():.1f}% / {n.mean():.2f}); {time.time() - t0:.0f}s", flush=True)
    for st in ("abs02", "rel10", "fp_abs05", "abs05m3", "ref_R2"):
        t1 = time.time()
        ok, n = simulate(t, s, u, P, dirm, parse(st))
        print(f"  {st:9s} {v}: {100 * ok.mean():.1f}% / {n.mean():.2f}  ({time.time() - t1:.1f}s, {len(s)} episodes)", flush=True)


# ------------------------------------------------------------------------------------------------ report helpers
def load(sets):
    """R[split][set][vol] = (n,12) at budget 50; Bd[split][set][B][vol] = (n,2).  r2o raster = cv5."""
    R, Bd = {}, {}
    for sp in ("cv5", "lso", "r2o"):
        for st in sets:
            for v in ALL:
                vv_sp = "cv5" if (sp == "r2o" and v in RASTER) else sp
                f = unit_path(vv_sp, v, st)
                if not f.exists():
                    continue
                z = np.load(f)
                R.setdefault(sp, {}).setdefault(st, {})[v] = z["50"]
                for B in BUDGETS[1:]:
                    Bd.setdefault(sp, {}).setdefault(st, {}).setdefault(B, {})[v] = z[str(B)]
    return R, Bd


def complete(R, sp, st):
    return sp in R and st in R[sp] and len(R[sp][st]) == 40


def vol_loss(Ra, Rb, vols):
    """Points gained (a - b) per volume."""
    return {v: 100 * (Ra[v][:, 0].mean() - Rb[v][:, 0].mean()) for v in vols}


def fmt_losers(dv, thr, choose_only_numbers=True):
    out = []
    for v, d in sorted(dv.items(), key=lambda x: x[1]):
        if d < -thr:
            out.append(f"{v[-2:]} {d:+.1f}" if DAY_OF[v] in CHOOSING else f"{v[-2:]}*")
    return ", ".join(out) if out else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", nargs="*")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if a.run is not None:
        sets = a.run or J3_SETS
        for st in sets:
            parse(st)
        return run(sets, a.workers)
    if a.report:
        import j3_report
        return j3_report.report()


if __name__ == "__main__":
    main()
