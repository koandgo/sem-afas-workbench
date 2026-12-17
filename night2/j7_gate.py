"""J7: a different clean sharpness gate in the finish (reorder controller B), under lso (headline) and r2o.

    python night2/j7_gate.py --smoke                 one lso volume: gate S must equal J1's B on every column and budget
    python night2/j7_gate.py --run SET [SET ...]     all units for these settings (lso 40 vols, r2o 14-40, cv5 01-13), 12 procs
    python night2/j7_gate.py --choose SET [...]      lso numbers on the CHOOSING days only (for picking threshold / column)
    python night2/j7_gate.py --report SET [...]      headline tables against the reference, saved arrays (passing gates)
    python night2/j7_gate.py --bright                diagnosis: correlation of S with mean brightness per lattice

The finish moves to a neighbour only if the gate says it is sharper AND the ranker P > pthr.  Menu, fixed before any run:
  S            reference: gate = column 133 (log normalised variance = log var/mean^2), pthr 0.2  (= J1's B)
  none<pp>     no sharpness gate, ranker alone, pthr = pp/100, pp in 20, 35, 50, 65 (pick on choosing days)
  c<NNN>       gate = single column NNN in place of S, pthr 0.2.  Chosen by definition (feat.py), all independent of the
               image mean (subtracted before the FFT) and of gain (each is a ratio to the corner noise power):
                 c132  kc: first spatial frequency where ring power / noise falls below 2 (spectral cutoff, cycles/px)
                 c010  log(ring power / noise), ring 0.063-0.078 cycles/px (low-mid band)
                 c013  log(ring power / noise), ring 0.117-0.144 cycles/px (mid band)
                 c016  log(ring power / noise), ring 0.218-0.268 cycles/px (high-mid band)
               (polar sectors 20-115 and the ellipse terms 116-131 are directional/astigmatic: excluded by definition)
  andS_c<NNN>  move only if S AND column NNN both say sharper (NNN = best c on choosing days)
  orS_c<NNN>   move if either says sharper
  lap          gate = log(var(Laplacian(frame)) / var(frame)), computed from the rendered frames (j7_lap.py)
  ..._R3       with J4's walk limit 3 (never check or accept a point more than 3 steps from the landing)
Selection rule (declared): highest exact success on the choosing days under lso at budget 50; tie -> fewer images.
Reuses J1's dumps (s, u, P) and direction models; nothing is retrained.  Budgets 10/12/15/20/25 are TRUE reruns.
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

OUT = HERE / "out" / "j7"
J1OUT = HERE / "out" / "j1"
BUDGETS = [50, 25, 20, 15, 12, 10]
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING
CHOOSE_VOLS = [v for v in ALL if DAY_OF[v] in CHOOSING]
FORBID = {134, 135, 136}


def parse(name):
    o = dict(gate=("col", 133), pthr=0.2, R=None)
    s = name
    m = re.search(r"_R(\d)$", s)
    if m:
        o["R"] = int(m.group(1)); s = s[:m.start()]
    if s == "S":
        pass
    elif s.startswith("none"):
        o["gate"] = ("none",); o["pthr"] = int(s[4:]) / 100
    elif re.fullmatch(r"c\d{3}", s):
        o["gate"] = ("col", int(s[1:]))
    elif re.fullmatch(r"(and|or)S_c\d{3}", s):
        o["gate"] = (s[:s.index("S")], 133, int(s[-3:]))
    elif s == "lap":
        o["gate"] = ("lap",)
    else:
        raise ValueError(name)
    for c in o["gate"][1:]:
        assert c not in FORBID and 0 <= c <= 133, name
    return o


def gate_fn(t, gate):
    """Returns better(rb, rp) -> bool: is row rp sharper than row rb by this gate."""
    F = t.F
    if gate[0] == "none":
        return lambda rb, rp: True
    if gate[0] == "col":
        g = F[:, gate[1]]
        return lambda rb, rp: g[rp] > g[rb]
    if gate[0] in ("and", "or"):
        a, c = F[:, gate[1]], F[:, gate[2]]
        if gate[0] == "and":
            return lambda rb, rp: a[rp] > a[rb] and c[rp] > c[rb]
        return lambda rb, rp: a[rp] > a[rb] or c[rp] > c[rb]
    if gate[0] == "lap":
        z = np.load(OUT / "lap" / f"{t.vid}.npz")
        assert np.array_equal(z["off"].astype(int), t.off), t.vid
        g = z["lap"]
        return lambda rb, rp: g[rp] > g[rb]
    raise ValueError(gate)


# ------------------------------------------------------------------------------------------------ simulate
def simulate(t, s, u, P, models, opt, max_steps=50, info=None):
    """j3_stop.simulate with tau = 0 (no early stop) and the sharpness test replaced by the gate.  With opt = parse('S')
    it is J1's B (checked in --smoke and in --report on every episode)."""
    import ctrl as C
    from fc02_skip import DIRS, ND, keep
    F = t.F
    better = gate_fn(t, opt["gate"])
    pthr, R = opt["pthr"], opt["R"]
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
    inbox = (lambda i, p: True) if R is None else (lambda i, p: np.abs(np.array(p) - land[i]).max() <= R)

    def test(i, d, p):
        rb, rp = row(b[i]), row(p)
        if better(rb, rp) and P[rb, d] > pthr:
            rej[i].add(b[i]); hint[i] = hint[i] - DIRS[d]; b[i] = p; held[i].add(p)
            if p == (0, 0, 0) and nopt[i] < 0:
                nopt[i] = n[i]
        else:
            rej[i].add(p)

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
        info.update(b=list(b), seen=seen, held=held, nopt=nopt, n8=n8)
    return ok, n


# ------------------------------------------------------------------------------------------------ units
def units():
    """(split, training volumes, volume): lso all 40, r2o vol_14-40, cv5 vol_01-13 (r2o raster rows = cv5, J1's rule)."""
    U = []
    for name, tr, va in J1.parts():
        sp = name.split(":")[0]
        for v in va:
            if sp == "cv5" and v not in RASTER:
                continue
            U.append((sp, tr, v))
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


def run(sets, workers=12, splits=None):
    U = [x for x in units() if (splits is None or x[0] in splits) and any(not unit_path(x[0], x[2], st).exists() for st in sets)]
    import env
    size = {v: len(env.table(v).starts()) for v in ALL}
    U.sort(key=lambda x: -size[x[2]])
    tot = sum(size[x[2]] for x in U)
    print(f"{len(U)} units x {len(sets)} settings x {len(BUDGETS)} budgets; {workers} processes. "
          f"Estimate ~{0.75 * len(sets) * len(U) / workers:.0f} min (J3 rate)", flush=True)
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_unit, sp, tr, v, sets): (sp, v) for sp, tr, v in U}
        for f in as_completed(fut):
            sp, v = fut[f]
            dt = f.result()
            done += size[v]
            el = time.time() - t0
            print(f"  {sp} {v} done in {dt:.0f}s; {100 * done / tot:.0f}% of episodes; {el / 60:.1f} min elapsed, "
                  f"~{el / done * (tot - done) / 60:.1f} min left", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)


def smoke():
    import env
    sp, tr, v = next(x for x in units() if x[0] == "lso" and x[2] == "vol_14")
    t0 = time.time()
    z = np.load(J1OUT / "dump" / sp / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    dirm = load_dir(tr); t = env.table(v); land = s - np.rint(u).astype(int)
    ref = np.load(J1OUT / "lso.npz")
    for B in BUDGETS:
        info = {}
        ok, n = simulate(t, s, u, P, dirm, parse("S"), max_steps=B, info=info)
        a = J1.episode_array(ok, n, info, land) if B == 50 else np.column_stack([ok, n]).astype(np.int16)
        assert np.array_equal(a, ref[f"B|{B}|{v}"]), (v, B)
        print(f"  S {v} budget {B}: equal to J1 B; {time.time() - t0:.0f}s", flush=True)
    for st in ("none20", "c132", "andS_c013", "S_R3"):
        t1 = time.time()
        ok, n = simulate(t, s, u, P, dirm, parse(st))
        print(f"  {st:10s} {v}: ran ({time.time() - t1:.1f}s, {len(s)} episodes)", flush=True)


# ------------------------------------------------------------------------------------------------ report
def load(sets):
    R, Bd = {}, {}
    for sp in ("lso", "r2o"):
        for st in sets:
            for v in ALL:
                vsp = "cv5" if (sp == "r2o" and v in RASTER) else sp
                f = unit_path(vsp, v, st)
                if not f.exists():
                    continue
                z = np.load(f)
                R.setdefault(sp, {}).setdefault(st, {})[v] = z["50"]
                for B in BUDGETS[1:]:
                    Bd.setdefault(sp, {}).setdefault(st, {}).setdefault(B, {})[v] = z[str(B)]
    return R, Bd


def stats(V, BV, vols):
    A = np.vstack([V[v] for v in vols])
    fin = np.abs(A[:, 2:5]).max(1)
    o = dict(exact=100 * A[:, 0].mean(), img=A[:, 1].mean(), p90=np.percentile(A[:, 1], 90),
             w1=100 * (fin <= 1).mean(), w2=100 * (fin <= 2).mean())
    for B in (10, 12, 15, 20, 25):
        o[f"b{B}"] = 100 * np.concatenate([BV[B][v][:, 0] for v in vols]).mean()
    return o


def choose(sets):
    R, Bd = load(sets)
    print(f"lso, choosing days only ({len(CHOOSE_VOLS)} volumes), budget 50:")
    rows = []
    for st in sets:
        if len(R["lso"].get(st, {})) < 40:
            print(f"  {st}: incomplete"); continue
        o = stats(R["lso"][st], Bd["lso"][st], CHOOSE_VOLS)
        rows.append((st, o))
        print(f"  {st:12s} exact {o['exact']:6.2f}%  images {o['img']:5.2f}  @12 {o['b12']:5.1f}%  @15 {o['b15']:5.1f}%")
    return rows


def report(sets, ref="S"):
    R, Bd = load([ref] + sets)
    # reproduction check
    for sp in ("lso", "r2o"):
        z = np.load(J1OUT / f"{sp}.npz")
        same = all(np.array_equal(R[sp][ref][v], z[f"B|50|{v}"]) and all(np.array_equal(Bd[sp][ref][B][v], z[f"B|{B}|{v}"]) for B in BUDGETS[1:]) for v in ALL)
        o = stats(R[sp][ref], Bd[sp][ref], ALL)
        print(f"CHECK {sp} reference: {o['exact']:.2f}% / {o['img']:.2f}; identical to J1 B on every episode and budget: {same}")
    L = ["| split | gate | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster | outward | choosing days | vs S: points | images | vols losing > 5 | entry |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for sp in ("lso", "r2o"):
        for st in [ref] + sets:
            o = stats(R[sp][st], Bd[sp][st], ALL)
            g = {k: stats(R[sp][st], Bd[sp][st], vs) for k, vs in (("r", RASTER), ("o", OUTWARD), ("c", CHOOSE_VOLS))}
            if st == ref:
                dd, los, ent = "- | -", "", ""
            else:
                b = J1.boot(R[sp][st], R[sp][ref], ALL)
                dv = {v: 100 * (R[sp][st][v][:, 0].mean() - R[sp][ref][v][:, 0].mean()) for v in ALL}
                bad = sorted([(v, d) for v, d in dv.items() if d < -5], key=lambda x: x[1])
                dd = f"{b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f}) | {b[3]:+.2f} ({b[4]:+.2f} to {b[5]:+.2f})"
                los = ", ".join(f"{v[-2:]} {d:+.1f}" if DAY_OF[v] in CHOOSING else f"{v[-2:]}*" for v, d in bad) or "none"
                okk = b[0] > 0 and not bad
                verdict.setdefault(st, []).append(okk)
                verdict.setdefault(st + "|gain", []).append(b[0] > 0)
                ent = "gain, ok" if okk else "fail"
            L.append(f"| {sp} | {st} | {o['exact']:.2f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
                     + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25)) + " | "
                     + " | ".join(f"{g[k]['exact']:.1f}% / {g[k]['img']:.2f}" for k in "roc") + f" | {dd} | {los} | {ent} |")
    L.append("")
    passing = [st for st in sets if all(verdict.get(st, [False]))]
    for st in sets:
        L.append(f"- {st}: entry rule (gain under lso AND r2o, no volume losing > 5 points) {'PASS' if st in passing else 'FAIL'}")
    txt = "\n".join(L)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    # arrays for passing gates, and for gates that gain under both splits but fail only on per-volume losses
    keep = [ref] + [st for st in sets if st in passing or all(verdict.get(st + "|gain", [False])) or st.endswith("_R3")]
    for sp in ("lso", "r2o"):
        d = {}
        for st in keep:
            for v in ALL:
                d[f"{st}|50|{v}"] = R[sp][st][v]
                for B in BUDGETS[1:]:
                    d[f"{st}|{B}|{v}"] = Bd[sp][st][B][v]
        np.savez_compressed(OUT / f"{sp}.npz", **d)
    print(f"saved {OUT}/{{lso,r2o}}.npz for {keep}, keys <gate>|<budget>|<vol>")


def bright():
    """Diagnosis only: Pearson r between S (col 133) and mean brightness (col 134) over each lattice's recorded frames."""
    import env
    rs = {}
    for v in ALL:
        t = env.table(v)
        m = t.recorded
        rs[v] = np.corrcoef(t.F[m, 133], t.F[m, 134])[0, 1]
    for nm, vs in (("raster 01-13", RASTER), ("outward 14-40", OUTWARD), ("all 40", ALL)):
        a = np.array([rs[v] for v in vs])
        print(f"{nm}: median r {np.median(a):+.2f}, range {a.min():+.2f} to {a.max():+.2f}, r < -0.5 in {(a < -0.5).sum()}/{len(a)}")
    print("worst four:", ", ".join(f"{v[-2:]} {rs[v]:+.2f}" for v in ("vol_16", "vol_17", "vol_14", "vol_21")))
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", nargs="*")
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--choose", nargs="*")
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--bright", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if a.run is not None:
        for st in a.run:
            parse(st)
        return run(a.run, a.workers, a.splits)
    if a.choose is not None:
        return choose(a.choose)
    if a.report is not None:
        return report(a.report)
    if a.bright:
        return bright()


if __name__ == "__main__":
    main()
