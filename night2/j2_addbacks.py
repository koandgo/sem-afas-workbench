"""J2 item 1: the two accuracy add-backs of v4_reorder, scored against the simple reorder finish under cv5, lso and r2o.

    python night2/j2_addbacks.py                    all parts (5 cv5 folds, 7 lso days, 1 r2o), 7 at a time, 2 threads each
    python night2/j2_addbacks.py --part cv5:0       one part (worker); --check also compares form a with J1's arrays
    python night2/j2_addbacks.py --report           section tables from the saved arrays (seconds)

Forms (all: v3_clean probes + jump, direction model orders the neighbour checks, nothing skipped, J1's dumps and models):
    a   plain ranker (v3_clean's), move if sharper AND P > 0.2                      = J1 controller B
    b   near-weighted ranker (pairs weighted 1/(1+d)^2), same move rule
    c   plain ranker, move if (sharper AND P > 0.2) OR P > 0.97
    d   near-weighted ranker and the 0.97 override                                 = v4_reorder as committed by the other chat
The near-weighted ranker is finish/fc13_ranker.rank_data(vols, axis_only=False, weight="near") (the same recipe as
v4_reorder/ctrl.rank_data), trained on each part's training volumes only.  cv5 rankers are read from finish/cache
(read only); lso and r2o rankers are trained here into night2/out/j2/cache.
Inputs: night2/out/j1/dump/<split>/<vol>.npz (s, u, P) and the direction models J1 used (finish/cache for cv5,
night2/out/j1/cache for lso and r2o).  Budgets 10/12/15/20/25 are true reruns.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j1_baseline as J1                                  # parts(), key(), episode_array(), stats(), boot(), day lists

OUT = HERE / "out" / "j2"
CACHE = OUT / "cache"
J1OUT = HERE / "out" / "j1"
FORMS = ("a", "b", "c", "d")
LABEL = {"a": "a reorder only", "b": "b + near ranker", "c": "c + 0.97 override", "d": "d both"}
CFG = {"a": ("P", None), "b": ("Pn", None), "c": ("P", 0.97), "d": ("Pn", 0.97)}
BUDGETS = J1.BUDGETS
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING


# ------------------------------------------------------------------------------------------------ models
def near_ranker(tr, prog):
    import joblib
    import fc13_ranker as R13                              # finish/ is on sys.path via j1_baseline
    k = J1.key(tr)
    for d in (ROOT / "finish" / "cache", CACHE):
        f = d / f"rank_all_near_{k}.joblib"
        if f.exists():
            prog(f"near ranker loaded from {f.parent.parent.name}/{f.parent.name}/{f.name}")
            return joblib.load(f)
    R13.CACHE = CACHE                                      # fit_rank writes only here
    CACHE.mkdir(parents=True, exist_ok=True)
    return R13.fit_rank(tr, "all near", prog)


def dir_models(tr):
    import joblib
    k = J1.key(tr)
    for d in (ROOT / "finish" / "cache", J1OUT / "cache"):
        f = d / f"dir_all_{k}.joblib"
        if f.exists():
            return joblib.load(f), f
    raise SystemExit(f"direction models for key {k} not found (run night2/j1_baseline.py first)")


# ------------------------------------------------------------------------------------------------ simulate (tracked)
def simulate(t, s, u, P, models, pthr=0.2, phi=None, max_steps=50, info=None):
    """J1's tracked copy of fc02_skip.simulate (order="model", tau=0) with fc02's phi override added:
    move if (sharper AND P > pthr) OR P > phi."""
    import ctrl as C
    from fc02_skip import DIRS, ND, LV, keep
    lv, F = t.F[:, LV], t.F
    n_ep = len(s)
    b = [tuple(s[i] - np.rint(u[i]).astype(int)) for i in range(n_ep)]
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

    def test(i, d, p):
        rb, rp = row(b[i]), row(p)
        if (lv[rp] > lv[rb] and P[rb, d] > pthr) or (phi is not None and P[rb, d] > phi):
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
                if p not in rej[i]:
                    c.append((d, p))
            cand.append(c)
        need = [k for k, i in enumerate(act) if cand[k] and not first[i] and not any(p in seen[i] for _, p in cand[k])]
        Q = np.zeros((len(act), 6))
        if need:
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


# ------------------------------------------------------------------------------------------------ worker
def worker(pname, check=False):
    import env
    from fc13_ranker import table_P
    t0 = time.time()
    split = pname.split(":")[0]
    name, tr, va = next(p for p in J1.parts() if p[0] == pname)
    total = 2 + len(va) * len(FORMS) * len(BUDGETS)
    done = [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        print(f"[{pname}] step {done[0]}/{total}: {msg}; {el:.0f}s elapsed, ~{el / done[0] * (total - done[0]):.0f}s left", flush=True)

    print(f"[{pname}] train {len(tr)} volumes (key {J1.key(tr)}), score {len(va)}: {','.join(v[-2:] for v in va)}", flush=True)
    rn = near_ranker(tr, prog)
    dirm, fdir = dir_models(tr)
    prog(f"direction models from {fdir.parent.parent.name}/{fdir.parent.name}/{fdir.name}")
    ref = None
    if check:
        z = np.load(J1OUT / f"{split}.npz")
        ref = {k: z[k] for k in z.files}
    res, bad = {}, []
    for vid in va:
        t = env.table(vid)
        z = np.load(J1OUT / "dump" / split / f"{vid}.npz")
        assert str(z["train_key"]) == J1.key(tr), (vid, z["train_key"])
        s, u = z["s"], z["u"]
        T = {"P": z["P"], "Pn": table_P(t, rn)}
        land = s - np.rint(u).astype(int)
        for c in FORMS:
            tab, phi = CFG[c]
            for B in BUDGETS:
                info = {}
                ok, n = simulate(t, s, u, T[tab], dirm, phi=phi, max_steps=B, info=info)
                if B == 50:
                    res[f"{c}_{vid}"] = J1.episode_array(ok, n, info, land)
                    if ref is not None and c == "a":
                        same = np.array_equal(ref[f"B|50|{vid}"], res[f"{c}_{vid}"])
                        if not same:
                            bad.append(vid)
                else:
                    res[f"{c}_b{B}_{vid}"] = np.column_stack([ok, n]).astype(np.int16)
                    if ref is not None and c == "a" and not np.array_equal(ref[f"B|{B}|{vid}"], res[f"{c}_b{B}_{vid}"]):
                        bad.append(f"{vid}@{B}")
                prog(f"{vid} {c} budget {B:2d}: {100 * ok.mean():5.1f}% / {n.mean():5.2f}")
    if check:
        print(f"[{pname}] form a vs J1 B (all budgets, every column): {'IDENTICAL' if not bad else 'DIFFERENT ' + str(bad)}", flush=True)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "parts" / f"{pname.replace(':', '_')}.npz", **res)
    print(f"[{pname}] done in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ driver
def run_all(only=None, conc=7, threads=2):
    P = [p[0] for p in J1.parts()]
    if only:
        P = [p for p in P if p.split(":")[0] in only]
    todo = [p for p in P if not (OUT / "parts" / f"{p.replace(':', '_')}.npz").exists()]
    print(f"{len(todo)} parts to run ({len(P) - len(todo)} saved), {conc} at a time, {threads} threads each. "
          f"Estimate: cv5 ~4 min per part, lso/r2o ~6 min per part (ranker fit ~2 min); ~15 min in all.", flush=True)
    t0 = time.time()
    envv = dict(os.environ, OMP_NUM_THREADS=str(threads))
    queue, running, failed, finished = list(todo), [], [], [0]
    lock = threading.Lock()

    def pump(p, nm):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
        rc = p.wait()
        with lock:
            finished[0] += 1
            if rc:
                failed.append(nm)
            el = time.time() - t0
            print(f"=== part {nm} finished (rc {rc}); {finished[0]}/{len(todo)} parts done, {el / 60:.1f} min elapsed, "
                  f"~{el / finished[0] * (len(todo) - finished[0]) / 60:.1f} min left (rough)", flush=True)

    while queue or running:
        running = [(p, th) for p, th in running if th.is_alive()]
        while queue and len(running) < conc:
            nm = queue.pop(0)
            p = subprocess.Popen([sys.executable, "-u", __file__, "--part", nm, "--check"], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, env=envv)
            th = threading.Thread(target=pump, args=(p, nm)); th.start()
            running.append((p, th))
        time.sleep(2)
    if failed:
        raise SystemExit(f"failed parts: {failed}")
    print(f"all parts done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------ report
def load():
    R, Bd = {}, {}
    for f in sorted((OUT / "parts").glob("*.npz")):
        split = f.stem.split("_")[0]
        z = np.load(f)
        for k in z.files:
            p = k.split("_")
            c, vid = p[0], "_".join(p[-2:])
            if len(p) == 3:
                R.setdefault(split, {}).setdefault(c, {})[vid] = z[k]
            else:
                Bd.setdefault(split, {}).setdefault(c, {}).setdefault(int(p[1][1:]), {})[vid] = z[k]
    if "r2o" in R and "cv5" in R:                           # r2o raster volumes = cv5 (as J1)
        for c in FORMS:
            for v in RASTER:
                R["r2o"][c][v] = R["cv5"][c][v]
                for B in Bd["r2o"][c]:
                    Bd["r2o"][c][B][v] = Bd["cv5"][c][B][v]
    return R, Bd


def report():
    R, Bd = load()
    for sp in R:                                            # per-split arrays, keys <form>|<budget>|<vol> (J1 layout)
        d = {}
        for c in R[sp]:
            for v, a in R[sp][c].items():
                d[f"{c}|50|{v}"] = a
            for B in Bd[sp][c]:
                for v, a in Bd[sp][c][B].items():
                    d[f"{c}|{B}|{v}"] = a
        np.savez_compressed(OUT / f"{sp}.npz", **d)
    sps = [s for s in ("cv5", "lso", "r2o") if s in R and all(len(R[s].get(c, {})) == 40 for c in FORMS)]
    choosing = [v for v in ALL if DAY_OF[v] in CHOOSING]
    L = ["| split | form | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sp in sps:
        for c in FORMS:
            o = J1.stats(R[sp][c], Bd[sp][c], ALL)
            g = {nm: J1.stats(R[sp][c], Bd[sp][c], vs) for nm, vs in (("r", RASTER), ("o", OUTWARD), ("c", choosing))}
            L.append(f"| {sp} | {LABEL[c]} | {o['exact']:.1f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
                     + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25))
                     + " | " + " | ".join(f"{g[k]['exact']:.1f}% / {g[k]['img']:.2f}" for k in "roc") + " |")
    L += ["", "Per-volume numbers only for choosing-day volumes; scoring-day volumes are only named when they lose more than "
          "5 points (the rule needs it). r2o per-volume lists cover vol_14-40 only (vol_01-13 repeat cv5).", "",
          "| split | form | exact vs a (points, 95%) | images vs a (95%) | volumes losing > 5 points | choosing-day volumes changing > 2 points |",
          "|---|---|---|---|---|---|"]
    verdict = {}
    for sp in sps:
        for c in "bcd":
            d = J1.boot(R[sp][c], R[sp]["a"], ALL)
            dv = {v: 100 * (R[sp][c][v][:, 0].mean() - R[sp]["a"][v][:, 0].mean()) for v in ALL}
            vols = [v for v in ALL if not (sp == "r2o" and v in RASTER)]
            big = ", ".join(f"{v[-2:]} {dv[v]:+.1f}" for v in sorted(vols, key=lambda q: dv[q]) if abs(dv[v]) > 2 and v in choosing) or "none"
            lose5 = [v for v in vols if dv[v] < -5]
            verdict.setdefault(c, []).append((sp, d[0], lose5))
            L.append(f"| {sp} | {c} | {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) | {d[3]:+.2f} ({d[4]:+.2f} to {d[5]:+.2f}) | "
                     f"{', '.join(v[-2:] for v in lose5) or 'none'} | {big} |")
    L += ["", "Rule: gain over a under lso AND r2o, and no volume losing more than 5 points (any split)."]
    for c in "bcd":
        v = {sp: (g, l) for sp, g, l in verdict.get(c, [])}
        if "lso" in v and "r2o" in v:
            ok = v["lso"][0] > 0 and v["r2o"][0] > 0 and not any(l for _, l in v.values())
            L.append(f"- {LABEL[c]}: lso {v['lso'][0]:+.2f}, r2o {v['r2o'][0]:+.2f}, volumes losing > 5: "
                     f"{sorted(set(x for _, l in v.values() for x in l)) or 'none'} -> {'PASSES' if ok else 'FAILS'}")
    txt = "\n".join(L)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--conc", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.report:
        return report()
    if a.part:
        return worker(a.part, check=a.check)
    run_all(a.only, a.conc, a.threads)
    report()


if __name__ == "__main__":
    main()
