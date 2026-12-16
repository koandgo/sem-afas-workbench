"""Stage 1: a jump that never trains on a synthetic margin frame, replayed with the old and the new finish.

    python finish/fc07_marginfree.py              all 5 folds as 5 parallel processes (about 3-5 min on 16 cores)
    python finish/fc07_marginfree.py --fold 0     one fold (worker), then that fold's table (about 1-2 min)
    python finish/fc07_marginfree.py --report     the tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01_patterns.py) and the cached direction models finish/cache/dir_{all,raster}_*.joblib
(fc02_skip.py).  Only the jump is trained here; the ranker table P and the direction models do not depend on the jump.

Jumps:
    old   the v3_clean jump as it is: trained on every start, so on probes that land on synthetic margin frames
    int   same model and inputs, trained ONLY on starts whose six probes are all recorded frames ("interior" starts).
          It never sees a synthetic frame in training.  At test time it still receives them (83.6% of starts): the
          benchmark serves them and the controller may not know which frames they are.
Finishes (fc02_skip.simulate):
    v3            v3_clean's check order (the jump's rounding remainder), all six neighbours checked
    all|tau       direction model trained on all training volumes orders the checks; stop when the best is below tau
    raster|tau    the same with the direction model trained on vol_01..13 only (recording-order control)
tau = 0 never skips.  5 folds only; days held out are not run here.  Thresholds are not tuned here.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "v3_clean"))
DUMP, OUT, CACHE = HERE / "dump", HERE / "out", HERE / "cache"
FINISHES = [("v3", None, 0.0), ("all|0", "all", 0.0), ("all|0.02", "all", 0.02), ("raster|0", "raster", 0.0), ("raster|0.02", "raster", 0.02)]
JUMPS = ["old", "int"]
REF = "old#v3"
DAYS = [(1, 7, "03-29"), (8, 13, "04-03"), (14, 15, "08-24"), (16, 17, "08-27"), (18, 24, "10-08"), (25, 31, "10-29"), (32, 40, "10-31")]
CHOOSING = ("03-29", "08-24", "10-08", "10-31")          # night/SCORING.md


def key(vols):
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def probes_recorded(t, s):
    """True for starts whose six probes all land on recorded frames (no synthetic margin frame)."""
    import ctrl as C
    r = [t.rows(s + p) for p in C.CROSS]
    assert all((x >= 0).all() for x in r), "a +/-2 probe from a recorded start left the open world"
    return np.all([t.recorded[x] for x in r], 0)


def jump_X(t, s):
    import ctrl as C
    f0 = t.F[t.rows(s)]
    return np.hstack([t.F[t.rows(s + p)][:, C.DIFF] - f0[:, C.DIFF] for p in C.CROSS]).astype(np.float32)


def fit_int_jump(train_vols, prog):
    """v3_clean's three jump regressors, trained only on interior starts."""
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    import env
    import ctrl as C
    f = CACHE / f"jump_int_{key(train_vols)}.joblib"
    if f.exists():
        prog("margin-free jump loaded from cache"); prog("-"); prog("-")
        return joblib.load(f)
    X, Y, n_all = [], [], 0
    for v in sorted(train_vols):
        t = env.table(v)
        s = t.starts(); n_all += len(s)
        s = s[probes_recorded(t, s)]
        for p in C.CROSS:                                                     # belt and braces: no synthetic row enters training
            assert t.recorded[t.rows(s + p)].all() and t.recorded[t.rows(s)].all()
        X.append(jump_X(t, s)); Y.append(s.astype(np.float32))
    X, Y = np.vstack(X), np.vstack(Y)
    ms = []
    for ax in range(3):
        ms.append(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                random_state=0).fit(X, Y[:, ax]))
        prog(f"margin-free jump, knob {ax + 1}/3 trained on {len(Y)} of {n_all} starts (largest offset {int(np.abs(Y).max())})")
    CACHE.mkdir(exist_ok=True)
    joblib.dump(ms, f)
    return ms


def load_dir(tag, vols):
    import joblib
    f = CACHE / f"dir_{tag}_{key(vols)}.joblib"
    if not f.exists():
        raise SystemExit(f"missing {f}: run finish/fc02_skip.py first (this script does not train direction models)")
    return joblib.load(f)


def worker(fold):
    import env
    from fc02_skip import simulate
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    total = 3 + len(va) * len(JUMPS) * len(FINISHES)
    done = [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        print(f"[fold {fold}] step {done[0]}/{total}: {msg}; {el:.0f}s elapsed, ~{el / done[0] * (total - done[0]):.0f}s left", flush=True)

    jump = fit_int_jump(tr, prog)
    M = {"all": load_dir("all", tr), "raster": load_dir("raster", [v for v in tr if int(v[-2:]) <= 13])}
    res = {}
    for vid in va:
        t = env.table(vid)
        z = np.load(DUMP / f"{vid}.npz")
        s, P = z["s"], z["P"]
        assert int(z["fold"]) == fold and np.array_equal(s, t.starts())
        U = {"old": z["u"], "int": np.stack([m.predict(jump_X(t, s)) for m in jump], 1)}
        res[f"{vid}#meta#s"], res[f"{vid}#meta#mp"] = s, ~probes_recorded(t, s)
        for j in JUMPS:
            res[f"{vid}#meta#u_{j}"] = U[j]
            for name, tag, tau in FINISHES:
                ok, n = simulate(t, s, U[j], P, M[tag] if tag else None, tau, order="model" if tag else "v3")
                res[f"{vid}#{j}#{name}#ok"], res[f"{vid}#{j}#{name}#n"] = ok, n
                prog(f"{vid} jump {j:3s} finish {name:11s} {100 * ok.mean():5.1f}% / {n.mean():5.2f}")
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fc07_fold{fold}.npz", **res)


def report(folds=range(5)):
    R, META = {}, {}
    for f in folds:
        z = np.load(OUT / f"fc07_fold{f}.npz")
        for k in z.files:
            p = k.split("#")
            if p[1] == "meta":
                META.setdefault(p[0], {})[p[2]] = z[k]
            else:
                R.setdefault(f"{p[1]}#{p[2]}", {}).setdefault(p[0], {})[p[3]] = z[k]
    vols = sorted(META)
    day = {f"vol_{i:02d}": d for a, b, d in DAYS for i in range(a, b + 1)}
    groups = {"all": vols, "raster": [v for v in vols if int(v[-2:]) <= 13], "outward": [v for v in vols if int(v[-2:]) >= 14],
              "choosing": [v for v in vols if day[v] in CHOOSING], "scoring": [v for v in vols if day[v] not in CHOOSING]}
    n_ep = sum(len(META[v]["s"]) for v in vols)

    def agg(V, vs, sel=None, budget=50):
        ok = np.concatenate([(V[v]["ok"] * (V[v]["n"] <= budget))[sel[v] if sel else slice(None)] for v in vs])
        n = np.concatenate([V[v]["n"][sel[v] if sel else slice(None)] for v in vs])
        return (100 * ok.mean(), n.mean(), len(ok)) if len(ok) else (float("nan"), float("nan"), 0)

    def boot(V, W, B=4000):
        rng = np.random.default_rng(0)
        a = np.array([[V[v]["ok"].sum(), W[v]["ok"].sum(), V[v]["n"].sum(), W[v]["n"].sum(), len(V[v]["ok"])] for v in vols], float)
        d = np.array([(lambda q: (100 * (q[0] - q[1]) / q[4], (q[2] - q[3]) / q[4]))(a[rng.integers(0, len(vols), len(vols))].sum(0)) for _ in range(B)])
        return np.percentile(d[:, 0], [2.5, 97.5]), np.percentile(d[:, 1], [2.5, 97.5])

    print(f"\nMARGIN-FREE JUMP, folds {list(folds)}, {len(vols)} volumes, {n_ep} episodes, 5-fold models, 50-image budget")
    print("\n1. WHERE THE JUMP LANDS (before any finish)")
    print("   jump   starts                    n      exact   within 1   within 2   mean distance   longest jump predicted")
    for j in JUMPS:
        for lab, want in (("all starts", None), ("no probe in the margin", False), ("a probe in the margin", True)):
            L, U = [], []
            for v in vols:
                m = np.ones(len(META[v]["s"]), bool) if want is None else META[v]["mp"] == want
                u = META[v][f"u_{j}"][m]
                L.append(META[v]["s"][m] - np.rint(u).astype(int)); U.append(u)
            L, U = np.vstack(L), np.vstack(U)
            ch = np.abs(L).max(1)
            print(f"   {j:5s}  {lab:24s} {len(L):6d}   {100 * (ch == 0).mean():5.1f}%    {100 * (ch <= 1).mean():5.1f}%     {100 * (ch <= 2).mean():5.1f}%"
                  f"        {np.abs(L).sum(1).mean():5.2f}          {np.abs(U).max():5.2f}")

    print("\n2. END TO END: exact success / mean images")
    print("   jump  finish        all 40          vol 01-13       vol 14-40       choosing days   scoring days    within 25   vs v3_clean, 95% over volumes: points, images")
    ref = R[REF]
    for j in JUMPS:
        for name, _, _ in FINISHES:
            V = R[f"{j}#{name}"]
            cells = "   ".join(f"{agg(V, groups[g])[0]:5.1f}% / {agg(V, groups[g])[1]:5.2f}" for g in ("all", "raster", "outward", "choosing", "scoring"))
            a, r = agg(V, vols), agg(ref, vols)
            ci, cn = boot(V, ref)
            tail = "reference" if f"{j}#{name}" == REF else f"{a[0] - r[0]:+5.1f} ({ci[0]:+5.1f} to {ci[1]:+5.1f}), {a[1] - r[1]:+5.2f} ({cn[0]:+5.2f} to {cn[1]:+5.2f})"
            print(f"   {j:4s}  {name:11s}   {cells}   {agg(V, vols, budget=25)[0]:5.1f}%      {tail}")

    show = [REF, "int#v3", "int#all|0", "int#all|0.02", "int#raster|0", "int#raster|0.02"]
    print("\n3. BY WHETHER A PROBE TOUCHES THE MARGIN, AND BY START DISTANCE (largest offset on any knob): exact success / images")
    print("   " + " " * 26 + "".join(f"{c:>18s}" for c in show))
    sels = [("no probe in the margin", {v: ~META[v]["mp"] for v in vols}), ("a probe in the margin", {v: META[v]["mp"] for v in vols})]
    sels += [(f"start {k} steps out", {v: np.abs(META[v]["s"]).max(1) == k for v in vols}) for k in range(6)]
    for lab, sel in sels:
        n = agg(ref, vols, sel)[2]
        if n:
            print(f"   {lab:22s} {n:6d}" + "".join(f"   {agg(R[c], vols, sel)[0]:5.1f}% / {agg(R[c], vols, sel)[1]:5.2f}" for c in show))

    print("\n4. PER VOLUME: exact success / images")
    print("   volume  day    half n     " + "".join(f"{c:>18s}" for c in show))
    for v in vols:
        s = META[v]["s"]
        print(f"   {v}  {day[v]}  {int(np.abs(s).max())}  {len(s):5d}" + "".join(f"   {100 * R[c][v]['ok'].mean():5.1f}% / {R[c][v]['n'].mean():5.2f}" for c in show))
    print("\nNot final numbers: 5 folds only, replay only, and thresholds 0 and 0.02 were first seen on all 40 volumes (fc02).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--no-table", action="store_true", help="with --fold: do not print that fold's table (used by the parallel run)")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.fold is not None:
        worker(a.fold)
        return None if a.no_table else report([a.fold])
    t0 = time.time()
    th = max(2, (os.cpu_count() or 8) // 5)
    print(f"5 folds in parallel, {th} threads each. Each fold: 3 jump fits (seconds) then 8 volumes x 10 replays. Estimate 3-5 min in all.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS=str(th))
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f), "--no-table"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a fold failed: rerun it alone with --fold N to see the error")
    report()
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
