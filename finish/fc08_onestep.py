"""One-step probes: does a jump with probes at +/-1 (more margin-free training starts, further out) beat the +/-2 one?

    python finish/fc08_onestep.py              all 5 folds as 5 parallel processes (about 6-8 min on 16 cores)
    python finish/fc08_onestep.py --fold 0     one fold (worker), then that fold's table (about 3 min)
    python finish/fc08_onestep.py --report     the tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01), the cached direction models (fc02) and, for the comparison rows, finish/out/fc07_fold*.npz.

With probes one step out, a start is free of synthetic margin frames when it is 1 step inside the lattice surface
(2 steps for v3_clean's +/-2 probes): 11,658 such starts against 4,162, reaching 3 steps out in 27 volumes.
Jumps trained here (v3_clean's model and inputs, only the probe distance changes):
    p1int   +/-1 probes, trained ONLY on starts whose six probes are recorded frames (never sees a synthetic frame)
    p1all   +/-1 probes, trained on every start (probes of surface starts are synthetic): shows what the weaker probe
            costs by itself
Comparison rows from fc07:  old = v3_clean's +/-2 jump trained on every start,  int = +/-2 jump trained margin-free.
Finishes (fc02_skip.simulate): v3 = v3_clean's check order;  all|0, raster|0 = direction model orders the checks, no
skipping (raster = that model trained on vol_01..13 only).  5 folds only, replay only.

Image count: the simulator assumes the controller stands on the landing after the jump.  With +/-1 probes a jump of
zero lands on the start, whose six neighbours are the probes, so the finish can stop without a new image while the
controller is still on the last probe: those episodes (7 images in the simulator) get the return move added here.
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
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "v3_clean"))
import fc07_marginfree as M7

OUT, CACHE, DUMP = M7.OUT, M7.CACHE, M7.DUMP
E = np.eye(3, dtype=int)
CROSS1 = [E[0], -E[0], E[1], -E[1], E[2], -E[2]]
FINISHES = [("v3", None), ("all|0", "all"), ("raster|0", "raster")]
NEW = ["p1all", "p1int"]
REF = "old#v3"


def use_one_step():
    """Every helper (fc07's jump_X and probes_recorded, fc02's simulate) reads the probe pattern from ctrl.CROSS."""
    import ctrl as C
    C.CROSS = CROSS1


def fit_jump(train_vols, interior, prog):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    import env
    tag = "p1int" if interior else "p1all"
    f = CACHE / f"jump_{tag}_{M7.key(train_vols)}.joblib"
    if f.exists():
        for _ in range(3):
            prog(f"{tag} jump loaded from cache")
        return joblib.load(f)
    X, Y, n_all = [], [], 0
    for v in sorted(train_vols):
        t = env.table(v)
        s = t.starts(); n_all += len(s)
        if interior:
            s = s[M7.probes_recorded(t, s)]
            for p in CROSS1:                                                   # no synthetic row enters training
                assert t.recorded[t.rows(s + p)].all() and t.recorded[t.rows(s)].all()
        X.append(M7.jump_X(t, s)); Y.append(s.astype(np.float32))
    X, Y = np.vstack(X), np.vstack(Y)
    ms = []
    for ax in range(3):
        ms.append(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                random_state=0).fit(X, Y[:, ax]))
        prog(f"{tag} jump, knob {ax + 1}/3 trained on {len(Y)} of {n_all} starts (largest offset {int(np.abs(Y).max())})")
    CACHE.mkdir(exist_ok=True)
    joblib.dump(ms, f)
    return ms


def worker(fold):
    import env
    from fc02_skip import simulate
    use_one_step()
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    total = 6 + len(va) * len(NEW) * len(FINISHES)
    done = [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        print(f"[fold {fold}] step {done[0]}/{total}: {msg}; {el:.0f}s elapsed, ~{el / done[0] * (total - done[0]):.0f}s left", flush=True)

    J = {"p1int": fit_jump(tr, True, prog), "p1all": fit_jump(tr, False, prog)}
    M = {"all": M7.load_dir("all", tr), "raster": M7.load_dir("raster", [v for v in tr if int(v[-2:]) <= 13])}
    res = {}
    for vid in va:
        t = env.table(vid)
        z = np.load(DUMP / f"{vid}.npz")
        s, P = z["s"], z["P"]
        assert int(z["fold"]) == fold and np.array_equal(s, t.starts())
        X = M7.jump_X(t, s)
        res[f"{vid}#meta#s"], res[f"{vid}#meta#mp1"] = s, ~M7.probes_recorded(t, s)
        for j in NEW:
            u = np.stack([m.predict(X) for m in J[j]], 1)
            res[f"{vid}#meta#u_{j}"] = u
            for name, tag in FINISHES:
                ok, n = simulate(t, s, u, P, M[tag] if tag else None, 0.0, order="model" if tag else "v3")
                n = n + (n == 7)                                               # return move from the last probe (see docstring)
                res[f"{vid}#{j}#{name}#ok"], res[f"{vid}#{j}#{name}#n"] = ok, n
                prog(f"{vid} jump {j} finish {name:8s} {100 * ok.mean():5.1f}% / {n.mean():5.2f}")
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"onestep_fold{fold}.npz", **res)


def load(folds):
    R, META = {}, {}
    for f in folds:
        for stem in ("fc07", "onestep"):
            z = np.load(OUT / f"{stem}_fold{f}.npz")
            for k in z.files:
                p = k.split("#")
                if p[1] == "meta":
                    META.setdefault(p[0], {})[p[2]] = z[k]
                else:
                    R.setdefault(f"{p[1]}#{p[2]}", {}).setdefault(p[0], {})[p[3]] = z[k]
    return R, META


def report(folds=range(5)):
    R, META = load(folds)
    vols = sorted(META)
    day = {f"vol_{i:02d}": d for a, b, d in M7.DAYS for i in range(a, b + 1)}
    groups = {"all": vols, "raster": [v for v in vols if int(v[-2:]) <= 13], "outward": [v for v in vols if int(v[-2:]) >= 14],
              "choosing": [v for v in vols if day[v] in M7.CHOOSING], "scoring": [v for v in vols if day[v] not in M7.CHOOSING]}
    names = {"old": "2-step, every start", "int": "2-step, margin-free", "p1all": "1-step, every start", "p1int": "1-step, margin-free"}

    def agg(V, vs, sel=None, budget=50):
        ok = np.concatenate([(V[v]["ok"] * (V[v]["n"] <= budget))[sel[v] if sel else slice(None)] for v in vs])
        n = np.concatenate([V[v]["n"][sel[v] if sel else slice(None)] for v in vs])
        return (100 * ok.mean(), n.mean(), len(ok)) if len(ok) else (float("nan"), float("nan"), 0)

    def boot(V, W, B=4000):
        rng = np.random.default_rng(0)
        a = np.array([[V[v]["ok"].sum(), W[v]["ok"].sum(), V[v]["n"].sum(), W[v]["n"].sum(), len(V[v]["ok"])] for v in vols], float)
        d = np.array([(lambda q: (100 * (q[0] - q[1]) / q[4], (q[2] - q[3]) / q[4]))(a[rng.integers(0, len(vols), len(vols))].sum(0)) for _ in range(B)])
        return np.percentile(d[:, 0], [2.5, 97.5]), np.percentile(d[:, 1], [2.5, 97.5])

    n_ep = sum(len(META[v]["s"]) for v in vols)
    print(f"\nONE-STEP PROBES, folds {list(folds)}, {len(vols)} volumes, {n_ep} episodes, 5-fold models, 50-image budget")
    print("\n1. WHERE THE JUMP LANDS (before any finish)")
    print("   jump                   starts                    n      exact   within 1   within 2   mean distance   longest jump predicted")
    half = {v: int(np.abs(META[v]["s"]).max()) for v in vols}
    for j in ("old", "int", "p1all", "p1int"):
        for lab, sel in (("all starts", lambda v: np.ones(len(META[v]["s"]), bool)),
                         ("inside the surface shell", lambda v: np.abs(META[v]["s"]).max(1) < half[v]),
                         ("on the surface shell", lambda v: np.abs(META[v]["s"]).max(1) == half[v])):
            L = np.vstack([(META[v]["s"] - np.rint(META[v][f"u_{j}"]).astype(int))[sel(v)] for v in vols])
            U = np.vstack([META[v][f"u_{j}"][sel(v)] for v in vols])
            ch = np.abs(L).max(1)
            print(f"   {names[j]:21s}  {lab:24s} {len(L):6d}   {100 * (ch == 0).mean():5.1f}%    {100 * (ch <= 1).mean():5.1f}%     {100 * (ch <= 2).mean():5.1f}%"
                  f"        {np.abs(L).sum(1).mean():5.2f}          {np.abs(U).max():5.2f}")

    print("\n2. END TO END: exact success / mean images")
    print("   jump                   finish     all 40          vol 01-13       vol 14-40       choosing days   scoring days    within 25   vs v3_clean, 95% over volumes: points, images")
    ref = R[REF]
    for j in ("old", "int", "p1all", "p1int"):
        for name, _ in FINISHES:
            V = R[f"{j}#{name}"]
            cells = "   ".join(f"{agg(V, groups[g])[0]:5.1f}% / {agg(V, groups[g])[1]:5.2f}" for g in ("all", "raster", "outward", "choosing", "scoring"))
            a, r = agg(V, vols), agg(ref, vols)
            ci, cn = boot(V, ref)
            tail = "reference" if f"{j}#{name}" == REF else f"{a[0] - r[0]:+5.1f} ({ci[0]:+5.1f} to {ci[1]:+5.1f}), {a[1] - r[1]:+5.2f} ({cn[0]:+5.2f} to {cn[1]:+5.2f})"
            print(f"   {names[j]:21s}  {name:8s}   {cells}   {agg(V, vols, budget=25)[0]:5.1f}%      {tail}")

    show = [REF, "old#all|0", "int#all|0", "p1all#all|0", "p1int#all|0", "p1int#raster|0"]
    print("\n3. BY START DISTANCE (largest offset on any knob) AND BY SHELL: exact success / images")
    print("   " + " " * 31 + "".join(f"{c:>18s}" for c in show))
    sels = [(f"start {k} steps out", {v: np.abs(META[v]["s"]).max(1) == k for v in vols}) for k in range(6)]
    sels += [("inside the surface shell", {v: np.abs(META[v]["s"]).max(1) < half[v] for v in vols}),
             ("on the surface shell", {v: np.abs(META[v]["s"]).max(1) == half[v] for v in vols})]
    for lab, sel in sels:
        n = agg(ref, vols, sel)[2]
        if n:
            print(f"   {lab:25s} {n:6d}" + "".join(f"   {agg(R[c], vols, sel)[0]:5.1f}% / {agg(R[c], vols, sel)[1]:5.2f}" for c in show))

    print("\n4. PER VOLUME: exact success / images")
    print("   volume  day    half n     " + "".join(f"{c:>18s}" for c in show))
    for v in vols:
        print(f"   {v}  {day[v]}  {half[v]}  {len(META[v]['s']):5d}" + "".join(f"   {100 * R[c][v]['ok'].mean():5.1f}% / {R[c][v]['n'].mean():5.2f}" for c in show))
    print("\nNot final numbers: 5 folds only, replay only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--no-table", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.fold is not None:
        worker(a.fold)
        return None if a.no_table else report([a.fold])
    t0 = time.time()
    th = max(2, (os.cpu_count() or 8) // 5)
    print(f"5 folds in parallel, {th} threads each. Each fold: 6 jump fits (most of the time) then 8 volumes x 6 replays. Estimate 6-8 min in all.", flush=True)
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
