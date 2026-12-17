"""Focus-pair jump (DeepFocus-style stage 1 with the tree model): is a +/-1 focus pair, applied 1-3 times, close enough?

    python finish/fc09_pairjump.py              all 5 folds as 5 parallel processes (about 5-7 min on 16 cores)
    python finish/fc09_pairjump.py --fold 0     one fold (worker), then that fold's table (about 3 min)
    python finish/fc09_pairjump.py --report     the tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01), the cached direction models (fc02) and, for the reference rows, finish/out/fc07_fold*.npz.

Stage 1 here replaces v3_clean's six-probe cross.  One "round" at position L: image L (free in round 1: it is the start),
L+focus and L-focus; three regressors predict L's offset from the optimum from the differences (L+f)-L, (L-f)-L and
(L+f)-(L-f) of feature columns 0..133; jump by the rounded prediction.  The same model is used at every round (it does
not know which round it is), as in the DeepFocus closed loop; rounds stop early when the prediction rounds to no move.
    R1: 3 images + the landing = 4 before the finish.   R2: at most 7.   R3: at most 10.   (v3_clean: 8)
Training sets:
    all   every recorded position of the training volumes (on the top and bottom focus layer one probe is synthetic)
    int   only positions whose two focus neighbours are recorded frames: never sees a synthetic frame
Finishes (fc02_skip.simulate, unchanged rules): v3 = v3_clean's check order; all|0 = direction model reorders, no skip.
The finish knows every image stage 1 took, so focus neighbours already imaged are compared at no cost.
5 folds only, replay only.  The raster-trained direction model and days-held-out are not run here.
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
Z = np.array([1, 0, 0])
TAGS, ROUNDS = ["all", "int"], [1, 2, 3]
FINISHES = [("v3", None), ("all|0", "all")]
REF = "old#v3"


def pair_X(t, p):
    import ctrl as C
    f0, fp, fm = (t.F[t.rows(q)][:, C.DIFF] for q in (p, p + Z, p - Z))
    return np.hstack([fp - f0, fm - f0, fp - fm]).astype(np.float32)


def pair_recorded(t, p):
    return t.recorded[t.rows(p + Z)] & t.recorded[t.rows(p - Z)]


def fit_pair(train_vols, tag, prog):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    import env
    f = CACHE / f"jump_pair{tag}_{M7.key(train_vols)}.joblib"
    if f.exists():
        for _ in range(3):
            prog(f"pair jump '{tag}' loaded from cache")
        return joblib.load(f)
    X, Y, n_all = [], [], 0
    for v in sorted(train_vols):
        t = env.table(v)
        s = t.starts(); n_all += len(s)
        if tag == "int":
            s = s[pair_recorded(t, s)]
            assert t.recorded[t.rows(s + Z)].all() and t.recorded[t.rows(s - Z)].all() and t.recorded[t.rows(s)].all()
        X.append(pair_X(t, s)); Y.append(s.astype(np.float32))
    X, Y = np.vstack(X), np.vstack(Y)
    ms = []
    for ax in range(3):
        ms.append(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                random_state=0).fit(X, Y[:, ax]))
        prog(f"pair jump '{tag}', knob {ax + 1}/3 trained on {len(Y)} of {n_all} positions")
    CACHE.mkdir(exist_ok=True)
    joblib.dump(ms, f)
    return ms


def stage1(t, s, models, R):
    """Up to R focus-pair rounds for every start of one volume. Returns what fc02_skip.simulate needs, and the landing."""
    n_ep = len(s)
    L = s.copy()
    n = np.ones(n_ep, int)
    seen = [{tuple(x)} for x in s]
    here = [tuple(x) for x in s]
    alive, done = np.ones(n_ep, bool), np.zeros(n_ep, bool)
    hint = np.zeros((n_ep, 3))
    for _ in range(R):
        for i in np.where(alive & ~done)[0]:
            for q in (L[i], L[i] + Z, L[i] - Z):
                q = tuple(int(c) for c in q)
                if q not in seen[i]:
                    n[i] += 1; seen[i].add(q); here[i] = q
                    if not t.in_area([q])[0]:
                        alive[i] = False                     # left the area: the episode is over
                        break
        idx = np.where(alive & ~done)[0]
        if not len(idx):
            break
        u = np.stack([m.predict(pair_X(t, L[idx])) for m in models], 1)
        step = np.rint(u).astype(int)
        hint[idx] = step - u
        L[idx] = L[idx] - step
        done[idx[(step == 0).all(1)]] = True
    b = [tuple(int(c) for c in L[i]) if alive[i] else None for i in range(n_ep)]
    n_land = n + np.array([b[i] is not None and b[i] not in seen[i] for i in range(n_ep)])
    return (b, seen, n, hint, here), L, alive, n_land


def worker(fold):
    import env
    from fc02_skip import simulate
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    total = 3 * len(TAGS) + len(va) * len(TAGS) * len(ROUNDS) * len(FINISHES)
    done = [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        print(f"[fold {fold}] step {done[0]}/{total}: {msg}; {el:.0f}s elapsed, ~{el / done[0] * (total - done[0]):.0f}s left", flush=True)

    J = {tag: fit_pair(tr, tag, prog) for tag in TAGS}
    M = {"all": M7.load_dir("all", tr)}
    res = {}
    for vid in va:
        t = env.table(vid)
        z = np.load(DUMP / f"{vid}.npz")
        s, P = z["s"], z["P"]
        assert int(z["fold"]) == fold and np.array_equal(s, t.starts())
        res[f"{vid}#meta#s"], res[f"{vid}#meta#mz"] = s, ~pair_recorded(t, s)
        for tag in TAGS:
            for R in ROUNDS:
                j = f"{tag}R{R}"
                init, L, alive, n_land = stage1(t, s, J[tag], R)
                res[f"{vid}#meta#L_{j}"], res[f"{vid}#meta#alive_{j}"], res[f"{vid}#meta#nl_{j}"] = L, alive, n_land
                for name, mt in FINISHES:
                    ok, n = simulate(t, s, np.zeros(s.shape), P, M[mt] if mt else None, 0.0, order="model" if mt else "v3", init=init)
                    res[f"{vid}#{j}#{name}#ok"], res[f"{vid}#{j}#{name}#n"] = ok, n
                    prog(f"{vid} pair jump {j} finish {name:5s} {100 * ok.mean():5.1f}% / {n.mean():5.2f}")
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"pairjump_fold{fold}.npz", **res)


def load(folds):
    R, META = {}, {}
    for f in folds:
        for stem in ("fc07", "pairjump"):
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
    groups = {"all": vols, "raster": [v for v in vols if int(v[-2:]) <= 13], "outward": [v for v in vols if int(v[-2:]) >= 14]}
    jumps = [f"{tag}R{r}" for tag in TAGS for r in ROUNDS]
    label = {"old": "cross +/-2 (v3_clean)", **{f"{tag}R{r}": f"pair, {r} round{'s' if r > 1 else ' '}, trained {tag}" for tag in TAGS for r in ROUNDS}}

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
    mz = 100 * np.concatenate([META[v]["mz"] for v in vols]).mean()
    print(f"\nFOCUS-PAIR JUMP, folds {list(folds)}, {len(vols)} volumes, {n_ep} episodes, 5-fold models, 50-image budget")
    print(f"Starts with a first-round probe on a synthetic frame: {mz:.1f}% (cross +/-2: 83.6%)")
    print("\n1. WHERE STAGE 1 LANDS (before any finish); images = taken up to and including the landing")
    print("   stage 1                          starts                        n      exact   within 1   within 2   images")
    for j in ["old"] + jumps:
        for lab, want in (("all starts", None), ("pair on recorded frames", False), ("a pair probe synthetic", True)):
            ch, im = [], []
            for v in vols:
                m = np.ones(len(META[v]["s"]), bool) if want is None else META[v]["mz"] == want
                if j == "old":
                    Lv = META[v]["s"] - np.rint(META[v]["u_old"]).astype(int)
                    c, k = np.abs(Lv).max(1), np.full(len(Lv), 8.0)
                else:
                    c = np.where(META[v][f"alive_{j}"], np.abs(META[v][f"L_{j}"]).max(1), 99)
                    k = META[v][f"nl_{j}"]
                ch.append(c[m]); im.append(k[m])
            ch, im = np.concatenate(ch), np.concatenate(im)
            print(f"   {label[j]:31s}  {lab:25s} {len(ch):6d}   {100 * (ch == 0).mean():5.1f}%    {100 * (ch <= 1).mean():5.1f}%     {100 * (ch <= 2).mean():5.1f}%    {im.mean():5.2f}")

    print("\n2. END TO END: exact success / mean images")
    print("   stage 1                          finish   all 40          vol 01-13       vol 14-40       within 25   vs v3_clean, 95% over volumes: points, images")
    ref = R[REF]
    for j in ["old"] + jumps:
        for name, _ in FINISHES:
            V = R[f"{j}#{name}"]
            cells = "   ".join(f"{agg(V, groups[g])[0]:5.1f}% / {agg(V, groups[g])[1]:5.2f}" for g in groups)
            a, r = agg(V, vols), agg(ref, vols)
            ci, cn = boot(V, ref)
            tail = "reference" if f"{j}#{name}" == REF else f"{a[0] - r[0]:+5.1f} ({ci[0]:+5.1f} to {ci[1]:+5.1f}), {a[1] - r[1]:+5.2f} ({cn[0]:+5.2f} to {cn[1]:+5.2f})"
            print(f"   {label[j]:31s}  {name:6s}   {cells}   {agg(V, vols, budget=25)[0]:5.1f}%      {tail}")

    show = ["old#all|0"] + [f"{j}#all|0" for j in jumps]
    print("\n3. BY WHETHER A FIRST-ROUND PROBE IS SYNTHETIC, AND BY START DISTANCE: exact success / images (finish all|0)")
    print("   " + " " * 33 + "".join(f"{c.split('#')[0]:>18s}" for c in show))
    sels = [("pair on recorded frames", {v: ~META[v]["mz"] for v in vols}), ("a pair probe synthetic", {v: META[v]["mz"] for v in vols})]
    sels += [(f"start {k} steps out", {v: np.abs(META[v]["s"]).max(1) == k for v in vols}) for k in range(6)]
    for lab, sel in sels:
        n = agg(ref, vols, sel)[2]
        if n:
            print(f"   {lab:25s} {n:6d}" + "".join(f"   {agg(R[c], vols, sel)[0]:5.1f}% / {agg(R[c], vols, sel)[1]:5.2f}" for c in show))

    print("\n4. PER VOLUME: exact success / images (finish all|0)")
    print("   volume     n     " + "".join(f"{c.split('#')[0]:>18s}" for c in show))
    for v in vols:
        print(f"   {v}  {len(META[v]['s']):5d}" + "".join(f"   {100 * R[c][v]['ok'].mean():5.1f}% / {R[c][v]['n'].mean():5.2f}" for c in show))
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
    print(f"5 folds in parallel, {th} threads each. Each fold: 6 jump fits then 8 volumes x 12 replays. Estimate 5-7 min in all.", flush=True)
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
