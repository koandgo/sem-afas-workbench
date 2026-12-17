"""Ranker threshold sweep: the move rule is 'sharper AND ranker > pthr' (v3_clean uses 0.2). What does pthr change?

    python finish/fc11_pthr.py              all 5 folds as 5 parallel processes (about 3-4 min on 16 cores)
    python finish/fc11_pthr.py --fold 0     one fold (worker)
    python finish/fc11_pthr.py --report     the tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01) and the cached direction models (fc02).  Nothing is trained: the ranker table P and the
direction models do not depend on pthr.  v3_clean's jump; finishes v3 (v3_clean's order) and all|0 (reorder, no skip).
pthr = 0 is 'sharper only'.  5 folds only, replay only.  Choosing / scoring days as in night/SCORING.md.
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

OUT = M7.OUT
PTHRS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
FIN = [("v3", None), ("all|0", "all")]
LABEL = {"v3": "v3_clean order", "all|0": "reorder"}
OPT = (0, 0, 0)
SHOW = ["vol_10", "vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_30", "vol_35", "vol_36", "vol_38", "vol_39"]


def worker(fold, pthrs=None):
    import env
    from fc02_skip import simulate
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    M = {"all": M7.load_dir("all", tr)}
    f_out = OUT / f"fc11_fold{fold}.npz"
    pthrs = pthrs or PTHRS
    res = dict(np.load(f_out)) if (pthrs != PTHRS and f_out.exists()) else {}      # extra thresholds are added to the saved sweep
    total, done = len(va) * len(FIN) * len(pthrs), 0
    for vid in va:
        t = env.table(vid)
        z = np.load(M7.DUMP / f"{vid}.npz")
        s, u, P = z["s"], z["u"], z["P"]
        for name, tag in FIN:
            for pt in pthrs:
                info = {}
                ok, n = simulate(t, s, u, P, M[tag] if tag else None, 0.0, pthr=pt, order="model" if tag else "v3", info=info)
                d = np.array([99 if q is None else max(map(abs, q)) for q in info["b"]])
                held = np.array([OPT in q for q in info["held"]])
                for k, x in (("ok", ok), ("n", n), ("d", d), ("held", held)):
                    res[f"{vid}#{name}#{pt}#{k}"] = x
                done += 1
                el = time.time() - t0
                print(f"[fold {fold}] step {done}/{total}: {vid} {name:6s} ranker>{pt:4.2f}  {100 * ok.mean():5.1f}% / {n.mean():5.2f}; "
                      f"{el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez(f_out, **res)


def report(folds=range(5)):
    R = {}
    for f in folds:
        z = np.load(OUT / f"fc11_fold{f}.npz")
        for k in z.files:
            v, name, pt, what = k.split("#")
            R.setdefault((name, float(pt)), {}).setdefault(v, {})[what] = z[k]
    vols = sorted(R[("v3", 0.2)])
    day = {f"vol_{i:02d}": d for a, b, d in M7.DAYS for i in range(a, b + 1)}
    G = [("all 40", vols), ("vol 01-13", [v for v in vols if int(v[-2:]) <= 13]), ("vol 14-40", [v for v in vols if int(v[-2:]) >= 14]),
         ("choosing days", [v for v in vols if day[v] in M7.CHOOSING]), ("scoring days", [v for v in vols if day[v] not in M7.CHOOSING]),
         ("without 16, 17", [v for v in vols if v not in ("vol_16", "vol_17")])]
    cat = lambda V, vs, k: np.concatenate([V[v][k] for v in vs])

    def boot(V, W, B=4000):
        rng = np.random.default_rng(0)
        a = np.array([[V[v]["ok"].sum() - W[v]["ok"].sum(), V[v]["n"].sum() - W[v]["n"].sum(), len(V[v]["ok"])] for v in vols], float)
        q = np.array([a[rng.integers(0, len(vols), len(vols))].sum(0) for _ in range(B)])
        return np.percentile(100 * q[:, 0] / q[:, 2], [2.5, 97.5]), np.percentile(q[:, 1] / q[:, 2], [2.5, 97.5])

    print(f"\nRANKER THRESHOLD SWEEP, folds {list(folds)}, {len(vols)} volumes, 5-fold models, 50-image budget. v3_clean uses 0.2.")
    for name, _ in FIN:
        ref = R[(name, 0.2)]
        print(f"\n{LABEL[name]}: exact / images")
        print("   ranker >   " + "".join(f"{g:>17s}" for g, _ in G) + "   within 1  within 2  held then left   vs 0.2, 95% over volumes: points, images")
        for pt in sorted({q for _, q in R}):
            V = R[(name, pt)]
            d = cat(V, vols, "d")
            ci, cn = boot(V, ref)
            tail = "reference" if pt == 0.2 else (f"{100 * (cat(V, vols, 'ok').mean() - cat(ref, vols, 'ok').mean()):+5.1f} ({ci[0]:+5.1f} to {ci[1]:+5.1f}), "
                                                  f"{cat(V, vols, 'n').mean() - cat(ref, vols, 'n').mean():+5.2f} ({cn[0]:+5.2f} to {cn[1]:+5.2f})")
            print(f"   {pt:4.2f}       " + "".join(f"   {100 * cat(V, vs, 'ok').mean():5.1f}% / {cat(V, vs, 'n').mean():5.2f}" for _, vs in G)
                  + f"    {100 * (d <= 1).mean():5.1f}%    {100 * (d <= 2).mean():5.1f}%     {100 * (cat(V, vols, 'held') & (d > 0)).mean():5.1f}%         {tail}")
        print(f"\n{LABEL[name]}: exact success per volume (volumes that move)")
        print("   ranker >   " + "".join(f"{v[-6:]:>8s}" for v in SHOW))
        for pt in sorted({q for _, q in R}):
            print(f"   {pt:4.2f}       " + "".join(f"{100 * R[(name, pt)][v]['ok'].mean():7.1f}%" for v in SHOW))
    print("\nNot final numbers: 5 folds only, replay only. Pick a threshold from the choosing-days column only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--pthr", type=float, nargs="+", help="only these thresholds, added to the saved sweep")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.fold is not None:
        return worker(a.fold, a.pthr)
    t0 = time.time()
    th = max(2, (os.cpu_count() or 8) // 5)
    k = len(FIN) * len(a.pthr or PTHRS)
    print(f"5 folds in parallel, {th} threads each. Each fold: 8 volumes x {k} replays, no training. Estimate {max(1, round(k * 14 / 60))} min in all.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS=str(th))
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f)] + (["--pthr"] + [str(q) for q in a.pthr] if a.pthr else []), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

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
