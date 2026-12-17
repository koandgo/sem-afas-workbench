"""Where each episode ends: exact, within 1, within 2, and the misses that had the optimum in hand.

    python finish/fc10_outcome.py              all 5 folds as 5 parallel processes (about 2-3 min on 16 cores)
    python finish/fc10_outcome.py --fold 0     one fold (worker)
    python finish/fc10_outcome.py --report     the tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01) and the cached direction models (fc02).  Nothing is trained here.
v3_clean's +/-2 jump with five finishes (fc02_skip.simulate): v3 = v3_clean's order; all|tau, raster|tau = direction
model orders the checks and stops below tau (raster = that model trained on vol_01..13 only).

Distance = largest offset on any knob between the final position and the labelled optimum (as env.py's within1).
A miss is one of:
    held, then left     the optimum was the controller's current best at some point and it moved off it
    imaged, not taken   the optimum was imaged (start, probe or a neighbour check) but never became the current best
    never imaged        no image was taken at the optimum
5 folds only, replay only.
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
FINISHES = M7.FINISHES
LABEL = {"v3": "v3_clean", "all|0": "reorder", "all|0.02": "reorder, stop below 0.02", "raster|0": "reorder, raster-trained",
         "raster|0.02": "stop below 0.02, raster-trained"}
OPT = (0, 0, 0)


def worker(fold):
    import env
    from fc02_skip import simulate
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    M = {"all": M7.load_dir("all", tr), "raster": M7.load_dir("raster", [v for v in tr if int(v[-2:]) <= 13])}
    total, done, res = len(va) * len(FINISHES), 0, {}
    for vid in va:
        t = env.table(vid)
        z = np.load(M7.DUMP / f"{vid}.npz")
        s, u, P = z["s"], z["u"], z["P"]
        for name, tag, tau in FINISHES:
            info = {}
            ok, n = simulate(t, s, u, P, M[tag] if tag else None, tau, order="model" if tag else "v3", info=info)
            left = np.array([q is None for q in info["b"]])
            d = np.array([99 if q is None else max(map(abs, q)) for q in info["b"]])
            saw = np.array([OPT in q for q in info["seen"]]); held = np.array([OPT in q for q in info["held"]])
            assert np.array_equal(ok == 1, d == 0) and not (held & ~saw).any()
            for k, x in (("ok", ok), ("n", n), ("d", d), ("saw", saw), ("held", held), ("left", left)):
                res[f"{vid}#{name}#{k}"] = x
            done += 1
            el = time.time() - t0
            print(f"[fold {fold}] step {done}/{total}: {vid} {name:11s} exact {100 * ok.mean():5.1f}%  within 1 {100 * (d <= 1).mean():5.1f}%  "
                  f"held then left {100 * (held & (d > 0)).mean():4.1f}%; {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fc10_fold{fold}.npz", **res)


def report(folds=range(5)):
    R = {}
    for f in folds:
        z = np.load(OUT / f"fc10_fold{f}.npz")
        for k in z.files:
            v, name, what = k.split("#")
            R.setdefault(name, {}).setdefault(v, {})[what] = z[k]
    vols = sorted(R["v3"])
    groups = [("all 40", vols), ("vol 01-13", [v for v in vols if int(v[-2:]) <= 13]), ("vol 14-40", [v for v in vols if int(v[-2:]) >= 14]),
              ("without 16, 17", [v for v in vols if v not in ("vol_16", "vol_17")])]

    def cells(V, vs):
        c = lambda k: np.concatenate([V[v][k] for v in vs])
        d, saw, held, n = c("d"), c("saw"), c("held"), c("n")
        miss = d > 0
        return (len(d), 100 * (d == 0).mean(), 100 * (d <= 1).mean(), 100 * (d <= 2).mean(), n.mean(), 100 * miss.mean(),
                100 * (miss & held).mean(), 100 * (miss & saw & ~held).mean(), 100 * (miss & ~saw).mean(), 100 * c("left").mean())

    head = "      n    exact  within 1  within 2  images |  misses = held, then left + imaged, not taken + never imaged   (left the area)"
    fmt = lambda x: (f"{x[0]:7d}  {x[1]:5.1f}%   {x[2]:5.1f}%    {x[3]:5.1f}%   {x[4]:5.2f} |  {x[5]:5.1f}%   {x[6]:5.1f}%              {x[7]:5.1f}%"
                     f"               {x[8]:5.1f}%          ({x[9]:.1f}%)")
    print(f"\nOUTCOMES, folds {list(folds)}, {len(vols)} volumes, 5-fold models, 50-image budget. All percentages are of all episodes in the row.")
    for g, vs in groups:
        print(f"\n{g}\n   {'finish':32s}{head}")
        for name, _, _ in FINISHES:
            print(f"   {LABEL[name]:32s}{fmt(cells(R[name], vs))}")
    for name in ("v3", "all|0", "all|0.02"):
        print(f"\nPER VOLUME, {LABEL[name]} (volumes below 99% exact)\n   {'volume':32s}{head}")
        for v in vols:
            x = cells(R[name], [v])
            if x[1] < 99:
                print(f"   {v:32s}{fmt(x)}")
    land = {v: (lambda z: np.abs(z["s"] - np.rint(z["u"]).astype(int)).max(1))(np.load(M7.DUMP / f"{v}.npz")) for v in vols}
    L = np.concatenate([land[v] for v in vols])
    print(f"\nJUMP LANDING, all 40: exact {100 * (L == 0).mean():.1f}%  within 1 {100 * (L <= 1).mean():.1f}%  within 2 {100 * (L <= 2).mean():.1f}%")
    cut = lambda x: np.minimum(x, 3)
    for name in ("v3", "all|0", "all|0.02"):
        D = np.concatenate([R[name][v]["d"] for v in vols])
        print(f"\nLANDING (rows) AGAINST FINAL (columns), {LABEL[name]}: share of all episodes\n   {'landed':14s}" + "".join(f"{c:>10s}" for c in ("exact", "1 off", "2 off", "3+ off", "total")))
        for a in range(4):
            print(f"   {('exact', '1 off', '2 off', '3+ off')[a]:14s}" + "".join(f"{100 * ((cut(L) == a) & (cut(D) == b)).mean():9.1f}%" for b in range(4)) + f"{100 * (cut(L) == a).mean():9.1f}%")
        print(f"   {'total':14s}" + "".join(f"{100 * (cut(D) == b).mean():9.1f}%" for b in range(4)))
        print(f"   landed within 2 but ended 3+ off, by volume (share of that volume): " + ", ".join(
            f"{v[-2:]}: {100 * q:.0f}%" for v, q in sorted(((v, ((land[v] <= 2) & (R[name][v]['d'] > 2)).mean()) for v in vols), key=lambda x: -x[1]) if q >= 0.005))
    print("\nNot final numbers: 5 folds only, replay only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.fold is not None:
        return worker(a.fold)
    t0 = time.time()
    th = max(2, (os.cpu_count() or 8) // 5)
    print(f"5 folds in parallel, {th} threads each. Each fold: 8 volumes x 5 replays, no training. Estimate 2-3 min in all.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS=str(th))
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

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
