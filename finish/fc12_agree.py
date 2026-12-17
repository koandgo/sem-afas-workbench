"""Ranker against sharpness: how often they agree, who is right when they differ, and a rule where the ranker only
overrides when it is confident.

    python finish/fc12_agree.py              agreement tables (seconds), then 5 folds in parallel (about 4 min on 16 cores)
    python finish/fc12_agree.py --fold 0     one fold (worker)
    python finish/fc12_agree.py --report     all tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01) and the cached direction models (fc02).  Nothing is trained.

Agreement is measured on every pair (position B within 2 steps of the optimum on every knob, one-step neighbour):
1,500 pairs per volume at most.  Truth: the neighbour is closer to the labelled optimum.
    sharpness says move   log normalised variance (feature 133) is higher at the neighbour
    cut-off says move     spectrum cut-off frequency (feature 132) is higher at the neighbour
    ranker P              v3_clean's order-blind ranker, P(neighbour is closer), from models that never saw the volume

Rules replayed (v3_clean's jump, reorder finish, nothing skipped):
    move if (score higher AND P > lo) OR P > hi
lo is the veto bar (v3_clean: 0.2), hi the bar above which the ranker forces a move by itself (v3_clean: never).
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
from fc02_skip import DIRS, G5, LV

OUT, KC = M7.OUT, 132
HIS = [None, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
RULES = [(f"sharper AND P>{lo}" + (f", OR P>{hi}" if hi else ""), lo, hi, LV) for lo in (0.2, 0.1) for hi in HIS]
RULES += [("sharper only", 0.0, None, LV), ("ranker only, P>0.5", 2.0, 0.5, LV), ("cut-off higher AND P>0.2", 0.2, None, KC)]
REF = RULES[0][0]
SHOW = ["vol_10", "vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_30", "vol_35", "vol_38", "vol_39"]
BINS = [0, 0.05, 0.2, 0.35, 0.5, 0.8, 0.95, 1.0001]


def pairs(v):
    """Truth, sharpness vote, cut-off vote and ranker P for every (B, neighbour) pair near the optimum of volume v."""
    import env
    t = env.table(v)
    P = np.load(M7.DUMP / f"{v}.npz")["P"]
    rb = t.rows(G5)
    Y, S, K, Q = [], [], [], []
    for d in range(6):
        rn = t.rows(G5 + DIRS[d])
        ok = (rb >= 0) & (rn >= 0) & np.isfinite(P[np.maximum(rb, 0), d])
        ax, sg = d // 2, (1 if d % 2 == 0 else -1)
        Y.append((G5[ok, ax] * sg < 0)); S.append(t.F[rn[ok], LV] > t.F[rb[ok], LV]); K.append(t.F[rn[ok], KC] > t.F[rb[ok], KC]); Q.append(P[rb[ok], d])
    return np.concatenate(Y), np.concatenate(S), np.concatenate(K), np.concatenate(Q)


def agreement():
    import env
    vols = sorted(v for f in range(5) for v in env.FOLDS[f]["val"])
    D = {v: pairs(v) for v in vols}
    G = [("all 40", vols), ("vol 01-13", [v for v in vols if int(v[-2:]) <= 13]), ("vol 14-40", [v for v in vols if int(v[-2:]) >= 14]),
         ("without 16, 17", [v for v in vols if v not in ("vol_16", "vol_17")])] + [(v, [v]) for v in ("vol_10", "vol_16", "vol_17", "vol_14", "vol_21", "vol_38", "vol_15")]
    cat = lambda vs: [np.concatenate([D[v][k] for v in vs]) for k in range(4)]
    pc = lambda x: f"{100 * x.mean():5.1f}%" if len(x) else "    - "
    print("\nA. HOW OFTEN EACH VOTE IS RIGHT (is the neighbour closer to the optimum?), pairs within 2 steps of the optimum")
    print(f"   {'volumes':16s}   pairs  sharpness  cut-off  ranker>0.5  ranker>0.2 | sharpness and ranker>0.5 agree | when they differ: ranker right | both wrong")
    for g, vs in G:
        y, s, k, q = cat(vs); r = q > 0.5
        print(f"   {g:16s} {len(y):7d}    {pc(s == y)}   {pc(k == y)}     {pc(r == y)}      {pc((q > 0.2) == y)} |            {pc(s == r)}             |            {pc((r == y)[s != r])}            |   {pc((s != y) & (r != y))}")
    print("\nB. THE MOVE RULE'S TWO ERRORS: share of pairs where each vote says 'move'")
    print(f"   {'volumes':16s} | neighbour truly closer:  sharper  P>0.2  both (rule moves) | neighbour truly farther:  sharper  P>0.2  both (rule moves wrongly)  P>0.5  P>0.8")
    for g, vs in G:
        y, s, k, q = cat(vs)
        print(f"   {g:16s} |                          {pc(s[y])}  {pc(q[y] > 0.2)}  {pc((s & (q > 0.2))[y])}            |"
              f"                           {pc(s[~y])} {pc(q[~y] > 0.2)}  {pc((s & (q > 0.2))[~y])}                    {pc(q[~y] > 0.5)} {pc(q[~y] > 0.8)}")
    print("\nC. WHAT A RANKER RATING MEANS: share of pairs in each band / how often the neighbour is truly closer there / how often it is sharper")
    print(f"   {'ranker P':16s}" + "".join(f"{f'{a:.2f}-{min(b, 1):.2f}':>22s}" for a, b in zip(BINS, BINS[1:])))
    for g, vs in G:
        y, s, k, q = cat(vs)
        cells = []
        for a, b in zip(BINS, BINS[1:]):
            m = (q >= a) & (q < b)
            cells.append(f"{100 * m.mean():4.0f}% /{pc(y[m])} /{pc(s[m])}")
        print(f"   {g:16s}" + "".join(f"{c:>22s}" for c in cells))
    print("\nD. LOWEST AGREEMENT between sharpness and ranker>0.5, by volume: " + ", ".join(
        f"{v[-2:]}: {100 * a:.0f}%" for a, v in sorted(((D[v][1] == (D[v][3] > 0.5)).mean(), v) for v in vols)[:10]))


def worker(fold):
    import env
    from fc02_skip import simulate
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    M = M7.load_dir("all", tr)
    total, done, res = len(va) * len(RULES), 0, {}
    for vid in va:
        t = env.table(vid)
        z = np.load(M7.DUMP / f"{vid}.npz")
        s, u, P = z["s"], z["u"], z["P"]
        for name, lo, hi, col in RULES:
            info = {}
            ok, n = simulate(t, s, u, P, M, 0.0, pthr=lo, phi=hi, lvcol=col, info=info)
            d = np.array([99 if q is None else max(map(abs, q)) for q in info["b"]])
            res[f"{vid}#{name}#ok"], res[f"{vid}#{name}#n"], res[f"{vid}#{name}#d"] = ok, n, d
            done += 1
            el = time.time() - t0
            print(f"[fold {fold}] step {done}/{total}: {vid} {name:28s} {100 * ok.mean():5.1f}% / {n.mean():5.2f}; {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fc12_fold{fold}.npz", **res)


def report(folds=range(5)):
    R = {}
    for f in folds:
        z = np.load(OUT / f"fc12_fold{f}.npz")
        for k in z.files:
            v, name, what = k.split("#")
            R.setdefault(name, {}).setdefault(v, {})[what] = z[k]
    vols = sorted(R[REF])
    day = {f"vol_{i:02d}": d for a, b, d in M7.DAYS for i in range(a, b + 1)}
    G = [("all 40", vols), ("vol 01-13", [v for v in vols if int(v[-2:]) <= 13]), ("vol 14-40", [v for v in vols if int(v[-2:]) >= 14]),
         ("choosing days", [v for v in vols if day[v] in M7.CHOOSING]), ("scoring days", [v for v in vols if day[v] not in M7.CHOOSING]),
         ("without 16, 17", [v for v in vols if v not in ("vol_16", "vol_17")])]
    cat = lambda V, vs, k: np.concatenate([V[v][k] for v in vs])

    def boot(V, W, B=4000):
        rng = np.random.default_rng(0)
        a = np.array([[V[v]["ok"].sum() - W[v]["ok"].sum(), len(V[v]["ok"])] for v in vols], float)
        q = np.array([a[rng.integers(0, len(vols), len(vols))].sum(0) for _ in range(B)])
        return np.percentile(100 * q[:, 0] / q[:, 1], [2.5, 97.5])

    print(f"\nE. RULES END TO END (reorder finish), folds {list(folds)}, {len(vols)} volumes, 50-image budget: exact / images")
    print(f"   {'move if':30s}" + "".join(f"{g:>17s}" for g, _ in G) + "   within 1  within 2   vs v3_clean's rule, points (95% over volumes)")
    for name, *_ in RULES:
        V = R[name]; d = cat(V, vols, "d"); ci = boot(V, R[REF])
        tail = "reference" if name == REF else f"{100 * (cat(V, vols, 'ok').mean() - cat(R[REF], vols, 'ok').mean()):+5.1f} ({ci[0]:+5.1f} to {ci[1]:+5.1f})"
        print(f"   {name:30s}" + "".join(f"   {100 * cat(V, vs, 'ok').mean():5.1f}% / {cat(V, vs, 'n').mean():5.2f}" for _, vs in G)
              + f"    {100 * (d <= 1).mean():5.1f}%    {100 * (d <= 2).mean():5.1f}%    {tail}")
    print(f"\nF. EXACT SUCCESS PER VOLUME\n   {'move if':30s}" + "".join(f"{v[-6:]:>8s}" for v in SHOW))
    for name, *_ in RULES:
        print(f"   {name:30s}" + "".join(f"{100 * R[name][v]['ok'].mean():7.1f}%" for v in SHOW))
    print("\nNot final numbers: 5 folds only, replay only. Pick a rule from the choosing-days column only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.fold is not None:
        return worker(a.fold)
    t0 = time.time()
    agreement()
    if a.report:
        return report()
    th = max(2, (os.cpu_count() or 8) // 5)
    print(f"\n5 folds in parallel, {th} threads each. Each fold: 8 volumes x {len(RULES)} replays, no training. Estimate 4 min in all.", flush=True)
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
