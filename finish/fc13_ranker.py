"""Two attempts at a better ranker for the final check.

    python finish/fc13_ranker.py --part sym       two-way rating, no training (about 4 min on 16 cores, 5 folds in parallel)
    python finish/fc13_ranker.py --part train     retrained rankers (about 12-15 min)
    python finish/fc13_ranker.py --part sym --fold 0      one fold (worker)
    python finish/fc13_ranker.py --part train --report    the tables again from the saved results (seconds)

Needs finish/dump/*.npz (fc01) and the cached direction models (fc02).  v3_clean's jump, reorder finish, nothing skipped.
Move rule everywhere: (sharper AND rating > lo) OR rating > hi.   v3_clean: rating = P, lo = 0.2, no hi.

Part sym.  P(B -> N) is the saved ranker rating that neighbour N is closer than B.  Asked the other way, P(N -> B) should be
1 - P(B -> N).  Ratings tried:
    P       v3_clean's (forward only)
    Psym    mean of P(B -> N) and 1 - P(N -> B)
    Pmin    the smaller of the two (move only if both directions agree)

Part train.  v3_clean's ranker recipe (ctrl.rank_data: anchors within 3 steps of the optimum x 24 partners, unweighted,
shell-ordered volumes only inside one shell, no synthetic frames) with these changes, one at a time and combined:
    axis      only the six one-step single-knob partners (the only moves the finish asks about)
    near      pairs weighted 1 / (1 + anchor's distance in single-knob steps)^2
    landing   pairs weighted by where the jump lands (fc01: 31% exact, 35% one step, 19% two steps, 15% the rest)
    -1617     vol_16 and vol_17 left out of training (labels suspected wrong)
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
from fc02_skip import DIRS, G5, LV, W_L1

OUT, CACHE = M7.OUT, M7.CACHE
SHOW = ["vol_10", "vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_30", "vol_35", "vol_38", "vol_39"]
REF = "P|0.2|-"
SYM_RULES = [("P", 0.2, None)] + [("Psym", lo, None) for lo in (0.1, 0.2, 0.3, 0.4, 0.5)] + [("Pmin", lo, None) for lo in (0.1, 0.2, 0.3)] \
    + [("Psym", 0.2, 0.95), ("Psym", 2.0, 0.5), ("Pmin", 2.0, 0.5)]
VARIANTS = {"cur -1617": (False, None, True), "all near": (False, "near", False), "axis": (True, None, False), "axis near": (True, "near", False),
            "axis landing": (True, "landing", False), "axis near -1617": (True, "near", True)}
TR_RULES = [("P", 0.2, None)] + [(v, lo, hi) for v in VARIANTS for lo, hi in ((0.2, None), (0.1, None), (0.3, None), (2.0, 0.5))]
COMBO_VARIANTS = {"all near": VARIANTS["all near"], "all near1": (False, "near1", False), "all near3": (False, "near3", False)}
ALLV = {**VARIANTS, **COMBO_VARIANTS}
COMBO_RULES = [("P", 0.2, None)] + [("P", 0.2, h) for h in (0.95, 0.97, 0.99)] + [("all near", 0.2, h) for h in (None, 0.95, 0.97, 0.99)] \
    + [(v, 0.2, h) for v in ("all near1", "all near3") for h in (None, 0.95)]
PARTS = {"sym": ({}, SYM_RULES), "train": (VARIANTS, TR_RULES), "combo": (COMBO_VARIANTS, COMBO_RULES)}
rname = lambda r: f"{r[0]}|{r[1]}|{r[2] or '-'}"


def nice(name):
    tag, lo, hi = name.split("|")
    if float(lo) > 1:
        return f"{tag}: rating > {hi} only"
    return f"{tag}: sharper AND > {lo}" + ("" if hi == "-" else f", OR > {hi}")


def two_way(t, P):
    """Psym and Pmin from the forward table P (rows x 6 directions)."""
    rev = np.full_like(P, np.nan)
    for d in range(6):
        rn = t.rows(t.off + DIRS[d])
        ok = rn >= 0
        rev[ok, d] = 1 - P[rn[ok], d ^ 1]
    both = np.isfinite(P) & np.isfinite(rev)
    return np.where(both, (P + rev) / 2, P), np.where(both, np.minimum(P, rev), P)


def rank_data(vols, axis_only, weight):
    """ctrl.rank_data with a choice of partners and a weight per pair."""
    import env
    import ctrl as C
    X, Y, W = [], [], []
    for v in vols:
        t = env.table(v)
        rA = t.rows(C.GT)
        FA, lA = t.F[rA], np.abs(C.GT).sum(1)
        w = (np.ones(len(C.GT)) if weight is None else np.array([W_L1.get(int(k), 0.15 / 318) for k in lA]) if weight == "landing"
             else 1 / (1 + lA) ** {"near": 2, "near1": 1, "near3": 3}[weight])
        for d in (C.AX6 if axis_only else C.DS):
            B = C.GT + d
            rB = t.rows(B)
            lB = np.abs(B).sum(1)
            ok = (rB >= 0) & (lB != lA)
            if int(v[-2:]) >= 14:
                ok &= np.abs(B).max(1) == np.abs(C.GT).max(1)
            ok &= t.recorded[np.maximum(rB, 0)]
            if ok.any():
                X.append(C.rank_x(FA[ok], t.F[rB[ok]], np.tile(d, (int(ok.sum()), 1)))); Y.append((lB < lA)[ok]); W.append(w[ok])
    return np.vstack(X), np.concatenate(Y).astype(int), np.concatenate(W)


def fit_rank(train_vols, tag, prog):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    import ctrl as C
    axis_only, weight, drop = ALLV[tag]
    vols = [v for v in sorted(train_vols) if not (drop and v in ("vol_16", "vol_17"))]
    f = CACHE / f"rank_{tag.replace(' ', '_')}_{M7.key(vols)}.joblib"
    if f.exists():
        prog(f"ranker '{tag}' loaded from cache")
        return joblib.load(f)
    X, Y, W = rank_data(vols, axis_only, weight)
    if len(Y) > C.RANK_MAXROWS:
        idx = np.sort(np.random.default_rng(0).choice(len(Y), C.RANK_MAXROWS, replace=False))
        X, Y, W = X[idx], Y[idx], W[idx]
    m = HistGradientBoostingClassifier(max_iter=C.RANK_IT, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0,
                                       early_stopping=False).fit(X, Y, sample_weight=W)
    prog(f"ranker '{tag}' trained on {len(Y)} pairs from {len(vols)} volumes")
    joblib.dump(m, f)
    return m


def table_P(t, m):
    import ctrl as C
    P = np.full((len(t.off), 6), np.nan, np.float32)
    for d in range(6):
        rb = t.rows(t.off + DIRS[d])
        ok = rb >= 0
        P[ok, d] = m.predict_proba(C.rank_x(t.F[ok], t.F[rb[ok]], np.tile(DIRS[d], (int(ok.sum()), 1))))[:, 1]
    return P


def worker(fold, part):
    import env
    from fc02_skip import simulate
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    M = M7.load_dir("all", tr)
    variants, rules = PARTS[part]
    total, done, res = len(variants) + len(va) * len(rules), [0], {}

    n_fit = len(variants)
    mark = [t0, 0]                                             # start of the current phase and steps done before it

    def prog(msg):
        done[0] += 1
        now = time.time()
        if done[0] <= n_fit:                                   # training: fits left at this phase's rate, replays at about 2 s each
            left = (now - t0) / done[0] * (n_fit - done[0]) + 2.0 * (total - n_fit)
            if done[0] == n_fit:
                mark[:] = [now, n_fit]
        else:                                                  # replays: timed by themselves, not averaged with the fits
            left = (now - mark[0]) / (done[0] - mark[1]) * (total - done[0])
        print(f"[fold {fold}] step {done[0]}/{total}: {msg}; {now - t0:.0f}s elapsed, ~{left:.0f}s left", flush=True)

    R = {tag: fit_rank(tr, tag, prog) for tag in variants}
    for vid in va:
        t = env.table(vid)
        z = np.load(M7.DUMP / f"{vid}.npz")
        s, u = z["s"], z["u"]
        T = {"P": z["P"]}
        if part == "sym":
            T["Psym"], T["Pmin"] = two_way(t, z["P"])
        else:
            T.update({tag: table_P(t, R[tag]) for tag in variants})
        near = t.rows(G5)                                      # keep the ratings near the optimum for the pair tables
        for tag in T:
            res[f"{vid}#tab#{tag}"] = np.stack([np.where((near >= 0)[:, None], T[tag][np.maximum(near, 0)], np.nan)])[0]
        for r in rules:
            info = {}
            ok, n = simulate(t, s, u, T[r[0]], M, 0.0, pthr=r[1], phi=r[2], info=info)
            d = np.array([99 if q is None else max(map(abs, q)) for q in info["b"]])
            res[f"{vid}#{rname(r)}#ok"], res[f"{vid}#{rname(r)}#n"], res[f"{vid}#{rname(r)}#d"] = ok, n, d
            prog(f"{vid} {nice(rname(r)):42s} {100 * ok.mean():5.1f}% / {n.mean():5.2f}")
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fc13{part}_fold{fold}.npz", **res)


def report(part, folds=range(5)):
    import env
    R, T = {}, {}
    for f in folds:
        z = np.load(OUT / f"fc13{part}_fold{f}.npz")
        for k in z.files:
            v, name, what = k.split("#")
            if name == "tab":
                T.setdefault(what, {})[v] = z[k]
            else:
                R.setdefault(name, {}).setdefault(v, {})[what] = z[k]
    vols = sorted(R[REF])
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

    # ---- pair tables: truth and sharpness for every (B within 2 steps, neighbour)
    truth, sharp, valid = {}, {}, {}
    for v in vols:
        t = env.table(v)
        rb = t.rows(G5)
        Y, S, OK = np.zeros((len(G5), 6), bool), np.zeros((len(G5), 6), bool), np.zeros((len(G5), 6), bool)
        for d in range(6):
            rn = t.rows(G5 + DIRS[d]); ok = (rb >= 0) & (rn >= 0)
            Y[:, d] = G5[:, d // 2] * (1 if d % 2 == 0 else -1) < 0
            S[ok, d] = t.F[rn[ok], LV] > t.F[rb[ok], LV]; OK[:, d] = ok
        truth[v], sharp[v], valid[v] = Y, S, OK
    opt = int(np.where((G5 == 0).all(1))[0][0])
    one = np.abs(G5).sum(1) == 1
    print(f"\nPART {part.upper()}, folds {list(folds)}, {len(vols)} volumes, 5-fold models, 50-image budget")
    print("\n1. THE RATING BY ITSELF, pairs within 2 steps of the optimum")
    print(f"   {'rating':18s} right (>0.5): all 40  vol 01-13  vol 14-40 | at the optimum, neighbours rated > 0.2: all 40  vol 01-13  vol 14-40"
          f" | one step away, the move to the optimum rated > 0.2: all 40  vol 01-13  vol 14-40 | volumes whose optimum holds (rating and sharpness)")
    for tag in T:
        acc, atopt, last, hold = [], [], [], 0
        for _, vs in G[:3]:
            a = np.concatenate([((T[tag][v] > 0.5) == truth[v])[valid[v] & np.isfinite(T[tag][v])] for v in vs])
            o = np.concatenate([(T[tag][v][opt] > 0.2)[valid[v][opt]] for v in vs])
            l = np.concatenate([(T[tag][v] > 0.2)[one[:, None] & truth[v] & valid[v]] for v in vs])
            acc.append(a.mean()); atopt.append(o.mean()); last.append(l.mean())
        hold = sum(not ((T[tag][v][opt] > 0.2) & sharp[v][opt] & valid[v][opt]).any() for v in vols)
        f3 = lambda x: "".join(f"{100 * q:9.1f}%" for q in x)
        print(f"   {tag:18s}             {f3(acc)}  |                                    {f3(atopt)}  |                                                 {f3(last)}   |   {hold} of {len(vols)}")

    print("\n2. END TO END (reorder finish): exact / images")
    print(f"   {'rating: move if':44s}" + "".join(f"{g:>17s}" for g, _ in G) + "   within 1  within 2   vs v3_clean's ranker, 95% over volumes: points, images")
    for name in R:
        V = R[name]; d = cat(V, vols, "d"); ci, cn = boot(V, R[REF])
        tail = "reference" if name == REF else (f"{100 * (cat(V, vols, 'ok').mean() - cat(R[REF], vols, 'ok').mean()):+5.1f} ({ci[0]:+5.1f} to {ci[1]:+5.1f}), "
                                               f"{cat(V, vols, 'n').mean() - cat(R[REF], vols, 'n').mean():+5.2f} ({cn[0]:+5.2f} to {cn[1]:+5.2f})")
        print(f"   {nice(name):44s}" + "".join(f"   {100 * cat(V, vs, 'ok').mean():5.1f}% / {cat(V, vs, 'n').mean():5.2f}" for _, vs in G)
              + f"    {100 * (d <= 1).mean():5.1f}%    {100 * (d <= 2).mean():5.1f}%    {tail}")
    print(f"\n3. EXACT SUCCESS PER VOLUME\n   {'rating: move if':44s}" + "".join(f"{v[-6:]:>8s}" for v in SHOW))
    for name in R:
        print(f"   {nice(name):44s}" + "".join(f"{100 * R[name][v]['ok'].mean():7.1f}%" for v in SHOW))
    print("\nNot final numbers: 5 folds only, replay only. Pick a variant from the choosing-days column only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sym", "train", "combo"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.part)
    if a.fold is not None:
        return worker(a.fold, a.part)
    t0 = time.time()
    th = max(2, (os.cpu_count() or 8) // 5)
    nv, k = len(PARTS[a.part][0]), len(PARTS[a.part][1])
    print(f"5 folds in parallel, {th} threads each. Each fold: {nv} ranker fits (up to 75 s each, cached ones are instant), then 8 volumes x {k} replays. "
          f"Estimate {round((nv * 75 + 8 * k * 2.2) / 60) + 1} min in all at most.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS=str(th))
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--part", a.part, "--fold", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a fold failed: rerun it alone with --part ... --fold N to see the error")
    report(a.part)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
