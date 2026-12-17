"""Skip final checks: after each neighbour check, a model predicts whether the optimum lies in each unchecked direction.

    python finish/fc02_skip.py                 all 5 folds as 5 parallel processes (about 10 min on 16 cores)
    python finish/fc02_skip.py --fold 0        one fold (worker)

Needs finish/dump/*.npz from fc01_patterns.py.

"Direction model" (one classifier per direction d): input = for each of the six neighbours of the current best B, the
neighbour-minus-B feature differences (columns 0..133) if that neighbour has been imaged, else missing.  Target = the
optimum lies on that side of B on that knob.  Trained on B within 2 steps (every knob) of the optimum of the TRAINING
volumes with random subsets of neighbours imaged, weighted to the real landing distribution.  Two training sets:
    all     every training volume            (may read recording order in the shell-ordered volumes: CHEATS row 6 kind)
    raster  only vol_01..vol_13              (recorded in raster order: cannot learn "outward = later")
Finish policy: the first check follows the jump's rounding remainder (as v3_clean).  After that, check the unchecked
direction the model rates highest; stop when the highest is below tau.  A move still needs v3_clean's rule (sharper AND
ranker > 0.2).  tau = 0 never skips.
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
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "v3_clean"))
DUMP, OUT, CACHE = HERE / "dump", HERE / "out", HERE / "cache"
E = np.eye(3, dtype=int)
DIRS = np.array([sg * E[ax] for ax in range(3) for sg in (1, -1)])
LV, ND = 133, 134
TAUS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
G5 = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
W_L1 = {0: 0.31, 1: 0.35 / 6, 2: 0.19 / 18}          # landing distribution measured by fc01; the rest shared equally
K_SUB = 24


def say(msg, t0):
    print(f"{msg}  ({time.time() - t0:.0f}s)", flush=True)


def keep(d):
    """Columns model d sees: the five other neighbours (its own is never imaged when it is asked)."""
    return np.r_[0:d * ND, (d + 1) * ND:6 * ND]


def train_rows(vols, rng, zbias=0.0):
    import env
    X, B, M, W = [], [], [], []
    for v in vols:
        t = env.table(v)
        rb = t.rows(G5)
        D = np.full((6, len(G5), ND), np.nan, np.float32)
        for d in range(6):
            rn = t.rows(G5 + DIRS[d])
            ok = (rb >= 0) & (rn >= 0)
            D[d, ok] = t.F[rn[ok]][:, :ND] - t.F[rb[ok]][:, :ND]
        l1 = np.abs(G5).sum(1)
        w = np.array([W_L1.get(int(k), 0.15 / 100) for k in l1])
        for _ in range(K_SUB):
            mask = rng.random((len(G5), 6)) < rng.random((len(G5), 1))         # each row: its own share of neighbours imaged
            if zbias:
                mask[rng.random(len(G5)) < zbias, :2] = True                   # option 4: the focus pair is often imaged first
            x = np.where(mask.T[:, :, None], D, np.nan)                        # (6, n, ND)
            X.append(x.transpose(1, 0, 2).reshape(len(G5), 6 * ND)); B.append(G5); M.append(mask); W.append(w)
    return np.vstack(X), np.vstack(B), np.vstack(M), np.concatenate(W)


def fit_dir_models(train_vols, tag, t0, prog):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    import hashlib
    f = CACHE / f"dir_{tag}_{hashlib.md5(','.join(sorted(train_vols)).encode()).hexdigest()[:10]}.joblib"
    if f.exists():
        return joblib.load(f)
    X, B, M, W = train_rows(sorted(train_vols), np.random.default_rng(0))
    ms = []
    for d in range(6):
        ax, sg = d // 2, (1 if d % 2 == 0 else -1)
        y = (-B[:, ax] * sg > 0).astype(int)                                   # optimum is on this side of B
        use = ~M[:, d]                                                         # only states where d is not imaged yet
        ms.append(HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                                 random_state=0, early_stopping=False).fit(X[use][:, keep(d)], y[use], sample_weight=W[use]))
        prog(f"direction model '{tag}' {d + 1}/6 trained on {int(use.sum())} states from {len(train_vols)} volumes")
    CACHE.mkdir(exist_ok=True)
    joblib.dump(ms, f)
    return ms


def simulate(t, s, u, P, models, tau, pthr=0.2, max_steps=50, order="model", xform=None, cols=None, zfirst=None, init=None, info=None, phi=None, lvcol=LV):
    """All episodes of one volume in lockstep. Returns success, images, number of neighbour images skipped by the stop."""
    import ctrl as C
    lv, F = t.F[:, lvcol], t.F                       # lvcol: the score compared between neighbours (default sharpness)
    n_ep = len(s)
    b = [tuple(s[i] - np.rint(u[i]).astype(int)) for i in range(n_ep)]
    seen = [{tuple(s[i])} | {tuple(s[i] + p) for p in C.CROSS} for i in range(n_ep)]
    n = np.full(n_ep, 7); ok = np.zeros(n_ep, int); here = list(b)
    hint = [(-u[i]) - (np.array(b[i]) - s[i]) for i in range(n_ep)]
    if init is not None:                             # fc09: another stage 1 supplies landing, images seen, count, hint, position
        b, seen, n, hint, here = list(init[0]), [set(q) for q in init[1]], np.array(init[2]), [np.array(h, float) for h in init[3]], list(init[4])
    rej = [set() for _ in range(n_ep)]
    held = [{q} for q in b]                          # every position that was the current best (for info)
    first = np.ones(n_ep, bool)
    pend = np.ones(n_ep, bool)                       # zfirst: focus pair of the current best still to image
    act = []
    for i in range(n_ep):
        if b[i] is None:                             # only with init: the episode ended in stage 1
            continue
        if b[i] not in seen[i]:
            n[i] += 1; seen[i].add(b[i]); here[i] = b[i]
        if t.in_area([b[i]])[0]:
            act.append(i)
    row = lambda p: t.rows([p])[0]

    def test(i, d, p):                               # v3 rule on an imaged neighbour p of b[i]
        rb, rp = row(b[i]), row(p)
        if (lv[rp] > lv[rb] and P[rb, d] > pthr) or (phi is not None and P[rb, d] > phi):   # phi (fc12): ranker alone forces a move
            rej[i].add(b[i]); hint[i] = hint[i] - DIRS[d]; b[i] = p; held[i].add(p)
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
        if need and models is not None:
            if xform is None:
                xx = X[need].reshape(len(need), 6 * ND)
                for d in range(6):
                    Q[need, d] = models[d].predict_proba(xx[:, keep(d)])[:, 1]
            else:
                xx = xform(X[need])
                for d in range(6):
                    Q[need, d] = models[d].predict_proba(xx[:, cols(d)])[:, 1]
        nxt = []
        for k, i in enumerate(act):
            c = cand[k]
            if not c or max_steps - n[i] <= 1:
                continue
            if order == "v3":                        # exactly v3_clean's order: rounding remainder, preferred sides first
                h = hint[i]
                pref = [2 * ax + (0 if h[ax] >= 0 else 1) for ax in np.argsort(-np.abs(h))]
                cd = dict(c)
                d = next(q for q in pref + [q ^ 1 for q in pref] if q in cd)
                p = cd[d]
                if p not in seen[i]:
                    n[i] += 1; seen[i].add(p); here[i] = p
                    if not t.in_area([p])[0]:
                        b[i] = None; continue
                test(i, d, p); nxt.append(i); continue
            free = [(d, p) for d, p in c if p in seen[i]]
            if free:                                 # already imaged (old B, a probe): compare at no cost
                test(i, *free[0]); nxt.append(i); continue
            zc = [(d, p) for d, p in c if d < 2] if (zfirst and pend[i]) else []
            if zfirst == "landing" and pend[i] and not zc:
                pend[i] = False                      # focus settled once; from here the model chooses
            if zc:                                   # zfirst: image the focus pair of B before anything else
                d, p = max(zc, key=lambda q: (hint[i][0] >= 0) == (q[0] == 0))
                first[i] = False
            elif first[i] and not zfirst:            # first check: the jump's rounding remainder, as v3_clean
                h = hint[i]
                d, p = max(c, key=lambda q: abs(h[q[0] // 2]) + (10 if (h[q[0] // 2] >= 0) == (q[0] % 2 == 0) else 0))
                first[i] = False
            else:
                d, p = max(c, key=lambda q: Q[k, q[0]])
                if Q[k, d] < tau:
                    continue                         # stop: nothing left worth imaging
            n[i] += 1; seen[i].add(p); here[i] = p
            if not t.in_area([p])[0]:
                b[i] = None; continue                # left the area
            test(i, d, p); nxt.append(i)
        act = nxt
    for i in range(n_ep):
        if b[i] is None:
            continue
        if here[i] != b[i]:
            n[i] += 1
        ok[i] = int(b[i] == (0, 0, 0))
    if info is not None:                             # fc10: final position, images taken, positions held
        info.update(b=list(b), seen=seen, held=held)
    return ok, n


def worker(fold, control=True):
    import env
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    raster = [v for v in tr if int(v[-2:]) <= 13]
    nfit = 12 if control else 6
    total = nfit + len(va)
    done = [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        say(f"[fold {fold}] step {done[0]}/{total}: {msg}; ~{el / done[0] * (total - done[0]):.0f}s left", t0)

    M = {"all": fit_dir_models(tr, "all", t0, prog)}
    if control:
        M["raster"] = fit_dir_models(raster, "raster", t0, prog)
    done[0] = nfit
    t0s = time.time()
    res = {}
    for j, vid in enumerate(va):
        t = env.table(vid)
        z = np.load(DUMP / f"{vid}.npz")
        s, u, P = z["s"], z["u"], z["P"]
        for tag in M:
            for tau in TAUS:
                ok, n = simulate(t, s, u, P, M[tag], tau)
                res[f"{vid}|{tag}|{tau}|ok"] = ok; res[f"{vid}|{tag}|{tau}|n"] = n
        a, b_ = res[f"{vid}|all|0.0|ok"], res[f"{vid}|all|0.1|ok"]
        el = time.time() - t0s
        say(f"[fold {fold}] step {nfit + j + 1}/{total}: {vid} no skip {100 * a.mean():.1f}% / {res[f'{vid}|all|0.0|n'].mean():.2f}   "
            f"tau 0.1 {100 * b_.mean():.1f}% / {res[f'{vid}|all|0.1|n'].mean():.2f}; ~{el / (j + 1) * (len(va) - j - 1):.0f}s left", t0)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"fc02_fold{fold}.npz", **res)


def report(folds=range(5)):
    import env
    R = {}
    for f in folds:
        z = np.load(OUT / f"fc02_fold{f}.npz")
        for k in z.files:
            vid, tag, tau, what = k.split("|")
            R.setdefault((tag, float(tau)), {}).setdefault(vid, {})[what] = z[k]
    print(f"\nFINISH WITH SKIPPING, folds {list(folds)}, every start (v3_clean on all 40: 85.2% / 17.85)")
    print("  training   tau    exact   images   mean over volumes   volumes that lose >2 points vs no skip")
    base = R[("all", 0.0)]
    for (tag, tau), V in sorted(R.items()):
        ok = np.concatenate([V[v]["ok"] for v in sorted(V)]); n = np.concatenate([V[v]["n"] for v in sorted(V)])
        macro = np.mean([V[v]["ok"].mean() for v in V])
        lose = [f"{v[-2:]}:{100 * (V[v]['ok'].mean() - base[v]['ok'].mean()):+.0f}" for v in sorted(V) if V[v]["ok"].mean() < base[v]["ok"].mean() - 0.02]
        print(f"  {tag:8s}  {tau:4.2f}   {100 * ok.mean():5.1f}%   {n.mean():5.2f}   {100 * macro:5.1f}%              {' '.join(lose) or '-'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--quick", action="store_true", help="with --fold: no raster control, then print that fold's table")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.fold is not None:
        worker(a.fold, control=not a.quick)
        return report([a.fold]) if a.quick else None
    t0 = time.time()
    th = max(2, (os.cpu_count() or 8) // 5)
    print(f"5 folds in parallel, {th} threads each. Each fold: 12 model fits then 8 volumes. Estimate 10 min in all.", flush=True)
    envv = dict(os.environ, OMP_NUM_THREADS=str(th))
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=envv) for f in range(5)]

    def pump(p):
        for line in p.stdout:
            print(line.rstrip(), flush=True)
    ts = [threading.Thread(target=pump, args=(p,)) for p in procs]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(p.wait() for p in procs):
        raise SystemExit("a fold failed")
    report()
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
