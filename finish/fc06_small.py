"""Option 4: the skip decision from a SMALL model on physics inputs (22 numbers instead of 670).

    python finish/fc06_small.py                all 5 folds in parallel (about 5 min on 16 cores)
    python finish/fc06_small.py --fold 0       one fold (worker)
    python finish/fc06_small.py --report

Inputs at the current best B (missing where the neighbour has not been imaged):
    6   sharpness change (log normalised variance, column 133) from B to each of its six neighbours
    16  ellipse(focus+1) - ellipse(focus-1): the stretch difference of the focus pair (columns 116..131).
        Optics: proportional to the stigmator error, with its sign.
Model: one small gradient-boosted classifier per direction (100 trees of at most 8 leaves) -> P(optimum on that side).
Trained as fc02 (positions within 2 steps of the optimum of the training volumes, random neighbours imaged, half of the
states with the focus pair imaged), on 'all' training volumes or on 'raster' ones only (vol_01..13).

Finish: image the focus pair of B first (v3_clean's move rule), then check the direction the model rates highest and
stop when the highest is below tau.  Two variants:
    landing   the focus pair is forced only until focus has settled once; after a stigmator move the model chooses
    always    the focus pair of every new B is imaged before the model is asked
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
import fc02_skip as S

ND, TAUS, MODES = S.ND, S.TAUS, ("landing", "always")


def xform(X):
    """(n, 6, ND) neighbour-minus-B differences -> (n, 22)."""
    return np.hstack([X[:, :, 133], X[:, 0, 116:132] - X[:, 1, 116:132]]).astype(np.float32)


def cols(d):
    """Model d never sees its own neighbour; the focus directions never see the pair (it needs both imaged)."""
    c = [k for k in range(6) if k != d]
    return np.array(c + (list(range(6, 22)) if d >= 2 else []))


def fit(train_vols):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, B, M, W = S.train_rows(sorted(train_vols), np.random.default_rng(0), zbias=0.5)
    Xs = xform(X.reshape(len(X), 6, ND))
    del X
    ms = []
    for d in range(6):
        ax, sg = d // 2, (1 if d % 2 == 0 else -1)
        use = ~M[:, d]
        ms.append(HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0,
                                                 random_state=0, early_stopping=False).fit(Xs[use][:, cols(d)], (-B[use, ax] * sg > 0).astype(int), sample_weight=W[use]))
    return ms


def worker(fold):
    import env
    t0 = time.time()
    tr, va = list(env.FOLDS[fold]["train"]), list(env.FOLDS[fold]["val"])
    total, done = 2 + len(va), [0]

    def prog(msg):
        done[0] += 1
        el = time.time() - t0
        S.say(f"[fold {fold}] step {done[0]}/{total}: {msg}; ~{el / done[0] * (total - done[0]):.0f}s left", t0)

    M = {}
    M["all"] = fit(tr); prog(f"small models trained on all {len(tr)} training volumes")
    ras = [v for v in tr if int(v[-2:]) <= 13]
    M["raster"] = fit(ras); prog(f"small models trained on {len(ras)} raster volumes")
    res = {}
    for vid in va:
        t = env.table(vid); z = np.load(S.DUMP / f"{vid}.npz")
        for tag in M:
            for mode in MODES:
                for tau in TAUS:
                    ok, n = S.simulate(t, z["s"], z["u"], z["P"], M[tag], tau, xform=xform, cols=cols, zfirst=mode)
                    res[f"{vid}|{tag}-{mode}|{tau}|ok"] = ok; res[f"{vid}|{tag}-{mode}|{tau}|n"] = n
        k = f"{vid}|all-landing|"
        prog(f"{vid} tau 0: {100 * res[k + '0.0|ok'].mean():.1f}% / {res[k + '0.0|n'].mean():.2f}   tau 0.05: {100 * res[k + '0.05|ok'].mean():.1f}% / {res[k + '0.05|n'].mean():.2f}")
    S.OUT.mkdir(exist_ok=True)
    np.savez(S.OUT / f"fc06_fold{fold}.npz", **res)


def report():
    import env
    R = {}
    for f in range(5):
        z = np.load(S.OUT / f"fc06_fold{f}.npz")
        for k in z.files:
            vid, tag, tau, what = k.split("|")
            R.setdefault((tag, float(tau)), {}).setdefault(vid, {})[what] = z[k]
    ref = np.load(S.OUT / "v3_ref.npz")
    R[("v3_clean", -1.0)] = {v: {"ok": ref[v + "|ok"], "n": ref[v + "|n"]} for v in env.ALL_VOLS}
    G = {"vol 01-13 (raster)": [v for v in env.ALL_VOLS if int(v[-2:]) <= 13], "vol 14-40 (outward)": [v for v in env.ALL_VOLS if int(v[-2:]) >= 14], "all 40": env.ALL_VOLS}
    base = R[("v3_clean", -1.0)]
    print("\nOPTION 4: small model on 22 physics inputs.  exact success / mean images, every start")
    print(f"  {'training-variant':16s} {'tau':>5s}   " + "   ".join(f"{g:>20s}" for g in G) + "   volumes more than 5 points below v3_clean")
    for (tag, tau), V in sorted(R.items(), key=lambda kv: (kv[0][0] != "v3_clean", kv[0])):
        if tau > 0.1501:
            continue
        cells = [f"{100 * np.concatenate([V[v]['ok'] for v in vs]).mean():5.1f}% / {np.concatenate([V[v]['n'] for v in vs]).mean():5.2f}".rjust(20) for vs in G.values()]
        lose = [f"{v[-2:]}:{100 * (V[v]['ok'].mean() - base[v]['ok'].mean()):+.0f}" for v in env.ALL_VOLS if V[v]["ok"].mean() < base[v]["ok"].mean() - 0.05]
        print(f"  {tag:16s} {'' if tau < 0 else f'{tau:.2f}':>5s}   " + "   ".join(cells) + "   " + (" ".join(lose) or "-"))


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
    print(f"5 folds in parallel, {th} threads each. Each fold: 2 trainings then 8 volumes. Estimate 5 min in all.", flush=True)
    procs = [subprocess.Popen([sys.executable, "-u", __file__, "--fold", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env=dict(os.environ, OMP_NUM_THREADS=str(th))) for f in range(5)]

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
