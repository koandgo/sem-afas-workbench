"""Does the direction model read recording order?  (about 2 min; needs finish/out/fc02_fold*.npz and finish/cache/dir_*.joblib)

    python finish/fc14_dir_order.py

vol_14..40 were recorded from the optimum outward, shell by shell (shell = largest |offset| on any knob), so in those
volumes "recorded later" means "further out".  The ranker is trained order-blind; the direction models ("all") are not.

Part 1 (the main answer, end to end, from fc02's saved episodes; reorder only, tau = 0, cv5, no walk limit):
    direction models trained on every training volume ("all") against trained on raster volumes only ("raster", which
    cannot have learned "outward = later").  Paired per volume, 95% interval from resampling volumes.
Part 2 (direct, decision level, cached cv5 models, held-out volumes): AUC of "the optimum is on side d", all-trained and
    raster-trained, on the same states (fc02's generator, another seed), split by whether recording order could say
    anything about that knob:
        cue     the opposite neighbour is imaged and lies in a later shell than B   (|B_ax| >= every other |B_k|, B != optimum)
        no cue  both neighbours on that knob are in B's own shell (|B_ax| < another |B_k|), or the opposite one is not imaged
    Reading order predicts: all-trained beats raster-trained in the "cue" cell of outward volumes, and nowhere else.
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "v3_clean"))
import env
import joblib
from fc02_skip import CACHE, DIRS, G5, K_SUB, ND, OUT, W_L1, keep

T0 = time.time()
RNG = np.random.default_rng(12345)
NB = 2000


def say(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def outward(v):
    return int(v[-2:]) >= 14


def boot(vals, wts):
    """Weighted mean over volumes and a 95% interval from resampling volumes."""
    vals, wts = np.asarray(vals, float), np.asarray(wts, float)
    idx = RNG.integers(0, len(vals), (NB, len(vals)))
    b = (vals[idx] * wts[idx]).sum(1) / wts[idx].sum(1)
    return (vals * wts).sum() / wts.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)


# ------------------------------------------------------------------------------------------------ part 1: end to end
say("part 1/2: end to end, direction models trained on all volumes against raster volumes only (seconds)")
R = {}
for f in range(5):
    z = np.load(OUT / f"fc02_fold{f}.npz")
    for v in env.FOLDS[f]["val"]:
        R[v] = {tag: (z[f"{v}|{tag}|0.0|ok"].astype(float), z[f"{v}|{tag}|0.0|n"].astype(float)) for tag in ("all", "raster")}
print(f"\n{'volumes':<22}{'all-trained':>18}{'raster-trained':>18}   all minus raster-trained (95% interval over volumes)")
for name, sel in (("outward 14-40", [v for v in R if outward(v)]), ("raster 01-13", [v for v in R if not outward(v)]), ("all 40", list(R))):
    n = [len(R[v]["all"][0]) for v in sel]
    a_ok, a_n = boot([R[v]["all"][0].mean() for v in sel], n)[0], boot([R[v]["all"][1].mean() for v in sel], n)[0]
    r_ok, r_n = boot([R[v]["raster"][0].mean() for v in sel], n)[0], boot([R[v]["raster"][1].mean() for v in sel], n)[0]
    d_ok = boot([100 * (R[v]["all"][0].mean() - R[v]["raster"][0].mean()) for v in sel], n)
    d_n = boot([R[v]["all"][1].mean() - R[v]["raster"][1].mean() for v in sel], n)
    print(f"{name:<22}{100 * a_ok:>9.2f}% /{a_n:6.2f}{100 * r_ok:>9.2f}% /{r_n:6.2f}   "
          f"{d_ok[0]:+.2f} points ({d_ok[1]:+.2f} to {d_ok[2]:+.2f}), {d_n[0]:+.2f} images ({d_n[1]:+.2f} to {d_n[2]:+.2f})")
sel = [v for v in R if outward(v)]
worst = sorted(sel, key=lambda v: R[v]["all"][0].mean() - R[v]["raster"][0].mean())
print("outward volumes where all-trained gains most over raster-trained (points): " +
      ", ".join(f"{v} {100 * (R[v]['all'][0].mean() - R[v]['raster'][0].mean()):+.1f}" for v in worst[::-1][:5]))
print("outward volumes where it loses most: " +
      ", ".join(f"{v} {100 * (R[v]['all'][0].mean() - R[v]['raster'][0].mean()):+.1f}" for v in worst[:5]) + "\n")

# ------------------------------------------------------------------------------------------------ part 2: decisions
from sklearn.metrics import roc_auc_score


def key(vols):
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def states(v, rng):
    """fc02.train_rows for one volume: B within 2 steps of the optimum, a random subset of its neighbours imaged."""
    t = env.table(v)
    rb = t.rows(G5)
    D = np.full((6, len(G5), ND), np.nan, np.float32)
    for d in range(6):
        rn = t.rows(G5 + DIRS[d])
        ok = (rb >= 0) & (rn >= 0)
        D[d, ok] = t.F[rn[ok]][:, :ND] - t.F[rb[ok]][:, :ND]
    w = np.array([W_L1.get(int(k), 0.15 / 100) for k in np.abs(G5).sum(1)])
    X, B, M, W = [], [], [], []
    for _ in range(K_SUB):
        mask = rng.random((len(G5), 6)) < rng.random((len(G5), 1))
        x = np.where(mask.T[:, :, None], D, np.nan)
        X.append(x.transpose(1, 0, 2).reshape(len(G5), 6 * ND)); B.append(G5); M.append(mask); W.append(w)
    return np.vstack(X), np.vstack(B), np.vstack(M), np.concatenate(W)


say("part 2/2: decision level, 40 held-out volumes with the cached cv5 models (about 1-2 min)")
rng = np.random.default_rng(777)
A = {}                                                    # (volume, cell, tag) -> AUC
done = 0
for f in range(5):
    tr, va = list(env.FOLDS[f]["train"]), list(env.FOLDS[f]["val"])
    files = {"all": CACHE / f"dir_all_{key(tr)}.joblib", "raster": CACHE / f"dir_raster_{key([v for v in tr if not outward(v)])}.joblib"}
    for tag, p in files.items():
        if not p.exists():
            sys.exit(f"missing {p}: run finish/fc02_skip.py first (this script does not train)")
    M2 = {tag: joblib.load(p) for tag, p in files.items()}
    for v in va:
        X, B, M, W = states(v, rng)
        P, Y, C, WW = {"all": [], "raster": []}, [], [], []
        for d in range(6):
            ax, sg = d // 2, (1 if d % 2 == 0 else -1)
            use = ~M[:, d]
            a = np.abs(B[use, ax])
            m = np.delete(np.abs(B[use]), ax, 1).max(1)
            cue = M[use, d ^ 1] & (a >= m) & (np.abs(B[use]).max(1) > 0)
            Y.append((-B[use, ax] * sg > 0).astype(int)); C.append(cue); WW.append(W[use])
            for tag in M2:
                P[tag].append(M2[tag][d].predict_proba(X[use][:, keep(d)])[:, 1])
        Y, C, WW = np.concatenate(Y), np.concatenate(C), np.concatenate(WW)
        for tag in M2:
            p = np.concatenate(P[tag])
            for cell, s in (("cue", C), ("no cue", ~C), ("both", np.ones(len(Y), bool))):
                A[v, cell, tag] = roc_auc_score(Y[s], p[s], sample_weight=WW[s])
        done += 1
        el = time.time() - T0
        if done % 4 == 0 or done == 40:
            say(f"  {done}/40 volumes scored, ~{el / done * (40 - done):.0f}s left")

print(f"\nAUC of 'the optimum is on this side' on held-out volumes (mean over volumes; states weighted as the jump lands)")
print(f"{'test volumes':<16}{'cell':<9}{'all-trained':>12}{'raster-trained':>16}   all minus raster-trained (95% interval over volumes)")
G = {}
for name, pick in (("outward 14-40", outward), ("raster 01-13", lambda v: not outward(v))):
    vs = sorted(v for v in R if pick(v))
    for cell in ("cue", "no cue", "both"):
        g = [A[v, cell, "all"] - A[v, cell, "raster"] for v in vs]
        G[name, cell] = dict(zip(vs, g))
        d = boot(g, np.ones(len(vs)))
        print(f"{name:<16}{cell:<9}{np.mean([A[v, cell, 'all'] for v in vs]):>12.4f}{np.mean([A[v, cell, 'raster'] for v in vs]):>16.4f}"
              f"   {d[0]:+.4f} ({d[1]:+.4f} to {d[2]:+.4f})")
vs = sorted(G["outward 14-40", "cue"])
dd = boot([G["outward 14-40", "cue"][v] - G["outward 14-40", "no cue"][v] for v in vs], np.ones(len(vs)))
print(f"\nThe test: on outward volumes, (gain with cue) minus (gain without cue) = {dd[0]:+.4f} ({dd[1]:+.4f} to {dd[2]:+.4f})")
vs = sorted(G["raster 01-13", "cue"])
dd = boot([G["raster 01-13", "cue"][v] - G["raster 01-13", "no cue"][v] for v in vs], np.ones(len(vs)))
print(f"Same on raster volumes (no order cue exists there)           = {dd[0]:+.4f} ({dd[1]:+.4f} to {dd[2]:+.4f})")
say("done")
