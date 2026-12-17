"""Brightness-free versions of the bank's sharpness measures, by each measure's own scaling law, judged on the FASTGym design samples only.
A measure that scales as brightness**p (image times g -> measure times g**p) is divided by mean**p.  The powers come from the formulas in
baselines/sharpness_bank.py, not from the data.  Keypoint counts (threshold based, no clean power) are left out.  mean**2 = lmin2 / lmin2_mean.
Recorded settings only (the bank's 2-step simulated margin is cut).  Selection rule fixed before results: top 3 by the number of design samples
where the answer (grid centre) is the sharpest recorded setting, ties by mean Spearman with minus distance.  Then the Bayesian search
(combined.py, Bayesian only, planned stop 10% and step 1) runs with each on the design samples only, beside lmin2_mean."""
import json, os, sys, time
sys.path.insert(0, "local"); import numpy as np
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
DEV = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]
P = {**{f"lmin{s}": 2 for s in ("1", "1.5", "2", "3", "4", "6")}, "ldet2": 4, "ldet3": 4, "ltrace2": 2, "ltrace3": 2, "hmin2": 2, "hmin3": 2, "lcross1": 2, "lcross2": 2,
     **{f"dog{s}": 2 for s in ("1", "1.6", "2.5", "4")}, **{f"vario{s}": 2 for s in (2, 4, 8)}, **{f"{a}{s}": 2 for a in ("fmin", "fsum") for s in (6, 13, 29, 63)},
     "fratio": 0, "fcentroid": 0, "frc": 0, "gkurt": 0, "lmin2_var": 0, "tile_geo": 2, "tile_med": 2, "tile_p25": 2, "tile_p75": 2, "lmin_med5": 2, "vollath4": 2, "modlap": 1}


def free(v, k):
    """log measure minus p log mean brightness, on the recorded grid (margin cut), as an array centred on the answer."""
    b = np.load(f"outputs/baselines/bank/vol_{v:02d}.npz"); c = (slice(2, -2),) * 3
    if k == "lmin2_mean": return np.log(b[k][c] + 1e-12)
    lm = .5 * (np.log(b["lmin2"][c] + 1e-12) - np.log(b["lmin2_mean"][c] + 1e-12)); return np.log(np.maximum(b[k][c], 1e-12)) - P[k] * lm


def stats(v, k):
    a = free(v, k); n = np.array(a.shape) // 2; idx = np.indices(a.shape).reshape(3, -1).T - n; d = np.sqrt((idx ** 2).sum(1)); c = a[tuple(n)]
    return int(c >= a.max() - 1e-12), float((a > c).sum() / (a.size - 1)), float(spearmanr(a.ravel(), -d).statistic)


def sharp_alt(k):
    s = np.load("outputs/probe_jump/spectra.npz"); out = {}
    for v in range(1, 41):
        off = s["off"][s["vol"] == v].astype(int); a = free(v, k); h = (np.array(a.shape) - 1) // 2
        out[v] = {tuple(o): float(a[tuple(o + h)]) for o in off}
    return out


def one(a):
    k, start = a; import probe_jump_finish as F
    if not hasattr(F, "_orig"): F._orig = F.sharp
    F.sharp = lambda sig, k=k: sharp_alt(k); import combined as C; C._C.clear(); return C.Play("fastgym", "m", start).finish()


if __name__ == "__main__":
    import combined_score as CS                                                 # its import re-scores the saved runs with the ORIGINAL score, so import it before any swap
    t0 = time.time(); R = {}
    for k in ["lmin2_mean", *P]:
        t = np.array([stats(v, k) for v in DEV]); R[k] = dict(best=int(t[:, 0].sum()), above=float(t[:, 1].mean()), rho=float(t[:, 2].mean()), rho_sd=float(t[:, 2].std(ddof=1)), p=P.get(k, 0))
    order = sorted(R, key=lambda k: (-R[k]["best"], -R[k]["rho"]))
    print("Brightness-free measures on the 10 design samples (answer = sharpest recorded setting; share of settings scored above the answer; Spearman with minus distance, mean ± SD over samples):")
    for k in order: print(f"  {k:11s} power {R[k]['p']}: answer sharpest on {R[k]['best']:2d}/10, {100*R[k]['above']:5.2f}% above it, rho {R[k]['rho']:.2f} ± {R[k]['rho_sd']:.2f}")
    pick = [k for k in order if k != "lmin2_mean"][:3]; print("picked by the rule:", pick, flush=True)
    import combined as C, probe_jump_finish as F
    out = dict(signal=R, pick=pick, search={})
    for k in ["lmin2_mean", *pick]:
        orig = F.sharp; F.sharp = lambda sig, k=k: sharp_alt(k); C._C.clear(); S = [x for x in C.starts("fastgym", "m", 0) if x[0] in DEV]
        with ProcessPoolExecutor(5) as p: res = list(p.map(one, [(k, x) for x in S], chunksize=8))
        CS.ARMS = [("bayes", "")]; rows = CS.recount([dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(S, res)], "m"); F.sharp = orig
        m = np.array([[100 * np.mean([r["bayes"]["right"] for r in rows if r["sample"] == v]), np.mean([r["bayes"]["images"] for r in rows if r["sample"] == v])] for v in DEV])
        out["search"][k] = m.tolist(); print(f"Bayesian search, design samples, {k:11s}: {m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f} images  [{time.time()-t0:.0f}s]", flush=True)
        json.dump(out, open("outputs/combined/measure_free.json", "w"))
    base = np.array(out["search"]["lmin2_mean"]); rng = np.random.default_rng(0)
    for k in pick:
        d = np.array(out["search"][k]) - base; c = np.percentile(d[rng.integers(10, size=(20000, 10))].mean(1), [2.5, 97.5], axis=0)
        print(f"  {k} minus lmin2_mean: {d[:,0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:,1].mean():+.2f} images; better on {(d[:,0]>0).sum()}, worse on {(d[:,0]<0).sum()}")
