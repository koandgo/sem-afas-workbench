"""The collaborator's sharpness score (normalised variance, feature 133 of their feat.py) inside our Bayesian search, FASTGym design samples only.

    .venv/Scripts/python.exe local/nv_search.py   ->  outputs/combined/nv_search.json and .txt

Score per recorded image, read from their feature tables (local/v4_run/tables, computed by their feat.py on a 388-pixel crop):
  brightness divided out: log(variance / mean^2)                = F[:, 133]
  brightness left in:     log(variance) = F[:, 133] + 2 log mean = F[:, 133] + 2 log(255 F[:, 134])
Our current scores beside them on the same starts: log lmin2_mean (divided out) and log lmin2 (left in).
Search: combined.py, Bayesian only, planned settings (stop below 10%, unit step), non-edge starts, recorded images only,
25 images; images recounted as combined_score.recount does.  Nothing learned: their score is a formula, no model.

Rule fixed before any search result: their score is a candidate for the 30 test samples only if, with brightness divided
out, it beats lmin2_mean on the design samples by more than 1 point of mean success.  Scoring the test samples is then the
user's call."""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "local"); import numpy as np
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
DEV = [2, 6, 10, 15, 19, 22, 26, 30, 34, 38]
ARMS = [("lmin2", "raw", "ours, brightness left in"), ("var", "raw", "theirs, brightness left in"),
        ("lmin2_mean", "corrected", "ours, brightness divided out"), ("nv", "corrected", "theirs, brightness divided out")]


def nv_table(k):
    """{sample: {offset from best: score}} on our recorded positions."""
    s = np.load("outputs/probe_jump/spectra.npz"); out = {}
    for v in range(1, 41):
        z = np.load(f"local/v4_run/tables/vol_{v:02d}.npz"); row = {tuple(o): i for i, o in enumerate(z["off"].astype(int).tolist())}
        rec = (np.abs(z["off"]) <= z["half"]).all(1); F = z["F"].astype(np.float64)
        y = F[:, 133] + (2 * np.log(255 * F[:, 134]) if k == "var" else 0)
        off = s["off"][s["vol"] == v].astype(int); assert all(rec[row[tuple(o)]] for o in off.tolist()), v
        out[v] = {tuple(o): float(y[row[tuple(o)]]) for o in off.tolist()}
    return out


def table(k, sig):
    import probe_jump_finish as F
    if not hasattr(F, "_orig"): F._orig = F.sharp
    return F._orig(sig) if k in ("lmin2", "lmin2_mean") else nv_table(k)


def stats(S, v):
    a = S[v]; c = a[(0, 0, 0)]; o = np.array(list(a)); y = np.array(list(a.values())); d = np.sqrt((o ** 2).sum(1))
    return int(c >= y.max() - 1e-12), float((y > c).sum() / (len(y) - 1)), float(spearmanr(y, -d).statistic)


def one(a):
    k, sig, start = a; import probe_jump_finish as F, combined as C
    if getattr(F, "_now", None) != k:
        T = table(k, sig); F.sharp = lambda s, T=T: T; F._now = k; C._C.clear()
    return C.Play("fastgym", sig, start).finish()


if __name__ == "__main__":
    import combined_score as CS                                                 # import before any swap (its import re-scores saved runs)
    import combined as C, probe_jump_finish as F
    t0 = time.time(); out = dict(signal={}, search={}); lines = []
    def say(x=""): print(x, flush=True); lines.append(x)
    say("Their sharpness score inside our Bayesian search, 10 design samples, non-edge starts, 25 images")
    say("\nDoes each score rate the answer sharpest? (answer sharpest on n/10; share of settings above it; Spearman with minus distance, mean ± SD)")
    for k, sig, lab in ARMS:
        S = table(k, sig); t = np.array([stats(S, v) for v in DEV])
        out["signal"][k] = dict(best=int(t[:, 0].sum()), above=float(t[:, 1].mean()), rho=float(t[:, 2].mean()), rho_sd=float(t[:, 2].std(ddof=1)), per_sample=t.tolist())
        say(f"  {lab:32s} {k:10s}: sharpest on {int(t[:,0].sum()):2d}/10, {100*t[:,1].mean():5.2f}% above, rho {t[:,2].mean():.2f} ± {t[:,2].std(ddof=1):.2f}")
    say("\nBayesian search (mean ± SD between samples)")
    for k, sig, lab in ARMS:
        St = [x for x in C.starts("fastgym", sig, 0) if x[0] in DEV]
        with ProcessPoolExecutor(8) as p: res = list(p.map(one, [(k, sig, x) for x in St], chunksize=8))
        T = table(k, sig); F.sharp = lambda s, T=T: T; CS.ARMS = [("bayes", "")]
        rows = CS.recount([dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(St, res)], sig); F.sharp = F._orig
        m = np.array([[100 * np.mean([r["bayes"]["right"] for r in rows if r["sample"] == v]), np.mean([r["bayes"]["images"] for r in rows if r["sample"] == v])] for v in DEV])
        out["search"][k] = m.tolist(); json.dump(out, open("outputs/combined/nv_search.json", "w"))
        say(f"  {lab:32s} {k:10s}: {m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f} images  [{len(St)} starts, {time.time()-t0:.0f}s]")
    say("\nTheirs minus ours, paired over the 10 design samples (95% bootstrap range)"); rng = np.random.default_rng(0)
    for a, b, lab in (("var", "lmin2", "brightness left in"), ("nv", "lmin2_mean", "brightness divided out")):
        d = np.array(out["search"][a]) - np.array(out["search"][b]); c = np.percentile(d[rng.integers(10, size=(20000, 10))].mean(1), [2.5, 97.5], axis=0)
        say(f"  {lab:22s}: {d[:,0].mean():+5.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:,1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f}); better on {(d[:,0]>0).sum()}, worse on {(d[:,0]<0).sum()}")
    d = np.array(out["search"]["nv"])[:, 0] - np.array(out["search"]["lmin2_mean"])[:, 0]
    say(f"\nRule (fixed beforehand): candidate for the test samples if the divided-out gain is above 1 point: {'YES' if d.mean() > 1 else 'NO'} ({d.mean():+.1f})")
    say("\nPer design sample, success % (ours left in / theirs left in / ours divided out / theirs divided out):")
    for i, v in enumerate(DEV): say(f"  vol_{v:02d}: " + " / ".join(f"{out['search'][k][i][0]:5.1f}" for k, _, _ in ARMS))
    open("outputs/combined/nv_search.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
