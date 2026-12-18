"""FASTGym stop threshold and Bayesian step size, chosen on the 10 design samples only, then scored once on the 30 test samples.
Bayesian search only (combined.py's control arm).  Images recounted the earlier way (combined_score.recount).
Selection rule, fixed before any result is seen: per brightness version, the setting with the highest design-sample success;
if it is within 1 point of the planned setting (stop 10%, step 1), keep the planned one.  The chosen and planned settings are then
both scored on the 30 test samples, once."""
import json, os, sys, time
sys.path.insert(0, "local"); import numpy as np
from concurrent.futures import ProcessPoolExecutor
DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}; GRID = [(g, s) for g in (.05, .1, .2) for s in (.5, 1, 2)]


def one(a):
    import combined as C; kind, sig, start = a; return C.Play(kind, sig, start).finish()


def run(sig, gap, gps, keep):
    os.environ["GP_GAP"], os.environ["GP_SCALE"] = str(gap), str(gps)          # read by combined.py when each new worker imports it
    import combined as C; S = [x for x in C.starts("fastgym", sig, 0) if keep(x[0])]
    with ProcessPoolExecutor(5) as p: R = list(p.map(one, [("fastgym", sig, x) for x in S], chunksize=8))
    import combined_score as CS; CS.ARMS = [("bayes", "")]; rows = CS.recount([dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(S, R)], sig)
    ks = sorted({r["sample"] for r in rows}); return np.array([[100 * np.mean([r["bayes"]["right"] for r in rows if r["sample"] == k]), np.mean([r["bayes"]["images"] for r in rows if r["sample"] == k])] for k in ks])


f = lambda m: f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f} images"
if __name__ == "__main__":
    out = {}; t0 = time.time()
    for sig in ("raw", "corrected"):
        D = {}
        for g, s in GRID:
            D[(g, s)] = run(sig, g, s, lambda v: v in DEV); print(f"{sig:9s} design, stop below {g:.0%}, step x{s}: {f(D[(g, s)])}  [{time.time()-t0:.0f}s]", flush=True)
        best = max(GRID, key=lambda k: D[k][:, 0].mean()); pick = best if D[best][:, 0].mean() > D[(.1, 1)][:, 0].mean() + 1 else (.1, 1)
        print(f"{sig}: best on design {best}, chosen {pick}", flush=True)
        T = {k: run(sig, *k, lambda v: v not in DEV) for k in {pick, (.1, 1)}}
        for k, m in T.items(): print(f"{sig:9s} 30 TEST samples, stop below {k[0]:.0%}, step x{k[1]}: {f(m)}", flush=True)
        if pick != (.1, 1):
            d = T[pick] - T[(.1, 1)]; rng = np.random.default_rng(0); c = np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
            print(f"  chosen minus planned on test: {d[:,0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:,1].mean():+.2f} images ({c[0][1]:+.2f} to {c[1][1]:+.2f})", flush=True)
        out[sig] = dict(design={f"{g},{s}": D[(g, s)].tolist() for g, s in GRID}, pick=list(pick), test={f"{k[0]},{k[1]}": m.tolist() for k, m in T.items()})
        json.dump(out, open("outputs/combined/fastgym_robust.json", "w"))
