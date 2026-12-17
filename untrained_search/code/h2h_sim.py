"""Comparison run: our calibrated Bayesian search WITH the benchmark's simulated off-grid frames.

Same search and settings as h2h_ours.py (stop below 5%, half step, untrained, same 1,794 non-edge starts, 25 images),
but a request up to 2 steps past the recorded grid is answered with the benchmark's simulated frame (the 2-step margin in
the sharpness bank, built by sem_fastgym/oob_synth.py) instead of being refused.  Past the margin it is still refused,
as in the official simulator.  This is the condition v4 "as published" ran under; it is NOT a fair-rules result: the
simulated frames are blurred with a beam model centred on the expert's setting, so they point toward the answer.
    .venv/Scripts/python.exe local/h2h_sim.py   -> outputs/h2h/ours_fastgym_{raw,corrected}_sim.json"""
import json, os, sys, time
os.environ["GP_GAP"], os.environ["GP_SCALE"] = "0.05", "0.5"
sys.path.insert(0, "local")
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def sharp_sim(sig):
    """log lmin2 (raw) or lmin2_mean (corrected) on the recorded grid AND its 2-step simulated margin, keyed by steps from
    the expert's setting; plus the set of recorded settings, to count how often a simulated frame was used."""
    S, R = {}, {}; s = np.load("outputs/probe_jump/spectra.npz")
    for v in range(1, 41):
        off = s["off"][s["vol"] == v].astype(int); h = off.max(0)
        a = np.log(np.load(f"outputs/baselines/bank/vol_{v:02d}.npz")["lmin2" if sig == "raw" else "lmin2_mean"] + 1e-12)
        S[v] = {tuple(int(c) for c in np.subtract(i, h + 2)): float(a[i]) for i in np.ndindex(*a.shape)}
        R[v] = {tuple(o) for o in off.tolist()}
        assert all(t in S[v] for t in R[v]) and len(S[v]) == int(np.prod(h * 2 + 1 + 4)), v
    return S, R


def patch():
    import combined as C
    real = C.env

    def env(kind, sig):
        if kind == "fastgym" and (kind, sig) not in C._C:
            e = real(kind, sig); e["S"], e["R"] = sharp_sim(sig)
        return real(kind, sig)
    C.env = env
    return C


def one(a):
    C = patch(); kind, sig, start = a; p = C.Play(kind, sig, start); r = p.finish()
    R = C.env(kind, sig)["R"][start[0]]; at = [tuple(int(x + y) for x, y in zip(start[1], t)) for t in r["trail"]]
    r["simulated"] = sum(1 for q in at if q not in R and q not in p.bad and tuple(int(c) for c in np.subtract(q, start[1])) in p.seen)
    r["refused"] = len(p.bad)
    b = p.best(); r["chose_simulated"] = tuple(int(x + y) for x, y in zip(start[1], b)) not in R
    return r


def recount(rows, sig):
    """combined_score.recount's rule over every image actually served (recorded or simulated): going back is charged only
    if the last served image isn't the sharpest.  Checks it agrees with the saved right/wrong."""
    S, _ = sharp_sim(sig); n = 0
    for r in rows:
        v, st, b0 = r["sample"], r["start"], r["bayes"]; t = b0["trail"]
        rec = [x for x in t if tuple(p + q for p, q in zip(st, x)) in S[v]]; key = lambda x: S[v][tuple(p + q for p, q in zip(st, x))]
        b = max(rec, key=key); assert (tuple(p + q for p, q in zip(st, b)) == (0, 0, 0)) == b0["right"]
        new = len(t) + (b != rec[-1]); n += new != b0["images"]; b0["images"] = new
    print(f"  recounted: {n} of {len(rows)} searches change by one image")
    return rows


if __name__ == "__main__":
    C = patch(); t0 = time.time()
    for sig in ("raw", "corrected"):
        S = C.starts("fastgym", sig, 0)
        with ProcessPoolExecutor(3) as p: R = list(p.map(one, [("fastgym", sig, x) for x in S], chunksize=8))
        rows = recount([dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(S, R)], sig)
        for row, r in zip(rows, R):
            for k in ("simulated", "refused", "chose_simulated"): row["bayes"][k] = r[k]
        json.dump(rows, open(f"outputs/h2h/ours_fastgym_{sig}_sim.json", "w"))
        print(sig, len(rows), f"{100*sum(r['bayes']['right'] for r in rows)/len(rows):.1f}% (pooled) "
              f"simulated/run {np.mean([r['bayes']['simulated'] for r in rows]):.2f} [{time.time()-t0:.0f}s]", flush=True)
