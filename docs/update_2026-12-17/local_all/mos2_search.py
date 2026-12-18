"""Our Bayesian search (the FASTGym best: combined.py, Bayesian only, planned settings) on the MoS2 STEM series.

    .venv/Scripts/python.exe local/mos2_search.py   ->  outputs/mos2/search.json and search.txt   (needs local/mos2_build.py first)

Exactly the FASTGym search, nothing retuned: start image plus focus +-2 grid points, then the image most likely to be sharper
than the best so far among its 26 neighbours, stop when that chance is below 10%; 25 images; a setting off the grid is
refused and costs an image; going back to the sharpest image is charged only if the last recorded image is not it (as in
combined_score.recount).  One step = one grid point (the spacing is uneven in nm: 50 next to zero, 100 elsewhere).
Starts: the 125 non-edge settings (headline, our rule) and all 343 (to compare with the other team's STEM test, which
started its finish from every setting).  Both brightness versions.  One series only, so no spread between samples:
success has a 95% range from resampling starts (optimistic: starts share one specimen), images mean +- SD between starts."""
import itertools, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "local"); import numpy as np
from concurrent.futures import ProcessPoolExecutor
Z = np.load("outputs/mos2/scores.npz"); OFF = [tuple(int(a) for a in o) for o in Z["off"].tolist()]
S = {sig: {o: float(y) for o, y in zip(OFF, Z[sig])} for sig in ("raw", "corrected")}


def init():
    import combined as C
    for sig in S: C._C["fastgym", sig] = dict(S={1: S[sig]}, D=None)


def one(a):
    import combined as C
    sig, st = a; r = C.Play("fastgym", sig, (1, st)).finish()
    t = r["trail"]; rec = [x for x in t if tuple(p + q for p, q in zip(st, x)) in S[sig]]
    b = max(rec, key=lambda x: S[sig][tuple(p + q for p, q in zip(st, x))]); assert (tuple(p + q for p, q in zip(st, b)) == (0, 0, 0)) == r["right"]
    r["images"] = len(t) + (b != rec[-1]); return r


if __name__ == "__main__":
    t0 = time.time(); inner = [o for o in itertools.product(range(-2, 3), repeat=3)]; every = sorted(OFF)
    out, lines = {}, []
    def say(x=""): print(x, flush=True); lines.append(x)
    say(f"Our Bayesian search on the MoS2 STEM series (343 images, 7 x 7 x 7); stop below {os.environ.get('GP_GAP', '0.1')}, step x{os.environ.get('GP_SCALE', '1')}; 25 images")
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor(8, initializer=init) as p:
        for name, st in (("non-edge starts (125)", inner), ("every start (343)", every)):
            for sig, lab in (("raw", "brightness left in"), ("corrected", "brightness divided out")):
                R = list(p.map(one, [(sig, s) for s in st], chunksize=4)); ok = np.array([r["right"] for r in R], float); im = np.array([r["images"] for r in R], float)
                c = np.percentile(ok[rng.integers(len(ok), size=(20000, len(ok)))].mean(1), [2.5, 97.5]); w1 = np.mean([r["far"] <= 1 for r in R])
                out[f"{name}|{sig}"] = dict(starts=[list(s) for s in st], right=ok.tolist(), images=im.tolist(), far=[r["far"] for r in R], trails=[r["trail"] for r in R])
                say(f"  {name:22s} {lab:22s}: {100*ok.mean():5.1f}% right ({100*c[0]:.1f} to {100*c[1]:.1f}) in {im.mean():4.1f} ± {im.std(ddof=1):3.1f} images; "
                    f"within one step {100*w1:5.1f}%; limit reached {100*np.mean(im >= 25):.1f}%  [{time.time()-t0:.0f}s]")
                miss = [tuple(np.add(s, max((x for x in r["trail"] if tuple(np.add(s, x)) in S[sig]), key=lambda x: S[sig][tuple(np.add(s, x))]))) for s, r in zip(st, R) if not r["right"]]
                if miss:
                    from collections import Counter
                    say("      misses stop at (steps from best): " + ", ".join(f"{tuple(int(a) for a in k)} x{n}" for k, n in Counter(miss).most_common(4)))
    TAG = os.environ.get("MOS2_TAG", ""); json.dump(out, open(f"outputs/mos2/search{TAG}.json", "w"))
    say("\nFor reference, the other team's STEM test (stem/README.md): their finish alone from every setting, no probes, no jump, six")
    say("SEM-trained models, bottom-left 388-pixel crop chosen after a first attempt: 72-88% exact, 95-97% within one step, 15.0-15.8 images.")
    open(f"outputs/mos2/search{TAG}.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
