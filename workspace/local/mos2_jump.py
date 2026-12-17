"""Our combined search (Bayesian search, with and without the blur-formula jump) on the MoS2 STEM series, unchanged from FASTGym.

    .venv/Scripts/python.exe local/mos2_jump.py planned       # stop below 10%, unit step (the FASTGym plan)
    .venv/Scripts/python.exe local/mos2_jump.py calibrated    # stop below 5%, half step (the DeepFocus training-field calibration)
    -> outputs/mos2/combined_<setting>.json and .txt          (needs local/mos2_build.py first)

Arms as in combined.py: Bayesian only; 6 Bayesian images then a jump to the middle (median) of the formula's cloud of best
settings, or to its most likely grid setting; the same 6 images with no jump (control).  Then the Bayesian finish.
The sharpness score is outputs/mos2/scores.npz (log lmin2, full frame).  The formula reads the power spectrum features of
the other team's feat.py (the same features the FASTGym jump reads), computed on the CENTRE 388-pixel crop of each frame
(fixed before any result; 1 nm pixels kept).  One step = one grid point.  Nothing is learned; no metadata is used."""
import itertools, json, math, os, sys, time, io, zipfile
SET = (sys.argv[1:] or ["planned"])[0]
if SET == "calibrated": os.environ["GP_GAP"], os.environ["GP_SCALE"] = "0.05", "0.5"
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, "local"); import numpy as np
from concurrent.futures import ProcessPoolExecutor
OUT = "outputs/mos2"; SRC = "data_mos2/2026-12-16_MoS2_hackathon_focusstigseries"
Z = np.load(f"{OUT}/scores.npz"); OFF = [tuple(int(a) for a in o) for o in Z["off"].tolist()]
S = {sig: {o: float(y) for o, y in zip(OFF, Z[sig])} for sig in ("raw", "corrected")}


def spectra():
    f = f"{OUT}/spectra.npz"
    if not os.path.exists(f):
        sys.path.insert(0, "local/v4_run"); import feat
        F = []
        for name in Z["files"]:
            z = zipfile.ZipFile(f"{SRC}/{name}"); a = np.load(io.BytesIO(z.read("data.npy")), allow_pickle=False).astype(np.float32)
            F.append(feat.extract(a[62:450, 62:450]))
        F = np.array(F, np.float64)
        np.savez(f, polar=F[:, 20:116], lognoise=F[:, 135] + F[:, 136] - math.log(388 ** 2), logmean=np.log(F[:, 134]))
    z = np.load(f); return ({o: i for i, o in enumerate(OFF)}, z["polar"].astype(np.float32), z["lognoise"].astype(np.float32), z["logmean"].astype(np.float32))


def init():
    import combined as C; D = spectra()
    for sig in S: C._C["fastgym", sig] = dict(S={1: S[sig]}, D={1: D})


def recount(sig, st, r):
    t = r["trail"]; rec = [x for x in t if tuple(p + q for p, q in zip(st, x)) in S[sig]]
    b = max(rec, key=lambda x: S[sig][tuple(p + q for p, q in zip(st, x))]); assert (tuple(p + q for p, q in zip(st, b)) == (0, 0, 0)) == r["right"]
    r["images"] = len(t) + (b != rec[-1]); return r


if __name__ == "__main__":
    spectra(); init(); import combined as C
    t0 = time.time(); res, lines = {}, []
    def say(x=""): print(x, flush=True); lines.append(x)
    say(f"Combined search on the MoS2 STEM series, {SET} settings (stop below {C.GAP:g}, step {C.GPS:g}); 25 images; formula on {'GPU' if __import__('torch').cuda.is_available() else 'CPU'}")
    inner = list(itertools.product(range(-2, 3), repeat=3)); every = sorted(OFF); rng = np.random.default_rng(0)
    ARMS = [("bayes", "Bayesian only"), ("jump", "jump to the middle of the cloud"), ("jump_top", "jump to the most likely setting"), ("bayes6", "control: same 6 images, no jump")]
    with ProcessPoolExecutor(8, initializer=init) as pool:
        for sig, lab in (("raw", "brightness left in"), ("corrected", "brightness divided out")):
            St = [(1, s) for s in every]
            A = list(pool.map(C.phase_a, [("fastgym", sig, x) for x in St], chunksize=4))
            G = np.concatenate([C.formula([p for _, p in A[i:i + C.BATCH]], sig, 1 + i) for i in range(0, len(A), C.BATCH)])
            B = list(pool.map(C.phase_b, [(p, g) for (_, p), g in zip(A, G)], chunksize=4))
            rows = [dict(start=list(x[1]), bayes=recount(sig, x[1], one), bayes6=recount(sig, x[1], six), jump=recount(sig, x[1], j[0]), jump_top=recount(sig, x[1], j[1])) for x, (one, _), (six, j) in zip(St, A, B)]
            res[sig] = rows; say(f"\n{lab}  [{time.time()-t0:.0f}s]")
            for name, keep in (("non-edge starts (125)", set(inner)), ("every start (343)", set(every))):
                R = [r for r in rows if tuple(r["start"]) in keep]; say(f"  {name}:")
                base = np.array([r["bayes"]["right"] for r in R], float)
                for a, al in ARMS:
                    ok = np.array([r[a]["right"] for r in R], float); im = np.array([r[a]["images"] for r in R], float)
                    c = np.percentile(ok[rng.integers(len(ok), size=(20000, len(ok)))].mean(1), [2.5, 97.5]); w1 = np.mean([r[a]["far"] <= 1 for r in R])
                    extra = ""
                    if a.startswith("jump"):
                        d = ok - base; cd = np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5])
                        extra = f"; minus Bayesian only {100*d.mean():+.1f} ({100*cd[0]:+.1f} to {100*cd[1]:+.1f}); landed on the best {100*np.mean([r[a]['jump_hit'] for r in R]):.1f}%"
                    say(f"    {al:34s} {100*ok.mean():5.1f}% ({100*c[0]:.1f} to {100*c[1]:.1f}) in {im.mean():4.1f} ± {im.std(ddof=1):3.1f} images; within one step {100*w1:5.1f}%{extra}")
    json.dump(res, open(f"{OUT}/combined_{SET}.json", "w"))
    say("\nRanges are from resampling starts within this one series (optimistic: every start shares one specimen).")
    open(f"{OUT}/combined_{SET}.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
