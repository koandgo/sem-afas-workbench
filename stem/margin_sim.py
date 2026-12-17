"""Simulated positions outside the 7x7x7 STEM grid, made with SEM-FASTGym's own open-world code (sem_fastgym/oob_synth.py).

    python stem/margin_sim.py <folder with the .ndata1 files> <index.csv>

Same as the SEM simulator: (1) Whittle maximum-likelihood fit of the Gaussian beam model to the whole volume (its
_Whittle, _spectrum, _basis, the same 24-start grid and L-BFGS refinement as fit_grid); (2) an outside position is the
nearest edge image blurred by the extra beam covariance (GridFit.add_cov, _gauss_blur) with the removed white noise put
back (_colored_noise), rounded to 8 bits.
Forced differences: positions are given in true units (1 unit = 50 nm: -5, -3, -1, 0, 1, 3, 5) instead of grid index,
because this grid is unevenly spaced; images are the clean bottom-left 388 px crop, black level removed, scaled to 8 bits;
one step outside = 100 nm (+/-350, +/-450 nm).
Outputs: stem/feat_ext.npy (11,11,11,137): index 0..10 per knob = -450..450 nm, index 2..8 are the real images;
stem/beam_fit.json; and a held-out check (real +/-250 nm images rebuilt from +/-150 nm with a fit that never saw them).
"""
import csv, itertools, json, os, sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(os.environ.get("SEM_FASTGYM_DIR", ROOT.parent / "SEM-FASTGym"))))
import numpy as np
from scipy.optimize import minimize
from sem_fastgym import oob_synth as O
from feat import extract, N, NFEAT

SRC, INDEX = sys.argv[1], sys.argv[2]
NM = [-250, -150, -50, 0, 50, 150, 250]
UNIT = 50.0
EXT = [-450, -350] + NM + [350, 450]
CY, CX = 124, 0
t0 = time.time()


def say(msg):
    print(f"[{time.time() - t0:4.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ 8-bit crops
rows = list(csv.DictReader(open(INDEX)))
raw = {}
for r in rows:
    d = np.load(zipfile.ZipFile(os.path.join(SRC, r["file"])).open("data.npy"), allow_pickle=False)
    raw[(int(float(r["focus_nm"])), int(float(r["stigx_nm"])), int(float(r["stigy_nm"])))] = d
floor = float(np.percentile(np.stack(list(raw.values())), 0.1))
crop = {p: d[CY:CY + N, CX:CX + N].astype(np.float64) - floor for p, d in raw.items()}
top = float(np.stack(list(crop.values())).max())
scale = 255.0 / top                                  # no clipping: the sharpest images have the brightest points
IMG = {p: np.clip(np.rint(c * scale), 0, 255).astype(np.uint8) for p, c in crop.items()}
sat = np.mean([np.mean(i == 255) for i in IMG.values()])
say(f"343 crops as 8-bit: black level {floor:.4f}, scale {scale:.0f}, mean level {np.mean([i.mean() for i in IMG.values()]):.1f}, saturated pixels {sat:.4%}")
shape = (N, N)


# ------------------------------------------------------------------------------------------------ beam fit (fit_grid's steps)
def fit(pts, label):
    ref = O._spectrum(IMG[(0, 0, 0)])
    keep = np.ones(ref.shape, bool); keep[0, 0] = False
    spectra = np.empty((len(pts), int(keep.sum())), np.float32)
    for i, p in enumerate(pts):
        spectra[i] = O._spectrum(IMG[p])[keep]
    model = O._Whittle(spectra, ref[keep], O._basis(shape)[:, keep].astype(np.float32), np.array(pts, float) / UNIT)
    fx, fy = O._freqs(shape)
    fine = (np.hypot(fx, fy) > 0.4)[keep]
    log_n0 = float(np.log(np.median(spectra[:, fine]) / np.log(2)))
    starts, t1 = [], time.time()
    for h in (1, -1):
        for phi in np.radians(np.arange(0, 360, 30)):
            x0 = np.array([2.0, 2.0, phi, log_n0])
            starts.append((model(x0, h)[0], h, x0))
            if len(starts) in (1, 8, 16, 24):
                per = (time.time() - t1) / len(starts)
                say(f"{label}: start grid {len(starts)}/24, {per:.1f}s per evaluation, about {per * (24 - len(starts)):.0f}s of grid left, then up to ~{per * 60:.0f}s to refine")
    _, h, x0 = min(starts, key=lambda s: s[0])
    it = [0]

    def f(x):
        it[0] += 1
        if it[0] % 10 == 0:
            say(f"{label}: refine, likelihood evaluation {it[0]}")
        return model(x, h)

    sol = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    nll0 = model(np.array([0.0, 0.0, 0.0, sol.x[3]]), h)[0]
    theta = sol.x[:3].copy(); theta[2] = np.mod(theta[2], 2 * np.pi)
    g = O.GridFit(theta=theta, h=h, noise=float(np.exp(sol.x[3])), nll=float(sol.fun), nll_no_blur=float(nll0), n_images=len(pts), exclude_outer=False)
    say(f"{label}: done in {it[0]} evaluations. blur per 50 nm: focus {theta[0]:.3f} px, stig {theta[1]:.3f} px; stig axes rotated {np.degrees(theta[2]):.0f} deg, "
        f"stig y sign {h}; noise {g.noise:.0f}; fit {g.nll:.4f} against {g.nll_no_blur:.4f} with no blur")
    return g


def synth(g, p, q, tag):
    """GridSynth._synth: image at p (nm) from the real image at q (nm)."""
    src = IMG[q].astype(np.float64)
    rng = np.random.default_rng(O._seed("stem_mos2", p, q, 0, tag))
    cov = g.add_cov(np.array(p, float) / UNIT, np.array(q, float) / UNIT)
    mu = src.mean()
    out = O._gauss_blur(src - mu, cov) + mu
    out += O._colored_noise(g.noise * (1 - O._transfer2(cov, src.shape)), src.shape, rng)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


allpts = [p for p in IMG if p != (0, 0, 0)]
full = fit(allpts, "full fit (342 images)")
inner = fit([p for p in allpts if max(abs(c) for c in p) < 250], "inner fit (124 images, no +/-250 nm)")
json.dump({k: dict(theta=[float(v) for v in g.theta], h=int(g.h), noise=g.noise, nll=g.nll, nll_no_blur=g.nll_no_blur, n_images=g.n_images)
           for k, g in (("full", full), ("inner", inner))} | {"unit_nm": UNIT, "floor": floor, "scale": scale, "crop": [CY, CX]},
          open(HERE / "beam_fit.json", "w"), indent=1)

# ------------------------------------------------------------------------------------------------ held-out check
say("held-out check: rebuilding the 218 real outer images from one layer in, with the inner fit")
FR = {p: extract(i) for p, i in IMG.items()}
outer = [p for p in IMG if max(abs(c) for c in p) == 250]
real_d, syn_d, cors = [], [], []
for k, p in enumerate(outer):
    q = tuple(int(np.sign(c) * 150) if abs(c) == 250 else c for c in p)
    fs = extract(synth(inner, p, q, "inner"))
    a, b = FR[p][:134] - FR[q][:134], fs[:134] - FR[q][:134]
    real_d.append(a[133]); syn_d.append(b[133])
    a20, b20 = a[:20] - a[:20].mean(), b[:20] - b[:20].mean()
    cors.append(float((a20 * b20).sum() / np.sqrt((a20 ** 2).sum() * (b20 ** 2).sum() + 1e-12)))
real_d, syn_d = np.array(real_d), np.array(syn_d)
c = np.corrcoef if False else None
rd, sd = real_d - real_d.mean(), syn_d - syn_d.mean()
print(f"   sharpness change from the inner image to the outer one: real mean {real_d.mean():+.3f}, simulated mean {syn_d.mean():+.3f}; "
      f"correlation across the 218 {float((rd * sd).sum() / np.sqrt((rd ** 2).sum() * (sd ** 2).sum())):.2f}")
print(f"   simulated is blurrier than its source in {np.mean(syn_d < 0):.0%} of cases (real: {np.mean(real_d < 0):.0%}); "
      f"same sign as the real change in {np.mean(np.sign(syn_d) == np.sign(real_d)):.0%}")
print(f"   shape of the spectrum change (20 rings), simulated against real: median correlation {np.median(cors):.2f}", flush=True)

# ------------------------------------------------------------------------------------------------ the margin
F = np.zeros((11, 11, 11, NFEAT), np.float32)
pts = list(itertools.product(range(11), repeat=3))
n_syn = 0
for k, i in enumerate(pts):
    p = tuple(EXT[j] for j in i)
    if p in IMG:
        F[i] = FR[p]
    else:
        q = tuple(int(np.clip(c, -250, 250)) for c in p)
        F[i] = extract(synth(full, p, q, "full")); n_syn += 1
    if (k + 1) % 121 == 0:
        el = time.time() - t0
        say(f"margin features {k + 1}/1331 ({n_syn} simulated so far)")
np.save(HERE / "feat_ext.npy", F)
np.save(HERE / "feat_u8.npy", F[2:9, 2:9, 2:9])
lv = F[..., 133]
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print("sharpness along each knob through the centre, -450 .. 450 nm (first two and last two are simulated):")
print("   focus  ", lv[:, 5, 5]); print("   stig x ", lv[5, :, 5]); print("   stig y ", lv[5, 5, :])
say("saved feat_ext.npy and feat_u8.npy")
