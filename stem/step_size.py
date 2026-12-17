"""How many nm on the STEM is one SEM-benchmark step, judged by how much blur each adds?  No optimum label is needed
beyond "which image is the reference"; here the reference is the centre / the SEM volume's optimum.

    python -I stem/step_size.py [feat_bl.npy]

Round blur q of an image relative to the reference: the noise-subtracted ring power (feat.py radial features) drops
as exp(-q k^2); q is fitted over the rings where both images are at least 2x above the noise.  The beam model says
q = G * (distance)^2 along one knob.  G is measured per SEM step (40 volumes) and per nm (STEM); their ratio gives
nm per step, at the pixel scale the features were computed at.
"""
import sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import env
from feat import R_EDGES

FEAT = sys.argv[1] if len(sys.argv) > 1 else "feat_bl.npy"
KC = np.sqrt(R_EDGES[:-1] * R_EDGES[1:])
KNOBS = ["focus", "stig x", "stig y"]
E = np.eye(3, dtype=int)
t0 = time.time()


def q_of(f, fref):
    """Round blur of image f relative to fref, from the 20 radial features. NaN if fewer than 3 usable rings."""
    a, b = np.exp(f[:20]) - 1, np.exp(fref[:20]) - 1
    ok = (a > 2) & (b > 2) & (KC < 0.25)
    if ok.sum() < 3:
        return np.nan
    k2 = KC[ok] ** 2
    return float(-(k2 * (np.log(a[ok]) - np.log(b[ok]))).sum() / (k2 * k2).sum())


np.set_printoptions(precision=1, suppress=True, linewidth=160)
# ------------------------------------------------------------------------------------------------ STEM
F = np.load(HERE / FEAT)
NM = np.array([-250, -150, -50, 0, 50, 150, 250])
print(f"STEM ({FEAT}): round blur q against distance from the centre, mean of the two sides")
G_stem = np.zeros(3)
for ax in range(3):
    qs = []
    for d in (50, 150, 250):
        v = []
        for sg in (1, -1):
            i = [3, 3, 3]; i[ax] = int(np.where(NM == sg * d)[0][0])
            v.append(q_of(F[tuple(i)], F[3, 3, 3]))
        qs.append(np.nanmean(v))
    qs = np.array(qs)
    G_stem[ax] = np.mean(qs[:2] / np.array([50, 150]) ** 2)
    print(f"   {KNOBS[ax]:7s} q at 50 / 150 / 250 nm: {qs}   q per nm^2 (x1e3): {qs / np.array([50, 150, 250]) ** 2 * 1e3}"
          f"   (flat = blur grows as distance squared)")

# ------------------------------------------------------------------------------------------------ SEM
vols = [f"vol_{i:02d}" for i in range(1, 41)]
Q = np.full((40, 3, 3), np.nan)                       # volume, knob, n steps (1..3)
for vi, v in enumerate(vols):
    t = env.table(v)
    f0 = t.F[t.rows(np.zeros((1, 3), int))[0]]
    for ax in range(3):
        for n in (1, 2, 3):
            vals = []
            for sg in (1, -1):
                r = t.rows((sg * n * E[ax])[None])[0]
                if r >= 0 and t.recorded[r]:
                    vals.append(q_of(t.F[r], f0))
            if vals and not np.all(np.isnan(vals)):
                Q[vi, ax, n - 1] = np.nanmean(vals)
    if (vi + 1) % 10 == 0:
        print(f"SEM tables {vi + 1}/40 read, {time.time() - t0:.0f}s elapsed", flush=True)

print("\nSEM (40 volumes): round blur q at 1 / 2 / 3 steps from the optimum, median over volumes (and middle half)")
for ax in range(3):
    med = np.nanmedian(Q[:, ax], 0); lo = np.nanpercentile(Q[:, ax], 25, 0); hi = np.nanpercentile(Q[:, ax], 75, 0)
    print(f"   {KNOBS[ax]:7s} median {med}   25%: {lo}   75%: {hi}   q per step^2: {med / np.array([1, 4, 9])}   volumes negative at 1 step: {int((Q[:, ax, 0] < 0).sum())}")

print("\nSTEM nm that add the same blur as n SEM steps (per volume, then median and middle half over volumes)")
print("                  n = 1 step            n = 2 steps (the probe distance)     n = 3 steps")
res = {}
for ax in range(3):
    d = np.sqrt(np.maximum(Q[:, ax], 0) / G_stem[ax])                            # (40, 3) nm
    res[ax] = d
    s = "   ".join(f"{np.nanmedian(d[:, n]):5.0f} nm ({np.nanpercentile(d[:, n], 25):.0f} to {np.nanpercentile(d[:, n], 75):.0f})" for n in range(3))
    print(f"   {KNOBS[ax]:7s} {s}")
print("\nnm per SEM step implied by the 2-step blur, by group of volumes (raster 01-13, outward 14-40):")
for ax in range(3):
    d = res[ax][:, 1] / 2
    print(f"   {KNOBS[ax]:7s} all {np.nanmedian(d):.0f} nm   raster {np.nanmedian(d[:13]):.0f}   outward {np.nanmedian(d[13:]):.0f}   "
          f"smallest volume {np.nanmin(d):.0f}, largest {np.nanmax(d):.0f}")
print(f"\ndone in {time.time() - t0:.0f}s")
