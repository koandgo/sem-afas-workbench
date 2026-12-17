"""Where is the optimum of the MoS2 STEM series, judged from the images alone (no use of the (0,0,0) label)?

    python -I stem/optimum_fit.py <folder with the .ndata1 files> <index.csv>

Per image: the noise-subtracted log power spectrum at low spatial frequency, minus the average of that over all 343
images (this cancels the specimen), is fitted with  c0 - q*|k|^2 - e1*(kx^2-ky^2) - e2*(2*kx*ky).
  q   = round blur (larger = blurrier);  (e1, e2) = elongated blur.
Beam model (README): round blur ~ z^2 + a^2 + b^2, elongated blur ~ z * (a, b), with z, a, b measured from the optimum.
  Fit A: q as a full quadratic in (focus, stig x, stig y) -> its minimum is the optimum.
  Fit B: (e1, e2) as bilinear in focus x stig -> the point where elongation vanishes for every setting of the others.
Uncertainty: the same fits on the four corner 388-pixel crops and the centre crop (different specimen patches).
"""
import csv, os, sys, time, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC, INDEX = sys.argv[1], sys.argv[2]
V = np.array([-250, -150, -50, 0, 50, 150, 250.0])
IX = {v: i for i, v in enumerate(V)}
N = 388
KLO, KHI = 0.008, 0.05
CROPS = {"centre": (62, 62), "top-left": (0, 0), "top-right": (0, 124), "bottom-left": (124, 0), "bottom-right": (124, 124)}
t0 = time.time()

f1 = np.fft.fftfreq(N)
KY, KX = np.meshgrid(f1, f1, indexing="ij")
KR = np.hypot(KX, KY)
SEL = (KR > KLO) & (KR < KHI)
CORNER = (np.abs(KX) > 0.42) & (np.abs(KY) > 0.42)
WIN = np.outer(np.hanning(N), np.hanning(N))
A = np.stack([np.ones(SEL.sum()), -(KR[SEL] ** 2), -(KX[SEL] ** 2 - KY[SEL] ** 2), -(2 * KX[SEL] * KY[SEL])], 1)
PINV = np.linalg.pinv(A)

OUT = HERE / "blur_fit.npz"
if OUT.exists():
    z = np.load(OUT); Q, E1, E2 = z["Q"], z["E1"], z["E2"]
    print("[1/2] per-image blur fits loaded", flush=True)
else:
    rows = list(csv.DictReader(open(INDEX)))
    L = np.zeros((len(CROPS), 7, 7, 7, int(SEL.sum())), np.float32)
    for k, r in enumerate(rows):
        d = np.load(zipfile.ZipFile(os.path.join(SRC, r["file"])).open("data.npy"), allow_pickle=False).astype(np.float64)
        i = (IX[float(r["focus_nm"])], IX[float(r["stigx_nm"])], IX[float(r["stigy_nm"])])
        for c, (y, x) in enumerate(CROPS.values()):
            a = d[y:y + N, x:x + N]
            P = np.abs(np.fft.fft2((a - a.mean()) * WIN)) ** 2
            n = P[CORNER].mean()
            L[(c,) + i] = np.log(np.maximum(P[SEL] - n, 0.05 * n))
        if (k + 1) % 49 == 0:
            el = time.time() - t0
            print(f"[1/2] spectra {k + 1}/343, {el:.0f}s elapsed, about {el / (k + 1) * (343 - k - 1):.0f}s left", flush=True)
    L -= L.mean(axis=(1, 2, 3), keepdims=True)                       # cancel the specimen, crop by crop
    C = L @ PINV.T                                                   # (crop, 7, 7, 7, 4)
    Q, E1, E2 = C[..., 1], C[..., 2], C[..., 3]
    np.savez(OUT, Q=Q, E1=E1, E2=E2)

F, SX, SY = [g.ravel() for g in np.meshgrid(V, V, V, indexing="ij")]
np.set_printoptions(precision=1, suppress=True, linewidth=150)


def fit_a(q, keep):
    X = np.stack([np.ones(len(F)), F, SX, SY, F * F, SX * SX, SY * SY, F * SX, F * SY, SX * SY], 1)[keep]
    b = np.linalg.lstsq(X, q.ravel()[keep], rcond=None)[0]
    H = np.array([[2 * b[4], b[7], b[8]], [b[7], 2 * b[5], b[9]], [b[8], b[9], 2 * b[6]]])
    r2 = 1 - ((X @ b - q.ravel()[keep]) ** 2).sum() / ((q.ravel()[keep] - q.ravel()[keep].mean()) ** 2).sum()
    return -np.linalg.solve(H, b[1:4]), np.diag(H) / 2, r2


def fit_b(e1, e2, keep):
    X = np.stack([np.ones(len(F)), F, SX, SY, F * SX, F * SY, F * F, SX * SX, SY * SY, SX * SY], 1)[keep]
    b1 = np.linalg.lstsq(X, e1.ravel()[keep], rcond=None)[0]
    b2 = np.linalg.lstsq(X, e2.ravel()[keep], rcond=None)[0]
    M = np.array([[b1[4], b1[5]], [b2[4], b2[5]]])                   # elongation = M @ (z*a, z*b)
    # e = M @ ((F - z0) * (S - s0)):  coefficient of S is -z0 * M, coefficient of F is -M @ s0
    z0 = -(b1[2] * b1[4] + b1[3] * b1[5] + b2[2] * b2[4] + b2[3] * b2[5]) / (M ** 2).sum()
    s0 = -np.linalg.solve(M, np.array([b1[1], b2[1]]))
    r2 = [1 - ((X @ b - e.ravel()[keep]) ** 2).sum() / ((e.ravel()[keep] - e.ravel()[keep].mean()) ** 2).sum() for b, e in ((b1, e1), (b2, e2))]
    return np.array([z0, s0[0], s0[1]]), M, r2


print("\n[2/2] optimum estimated from the images alone, in nm (focus, stig x, stig y). The label says (0, 0, 0).")
for label, keep in (("all 343 images", np.ones(len(F), bool)), ("inner 125 images (every knob within 150 nm)", (np.abs(F) <= 150) & (np.abs(SX) <= 150) & (np.abs(SY) <= 150))):
    print(f"\n-- {label}")
    ra, rb = [], []
    for c, name in enumerate(CROPS):
        oa, curv, r2a = fit_a(Q[c], keep)
        ob, M, r2b = fit_b(E1[c], E2[c], keep)
        ra.append(oa); rb.append(ob)
        print(f"   {name:13s} round-blur minimum {oa}  (fit explains {r2a:.0%}; curvature per knob {curv * 1e4})   "
              f"elongation zero {ob}  (fit explains {r2b[0]:.0%}, {r2b[1]:.0%})")
    ra, rb = np.array(ra), np.array(rb)
    print(f"   ROUND BLUR: mean {ra.mean(0)}, spread across crops {ra.std(0)}")
    print(f"   ELONGATION: mean {rb.mean(0)}, spread across crops {rb.std(0)}")

c = 0
print("\nRound blur q along each knob through the labelled centre (centre crop; lowest = sharpest):")
print("   nm:      ", V)
print("   focus:   ", Q[c][:, 3, 3] * 1e-2)
print("   stig x:  ", Q[c][3, :, 3] * 1e-2)
print("   stig y:  ", Q[c][3, 3, :] * 1e-2)
i = np.unravel_index(Q[c].argmin(), Q[c].shape)
print(f"   sharpest single image by round blur: ({V[i[0]]:.0f}, {V[i[1]]:.0f}, {V[i[2]]:.0f}) nm")
order = np.argsort(Q[c].ravel())[:6]
print("   six sharpest:", [(int(F[j]), int(SX[j]), int(SY[j])) for j in order])
print(f"\ndone in {time.time() - t0:.0f}s")
