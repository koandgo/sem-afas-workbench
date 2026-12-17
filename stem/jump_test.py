"""Zero-shot jump test on the MoS2 STEM focus/stig series (7x7x7, values -250..250 nm on focus, stig x, stig y).

    python -I stem/jump_test.py <folder with the .ndata1 files> <index.csv>

Uses the cached v3_clean stage-1 jump models (shared by v4_reorder), trained on SEM volumes only. Nothing is fitted here.

Starts: every position whose +/-100 nm probes exist on all three knobs, i.e. each knob at -150, -50, 50 or 150 nm
(64 starts). That makes the probe cross physically symmetric, taking one model "step" as 50 nm, so the true offset
of a start from the optimum is -3, -1, 1 or 3 steps per knob.
"""
import csv, os, sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import joblib
from feat import extract, N, NFEAT

SRC, INDEX = sys.argv[1], sys.argv[2]
V = [-250, -150, -50, 0, 50, 150, 250]
IX = {v: i for i, v in enumerate(V)}
DIFF = np.r_[0:134]
STEP = 50                                            # nm taken as one model step
E = np.eye(3, dtype=int)
CROSS = [2 * E[0], -2 * E[0], 2 * E[1], -2 * E[1], 2 * E[2], -2 * E[2]]
KNOBS = ["focus", "stig x", "stig y"]
t0 = time.time()


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


# ---------------------------------------------------------------------------------------------- 1) features
FEAT = HERE / (sys.argv[3] if len(sys.argv) > 3 else "feat_crop388.npy")
if FEAT.exists():
    F = np.load(FEAT)
    print(f"[1/3] features loaded from {FEAT.name}", flush=True)
else:
    rows = list(csv.DictReader(open(INDEX)))
    F = np.zeros((7, 7, 7, NFEAT), np.float32)
    c = (512 - N) // 2
    for k, r in enumerate(rows):
        d = np.load(zipfile.ZipFile(os.path.join(SRC, r["file"])).open("data.npy"), allow_pickle=False)
        img = d[c:c + N, c:c + N].astype(np.float32) * 255.0          # centre crop to the SEM frame size, 8-bit scale
        F[IX[float(r["focus_nm"])], IX[float(r["stigx_nm"])], IX[float(r["stigy_nm"])]] = extract(img)
        if (k + 1) % 49 == 0:
            el = time.time() - t0
            print(f"[1/3] features {k + 1}/343, {el:.0f}s elapsed, about {el / (k + 1) * (343 - k - 1):.0f}s left", flush=True)
    np.save(FEAT, F)


def feat_at(nm):
    return F[IX[nm[0]], IX[nm[1]], IX[nm[2]]]


# ---------------------------------------------------------------------------------------------- 2) jump
starts = np.array([[a, b, c] for a in (-150, -50, 50, 150) for b in (-150, -50, 50, 150) for c in (-150, -50, 50, 150)])
X = np.stack([np.hstack([feat_at(tuple(s + STEP * p))[DIFF] - feat_at(tuple(s))[DIFF] for p in CROSS]) for s in starts]).astype(np.float32)
true = starts / STEP                                  # start's offset from the optimum, in model steps

caches = sorted((HERE.parent / "v3_clean" / "cache").glob("models_*.joblib"))
U = []
for i, f in enumerate(caches):
    m = joblib.load(f)
    U.append(np.stack([j.predict(X) for j in m["jump"]], 1))
    print(f"[2/3] jump predicted with model {i + 1}/{len(caches)} ({len(m['train_vols'])} SEM training volumes), "
          f"{time.time() - t0:.0f}s elapsed", flush=True)
U = np.array(U)                                       # (models, 64, 3) predicted offset of the start from the optimum
u = U.mean(0)

# ---------------------------------------------------------------------------------------------- 3) report
np.set_printoptions(precision=2, suppress=True, linewidth=160)
print(f"\n[3/3] results over {len(starts)} starts, mean of {len(caches)} models (each model alone is listed further down)")
print("\nA) Does the predicted offset follow the true offset?  rows = predicted knob, columns = true knob (correlation)")
print("              true focus   true stig x   true stig y")
for a in range(3):
    print(f"   pred {KNOBS[a]:7s}" + "".join(f"{corr(u[:, a], true[:, b]):12.2f}" for b in range(3)))
print("\nB) Per knob: sign right, and predicted steps at each true offset (true offset -3, -1, +1, +3 steps)")
for a in range(3):
    sign = float((np.sign(u[:, a]) == np.sign(true[:, a])).mean())
    means = [float(u[true[:, a] == v, a].mean()) for v in (-3, -1, 1, 3)]
    slope = float((u[:, a] * true[:, a]).sum() / (true[:, a] ** 2).sum())
    print(f"   {KNOBS[a]:7s} sign right {sign:5.0%}   mean prediction {np.array(means)}   slope {slope:.2f} (1.00 = one model step is {STEP} nm)")
print("\nC) Where the jump lands (start minus rounded prediction, 50 nm per step), distance from the optimum in nm")
land = starts - STEP * np.rint(u)
before = np.abs(starts).max(1)
after = np.abs(land).max(1)
print(f"   largest knob error before the jump: mean {before.mean():.0f} nm;  after: mean {after.mean():.0f} nm")
print(f"   lands exactly on the optimum: {float((after == 0).mean()):.0%};  within 50 nm on every knob: {float((after <= 50).mean()):.0%};"
      f"  within 100 nm: {float((after <= 100).mean()):.0%};  ends further away than it started: {float((after > before).mean()):.0%}")
for a in range(3):
    print(f"   {KNOBS[a]:7s} mean |error| before {np.abs(starts[:, a]).mean():.0f} nm, after {np.abs(land[:, a]).mean():.0f} nm")
print("\nD) Each model alone: correlation of predicted with true offset (focus, stig x, stig y), and share landing within 50 nm")
for i in range(len(U)):
    l = starts - STEP * np.rint(U[i])
    print(f"   model {i + 1}: {np.array([corr(U[i][:, a], true[:, a]) for a in range(3)])}   within 50 nm: {float((np.abs(l).max(1) <= 50).mean()):.0%}")
print(f"\ndone in {time.time() - t0:.0f}s")
