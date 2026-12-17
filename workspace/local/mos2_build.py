"""Our sharpness score on the MoS2 STEM focus/stigmator series (2026-12-16_MoS2_hackathon_focusstigseries.zip, 343 HAADF images).

    .venv/Scripts/python.exe -I local/mos2_build.py data_mos2/2026-12-16_MoS2_hackathon_focusstigseries  ->  outputs/mos2/scores.npz

Settings come from each file's metadata title ("HAADF F: 0.0nm stigx: 0.0nm stigy: -150.0nm"); the file names have lost
their signs.  The 7 values per knob (-250 ... 250 nm, uneven: 50 nm next to zero, 100 nm elsewhere) become grid indices
0-6, so one step = one grid point and the labelled best (0, 0, 0) nm is the grid centre.  Cross-checked against the other
team's stem/index.csv.

Score, fixed before looking at any result: log lmin2 exactly as baselines/sharpness_bank.py computes it (Gaussian blur
sigma 2 px, 3x3 Sobel, weaker eigenvalue of the mean structure tensor) on the FULL 512 x 512 frame, no crop, no
resizing.  Brightness left in: log lmin2.  Divided out: log(lmin2 / mean^2).  The image metadata (C10, C12 and so on)
is read only for the settings in the title, never given to a search."""
import csv, glob, io, json, os, re, sys, zipfile
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); from baselines.sharpness_bank import _eig
cv2.setNumThreads(1)


def lmin2(f):
    b = cv2.GaussianBlur(f, (0, 0), 2.0)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    return _eig(float((gx * gx).mean()), float((gx * gy).mean()), float((gy * gy).mean()))[0]


src = Path(sys.argv[1]); files = sorted(src.glob("*.ndata1")); assert len(files) == 343, len(files)
pat = re.compile(r"HAADF F: (-?[\d.]+)nm stigx: (-?[\d.]+)nm stigy: (-?[\d.]+)nm$")
rows = []
for p in files:
    z = zipfile.ZipFile(p); m = json.loads(z.read("metadata.json")); a = np.load(io.BytesIO(z.read("data.npy")), allow_pickle=False).astype(np.float32)
    nm = tuple(float(x) for x in pat.match(m["title"]).groups()); assert a.shape == (512, 512), (p.name, a.shape)
    rows.append(dict(file=p.name, nm=nm, when=m.get("datetime_original", {}).get("local_datetime", ""), lmin2=lmin2(a), mean=float(a.mean())))
vals = sorted({r["nm"][0] for r in rows}); assert vals == sorted({r["nm"][1] for r in rows}) == sorted({r["nm"][2] for r in rows}) == [-250, -150, -50, 0, 50, 150, 250], vals
ix = {v: i - 3 for i, v in enumerate(vals)}
off = np.array([[ix[x] for x in r["nm"]] for r in rows]); assert len({tuple(o) for o in off.tolist()}) == 343
theirs = {r["file"]: (float(r["focus_nm"]), float(r["stigx_nm"]), float(r["stigy_nm"])) for r in csv.DictReader(open(ROOT / "local/v4_run/stem/index.csv", encoding="utf-8"))}
agree = sum(theirs.get(r["file"]) == r["nm"] for r in rows); print(f"settings agree with their index.csv on {agree} of 343 files")
L = np.log(np.array([r["lmin2"] for r in rows])); M = np.array([r["mean"] for r in rows])
out = ROOT / "outputs/mos2"; out.mkdir(parents=True, exist_ok=True)
np.savez(out / "scores.npz", off=off, nm=np.array([r["nm"] for r in rows]), raw=L, corrected=L - 2 * np.log(M), mean=M, files=np.array([r["file"] for r in rows]), when=np.array([r["when"] for r in rows]))
c = int(np.flatnonzero((off == 0).all(1))[0])
for k, y in (("raw", L), ("corrected", L - 2 * np.log(M))):
    r = int((y > y[c]).sum()); top = off[int(np.argmax(y))]
    print(f"{k:9s}: the labelled best is sharpest-ranked {r + 1} of 343; the sharpest frame is at {tuple(int(t) for t in top)} steps ({tuple(vals[t + 3] for t in top)} nm)")
print("mean brightness: min %.4f max %.4f (ratio %.2f)" % (M.min(), M.max(), M.max() / M.min()))
