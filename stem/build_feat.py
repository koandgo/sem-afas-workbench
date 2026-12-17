"""feat.py features for the 343 STEM images under a chosen preprocessing, saved as stem/feat_<name>.npy (7,7,7,137).

    python -I stem/build_feat.py <folder> <index.csv> <name> [--floor F] [--zoom Z]

--floor F   subtract F (detector black level, image units) before anything else.  'auto' = lowest 0.1% of all pixels.
--crop Y,X  top-left corner of the 388 px crop (default: central).
--zoom Z    resample by Z before cropping (Z < 1 shrinks: more nm per pixel).  The crop is always the central 388 px.
Also prints where sharpness (feature 133, log normalised variance) peaks, since the finish relies on it.
"""
import csv, itertools, os, sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from scipy import ndimage
from feat import extract, N, NFEAT

SRC, INDEX, NAME = sys.argv[1:4]
opt = dict(zip(sys.argv[4::2], sys.argv[5::2]))
V = [-250, -150, -50, 0, 50, 150, 250]
IX = {v: i for i, v in enumerate(V)}
t0 = time.time()
rows = list(csv.DictReader(open(INDEX)))
imgs = {}
for r in rows:
    d = np.load(zipfile.ZipFile(os.path.join(SRC, r["file"])).open("data.npy"), allow_pickle=False)
    imgs[(IX[float(r["focus_nm"])], IX[float(r["stigx_nm"])], IX[float(r["stigy_nm"])])] = d
allpix = np.stack(list(imgs.values()))
print(f"pixel values over all images: min {allpix.min():.4f}, lowest 0.1% {np.percentile(allpix, 0.1):.4f}, 1% {np.percentile(allpix, 1):.4f}, "
      f"median {np.median(allpix):.4f}, mean {allpix.mean():.4f}, max {allpix.max():.4f}", flush=True)
floor = opt.get("--floor", "0")
floor = float(np.percentile(allpix, 0.1)) if floor == "auto" else float(floor)
zoom = float(opt.get("--zoom", 1))
print(f"[{NAME}] floor {floor:.4f}, zoom {zoom}", flush=True)
F = np.zeros((7, 7, 7, NFEAT), np.float32)
for k, (i, d) in enumerate(imgs.items()):
    a = d.astype(np.float32) - floor
    if zoom != 1:
        a = ndimage.zoom(a, zoom, order=1)
    c = (a.shape[0] - N) // 2
    y, x = [int(v) for v in opt["--crop"].split(",")] if "--crop" in opt else (c, c)
    F[i] = extract(a[y:y + N, x:x + N] * 255.0)
    if (k + 1) % 49 == 0:
        el = time.time() - t0
        print(f"[{NAME}] features {k + 1}/343, {el:.0f}s elapsed, about {el / (k + 1) * (343 - k - 1):.0f}s left", flush=True)
np.save(HERE / f"feat_{NAME}.npy", F)
lv = F[..., 133]
E = np.eye(3, dtype=int)
D = [s * E[a] for a in range(3) for s in (1, -1)]
peaks = [p for p in itertools.product(range(7), repeat=3)
         if all(lv[p] > lv[tuple(np.array(p) + d)] for d in D if all(0 <= c <= 6 for c in np.array(p) + d))]
b = np.unravel_index(lv.argmax(), lv.shape)
print(f"[{NAME}] sharpness highest at ({V[b[0]]}, {V[b[1]]}, {V[b[2]]}) nm; {len(peaks)} local peak(s): "
      + ", ".join(f"({V[p[0]]}, {V[p[1]]}, {V[p[2]]})" for p in peaks[:8]))
np.set_printoptions(precision=3, suppress=True, linewidth=150)
print(f"[{NAME}] sharpness along focus / stig x / stig y through the centre:\n   {lv[:, 3, 3]}\n   {lv[3, :, 3]}\n   {lv[3, 3, :]}")
