"""More DeepFocus test fields: cut every image into separate 388 x 388 windows at full detail, and treat each window position as its own field of view.
1536 x 2048 images: 3 x 4 = 12 windows, evenly spaced, not overlapping.  768 x 1024 images: 2 x 2 = 4 windows (8 px overlap top to bottom).
Each window gets the same 8-direction x 12-ring spectrum the blur formula uses, log lmin2 and mean brightness, in the same layout as outputs/deepfocus_jump/spectra.npz.
    python local/deepfocus_windows.py   -> outputs/deepfocus_windows/spectra.npz   (series names '<set>/<n>#<window>')"""
import os, re, sys, zipfile
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "local/v3_run"), str(ROOT / "local")]
Z = [ROOT / "resources/deepfocus_dataset_0.zip", ROOT / "resources/deepfocus_dataset_2.zip", Path(r"C:\Users\koand\Downloads\deepfocus_dataset_1.zip")]
N = re.compile(r"series_(\d+)_def(-?\d+)_astx(-?\d+)_asty(-?\d+)_(base|pert(-?\d+))\.png$"); F = {}; W = 388


def corners(h, w):
    rows, cols = (3, 4) if h >= 1500 else (2, 2)
    ys = np.linspace(0, h - W, rows).round().astype(int); xs = np.linspace(0, w - W, cols).round().astype(int); return [(y, x) for y in ys for x in xs]


def one(a):
    import cv2; cv2.setNumThreads(1)
    from feat import extract
    from deepfocus_lmin import lmin2
    k, n = a; F.setdefault(k, None); F[k] = F[k] or zipfile.ZipFile(Z[k]); im = cv2.imdecode(np.frombuffer(F[k].read(n), np.uint8), 0); out = []
    for y, x in corners(*im.shape):
        f = np.ascontiguousarray(im[y:y + W, x:x + W]); e = extract(f); out.append(np.r_[e[20:116], e[135] + e[136] - np.log(W ** 2), np.log(f.mean()), np.log(lmin2(f) + 1e-12)])
    return np.array(out, np.float32)


if __name__ == "__main__":
    jobs, meta = [], []
    for k, z in enumerate(Z):
        for n in sorted(zipfile.ZipFile(z).namelist()):
            if not n.endswith(".png"): continue
            s = "/".join(n.split("/")[-3:-1]); m = N.search(n)
            if m: meta.append((s, int(m[2]), int(m[3]), int(m[4]), 0 if m[5] == "base" else int(m[6]), 0))
            elif n.endswith("_focused.png"): meta.append((s, 0, 0, 0, 0, 1))
            elif n.endswith("_focused_after.png"): meta.append((s, 0, 0, 0, 0, 2))
            else: continue
            jobs.append((k, n))
    print(len(jobs), "images", flush=True); X = []
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "3"))) as p:
        for i, x in enumerate(p.map(one, jobs, chunksize=8)):
            X.append(x)
            if i % 500 == 499: print(i + 1, flush=True)
    series, at, kind, rows = [], [], [], []
    for m, x in zip(meta, X):
        for j, v in enumerate(x): series.append(f"{m[0]}#{j:02d}"); at.append(m[1:5]); kind.append(m[5]); rows.append(v)
    (ROOT / "outputs/deepfocus_windows").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "outputs/deepfocus_windows/spectra.npz", series=np.array(series), at=np.array(at), kind=np.array(kind), x=np.array(rows)[:, None, :])
    print("saved", len(rows), "windows in", len(set(series)), "fields")
