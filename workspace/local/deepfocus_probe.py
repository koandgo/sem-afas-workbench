"""Probe: run the repo's single-image sharpness signals on DeepFocus images.

DeepFocus layout (per series = one field of view):
  <source>/<n>/series_<n>_focused.png            true best setting (offset 0,0,0)
  <source>/<n>/series_<n>_focused_after.png      same setting re-recorded after the series
  <source>/<n>/series_<n>_def<D>_astx<X>_asty<Y>_base.png      offset (D, X, Y)
  <source>/<n>/series_<n>_def<D>_astx<X>_asty<Y>_pert<P>.png   offset (D + P, X, Y)
Defocus D, P in nm; stigmator X, Y in 1e-3 units; offsets are setting minus the focused setting.

Every image is turned into a 388 x 388 uint8 frame two ways, then scored with
``baselines.sharpness_bank.bank`` (the RL agent's ``lmin2`` plus ~50 alternatives):
  scaled : whole frame resized (area) to 388 px tall, centre 388 crop  -> same field-of-view share as FASTGym
  native : centre 388 x 388 crop at full resolution                  -> same pixel scale, smaller field

Run:  .venv\\Scripts\\python.exe local\\deepfocus_probe.py   (writes outputs/deepfocus_probe/scores.npz)
"""

from __future__ import annotations

import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ROOT = REPO / "data" / "deepfocus_sample"
OUT = REPO / "outputs" / "deepfocus_probe"
NAME = re.compile(r"series_(\d+)_def(-?\d+)_astx(-?\d+)_asty(-?\d+)_(base|pert(-?\d+))\.png$")


def listing():
    rows = []
    for png in sorted(glob.glob(str(ROOT / "*" / "*" / "*" / "*.png"))):
        p = Path(png)
        split, source, series = p.parts[-4], p.parts[-3], p.parts[-2]
        m = NAME.search(p.name)
        if m:
            d, x, y = int(m[2]), int(m[3]), int(m[4])
            pert = 0 if m[5] == "base" else int(m[6])
            rows.append((f"{source}/{series}", png, d + pert, x, y, d, pert, "img"))
        elif p.name.endswith("_focused.png"):
            rows.append((f"{source}/{series}", png, 0, 0, 0, 0, 0, "focused"))
        elif p.name.endswith("_focused_after.png"):
            rows.append((f"{source}/{series}", png, 0, 0, 0, 0, 0, "focused_after"))
    return rows


def frames(path: str) -> dict[str, np.ndarray]:
    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    out = {}
    s = cv2.resize(img, (round(w * 388 / h), 388), interpolation=cv2.INTER_AREA)
    x0 = (s.shape[1] - 388) // 2
    out["scaled"] = np.ascontiguousarray(s[:, x0:x0 + 388])
    y0, x0 = (h - 388) // 2, (w - 388) // 2
    out["native"] = np.ascontiguousarray(img[y0:y0 + 388, x0:x0 + 388])
    return out


def score(path: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2

    cv2.setNumThreads(1)
    from baselines.sharpness_bank import bank

    res = {}
    for k, f in frames(path).items():
        vals, _ = bank(f)
        vals["mean"] = float(f.mean())
        res[k] = vals
    return res


def main():
    rows = listing()
    print(len(rows), "images in", len({r[0] for r in rows}), "series", flush=True)
    paths = [r[1] for r in rows]
    scores = []
    with ProcessPoolExecutor(7) as pool:
        for i, s in enumerate(pool.map(score, paths, chunksize=4)):
            scores.append(s)
            if (i + 1) % 100 == 0:
                print(i + 1, "of", len(paths), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "series": np.array([r[0] for r in rows]),
        "dz": np.array([r[2] for r in rows]),
        "dx": np.array([r[3] for r in rows]),
        "dy": np.array([r[4] for r in rows]),
        "base_dz": np.array([r[5] for r in rows]),
        "pert": np.array([r[6] for r in rows]),
        "kind": np.array([r[7] for r in rows]),
        "path": np.array(paths),
    }
    arrays = {}
    for view in ("scaled", "native"):
        for name in scores[0][view]:
            arrays[f"{view}/{name}"] = np.array([s[view][name] for s in scores])
    np.savez_compressed(OUT / "scores.npz", **meta, **arrays)
    print("saved", OUT / "scores.npz", len(arrays), "arrays")


if __name__ == "__main__":
    main()
