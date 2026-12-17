"""J7 (e): mean-free sharpness score lap = log(var(Laplacian(frame)) / var(frame)) for every lattice point of every volume,
rendered exactly as build_table.py renders the table (official SEMSimulator, open-world margin 2).  Gain and mean cancel.

    python night2/j7_lap.py [--workers 12]       writes night2/out/j7/lap/<vol>.npz (off, lap), same row order as tables/
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(os.environ.get("SEM_FASTGYM_DIR", ROOT.parent / "SEM-FASTGym")) / "data" / "sem_fastgym_v1"
OUT = HERE / "out" / "j7" / "lap"
MARGIN = 2


def build(vid):
    sys.path.insert(0, str(ROOT))
    from scipy.ndimage import laplace
    from sem_fastgym import SEMSimulator
    t0 = time.time()
    f = OUT / f"{vid}.npz"
    if f.exists():
        return vid, 0, 0.0
    sim = SEMSimulator(DATA, volume_id=vid, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    half = tuple(int(h) for h in sim._grid_images.half)
    offs = np.array(list(itertools.product(*[range(-h - MARGIN, h + MARGIN + 1) for h in half])), np.int16)
    ref = np.load(ROOT / "tables" / f"{vid}.npz")["off"]
    assert np.array_equal(ref, offs), vid
    lap = np.empty(len(offs), np.float64)
    for i, o in enumerate(offs):
        a = np.asarray(sim._render_at(tuple(int(c) for c in o)), np.float64)
        lap[i] = np.log(laplace(a).var() / (a.var() + 1e-12) + 1e-12)
    np.savez(f, off=offs, lap=lap)
    return vid, len(offs), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("vols", nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    vols = a.vols or [f"vol_{i:02d}" for i in range(1, 41)]
    t0 = time.time()
    print(f"{len(vols)} volumes, {a.workers} processes; estimate ~1 min per volume per process -> ~{len(vols) / a.workers * 1.0:.0f} min", flush=True)
    with Pool(min(a.workers, len(vols))) as p:
        for k, (vid, n, dt) in enumerate(p.imap_unordered(build, vols), 1):
            el = time.time() - t0
            print(f"  {vid}: {n} frames in {dt:.0f}s; {k}/{len(vols)} done; {el / 60:.1f} min elapsed, ~{el / k * (len(vols) - k) / 60:.1f} min left", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
