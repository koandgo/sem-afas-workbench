"""Feature table for every volume over the open-world lattice (recorded points plus the 2-step synthetic margin),
rendered through the official SEMSimulator so offline training sees exactly what the harness serves.

    python build_table.py [vol_01 ...]      (needs the SEM-FASTGym checkout + dataset; about 1 min per volume per core)
"""
import sys, time, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
import os
ROOT = Path(os.environ.get("SEM_FASTGYM_DIR", HERE.parent / "SEM-FASTGym")) / "data" / "sem_fastgym_v1"
MARGIN = 2


def build(vid):
    sys.path.insert(0, str(HERE))
    from sem_fastgym import SEMSimulator
    from feat import extract, NFEAT
    t = time.time()
    sim = SEMSimulator(ROOT, volume_id=vid, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    half = tuple(int(h) for h in sim._grid_images.half)
    offs = np.array(list(itertools.product(*[range(-h - MARGIN, h + MARGIN + 1) for h in half])), np.int16)
    F = np.empty((len(offs), NFEAT), np.float32)
    for i, o in enumerate(offs):
        F[i] = extract(sim._render_at(tuple(int(c) for c in o)))
    np.savez(HERE / "tables" / f"{vid}.npz", off=offs, F=F, half=np.array(half), mag=sim.get_mag(), dac=np.array(sim._dac_steps),
             has_mag=bool((sim._manifest.get(vid) or {}).get("magnification_x")))
    return vid, len(offs), time.time() - t


if __name__ == "__main__":
    vols = sys.argv[1:] or [f"vol_{i:02d}" for i in range(1, 41)]
    with Pool(min(8, len(vols))) as p:
        for r in p.imap_unordered(build, vols):
            print(*r, flush=True)
