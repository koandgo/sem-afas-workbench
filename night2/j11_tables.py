"""J11 step 1: perturbed feature tables (two copies of every volume) for augmented training.

    python night2/j11_tables.py                 all 40 volumes x 2 copies, 8 processes (fold 0's training volumes first)
    python night2/j11_tables.py vol_03 vol_04   only these

Exactly build_table.py's lattice (recorded points + the 2-step synthetic margin, rendered by the official SEMSimulator
with open_world_margin=2 via sim._render_at), but every rendered uint8 frame -- recorded or synthetic margin alike, as
at test time where the simulator serves margin frames and J9's PertEp perturbs whatever is served -- is perturbed before
feat.extract:
    copy A: offset -10% of 255, then Gaussian noise sd 2% of 255
    copy B: 1.5x down-up (skimage resize to 1/1.5 size with anti-aliasing, then bilinear back), then noise sd 4% of 255
then clipped to 0..255 and rounded to uint8 (as J9).  Noise is drawn once per lattice point (fixed seed per volume and
copy), so a copy is one consistent "session" of that volume.  Output: night2/out/j11/tables/<A|B>_<vol>.npz, same
format as tables/<vol>.npz.
"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
OUT = HERE / "out" / "j11" / "tables"
RANGE = 255.0
COPIES = ["A", "B"]


def perturb_copy(img, copy, rng):
    from skimage.transform import resize
    a = np.asarray(img, np.float32)
    h, w = a.shape
    if copy == "A":
        a = a - 0.10 * RANGE
        a = a + rng.normal(0, 0.02 * RANGE, a.shape).astype(np.float32)
    elif copy == "B":
        s = resize(a, (int(round(h / 1.5)), int(round(w / 1.5))), order=1, mode="edge", anti_aliasing=True, preserve_range=True)
        a = resize(s, (h, w), order=1, mode="edge", anti_aliasing=False, preserve_range=True).astype(np.float32)
        a = a + rng.normal(0, 0.04 * RANGE, a.shape).astype(np.float32)
    else:
        raise ValueError(copy)
    return np.clip(np.rint(a), 0, RANGE).astype(np.uint8)


def build(job):
    vid, copy = job
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from build_table import ROOT as DATA, MARGIN
    from sem_fastgym import SEMSimulator
    from feat import extract, NFEAT
    t = time.time()
    f = OUT / f"{copy}_{vid}.npz"
    if f.exists():
        return vid, copy, 0, 0.0
    sim = SEMSimulator(DATA, volume_id=vid, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    half = tuple(int(h) for h in sim._grid_images.half)
    offs = np.array(list(itertools.product(*[range(-h - MARGIN, h + MARGIN + 1) for h in half])), np.int16)
    ref = np.load(ROOT / "tables" / f"{vid}.npz")
    assert np.array_equal(ref["off"], offs)
    rng = np.random.default_rng([int(vid[-2:]), COPIES.index(copy), 11])
    F = np.empty((len(offs), NFEAT), np.float32)
    for i, o in enumerate(offs):
        F[i] = extract(perturb_copy(sim._render_at(tuple(int(c) for c in o)), copy, rng))
    tmp = OUT / f"{copy}_{vid}.tmp.npz"
    np.savez(tmp, off=offs, F=F, half=ref["half"], mag=ref["mag"], dac=ref["dac"], has_mag=ref["has_mag"])
    tmp.replace(f)
    return vid, copy, len(offs), time.time() - t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = json.loads((ROOT / "configs" / "folds_cv5.json").read_text())["folds"]
    tr0 = sorted(folds[0]["train"])
    allv = [f"vol_{i:02d}" for i in range(1, 41)]
    vols = sys.argv[1:] or (tr0 + [v for v in allv if v not in tr0])
    rows = {v: len(np.load(ROOT / "tables" / f"{v}.npz")["off"]) for v in vols}
    jobs = [(v, c) for v in vols for c in COPIES]
    if not sys.argv[1:]:                                  # default order: fold 0's training volumes, largest first
        jobs = sorted(jobs, key=lambda j: (j[0] not in tr0, -rows[j[0]]))
    total = sum(rows[v] for v, _ in jobs)
    print(f"{len(jobs)} tables, {total} frames; estimate ~{total * 0.11 / 8 / 60:.0f} min on 8 processes (measured ~0.11 s per frame per process)", flush=True)
    t0, done = time.time(), 0
    import os
    with Pool(int(os.environ.get("J11_PROCS", "8"))) as p:
        for vid, copy, n, dt in p.imap_unordered(build, jobs):
            done += rows[vid]
            el = time.time() - t0
            print(f"{copy}_{vid}: {n} frames in {dt:.0f}s  [{done}/{total} frames, {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left]",
                  flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
