"""Score methods from every recorded start. Results go to reports/data/<method>.npz, and finished ones are skipped.

    python benchmark.py [--data FOLDER] [--workers 10] [method ...]
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import argparse
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "reports" / "data"
OUTCOMES = ["stopped", "left the area", "ran out of images"]
DEFAULT = ["bayes_fair", "v4", "rl", "dfd2", "bayes80_fair", "dfd2_notie", "bayes", "bayes80", "dfd2_edge", "bayes_nb", "bayes80_nb", "rl_nb", "v4_all40", "dfd"]


def one(job):
    warnings.filterwarnings("ignore")
    import cv2
    cv2.setNumThreads(1)
    import methods as M
    method, v, part, parts = job
    vol, rows = M.volume(v), []
    for k in sorted(vol.files)[part::parts]:
        steps, final, outcome, _ = M.RUN[method](v, k)
        n = len(steps) + (outcome == "stopped" and steps[-1]["at"] != final)
        outside = sum(not M.recorded(vol, s["at"]) for s in steps)
        rows.append((int(v[4:]), *k, *np.clip([a - o for a, o in zip(final, vol.opt)], -99, 99), OUTCOMES.index(outcome), n, outside))
    return rows


def main():
    from serve import find_data
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("methods", nargs="*")
    a = ap.parse_args()
    os.environ["SEM_DATA"] = str(find_data(a.data))
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for m in a.methods or DEFAULT:
            if (OUT / f"{m}.npz").exists():
                continue
            t = time.time()
            jobs = [(m, f"vol_{i:02d}", p, 2) for i in range(40, 0, -1) for p in range(2)]
            rows = np.array(sorted(r for part in pool.imap_unordered(one, jobs) for r in part), np.int16)
            np.savez_compressed(OUT / f"{m}.npz", rows=rows)
            exact = (rows[:, 7] == 0) & (rows[:, 4:7] == 0).all(1)
            print(f"{m}: {len(rows)} starts, exact {100 * exact.mean():.2f}%, images {rows[:, 8].mean():.2f}, left {100 * (rows[:, 7] == 1).mean():.1f}%, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
