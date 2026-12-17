"""J11 step 2: train the v4 models (3 jump regressors + plain ranker from v3_clean, 6 direction models from fc02 "all")
on clean + perturbed copies of the fold's training volumes.  Same code and settings as now (v3_clean.fit_models,
finish/fc02_skip.fit_dir_models are called unchanged); only the list of "volumes" is longer: every training volume
vol_xx appears three times, as vol_xx (clean table), A_vol_xx and B_vol_xx (night2/out/j11/tables, j11_tables.py).
Each copy is its own table, so every training row (a start with its six probes, a ranker pair, a direction state) comes
from one copy only, as an episode at test time.  The ranker's 250,000-row cap (v3_clean RANK_MAXROWS) is kept, so the
ranker sees a random 250k of the (now larger) pair pool.  Models are written to night2/out/j11/cache (keyed by the
md5 of the longer volume list, so they never collide with the clean models).

    python night2/j11_train.py --fold 0 [--threads 8]
"""
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out" / "j11"
TAB = OUT / "tables"
CACHE = OUT / "cache"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def register_copies(vols):
    """Put A_/B_ copies of these volumes into env's table cache (env.table(name) then returns them)."""
    import numpy as np
    import env
    for v in vols:
        for c in "AB":
            name = f"{c}_{v}"
            if name in env._TABLES:
                continue
            t = env.Table.__new__(env.Table)
            z = np.load(TAB / f"{name}.npz")
            t.vid, t.off, t.F = name, z["off"].astype(int), z["F"]
            t.half = tuple(int(h) for h in z["half"])
            t.mag, t.dac, t.has_mag = float(z["mag"]), z["dac"].astype(float), bool(z["has_mag"])
            t.ext = np.array(t.half) + env.MARGIN
            t.lut = np.full(tuple(2 * t.ext + 1), -1, int)
            t.lut[tuple((t.off + t.ext).T)] = np.arange(len(t.off))
            t.recorded = (np.abs(t.off) <= np.array(t.half)).all(1)
            env._TABLES[name] = t


def aug_list(tr):
    return sorted(tr) + [f"{c}_{v}" for c in "AB" for v in sorted(tr)]


def fit_aug(tr, verbose=True):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "v3_clean"))
    V3 = _load("v3_clean_ctrl_j11", ROOT / "v3_clean" / "ctrl.py")
    FC02 = _load("fc02_skip_j11", ROOT / "finish" / "fc02_skip.py")
    register_copies(tr)
    names = aug_list(tr)
    CACHE.mkdir(parents=True, exist_ok=True)
    V3.CACHE, FC02.CACHE = CACHE, CACHE                     # write only into night2/out/j11/cache
    t0 = time.time()
    m3 = V3.fit_models(names, verbose)
    if verbose:
        print(f"[j11] jump + ranker done ({time.time() - t0:.0f}s); now 6 direction models", flush=True)
    t1 = time.time()

    def prog(msg):
        if verbose:
            el = time.time() - t1
            k = int(msg.split("/6")[0].split()[-1]) if "/6" in msg else 1
            print(f"[j11] {msg}; {time.time() - t0:.0f}s elapsed, ~{el / k * (6 - k):.0f}s left for direction models", flush=True)
    dirs = FC02.fit_dir_models(names, "all", t0, prog)
    return {"jump": m3["jump"], "rank": m3["rank"], "dirs": dirs, "train_vols": names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    sys.path.insert(0, str(ROOT))
    import env
    tr = sorted(env.FOLDS[a.fold]["train"])
    t0 = time.time()
    print(f"[j11] fold {a.fold}: training on {len(tr)} volumes x 3 (clean, A, B), {a.threads} threads. "
          f"Clean training takes ~15 min on 8 cores; expect ~2-3x that.", flush=True)
    fit_aug(tr)
    print(f"[j11] fold {a.fold} trained in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
