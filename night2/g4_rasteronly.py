"""G4: the pixel ranker trained ONLY on raster-recorded volumes (vol_01-13), for every volume under lso.

    python night2/g4_rasteronly.py --train [--seed 1]     GPU: two networks (held-out 03-29 -> train vol_08-13;
                                                         held-out 04-03 -> train vol_01-07), ~21 min each
    python night2/g4_rasteronly.py --eval  [--seed 1]     CPU 2 threads: raster days end to end (~6 min)
    python night2/g4_rasteronly.py --report [--seed 1]    tables over all 40 (seconds)

Rule fixed in advance: the pixel network never trains on an outward-recorded volume.  Outward days (vol_14-40) use
G2's raster-only network (vol_01-13, seed 0; never retrained here), whose lso replay is already in
night2/out/g3/hybrid/lso_<day>.npz (same tables, same J1 lso models).  Same architecture, settings, seed as G2.
Tables: night2/out/g4/tab/<vol>.npz (key Ppix, the dump P layout) for all 40 volumes.
--seed 1: second seed (G2 network first, then the two raster-day ones), outputs under night2/out/g4/seed1/;
--seed 1 --r2o-only: only the second seed of G2's network, scored on r2o exactly as G2 (the time-limited seed check).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g2_pixrank as G
import g3_pixrank_lso as G3

BASE = HERE / "out" / "g4"
SPLITS = {"03-29": (G.ALL[7:13], G.ALL[0:7]), "04-03": (G.ALL[0:7], G.ALL[7:13])}
R2O_ONLY = False


def out_dir(seed):
    return BASE if seed == 0 else BASE / f"seed{seed}"


def run_train(seed):
    import torch
    OUT = out_dir(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(d, tr, va) for d, (tr, va) in SPLITS.items()]
    if seed:                           # G2's network first: it covers 27 of the 40 volumes
        jobs.insert(0, ("r2o", G.RASTER, G.OUTWARD))
    if seed and R2O_ONLY:              # time-limited seed check: only G2's network again
        jobs = jobs[:1]
    jobs = [j for j in jobs if not (OUT / f"train_{j[0]}.json").exists()]
    G.log(f"seed {seed}: {len(jobs)} networks to train {[j[0] for j in jobs]}, about {21 * len(jobs)} min")
    frames, maps = G.load_frames(G.ALL)
    t0 = time.time()
    for k, (name, tr, va) in enumerate(jobs):
        P = G.make_pairs(tr, maps)
        S = G.pair_summary(P)
        G.log(f"network {k + 1}/{len(jobs)} '{name}': train {tr[0]}..{tr[-1]} ({S['pairs']} pairs), tables for {len(va)} volumes")
        model, info = G.train(P, frames, G.SAMPLES, G.CAP_MIN, f"g4 {name} s{seed}", seed=seed)
        G.tables(model, frames, maps, va, OUT / "tab", f"g4_{name}_s{seed}")
        torch.save(model.state_dict(), OUT / f"model_{name}.pt")
        info.update(S, train_vols=tr, val=va, seed=seed)
        (OUT / f"train_{name}.json").write_text(json.dumps(info, indent=1))
        el = time.time() - t0
        G.log(f"network '{name}' done; ~{el / (k + 1) * (len(jobs) - k - 1) / 60:.0f} min left")
        del model
        torch.cuda.empty_cache()
    if not seed:                       # outward tables: G2's raster-only network, copied unchanged
        for v in G.OUTWARD:
            shutil.copy(HERE / "out" / "g2" / "tab" / f"{v}.npz", OUT / "tab" / f"{v}.npz")


def run_eval(seed):
    OUT = out_dir(seed)
    G.OUT = OUT
    if seed and R2O_ONLY:              # second seed of G2's network, scored exactly as G2 (r2o, vol_14-40)
        if not (OUT / "r2o.npz").exists():
            G.run_eval(tabdir=OUT / "tab", tag="r2o")
        G.report("r2o")
        return
    days = list(SPLITS) if seed == 0 else list(G.DAYS)
    for k, day in enumerate(days):
        tr = sorted(v for v in G.ALL if G.DAY_OF[v] != day)
        va = sorted(v for v in G.ALL if G.DAY_OF[v] == day)
        if (OUT / f"lso_{day}.npz").exists():
            continue
        dirm = G3.J1 / "cache" / f"dir_all_{G3.key(tr)}.joblib"
        G.log(f"eval {k + 1}/{len(days)} lso {day} ({len(va)} volumes)")
        G.run_eval(tabdir=OUT / "tab", tag=f"lso_{day}", vols=va, dump=G3.J1 / "dump" / "lso", dirm_path=dirm)
    if seed == 0:                      # outward days: identical tables and models to G3 hybrid, reuse its replay
        for day in G.DAYS:
            if day not in SPLITS and not (OUT / f"lso_{day}.npz").exists():
                for f in (f"lso_{day}.npz", f"pairs_lso_{day}.json"):
                    shutil.copy(HERE / "out" / "g3" / "hybrid" / f, OUT / f)


def report(seed):
    OUT = out_dir(seed)
    G3.OUT = OUT
    G3.report()
    # entry rule: per-volume losses > 5 points, and r2o from G2
    R = {}
    for day in G.DAYS:
        z = np.load(OUT / f"lso_{day}.npz")
        for k in z.files:
            p = k.split("|")
            if len(p) == 3 and p[1] == "50":
                R.setdefault(p[0], {})[p[2]] = z[k]
    for r in ("pix", "mean"):
        lose = sorted([(v, 100 * (R[r][v][:, 0].mean() - R["feat"][v][:, 0].mean())) for v in R["feat"]], key=lambda x: x[1])
        lo5 = [(v, d) for v, d in lose if d < -5]
        print(f"ENTRY {r}: volumes losing > 5 points under lso: "
              + (", ".join(f"{v}" + (f" {d:+.1f}" if G.DAY_OF[v] in G.CHOOSING else " (scoring day)") for v, d in lo5) or "none"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--r2o-only", action="store_true", help="with --seed 1: only G2's network, scored on r2o")
    a = ap.parse_args()
    global R2O_ONLY
    R2O_ONLY = a.r2o_only
    if a.train:
        run_train(a.seed)
    if a.eval:
        run_eval(a.seed)
    if a.report or a.eval:
        if not (a.seed and R2O_ONLY):
            report(a.seed)


if __name__ == "__main__":
    main()
