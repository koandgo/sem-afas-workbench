"""G3b (post hoc, labelled): under lso, use the RASTER-ONLY pixel network (G2's, trained on vol_01-13) for the outward
volumes vol_14-40.  This is a legal lso model for those volumes (their days are never in vol_01-13) and needs no
training.  Raster volumes keep G3's lso tables (their own day held out).  Jump, feature ranker and direction models:
J1's lso models, as in G3.  Motivated by G1/G3 (the network trained with outward volumes breaks at the optimum on
day 10-31); not tuned on scores.

    python night2/g3b_hybrid.py            (2 threads, ~12 min)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g2_pixrank as G
import g3_pixrank_lso as G3

OUT = HERE / "out" / "g3" / "hybrid"


def main():
    tab = OUT / "tab"
    tab.mkdir(parents=True, exist_ok=True)
    for v in G.ALL:
        src = (HERE / "out" / "g2" / "tab" / f"{v}.npz") if int(v[-2:]) >= 14 else (HERE / "out" / "g3" / "tab" / f"{v}.npz")
        shutil.copy(src, tab / f"{v}.npz")
    G.OUT = OUT
    for k, (day, tr, va) in enumerate(G3.splits()):
        f = OUT / f"lso_{day}.npz"
        if f.exists():
            continue
        if int(va[0][-2:]) <= 13:          # raster days: identical to G3, copy its results
            shutil.copy(HERE / "out" / "g3" / f"lso_{day}.npz", f)
            shutil.copy(HERE / "out" / "g3" / f"pairs_lso_{day}.json", OUT / f"pairs_lso_{day}.json")
            G.log(f"lso {day}: raster day, G3 result copied")
            continue
        dirm = next(p for p in (G3.J1 / "cache" / f"dir_all_{G3.key(tr)}.joblib",) if p.exists())
        G.log(f"split {k + 1}/7 lso {day}")
        G.run_eval(tabdir=tab, tag=f"lso_{day}", vols=va, dump=G3.J1 / "dump" / "lso", dirm_path=dirm)
    G3.OUT = OUT
    G3.report()


if __name__ == "__main__":
    main()
