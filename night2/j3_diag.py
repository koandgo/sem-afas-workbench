"""J3 diagnosis: in episodes a stop rule loses (reference exact, rule not), where did it stop?  lso by default.

    python night2/j3_diag.py abs02 rel10 fp_abs05 [--split lso]
Prints, per rule and per losing volume, the share of lost episodes ending one step off on focus / stig x / stig y, or
farther, and the image count at the stop.  Scoring-day volumes are pooled (no per-volume line).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import j3_stop as S                                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--split", default="lso")
    a = ap.parse_args()
    R, _ = S.load(["ref"] + a.sets)
    sp = a.split
    for st in a.sets:
        print(f"== {st} ({sp}): lost episodes (ref exact, rule not)")
        groups = {}
        for v in S.ALL:
            r, x = R[sp]["ref"][v], R[sp][st][v]
            lost = (r[:, 0] == 1) & (x[:, 0] == 0)
            if not lost.any():
                continue
            g = v if S.DAY_OF[v] in S.CHOOSING else "scoring days (pooled)"
            groups.setdefault(g, []).append((x[lost], r[lost], len(r)))
        for g, L in groups.items():
            X = np.vstack([q[0] for q in L]); Rr = np.vstack([q[1] for q in L]); n = sum(q[2] for q in L)
            off = X[:, 2:5]
            l1 = np.abs(off).sum(1)
            one = l1 == 1
            ax = np.abs(off[one]).argmax(1)
            print(f"  {g}: {len(X)} lost of {n} ({100 * len(X) / n:.1f}%); one step off on focus {np.mean(ax == 0) * one.mean() * 100:.0f}%, "
                  f"stig x {np.mean(ax == 1) * one.mean() * 100:.0f}%, stig y {np.mean(ax == 2) * one.mean() * 100:.0f}%, farther {100 * (~one).mean():.0f}%; "
                  f"images rule {X[:, 1].mean():.1f} vs ref {Rr[:, 1].mean():.1f}")


if __name__ == "__main__":
    main()
