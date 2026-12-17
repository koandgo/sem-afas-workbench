"""P2 follow-up after a failed gate: what limits the landing?  Reads night2/out/p2/p2_cv5_<policy>.npz (seconds).

    python night2/p2_limits.py

1. Which knob: share of episodes whose held landing is more than 1 step off on each knob (D at 6, C at 7, cross at 8).
2. Do later stages add?  Landing after each jump stage (same episodes; stays keep their position; left = miss).
3. Does the first landing limit the second?  D's and C's landing after the stigmator probes, split by how far the
   first landing L1 was from the optimum.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import p2_report as R
import p2_stages as S


def jump_cols(pol):
    c = 1 + len(S.POLICIES[pol]["init"]); out = []
    for a in S.POLICIES[pol]["acts"]:
        if a == "jump":
            out.append(c); c += 1
        else:
            c += 2
    return out


def main():
    L = []
    pr = lambda x="": (print(x), L.append(x))
    pols = [p for p in "ABCD" if R.load("cv5", p) is not None]
    V = {p: R.load("cv5", p) for p in pols}
    vols = sorted(V[pols[0]])
    X = R.cross(vols)
    pr("## What limits the landing (cv5, all 40 volumes)\n")
    pr("**1. Which knob is more than one step off** (share of all episodes; left area or no landing counted on every knob)\n")
    pr("| Landing | focus > 1 off | stig x > 1 off | stig y > 1 off | any > 1 off |")
    pr("|---|---|---|---|---|")
    cases = [(p, k) for p, k in (("A", 6), ("B", 6), ("D", 6), ("C", 7), ("D", 7), ("C", 8), ("D", 8)) if p in V]
    for p, k in cases + [("X", 8)]:
        h = np.concatenate([(X if p == "X" else V[p])[v]["held"][:, k] for v in vols])
        e = np.abs(h) > 1
        pr(f"| {'cross' if p == 'X' else p} after {k} images | " + " | ".join(f"{100 * e[:, a].mean():.1f}%" for a in range(3)) + f" | {100 * e.any(1).mean():.1f}% |")
    pr("\n**2. Landing after each jump stage** (exact / within 1; left area counts as a miss; mean images used in brackets)\n")
    for p in pols:
        cells = []
        for j, c in enumerate(jump_cols(p)):
            pos = np.concatenate([V[p][v]["imgs"][:, c] for v in vols])
            left = np.concatenate([V[p][v]["left"] for v in vols])
            ch = np.where(left, 99, np.abs(pos).max(1))
            cells.append(f"jump {j + 1}: {100 * (ch == 0).mean():.1f}% / {100 * (ch <= 1).mean():.1f}%")
        st = np.concatenate([V[p][v]["stay"] for v in vols])
        sts = ", ".join(f"{100 * (st == k).mean():.0f}% at stage {k + 1}" for k in range(len(S.POLICIES[p]["acts"])) if (st == k).mean() > 0.005)
        pr(f"- {p}: " + "; ".join(cells) + f". Estimate said stay: {sts or 'never'}.")
    pr("\n**3. Landing after the stigmator probes, by the first landing's distance** (within 1 step of the first and second landings)\n")
    pr("| Policy | L1 distance (largest knob) | share | L1 within 1 | L2 exact | L2 within 1 | stig x exact at L2 | stig y exact at L2 |")
    pr("|---|---|---|---|---|---|---|---|")
    for p in [q for q in ("C", "D") if q in V]:
        c1, c2 = jump_cols(p)[:2]
        l1 = np.concatenate([V[p][v]["imgs"][:, c1] for v in vols]); l2 = np.concatenate([V[p][v]["imgs"][:, c2] for v in vols])
        left = np.concatenate([V[p][v]["left"] for v in vols])
        d1 = np.abs(l1).max(1); d2 = np.where(left, 99, np.abs(l2).max(1))
        for lab, m in (("0", d1 == 0), ("1", d1 == 1), ("2", d1 == 2), ("3+", d1 >= 3)):
            pr(f"| {p} | {lab} | {100 * m.mean():.1f}% | {100 * (d1[m] <= 1).mean():.0f}% | {100 * (d2[m] == 0).mean():.1f}% | {100 * (d2[m] <= 1).mean():.1f}% | "
               f"{100 * ((l2[m, 1] == 0) & ~left[m]).mean():.0f}% | {100 * ((l2[m, 2] == 0) & ~left[m]).mean():.0f}% |")
    pr("\n**4. Same episodes, other cuts** (within 1 step / exact)\n")
    choose = [v for v in vols if S.DATE_OF[v] in S.CHOOSING]
    for p, k in [q for q in (("D", 6), ("C", 7), ("C", 8)) if q[0] in V]:
        sy = np.concatenate([V[p][v]["synth"][:, k] for v in vols])
        a, xa = R.stats(V[p], k, vols, ~sy), R.stats(X, 8, vols, ~sy)
        c, xc = R.stats(V[p], k, choose), R.stats(X, 8, choose)
        pr(f"- {p} after {k} images: on its margin-free episodes ({100 * (~sy).mean():.0f}%) {a['w1']:.1f}% / {a['exact']:.1f}% against the cross "
           f"{xa['w1']:.1f}% / {xa['exact']:.1f}% on the same episodes; choosing days {c['w1']:.1f}% / {c['exact']:.1f}% against the cross {xc['w1']:.1f}% / {xc['exact']:.1f}%")
    (R.OUT / "limits_cv5.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
