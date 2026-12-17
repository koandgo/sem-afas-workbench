"""J4: limit on how far the finish may walk from the landing (R = 2, 3), on the reference finish and on J3's default.

    python night2/j4_walk.py --run        runs the four settings with j3_stop's engine (14 processes, a few minutes)
    python night2/j4_walk.py --report     tables, default-rule check, saved arrays in night2/out/j4/

The walk limit: the finish never checks or accepts a neighbour more than R steps (largest offset on any knob) from the
landing; such neighbours are treated as unavailable (so no image is spent on a move that could not be accepted).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import j1_baseline as J1                                        # noqa: E402
import j3_stop as S                                             # noqa: E402
import j3_report as RP                                          # noqa: E402

OUT = HERE / "out" / "j4"


def settings():
    d = json.loads((S.OUT / "named.json").read_text())["default"]
    base = ["ref"] + ([d] if d and d != "ref" else []) + ["fp_abs05"]   # fp_abs05: closest J3 pick to the default rule
    return base, [f"{b}_R{r}" for b in base for r in (2, 3)]


def report():
    base, walk = settings()
    R, Bd = S.load(base + walk)
    L = ["| split | setting | exact | images mean / p90 | over 25 images | within 1 | within 2 | vs its base: points | images | volumes losing > 5 (> 2) | default rule |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for sp in ("lso", "r2o", "cv5"):
        for st in base + walk:
            o = RP.stats(R[sp][st], Bd[sp][st], S.ALL)
            b0 = st.rsplit("_R", 1)[0] if "_R" in st else None
            if b0:
                b = J1.boot(R[sp][st], R[sp][b0], S.ALL)
                dv = S.vol_loss(R[sp][st], R[sp][b0], S.ALL)
                dd = f"{b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f}) | {b[3]:+.2f} ({b[4]:+.2f} to {b[5]:+.2f})"
                los = f"{S.fmt_losers(dv, 5)} ({S.fmt_losers(dv, 2)})"
                if sp in ("lso", "r2o"):
                    verdict.setdefault(st, []).append(b[0] >= -0.5 and min(dv.values()) >= -5)
                if b0 != "ref" and sp in ("lso", "r2o"):     # default-based rows: also against the reference finish
                    br = J1.boot(R[sp][st], R[sp]["ref"], S.ALL)
                    dvr = S.vol_loss(R[sp][st], R[sp]["ref"], S.ALL)
                    verdict.setdefault(st + "|vsref", []).append(br[0] >= -0.5 and min(dvr.values()) >= -5)
                ok = "" if sp == "cv5" else ("pass" if verdict[st][-1] else "fail")
            else:
                dd, los, ok = "base | ", "", ""
            L.append(f"| {sp} | {st} | {o['exact']:.2f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['o25']:.2f}% | {o['w1']:.1f}% | {o['w2']:.1f}% | {dd} | {los} | {ok} |")
    L.append("")
    for st in walk:
        L.append(f"- {st}: default rule (lso and r2o vs its base) {'PASSES' if all(verdict[st]) else 'FAILS'}"
                 + (f"; vs the reference finish {'PASSES' if all(verdict[st + '|vsref']) else 'FAILS'}" if st + "|vsref" in verdict else ""))
    # budgets and groups for the lso rows
    L += ["", "| lso setting | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days |", "|---|---|---|---|---|---|---|---|---|"]
    for st in base + walk:
        o = RP.stats(R["lso"][st], Bd["lso"][st], S.ALL)
        g = {k: RP.stats(R["lso"][st], Bd["lso"][st], vs) for k, vs in (("r", S.RASTER), ("o", S.OUTWARD), ("c", S.CHOOSE_VOLS))}
        L.append(f"| {st} | " + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25)) + " | "
                 + " | ".join(f"{g[k]['exact']:.1f}% / {g[k]['img']:.2f}" for k in "roc") + " |")
    txt = "\n".join(L)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    for sp in ("cv5", "lso", "r2o"):
        d = {}
        for st in base + walk:
            for v in S.ALL:
                d[f"{st}|50|{v}"] = R[sp][st][v]
                for B in (25, 20, 15, 12, 10):
                    d[f"{st}|{B}|{v}"] = Bd[sp][st][B][v]
        np.savez_compressed(OUT / f"{sp}.npz", **d)
    print(f"saved {OUT}/{{cv5,lso,r2o}}.npz, keys <setting>|<budget>|<vol>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.run:
        base, walk = settings()
        S.run(walk)
    if a.report:
        report()


if __name__ == "__main__":
    main()
