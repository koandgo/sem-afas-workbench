"""J5 report: re-jump against the reorder reference on identical episodes (lso headline, r2o, cv5).

    python night2/j5_report.py            (seconds; needs night2/out/j5/parts from j5_rejump.py --run)

Trigger choice (pre-declared, lso, choosing days only, budget 50): for each variant, among m2, m3, m6, mv2, mv1 take the one with
the fewest mean images whose exact success on the choosing days is at most 0.25 points below the reference there; if none
qualifies, the one with the highest exact success there.
Entry rule: under lso AND r2o, exact success not lower than the reference by more than 0.5 points, mean images lower, and no
volume losing more than 5 points.  r2o rows for vol_01-13 are the cv5 results (J1's convention).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import j1_baseline as J1                                        # noqa: E402
import j5_rejump as S                                           # noqa: E402

OUT = S.OUT
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING, CV = S.ALL, S.RASTER, S.OUTWARD, S.DAY_OF, S.CHOOSING, S.CHOOSE_VOLS
TRIGS = ["m2", "m3", "m6", "mv2", "mv1"]


def load(sets):
    R, Bd = {}, {}
    for sp in ("cv5", "lso", "r2o"):
        for st in sets:
            for v in ALL:
                f = S.unit_path("cv5" if (sp == "r2o" and v in RASTER) else sp, v, st)
                if not f.exists():
                    continue
                z = np.load(f)
                if "50" in z.files:
                    R.setdefault(sp, {}).setdefault(st, {})[v] = z["50"]
                for B in (25, 20, 15, 12, 10):
                    if str(B) in z.files:
                        Bd.setdefault(sp, {}).setdefault(st, {}).setdefault(B, {})[v] = z[str(B)]
    return R, Bd


def have(R, sp, st):
    return sp in R and st in R[sp] and len(R[sp][st]) == 40


def havb(Bd, sp, st):
    return sp in Bd and st in Bd[sp] and all(len(Bd[sp][st].get(B, {})) == 40 for B in (25, 20, 15, 12, 10))


def stats(V, BV, vols):
    A = np.vstack([V[v] for v in vols])
    fin = np.abs(A[:, 2:5]).max(1)
    o = dict(exact=100 * A[:, 0].mean(), img=A[:, 1].mean(), p90=np.percentile(A[:, 1], 90),
             w1=100 * (fin <= 1).mean(), w2=100 * (fin <= 2).mean(), o25=100 * (A[:, 1] > 25).mean())
    for B in (10, 12, 15, 20, 25):
        o[f"b{B}"] = 100 * np.concatenate([BV[B][v][:, 0] for v in vols]).mean() if BV else np.nan
    return o


def vol_d(Ra, Rb, vols=ALL):
    return {v: 100 * (Ra[v][:, 0].mean() - Rb[v][:, 0].mean()) for v in vols}


def fmt_vols(dv, thr):
    """Volumes changing by more than thr points; scoring-day volumes as name* without the number."""
    out = []
    for v, d in sorted(dv.items(), key=lambda x: x[1]):
        if abs(d) > thr:
            out.append(f"{v[-2:]} {d:+.1f}" if DAY_OF[v] in CHOOSING else f"{v[-2:]}{'*-' if d < 0 else '*+'}")
    return ", ".join(out) if out else "none"


def choose(R):
    pick = {}
    lines = ["| lso, choosing days, budget 50 | exact | images | vs ref points | vs ref images | fired |", "|---|---|---|---|---|---|"]
    r0 = stats(R["lso"]["ref"], None, CV)
    lines.append(f"| ref | {r0['exact']:.2f}% | {r0['img']:.2f} | | | |")
    for var in ("nb", "all"):
        cand = []
        for tg in TRIGS:
            st = f"{var}_{tg}"
            if not have(R, "lso", st):
                continue
            o = stats(R["lso"][st], None, CV)
            fr = 100 * np.mean(np.concatenate([R["lso"][st][v][:, 13] for v in CV]))
            lines.append(f"| {st} | {o['exact']:.2f}% | {o['img']:.2f} | {o['exact'] - r0['exact']:+.2f} | {o['img'] - r0['img']:+.2f} | {fr:.1f}% |")
            cand.append((st, o))
        if not cand:
            continue
        okc = [c for c in cand if c[1]["exact"] >= r0["exact"] - 0.25]
        pick[var] = min(okc, key=lambda c: c[1]["img"])[0] if okc else max(cand, key=lambda c: c[1]["exact"])[0]
    return pick, lines


def main_rows(R, Bd, sp, sets, ref="ref"):
    L = []
    for st in sets:
        if not have(R, sp, st):
            continue
        o = stats(R[sp][st], Bd[sp][st] if havb(Bd, sp, st) else None, ALL)
        bud = " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25))
        if st == ref:
            dd, vv = "reference | ", ""
        else:
            b = J1.boot(R[sp][st], R[sp][ref], ALL)
            dd = f"{b[0]:+.2f} ({b[1]:+.2f}, {b[2]:+.2f}) | {b[3]:+.2f} ({b[4]:+.2f}, {b[5]:+.2f})"
            vv = fmt_vols(vol_d(R[sp][st], R[sp][ref]), 2)
        L.append(f"| {sp} | {st} | {o['exact']:.2f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['o25']:.2f}% | {o['w1']:.1f}% | {o['w2']:.1f}% | {bud} | {dd} | {vv} |")
    return L


HEAD = ["| split | setting | exact | images mean / p90 | over 25 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | points vs ref (95%) | images vs ref (95%) | volumes changing > 2 points |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def fire_rows(R, sp, st):
    A = np.vstack([R[sp][st][v] for v in ALL])
    ask, fire = A[:, 12] == 1, A[:, 13] == 1
    f, tt = A[fire, 14], A[fire, 15]
    far = np.abs(A[:, 16:19]).max(1) >= 2                       # true offset 2+ on some knob where it was asked
    rec = 100 * (fire & far & ask).sum() / max(1, (far & ask).sum())
    pre = 100 * (fire & far).sum() / max(1, fire.sum())
    return (f"| {sp} | {st} | {100 * ask.mean():.1f}% | {100 * (ask & far).mean():.1f}% | {100 * fire.mean():.1f}% | {pre:.0f}% | {rec:.0f}% | "
            f"{100 * (tt < f).mean():.0f}% | {100 * (tt == f).mean():.0f}% | "
            f"{100 * ((tt > f) & (tt < 99)).mean():.0f}% | {100 * (tt == 99).mean():.1f}% | {100 * (tt == 0).mean():.0f}% |")


def landing_rows(R, sp, st, ref="ref"):
    A = np.vstack([R[sp][st][v] for v in ALL]); B = np.vstack([R[sp][ref][v] for v in ALL])
    l1 = np.abs(B[:, 5:8]).sum(1)
    out = []
    for k in range(4):
        m = (l1 == k) if k < 3 else (l1 >= 3)
        out.append(f"| {sp} | {st} | {k}{'+' if k == 3 else ''} | {100 * m.mean():.1f}% | {100 * B[m, 0].mean():.1f}% / {B[m, 1].mean():.2f} | "
                   f"{100 * A[m, 0].mean():.1f}% / {A[m, 1].mean():.2f} | {100 * (A[m, 0].mean() - B[m, 0].mean()):+.2f} | {A[m, 1].mean() - B[m, 1].mean():+.2f} | {100 * A[m, 13].mean():.1f}% |")
    ch = np.abs(B[:, 5:8]).max(1)
    m = ch >= 2
    out.append(f"| {sp} | {st} | any knob 2+ | {100 * m.mean():.1f}% | {100 * B[m, 0].mean():.1f}% / {B[m, 1].mean():.2f} | "
               f"{100 * A[m, 0].mean():.1f}% / {A[m, 1].mean():.2f} | {100 * (A[m, 0].mean() - B[m, 0].mean()):+.2f} | {A[m, 1].mean() - B[m, 1].mean():+.2f} | {100 * A[m, 13].mean():.1f}% |")
    return out


def entry(R, st, ref="ref"):
    res = {}
    for sp in ("lso", "r2o"):
        if not (have(R, sp, st) and have(R, sp, ref)):
            return None
        b = J1.boot(R[sp][st], R[sp][ref], ALL)
        dv = vol_d(R[sp][st], R[sp][ref])
        res[sp] = (b[0] >= -0.5 and b[3] < 0 and min(dv.values()) >= -5, b[0], b[3], min(dv.values()))
    return res


def report():
    named = OUT / "named.json"
    sets0 = ["ref", "ref_R3"] + [f"{v}_{t}" for v in ("nb", "all") for t in TRIGS]
    R, Bd = load(sets0)
    L = ["# J5 tables", ""]
    # reference reproduction against J1
    for sp in ("cv5", "lso", "r2o"):
        if not have(R, sp, "ref"):
            continue
        z = np.load(J1.OUT / f"{sp}.npz")
        same = sum(np.array_equal(R[sp]["ref"][v][:, :12], z[f"B|50|{v}"]) for v in ALL)
        sb = sum(np.array_equal(Bd[sp]["ref"][B][v], z[f"B|{B}|{v}"]) for B in (25, 20, 15, 12, 10) for v in ALL) if havb(Bd, sp, "ref") else -1
        o = stats(R[sp]["ref"], None, ALL)
        L.append(f"- reference reproduction {sp}: {o['exact']:.2f}% / {o['img']:.3f}; budget 50 identical to J1's B on {same}/40 volumes"
                 + (f", budgets 10-25 on {sb}/200 volume-budgets" if sb >= 0 else ""))
    pick, cl = choose(R) if have(R, "lso", "ref") else ({}, [])
    L += ["", "## Trigger choice (lso, choosing days)", ""] + cl + ["", f"picks: {pick}", ""]
    named.write_text(json.dumps(pick))
    best = [pick[v] for v in ("nb", "all") if v in pick]
    R3 = [f"{b}_R3" for b in best]
    R, Bd = load(sets0 + R3)
    L += ["## Headline", ""] + HEAD
    for sp in ("lso", "r2o", "cv5"):
        L += main_rows(R, Bd, sp, ["ref"] + best)
    L += ["", "## All triggers, budget 50", ""] + HEAD
    for sp in ("lso", "r2o", "cv5"):
        L += main_rows(R, Bd, sp, [f"{v}_{t}" for v in ("nb", "all") for t in TRIGS if f"{v}_{t}" not in best])
    L += ["", "## How often it fires (share of all episodes; closer/same/further/outside/onto the optimum = share of fired, L1 distance)", "",
          "asked far = asked where the true offset is 2+ on some knob; precision = share of fired that were asked far; recall = share of asked-far that fired.", "",
          "| split | setting | asked | asked far | fired | precision | recall | closer | same | further | outside | lands on optimum |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sp in ("lso", "r2o", "cv5"):
        for st in [f"{v}_{t}" for v in ("nb", "all") for t in TRIGS]:
            if have(R, sp, st):
                L.append(fire_rows(R, sp, st))
    L += ["", "## By landing error (L1 steps of the first jump)", "",
          "| split | setting | landing | share | ref exact / images | setting exact / images | points | images | fired |", "|---|---|---|---|---|---|---|---|---|"]
    for sp in ("lso", "r2o", "cv5"):
        for st in best:
            if have(R, sp, st):
                L += landing_rows(R, sp, st)
    L += ["", "## With J4's walk limit R = 3", ""] + HEAD
    for sp in ("lso", "r2o", "cv5"):
        L += main_rows(R, Bd, sp, ["ref_R3"] + R3)
    L += ["", "Against ref_R3 (does the re-jump add to the walk limit?):", ""] + HEAD
    for sp in ("lso", "r2o", "cv5"):
        L += [r for r in main_rows(R, Bd, sp, ["ref_R3"] + R3, ref="ref_R3")]
    L += ["", "## Entry rule (lso AND r2o vs ref: points >= -0.5, images lower, no volume < -5 points)", ""]
    for st in best + R3 + ["ref_R3"]:
        e = entry(R, st)
        if e:
            L.append(f"- {st}: {'PASSES' if all(x[0] for x in e.values()) else 'FAILS'} ("
                     + "; ".join(f"{sp} {x[1]:+.2f} points, {x[2]:+.2f} images, worst volume {x[3]:+.1f}" for sp, x in e.items()) + ")")
    L += ["", "## Groups (lso)", "", "| setting | raster 01-13 | outward 14-40 | choosing days |", "|---|---|---|---|"]
    for st in ["ref"] + best + ["ref_R3"] + R3:
        if have(R, "lso", st):
            g = [stats(R["lso"][st], None, vs) for vs in (RASTER, OUTWARD, CV)]
            L.append(f"| {st} | " + " | ".join(f"{o['exact']:.1f}% / {o['img']:.2f}" for o in g) + " |")
    txt = "\n".join(L)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    for sp in ("cv5", "lso", "r2o"):
        d = {}
        for st in ["ref"] + best + ["ref_R3"] + R3:
            if not have(R, sp, st):
                continue
            for v in ALL:
                d[f"{st}|50|{v}"] = R[sp][st][v]
                if havb(Bd, sp, st):
                    for B in (25, 20, 15, 12, 10):
                        d[f"{st}|{B}|{v}"] = Bd[sp][st][B][v]
        if d:
            np.savez_compressed(OUT / f"{sp}.npz", **d)
    print(f"saved {OUT}/{{cv5,lso,r2o}}.npz")


if __name__ == "__main__":
    report()
