"""J8: adaptive policy E = C, but complete the cross at the start when C's first estimate says the start is far.

    python night2/j8_adaptive.py [--split cv5] [--check vol_15]

E: start + focus +-2 (3 images).  u1 = C's stage-1 estimate (P2's model, night2/out/p2/p2_<split>_C.npz, U[:, 0]).
If trigger T fires on u1: take the four stigmator +-2 probes at the start (the cross, 7 images), jump with J1's cross
model, reorder finish  == P3's 'ref' episode.  Otherwise continue exactly as C == P3's 'C' episode.
Triggers (fixed menu; on the ROUNDED estimated move m = rint(u1), i.e. the move C would make):
  T1k  max |m| over the three knobs >= k, k in 2, 3, 4
  T2k  max(|m_x|, |m_y|) (stigmators) >= k, k in 2, 3
The trigger reads only the stage model's own output.  The finish of each episode depends only on that episode's own
state (models predict row by row), so E's episode equals P3's ref or C episode exactly: E is assembled from P3's saved
episodes (all budgets are P3's true reruns).  --check re-simulates one volume with the mixed start to confirm this.
Choice rule (choosing days only): among triggers with exact within 0.5 points of reorder, the fewest mean images.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import j1_baseline as J1   # noqa: E402
import p3_report as R3     # noqa: E402

OUT = HERE / "out" / "j8"
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING = J1.ALL, J1.RASTER, J1.OUTWARD, J1.DAY_OF, J1.CHOOSING
CHOOSE = [v for v in ALL if DAY_OF[v] in CHOOSING]
TRIG = {"T1_2": (0, 2), "T1_3": (0, 3), "T1_4": (0, 4), "T2_2": (1, 2), "T2_3": (1, 3)}
BUD = ["50", "25", "20", "15", "12", "10"]
T0 = time.time()


def say(msg, frac=None):
    el = time.time() - T0
    left = f", ~{el / frac * (1 - frac):.0f}s left" if frac else ""
    print(f"[j8 {el:6.1f}s{left}] {msg}", flush=True)


def fire(u, trig):
    m = np.abs(np.rint(u)).astype(int)
    kind, k = TRIG[trig]
    return (m.max(1) if kind == 0 else m[:, 1:].max(1)) >= k


def build(split):
    R = R3.load(split)
    zc = np.load(HERE / "out" / "p2" / f"p2_{split}_C.npz")
    U1 = {v: zc[f"{v}|U"][:, 0, :] for v in ALL}
    for v in ALL:
        assert np.array_equal(zc[f"{v}|s"], R3.J1_starts(v)), v
        assert len(R["ref"]["50"][v]) == len(U1[v])
    F = {}
    for i, tr in enumerate(TRIG):
        for wl in ("", "_R3"):
            name = f"E{tr}{wl}"
            R[name] = {}
            for B in BUD + ["mf"]:
                R[name][B] = {}
                for v in ALL:
                    f = fire(U1[v], tr)
                    a, c = R["ref" + wl][B][v], R["C" + wl][B][v]
                    R[name][B][v] = np.where(f.reshape(-1, *([1] * (a.ndim - 1))), a, c)
            F[name] = {v: fire(U1[v], tr) for v in ALL}
        say(f"assembled trigger {tr}", (i + 1) / len(TRIG) * 0.5)
    return R, F, U1


def check(split, v, trig):
    """Re-simulate one volume with E's mixed start; must equal the assembled episode arrays."""
    import env
    import p3_e2e as P3
    t = env.table(v)
    z = np.load(P3.dump_dir(split) / f"{v}.npz")
    s, u, P = z["s"], z["u"], z["P"]
    tr = [tr for nm, tr, vv in P3.units(split) if vv == v][0]
    models = P3.load_dir(tr)
    ir, _ = P3.init_cross(t, s, u)
    zz = np.load(HERE / "out" / "p2" / f"p2_{split}_C.npz")
    V = {w: zz[f"{v}|{w}"] for w in ("imgs", "taken", "landing", "U")}
    ic, _ = P3.init_policy(t, V, "C")
    f = fire(V["U"][:, 0, :], trig)
    mix = tuple([ir[j][i] if f[i] else ic[j][i] for i in range(len(s))] for j in range(5))
    mix = (mix[0], mix[1], np.array(mix[2]), mix[3], mix[4])
    ok, n = P3.simulate(t, P, models, P3.copy_init(mix), max_steps=50)
    return ok, n, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="cv5")
    ap.add_argument("--check", default=None)
    a = ap.parse_args()
    sp = a.split
    OUT.mkdir(parents=True, exist_ok=True)
    L = []
    pr = lambda x="": (print(x, flush=True), L.append(x))
    R, F, U1 = build(sp)
    names = {"ref": "reorder (J1 B)", "C": "C + reorder", "ref_R3": "reorder, walk limit 3", "C_R3": "C + reorder, walk limit 3"}
    for tr in TRIG:
        names[f"E{tr}"] = f"E {tr}"; names[f"E{tr}_R3"] = f"E {tr}, walk limit 3"
    # reference reproduction
    d_ref, d_c = R3.summ(R, "ref", ALL), R3.summ(R, "C", ALL)
    say(f"reference: reorder {d_ref['exact']:.2f}% / {d_ref['mean']:.3f}; C + reorder {d_c['exact']:.2f}% / {d_c['mean']:.3f}", 0.55)
    # choice on choosing days
    rc = R3.summ(R, "ref", CHOOSE)
    pr(f"\n## {sp}: trigger choice on choosing days (03-29, 08-24, 10-08, 10-31), reorder there {rc['exact']:.2f}% / {rc['mean']:.2f} images\n")
    pr("| trigger | exact (choosing) | vs reorder | images (choosing) | eligible (>= -0.5) |")
    pr("|---|---|---|---|---|")
    elig = []
    for tr in TRIG:
        d = R3.summ(R, f"E{tr}", CHOOSE)
        ok = d["exact"] - rc["exact"] >= -0.5
        if ok:
            elig.append((d["mean"], tr))
        pr(f"| {tr} | {d['exact']:.2f}% | {d['exact'] - rc['exact']:+.2f} | {d['mean']:.2f} | {'yes' if ok else 'no'} |")
    chosen = min(elig)[1] if elig else None
    pr(f"\nChosen trigger: {chosen or 'none eligible'}")
    say("choice done", 0.65)
    # headline table, all 40 volumes
    rows = ["ref", "C"] + [f"E{tr}" for tr in TRIG] + (["ref_R3", "C_R3", f"E{chosen}_R3"] if chosen else ["ref_R3", "C_R3"])
    pr(f"\n## {sp}: all 40 volumes, {sum(len(R['ref']['50'][v]) for v in ALL)} starts (budgets: P3's true reruns)\n")
    pr("| controller | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | fired | exact vs reorder (95%) | images vs reorder (95%) | vols < -5 |")
    pr("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for j, c in enumerate(rows):
        d = R3.summ(R, c, ALL)
        fr = f"{100 * np.concatenate([F[c][v] for v in ALL]).mean():.1f}%" if c in F else ("100%" if c.startswith("ref") else "0%")
        base = "ref_R3" if c.endswith("_R3") and False else "ref"
        b = "| |" if c == "ref" else "| {:+.2f} ({:+.2f} to {:+.2f}) | {:+.2f} ({:+.2f} to {:+.2f}) |".format(*R3.boot(R, c, base, ALL))
        nl = sum(x < -5 for x in R3.vol_changes(R, c, "ref", ALL).values())
        pr(f"| {names[c]} | {d['exact']:.2f}% | {d['mean']:.2f} / {d['p90']:.0f} | {d['w1']:.1f}% | {d['w2']:.1f}% | "
           + " | ".join(f"{d[f'b{B}']:.1f}%" for B in R3.BUD) + f" | {fr} {b} {nl} |")
        say(f"row {c}", 0.65 + 0.3 * (j + 1) / len(rows))
    pr("\nAll differences against reorder (J1 B, no walk limit), paired on identical starts, 95% interval from resampling volumes.")
    pr("\nGroups (exact / mean images):\n")
    pr("| controller | raster 01-13 | outward 14-40 | choosing days |")
    pr("|---|---|---|---|")
    for c in rows:
        pr(f"| {names[c]} | " + " | ".join(f"{R3.summ(R, c, vs)['exact']:.1f}% / {R3.summ(R, c, vs)['mean']:.2f}" for vs in (RASTER, OUTWARD, CHOOSE)) + " |")
    pr("\nPer volume, exact change against reorder (|change| > 2 points; * = scoring day, number withheld):\n")
    for c in rows[1:]:
        dv = R3.vol_changes(R, c, "ref", ALL)
        big = sorted([(d, v) for v, d in dv.items() if abs(d) > 2])
        pr(f"- {names[c]}: " + (", ".join(R3.vtxt(v, d) for d, v in big) or "none") + f"; volumes losing > 5: {sum(d < -5 for d in dv.values())}")
    sd = np.abs(np.concatenate([R3.J1_starts(v) for v in ALL])).max(1)
    pr("\nBy start distance (exact / mean images; fired share for E):\n")
    show = ["ref", "C"] + ([f"E{chosen}"] if chosen else [])
    pr("| start distance | n | " + " | ".join(names[c] for c in show) + " | fired |")
    pr("|---|---|" + "---|" * (len(show) + 1))
    fa = np.concatenate([F[f"E{chosen}"][v] for v in ALL]) if chosen else None
    for k in range(6):
        m = sd == k
        if m.any():
            pr(f"| {k} | {int(m.sum())} | " + " | ".join(f"{R3.summ(R, c, ALL, m)['exact']:.1f}% / {R3.summ(R, c, ALL, m)['mean']:.2f}" for c in show)
               + (f" | {100 * fa[m].mean():.0f}% |" if chosen else " | |"))
    if chosen:
        b = R3.boot(R, f"E{chosen}", "ref", ALL)
        nl = sum(x < -5 for x in R3.vol_changes(R, f"E{chosen}", "ref", ALL).values())
        ok = b[0] >= -0.5 and b[3] < 0 and nl == 0
        pr(f"\nRule for {sp} (loses at most 0.5 points, fewer images, no volume losing > 5): {'PASS' if ok else 'FAIL'}: "
           f"{-b[3]:.2f} images saved, {-b[0]:+.2f} points lost, {nl} volumes losing > 5.")
        d = {}
        for c in (f"E{chosen}", f"E{chosen}_R3"):
            for B in BUD + ["mf"]:
                for v in ALL:
                    d[f"{c}|{B}|{v}"] = R[c][B][v]
            for v in ALL:
                d[f"{c}|fired|{v}"] = F[c][v]
        np.savez_compressed(OUT / f"{sp}_E.npz", **d)
    (OUT / f"report_{sp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    say("report written", 1.0)
    if a.check and chosen:
        say(f"check: re-simulating {a.check} with E {chosen}'s mixed start (about 1 min)")
        ok, n, f = check(sp, a.check, chosen)
        A = R[f"E{chosen}"]["50"][a.check]
        say(f"check {a.check}: identical success {np.array_equal(ok, A[:, 0])}, identical images {np.array_equal(n, A[:, 1])}, fired {f.mean():.2f}")


if __name__ == "__main__":
    main()
