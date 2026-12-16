"""J02 probe patterns.  For 19 probe patterns: train the clean jump model (5 folds), measure where the jump lands, then run
the unchanged clean finisher end to end at 50 and 25 images.  Also: results by start-image type, and simple policies
that choose the pattern from the start image."""
import os
import sys
import numpy as np
import nlib as L
from nlib import env

JOB = "j02_patterns"
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
DESC = {
    "cross2": "±2 on focus, stig x, stig y (current)", "z2": "±2 focus only", "zp": "+2 focus only", "xy2": "±2 on both stigmators, no focus probe",
    "xy2_zp": "+2 focus, ±2 both stigmators", "z2_xp_yp": "±2 focus, +2 on each stigmator (one-sided)", "z2_xm_ym": "±2 focus, −2 on each stigmator (one-sided)",
    "zp_xp_yp": "+2 on each of the three knobs", "z2_x2_yp": "±2 focus, ±2 stig x, +2 stig y", "cross1": "±1 on all three knobs", "cross3": "±3 on all three knobs",
    "z2_xy3": "±2 focus, ±3 both stigmators", "z2_xy1": "±2 focus, ±1 both stigmators", "z3_xy2": "±3 focus, ±2 both stigmators",
    "z2_dd": "±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2)", "z2_d4": "±2 focus, four diagonal stigmator probes",
    "tetra": "four probes moving all three knobs at once (tetrahedron)", "zp_dd": "+2 focus, two diagonal stigmator probes", "cross2_dd": "current cross plus two diagonal stigmator probes",
}
ORDER = ["zp", "z2", "zp_dd", "zp_xp_yp", "tetra", "z2_dd", "xy2", "z2_xp_yp", "z2_xm_ym", "xy2_zp", "z2_x2_yp", "cross2", "z2_d4", "cross1", "z2_xy1", "z2_xy3", "z3_xy2", "cross3", "cross2_dd"]


def ell(F):
    h = F[:, 116:132]
    return np.sqrt(h[:, 0::2] ** 2 + h[:, 1::2] ** 2).mean(1)


def main():
    pats = ORDER if len(sys.argv) < 2 else sys.argv[1].split(",")
    L.s1_run("cv5", pats, ["clean"], workers=int(os.environ.get("NIGHT_W", 8)))
    L.pair_run("cv5", ["clean"], workers=int(os.environ.get("NIGHT_W", 8)))
    cfgs = [(f"{p}__{b}", "cv5", p, "clean", "", "clean", REF, b) for p in pats for b in (50, 25)]
    res = L.replay(cfgs, tag="pattern replay")
    S = {k: L.summ(v) for k, v in res.items()}
    np.savez_compressed(mk() / "R.npz", **{f"{k}__{v}": R for k, d in res.items() for v, R in d.items()})
    L.save_json(JOB, "summary.json", S)
    BASE = "cross2" if "cross2" in pats else pats[0]
    ref = res[f"{BASE}__50"]

    body = "Each pattern below is the set of probe images taken around the start before the jump. \"Images to landing\" counts the start, the probes and the landing image. All models are clean and trained per fold; the finish is the unchanged clean six-neighbour ring, so differences come from the probe stage only.\n\n"
    body += "**Where the jump lands.** Step-3 probes can fall outside the allowed area from an edge start, which ends the episode; \"probes legal\" is the share of starts where that does not happen, and the accuracy columns are for those starts only.\n\n"
    rows = []
    for p in pats:
        st = L.landing_stats(L.s1_load("cv5", p, "clean"))
        rows.append([DESC[p], len(L.PATTERNS[p]) + 2, L.pct(st["legal"]), L.pct(st["exact"]), L.pct(st["w1"]), L.pct(st["w2"])] + [L.pct(x, 0) for x in st["ax_exact"]])
    body += L.md_table(["Probe pattern", "Images to landing", "Probes legal", "Lands exactly", "Within 1 step", "Within 2 steps", "Focus exact", "Stig x exact", "Stig y exact"], rows)
    body += "\n**End to end with the same finish** (all starts; an illegal probe counts as a failure). The last column is the paired difference in exact success against the current cross, resampling volumes.\n\n"
    rows = []
    for p in pats:
        s50, s25 = S[f"{p}__50"], S[f"{p}__25"]
        d = L.boot_diff(res[f"{p}__50"], ref)
        rows.append([DESC[p], len(L.PATTERNS[p]) + 2, L.pct(s50["exact"]), L.pct(s50["weak8"]), L.pct(s50["other32"]), f"{s50['images']:.2f}", L.pct(s50["left"]), L.pct(s25["exact"]),
                     "reference" if p == BASE else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"])
    body += L.md_table(["Probe pattern", "Images to landing", "Exact success (50)", "Weak 8", "Other 32", "Mean images", "Left area", "Exact success (25 budget)", "Change vs current cross, points (95% interval)"], rows)
    body += "\nA pattern that saves probe images but lands worse makes the finish longer; \"Mean images\" is the net effect.\n"

    # ---- by start-image type
    starts = np.vstack([env.table(v).starts() for v in env.ALL_VOLS])
    F0 = np.vstack([env.table(v).F[env.table(v).rows(env.table(v).starts())] for v in env.ALL_VOLS])
    e, kc, sd = ell(F0), F0[:, 132], np.abs(starts).max(1)
    cat = lambda k: np.vstack([res[k][v] for v in env.ALL_VOLS])
    sel = [p for p in ["cross2", "zp", "z2_xp_yp", "xy2_zp", "z2_dd", "tetra", "z2", "z2_xy3", "cross3"] if p in pats]
    eq = np.quantile(e, [0.25, 0.5, 0.75])
    ebin = np.digitize(e, eq)
    body += "\n**By how distorted the start image looks** (ellipticity of the start image's spectrum, quartiles; quartile 1 = least elongated). Each cell: exact success / mean images.\n\n"
    body += L.md_table(["Start ellipticity"] + [DESC[p] for p in sel],
                       [[f"Quartile {q + 1}"] + [f"{L.pct((cat(p + '__50')[ebin == q, 0] == 0).mean())} / {cat(p + '__50')[ebin == q, 1].mean():.1f}" for p in sel] for q in range(4)])
    body += "\n**By true distance of the start from the optimum** (largest offset on any axis; not known to the controller, shown to see where each pattern breaks). Each cell: exact success / mean images.\n\n"
    body += L.md_table(["Start distance"] + [DESC[p] for p in sel],
                       [[d] + [f"{L.pct((cat(p + '__50')[sd == d, 0] == 0).mean())} / {cat(p + '__50')[sd == d, 1].mean():.1f}" for p in sel] for d in range(0, 6) if (sd == d).sum() > 50])

    # ---- start-conditioned policies (threshold = quantile of start ellipticity; an unsupervised statistic of start images)
    body += "\n**Choosing the pattern from the start image.** Policy: if the start image's ellipticity is above (or below) a cut, use pattern A, otherwise the current cross. Cuts are quartile boundaries of start ellipticity. This is exploratory: several policies were tried on the evaluation data.\n\n"
    rows = []
    base = cat(f"{BASE}__50")
    for A in [p for p in ["z2_xp_yp", "xy2_zp", "z2_dd", "tetra", "z2", "z2_xy3", "cross3", "z3_xy2"] if p in pats]:
        Ra = cat(A + "__50")
        for lab, m in [("most elongated quarter", ebin == 3), ("most elongated half", ebin >= 2), ("least elongated quarter", ebin == 0), ("least elongated half", ebin <= 1)]:
            mix = np.where(m[:, None], Ra, base)
            rows.append([DESC[A], lab, L.pct((mix[:, 0] == 0).mean()), f"{mix[:, 1].mean():.2f}", f"{100 * ((mix[:, 0] == 0).mean() - (base[:, 0] == 0).mean()):+.1f}", f"{mix[:, 1].mean() - base[:, 1].mean():+.2f}"])
    body += L.md_table(["Pattern A", "Used when the start image is in the", "Exact success", "Mean images", "Success change (points)", "Images change"], rows)
    best = np.zeros(len(base), bool)
    body += "\nUpper bound for any pattern-choosing rule: if an oracle picked, per episode, the cheapest pattern that succeeds among those in the first table, success would be {} at {:.2f} images.\n".format(
        L.pct(np.any([cat(p + "__50")[:, 0] == 0 for p in pats], 0).mean()),
        np.where(np.any([cat(p + "__50")[:, 0] == 0 for p in pats], 0), np.min([np.where(cat(p + "__50")[:, 0] == 0, cat(p + "__50")[:, 1], 99) for p in pats], 0), base[:, 1]).mean())
    q = None
    if "cross3" in pats:
        st3, st2 = L.landing_stats(L.s1_load("cv5", "cross3", "clean")), L.landing_stats(L.s1_load("cv5", "cross2", "clean"))
        q = ("### Step-3 probes and the lattice edge (J02)\n\nStep-3 probes are legal from only {} of starts. On those starts they land within one step {} of the time, against {} for step 2 over all starts. "
             "A rule that takes step 3 only when the start is predicted to be away from the edge would capture this, but it works by inferring the lattice edge (the optimum is always the lattice centre), so it was not built. "
             "The end-to-end rows above run step 3 blind and count the lost episodes.\n").format(L.pct(st3["legal"]), L.pct(st3["w1"]), L.pct(st2["w1"]))
    L.write_section(JOB, 2, "Probe patterns: fewer probes, one-sided probes, bigger steps, combined moves (J02)", body, quirks=q)


def mk():
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    return L.OUT / JOB


if __name__ == "__main__":
    main()
