"""J12 end-to-end frontier.  Crosses probe patterns with the better finishers found tonight, at several image budgets,
to answer: does a cheaper probe stage cost the finish more images than it saves, and what is the best success at each
budget?  5 folds for everything; whole-days-held-out repeat for the main patterns."""
import numpy as np
import nlib as L
from nlib import env
import j02_patterns as J2

JOB = "j12_frontier"
CRITF = str(L.OUT / "j06_ranker" / "crit_{v}.npz")
PATS = ["cross2", "xy2_zp", "z2_xp_yp", "z2_dd", "tetra", "zp_xp_yp", "z2", "cross2_dd", "z2_d4"]
LSO_PATS = ["cross2", "xy2_zp", "z2_xp_yp", "tetra"]
RK = {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.2, "need_sharper": True}
FINS = {"Sharpness only, full ring": {"fin": "ring", "crit": "lv", "pair": None},
        "Sharper AND ranker, full ring": RK,
        "Sharper AND ranker, one-sided ring (0.05)": {**RK, "skip_tau": 0.05},
        "Sharper AND ranker, one-sided ring (0.2)": {**RK, "skip_tau": 0.2},
        "Sharper AND ranker (0.1) + best diagonal": {**RK, "thr": 0.1, "diag": 2, "diag_k": 1}}
BUD = [12, 15, 20, 25, 30, 50]


def main():
    L.s1_run("cv5", PATS, ["clean"], workers=8)
    L.s1_run("lso", LSO_PATS, ["clean"], workers=8)
    L.pair_run("cv5", ["clean"]); L.pair_run("lso", ["clean"])
    cfgs = []
    for p in PATS:
        for fi, (fn, fc) in enumerate(FINS.items()):
            for b in BUD:
                cfgs.append((f"{p}|{fi}|cv5|{b}", "cv5", p, "clean", "", "clean", fc, b))
            if p in LSO_PATS:
                fl = {**fc, "pair": "pp_ranklso"} if fc.get("pair") == "pp_rank" else fc
                for b in (25, 50):
                    cfgs.append((f"{p}|{fi}|lso|{b}", "lso", p, "clean", "", "clean", fl, b))
    res = {}
    for k in range(0, len(cfgs), 30):
        res.update(L.replay(cfgs[k:k + 30], critf=CRITF, tag=f"frontier {k // 30 + 1}/{(len(cfgs) + 29) // 30}"))
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", S)
    fl = list(FINS)
    body = "Probe pattern × finish rule × image budget, all clean, all 40 volumes and every start. Each budget is a true rerun (the controller must return to its best position and stop within the budget).\n\n"
    body += "**Exact success at a 50-image budget / mean images** (5 folds):\n\n"
    body += L.md_table(["Probe pattern (images to landing)"] + fl, [[f"{J2.DESC[p]} ({len(L.PATTERNS[p]) + 2})"] + [f"{L.pct(S[f'{p}|{fi}|cv5|50']['exact'])} / {S[f'{p}|{fi}|cv5|50']['images']:.1f}" for fi in range(len(fl))] for p in PATS])
    body += "\n**Same, with whole acquisition days held out** (main patterns only):\n\n"
    body += L.md_table(["Probe pattern (images to landing)"] + fl, [[f"{J2.DESC[p]} ({len(L.PATTERNS[p]) + 2})"] + [f"{L.pct(S[f'{p}|{fi}|lso|50']['exact'])} / {S[f'{p}|{fi}|lso|50']['images']:.1f}" for fi in range(len(fl))] for p in LSO_PATS])
    body += "\n**Best exact success at each image budget** (5 folds; the best cell of a sweep is optimistic):\n\n"
    rows = []
    for b in BUD:
        best = sorted(((S[f"{p}|{fi}|cv5|{b}"]["exact"], p, fi) for p in PATS for fi in range(len(fl))), reverse=True)[:3]
        cur = S[f"cross2|1|cv5|{b}"]
        rows.append([b] + [f"{L.pct(e)}: {J2.DESC[p]}; {fl[fi]}" for e, p, fi in best] + [L.pct(S[f"cross2|0|cv5|{b}"]["exact"])])
    body += L.md_table(["Budget (images)", "Best", "Second", "Third", "Current cross + sharpness-only ring"], rows)
    body += "\n**Success against budget for the current cross and the cheapest useful patterns** (finish: sharper AND ranker, one-sided ring 0.05):\n\n"
    body += L.md_table(["Probe pattern"] + [f"{b} images" for b in BUD], [[J2.DESC[p]] + [L.pct(S[f"{p}|2|cv5|{b}"]["exact"]) for b in BUD] for p in PATS])
    body += "\n**Weak 8 / other 32 at 50 images** for the current cross under each finish: " + "; ".join(f"{fl[fi]}: {L.pct(S[f'cross2|{fi}|cv5|50']['weak8'])} / {L.pct(S[f'cross2|{fi}|cv5|50']['other32'])}" for fi in range(len(fl))) + ".\n"
    # paired: does a cheaper pattern pay with the best finisher?
    body += "\n**Does a cheaper probe stage pay?** Paired against the current cross with the same finish (sharper AND ranker, one-sided ring 0.05), 50-image budget:\n\n"
    rows = []
    for p in PATS[1:]:
        d = L.boot_diff(res[f"{p}|2|cv5|50"], res["cross2|2|cv5|50"])
        rows.append([J2.DESC[p], len(L.PATTERNS[p]) - 6, f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})", f"{d[3]:+.2f} ({d[4]:+.2f} to {d[5]:+.2f})"])
    body += L.md_table(["Probe pattern", "Probe images saved (−) or added (+)", "Change in exact success, points (95% interval)", "Net change in mean images (95% interval)"], rows)
    body += "\nIf the net change in images is smaller than the probe images saved, the finish is paying back part of the saving.\n"
    L.write_section(JOB, 5, "Success against images: probe pattern × finish × budget (J12)", body)


if __name__ == "__main__":
    main()
