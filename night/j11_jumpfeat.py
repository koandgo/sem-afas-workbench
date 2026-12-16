"""J11 what should the jump model see?  The clean jump lands exactly 29% of the time under the 5 folds but 14% when whole
acquisition days are held out, so it leans on session-specific appearance.  Probe-minus-start differences cancel the
specimen; the start image's own spectrum does not.  This job retrains the cross-probe jump with less and less of the
start image's absolute features, plus a longer-trained variant, under both splits."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j11_jumpfeat"
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
LVO = {"fin": "ring", "crit": "lv", "pair": None}
ARMS = {"clean": "Full start image (135 clean features) + probe differences (current clean jump)",
        "shape": "Start image: only ellipse terms, cut-off and normalised variance (18 features) + probe differences",
        "shapelite": "Start image: only ellipse terms (16 features) + probe differences",
        "diffonly": "Probe differences only (nothing about the start image itself)"}


def main():
    arms = list(ARMS)
    L.s1_run("cv5", ["cross2"], arms, workers=8)
    L.s1_run("lso", ["cross2"], arms, workers=8)
    L.s1_run("cv5", ["cross2"], ["clean"], it=600, tag="_it600", workers=8)
    L.s1_run("lso", ["cross2"], ["clean"], it=600, tag="_it600", workers=8)
    L.pair_run("cv5", ["clean"]); L.pair_run("lso", ["clean"])
    rk = (L.OUT / "j06_ranker" / "crit_vol_01.npz").exists()
    cfgs, names = [], []
    for a in arms + ["clean_it600"]:
        arm, tag = ("clean", "_it600") if a == "clean_it600" else (a, "")
        for sch in ("cv5", "lso"):
            cfgs.append((f"{a}|{sch}|lv", sch, "cross2", arm, tag, "clean", LVO, 50))
            if rk:
                cfgs.append((f"{a}|{sch}|rk", sch, "cross2", arm, tag, "clean", {**REF, "pair": "pp_rank" if sch == "cv5" else "pp_ranklso"}, 50))
    res = L.replay(cfgs, critf=str(L.OUT / "j06_ranker" / "crit_{v}.npz") if rk else None, tag="jump-feature replay")
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", S)
    names = {**ARMS, "clean_it600": "Full start image, three times more boosting rounds (600)"}
    body = "Same six probes at ±2, same finishers; only the inputs of the jump model change. \"Days held out\" means no volume from the test volume's acquisition day was in training.\n\n**Where the jump lands:**\n\n"
    rows = []
    for a in names:
        arm, tag = ("clean", "_it600") if a == "clean_it600" else (a, "")
        c, l = L.landing_stats(L.s1_load("cv5", "cross2", arm, tag)), L.landing_stats(L.s1_load("lso", "cross2", arm, tag))
        rows.append([names[a], L.pct(c["exact"]), L.pct(c["w1"]), L.pct(c["w2"]), L.pct(l["exact"]), L.pct(l["w1"]), L.pct(l["w2"])])
    body += L.md_table(["Jump model input", "Lands exactly (5 folds)", "Within 1 (5 folds)", "Within 2 (5 folds)", "Lands exactly (days held out)", "Within 1 (days held out)", "Within 2 (days held out)"], rows)
    body += "\n**End to end.** Finish A = sharpness only, full ring. Finish B = sharper AND the learned clean ranker agrees (above 0.2), full ring.\n\n"
    rows = []
    for a in names:
        r = [names[a]]
        for fin in ("lv", "rk"):
            for sch in ("cv5", "lso"):
                k = f"{a}|{sch}|{fin}"
                r += [f"{L.pct(S[k]['exact'])} / {S[k]['images']:.2f}"] if k in S else ["n/a"]
        if f"{a}|lso|lv" in res and a != "clean":
            d = L.boot_diff(res[f"{a}|lso|lv"], res["clean|lso|lv"])
            r.append(f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})")
        else:
            r.append("reference")
        rows.append(r)
    body += L.md_table(["Jump model input", "Finish A, 5 folds (success / images)", "Finish A, days held out", "Finish B, 5 folds", "Finish B, days held out", "Change vs full start image, finish A, days held out (points, 95% interval)"], rows)
    body += "\nIf a slimmer input loses little under the 5 folds and gains with days held out, the full start image was being used to recognise the session rather than to measure the offset.\n"
    L.write_section(JOB, 3, "What the jump model should see (J11)", body)


if __name__ == "__main__":
    main()
