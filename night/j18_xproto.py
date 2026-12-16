"""J18 cross-protocol control.  vol_01-13 were recorded in raster order; vol_14-40 were recorded optimum first, then
outward shell by shell.  In the second group "recorded earlier" and "closer to the optimum" are the same thing, so a
model could learn acquisition order instead of focus, and holding out days does not rule that out.  Here every learned
part is trained on one protocol and tested on the other.  Also adds a difference-only ranker."""
import numpy as np
import nlib as L
from nlib import env
import j06_ranker as J6

JOB = "j18_xproto"
SCH = [("cv5", "5 folds"), ("lso", "days held out"), ("xp", "other protocol only")]
RA, SH = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
GR = [("Raster-ordered volumes (vol_01 to vol_13)", RA), ("Shell-ordered volumes (vol_14 to vol_40)", SH)]
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}


def main():
    d = L.OUT / JOB
    d.mkdir(parents=True, exist_ok=True)
    for sch, _ in SCH:
        L.s1_run(sch, ["cross2"], ["clean", "diffonly"])
        L.pair_run(sch, ["clean"])
    tasks = [(sch, n, tr, va, g) for sch, _ in SCH for n, tr, va in L.splits(sch) for g in ("all", "diff")]
    T = {}
    for sch, g, out, info in L.pmap(J6.fit_task, tasks, 6, "rankers"):
        T.setdefault((sch, g), {}).update(out)
    for v in env.ALL_VOLS:
        np.savez(d / f"crit_{v}.npz", **{f"pp_{g}_{sch}": T[(sch, g)][v][0] for sch, _ in SCH for g in ("all", "diff")},
                 **{f"pp_{g}diag_{sch}": T[(sch, g)][v][1] for sch, _ in SCH for g in ("all", "diff")})
    RULES = [("A. Clean reference (whole-image jump, old pair check)", "clean", lambda s: REF),
             ("B. Difference-only jump + sharpness only", "diffonly", lambda s: {"fin": "ring", "crit": "lv", "pair": None}),
             ("C. Difference-only jump + sharper AND ranker (ranker sees the anchor image)", "diffonly", lambda s: {**REF, "pair": f"pp_all_{s}"}),
             ("D. Difference-only jump + sharper AND difference-only ranker", "diffonly", lambda s: {**REF, "pair": f"pp_diff_{s}"}),
             ("E. Difference-only jump + difference-only ranker alone (above 0.5)", "diffonly", lambda s: {**REF, "pair": f"pp_diff_{s}", "thr": 0.5, "need_sharper": False}),
             ("F. Difference-only jump + ranker (anchor image) alone (above 0.5)", "diffonly", lambda s: {**REF, "pair": f"pp_all_{s}", "thr": 0.5, "need_sharper": False})]
    cfgs = [(f"{i}|{sch}", sch, "cross2", arm, "", "clean", f(sch), 50) for i, (_, arm, f) in enumerate(RULES) for sch, _ in SCH]
    res = L.replay(cfgs, critf=str(d / "crit_{v}.npz"), tag="cross-protocol replay")
    np.savez_compressed(d / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    body = ("**Why.** In vol_14 to vol_40 the optimum was recorded first and the rest outward, shell by shell; in vol_01 to vol_13 the frames were recorded in raster order. In the first group anything that drifts with time (brightness, noise, contamination) also tells how close a frame is to the optimum. "
            "Holding out days does not remove this: a model can learn it on one shell-ordered day and use it on another. So here each learned part is trained only on volumes of the *other* protocol. "
            "The \"other protocol only\" column for shell-ordered volumes is the one that cannot use acquisition order: its models were trained on 13 raster-ordered volumes. "
            "It also has far less and different training data (13 volumes from two days, all with the small lattice), so a drop there can have two causes; no drop is the clean result.\n\n")
    body += "**The jump: lands exactly / within 1 step.**\n\n"
    rows = []
    for arm, lab in (("clean", "Whole-image jump"), ("diffonly", "Difference-only jump")):
        for gl, vs in GR:
            r = [lab, gl]
            for sch, _ in SCH:
                st = L.landing_stats(L.s1_load(sch, "cross2", arm), vs)
                r.append(f"{L.pct(st['exact'])} / {L.pct(st['w1'])}")
            rows.append(r)
    body += L.md_table(["Jump model", "Test volumes"] + [f"Trained: {l}" for _, l in SCH], rows)
    body += "\n**Image comparison: share of adjacent pairs near the optimum ranked correctly** (mean over volumes).\n\n"
    rows = []
    for gl, vs in GR:
        rows.append(["Sharpness (no training)", gl] + [L.pct(np.mean([J6.vol_metrics(v, None)["acc"] for v in vs]))] * 3)
        for g, lab in (("all", "Ranker that sees the anchor image"), ("diff", "Difference-only ranker")):
            rows.append([lab, gl] + [L.pct(np.mean([J6.vol_metrics(v, T[(sch, g)][v][0])["acc"] for v in vs])) for sch, _ in SCH])
    body += L.md_table(["Comparison", "Test volumes"] + [f"Trained: {l}" for _, l in SCH], rows)
    body += "\n**End to end: exact success / mean images.**\n\n"
    rows = []
    summ = {}
    for i, (n, _, _) in enumerate(RULES):
        for gl, vs in GR:
            r = [n, gl]
            for sch, _ in SCH:
                S = L.summ({v: res[f"{i}|{sch}"][v] for v in vs})
                summ[f"{i}|{sch}|{gl[:6]}"] = {"exact": S["exact"], "images": S["images"]}
                r.append(f"{L.pct(S['exact'])} / {S['images']:.2f}")
            rows.append(r)
    body += L.md_table(["Controller", "Test volumes"] + [f"Trained: {l}" for _, l in SCH], rows)
    body += "\n**All 40 volumes** (for the 5 folds and days held out; the cross-protocol column mixes the two directions):\n\n"
    body += L.md_table(["Controller"] + [f"Trained: {l}" for _, l in SCH], [[n] + [f"{L.pct(L.summ(res[f'{i}|{sch}'])['exact'])} / {L.summ(res[f'{i}|{sch}'])['images']:.2f}" for sch, _ in SCH] for i, (n, _, _) in enumerate(RULES)])
    hard = ["vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_36", "vol_38"]
    body += "\n**Hard shell-ordered volumes, controller D, exact success:** " + "; ".join(f"{v}: {L.pct((res['3|cv5'][v][:, 0] == 0).mean(), 0)} (5 folds), {L.pct((res['3|lso'][v][:, 0] == 0).mean(), 0)} (day held out), {L.pct((res['3|xp'][v][:, 0] == 0).mean(), 0)} (raster-trained)" for v in hard) + ".\n"
    L.save_json(JOB, "summary.json", summ)
    L.write_section(JOB, 1, "Cross-protocol control: does anything learn acquisition order? (J18)", body)


if __name__ == "__main__":
    main()
