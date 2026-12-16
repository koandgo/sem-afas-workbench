"""J20 order-blind ranker.  In vol_14-40 the frames were recorded from the optimum outward, so across acquisition
shells "recorded earlier" = "closer".  Here the ranker is trained without that: in shell-ordered training volumes only
pairs INSIDE one shell are used (recording order says nothing about distance there); raster-ordered volumes contribute
all their pairs.  The test is unchanged (all pairs, all volumes)."""
import numpy as np
import nlib as L
from nlib import env
import j06_ranker as J6
import j19_order as J19

JOB = "j20_orderblind"
SCH = [("cv5", "5 folds"), ("lso", "days held out")]
GRP = [("all", "Ranker (sees the anchor image)"), ("all_ob", "Ranker (sees the anchor image), order-blind training"), ("diff", "Difference-only ranker"), ("diff_ob", "Difference-only ranker, order-blind training")]
RA, SH = J19.RA, J19.SH
GR = [("Raster-ordered (vol_01 to vol_13)", RA), ("Shell-ordered (vol_14 to vol_40)", SH)]
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}


def main():
    d = L.OUT / JOB
    d.mkdir(parents=True, exist_ok=True)
    tasks = [(sch, n, tr, va, g) for sch, _ in SCH for n, tr, va in L.splits(sch) for g, _ in GRP]
    T = {}
    for sch, g, out, info in L.pmap(J6.fit_task, tasks, 6, "rankers"):
        T.setdefault((sch, g), {}).update(out)
    for v in env.ALL_VOLS:
        np.savez(d / f"crit_{v}.npz", **{f"pp_{g}_{sch}": T[(sch, g)][v][0] for sch, _ in SCH for g, _ in GRP})
    body = ("**Why.** The acquisition-order control (J19) could not rule out that rankers trained on shell-ordered volumes use recording order for pairs in different shells. "
            "This job removes the possibility at training time: in the shell-ordered training volumes only pairs inside one acquisition shell are used, where order carries no distance information. "
            "If an order-blind ranker still ranks cross-shell pairs well in held-out shell-ordered volumes, the ranker's skill there is real. If it drops to the level of sharpness, the earlier cross-shell accuracy came from recording order (or from drift that goes with it).\n\n"
            "**Pair accuracy near the optimum** (adjacent pairs, first frame within 2 steps):\n\n")
    rows = []
    for gl, vs in GR:
        P = {v: J19.pairs(v) for v in vs}

        def acc(pred):
            sc, sd, x = [], [], []
            for v in vs:
                rA, rB, ax, si, closer, conc, same = P[v]
                hit = pred(v, rA, rB, ax, si) == closer
                sc.append(hit[conc & same]); sd.append(hit[(~conc) & same]); x.append(hit[~same])
            return [L.pct(np.concatenate(k).mean()) for k in (sc, sd, x)]
        rows.append([gl, "Sharpness, no training", "-"] + acc(lambda v, rA, rB, ax, si: env.table(v).F[rB, L.LV] > env.table(v).F[rA, L.LV]))
        for g, lab in GRP:
            for sch, sl in SCH:
                rows.append([gl, lab, sl] + acc(lambda v, rA, rB, ax, si: T[(sch, g)][v][0][rA, ax, si] > 0.5))
    body += L.md_table(["Test volumes", "Comparison", "Training split", "Same shell: correct when the closer frame was recorded earlier", "Same shell: correct when recorded later", "Different shells: correct"], rows)
    RULES = [("Sharpness only", lambda s: {"fin": "ring", "crit": "lv", "pair": None})]
    for g, lab in GRP:
        RULES.append((f"Sharper AND {lab[0].lower() + lab[1:]} above 0.2", (lambda g: lambda s: {**REF, "pair": f"pp_{g}_{s}"})(g)))
    for g, lab in GRP[1::2]:
        RULES.append((f"{lab} alone above 0.5", (lambda g: lambda s: {**REF, "pair": f"pp_{g}_{s}", "thr": 0.5, "need_sharper": False})(g)))
    cfgs = [(f"{i}|{sch}", sch, "cross2", "diffonly", "", "clean", f(sch), 50) for i, (_, f) in enumerate(RULES) for sch, _ in SCH]
    res = L.replay(cfgs, critf=str(d / "crit_{v}.npz"), tag="order-blind replay")
    np.savez_compressed(d / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    body += "\n**End to end** (difference-only jump, six-neighbour ring; exact success / mean images). The jump model is unchanged here and has no order-blind version.\n\n"
    rows, summ = [], {}
    for i, (n, _) in enumerate(RULES):
        r = [n]
        for sch, _ in SCH:
            for gl, vs in [("all", env.ALL_VOLS)] + GR:
                S = L.summ({v: res[f"{i}|{sch}"][v] for v in vs})
                summ[f"{i}|{sch}|{gl[:6]}"] = {"exact": S["exact"], "images": S["images"]}
                r.append(f"{L.pct(S['exact'])} / {S['images']:.2f}")
        rows.append(r)
    body += L.md_table(["Finish rule"] + [f"{g} ({sl})" for _, sl in SCH for g in ("All 40", "Raster-ordered 13", "Shell-ordered 27")], rows)
    hard = ["vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_36", "vol_38"]
    body += "\n**Hard shell-ordered volumes, exact success (5 folds):** " + "; ".join(f"{v}: ranker {L.pct((res['1|cv5'][v][:, 0] == 0).mean(), 0)}, order-blind ranker {L.pct((res['2|cv5'][v][:, 0] == 0).mean(), 0)}, sharpness only {L.pct((res['0|cv5'][v][:, 0] == 0).mean(), 0)}" for v in hard) + ".\n"
    L.save_json(JOB, "summary.json", {"rules": [r[0] for r in RULES], "S": summ})
    L.write_section(JOB, 1, "Order-blind ranker: trained without the acquisition-order shortcut (J20)", body)


if __name__ == "__main__":
    main()
