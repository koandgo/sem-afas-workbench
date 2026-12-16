"""J25 the pixel network combined with the stencil second opinion.  Two settings: the 5 folds (all 40 volumes) and
the cross-protocol control (everything trained on the 13 raster-ordered volumes, tested on the 27 shell-ordered)."""
import numpy as np
import nlib as L
from nlib import env
import j16b_stencil3 as JB
import j22_final as F

JOB = "j25_pixstencil"
G = L.OUT / "g01_pixrank"
B = {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.5, "need_sharper": False}
RULES = [("Sharper AND feature ranker above 0.2 (reference)", "rank", {**B, "thr": 0.2, "need_sharper": True}),
         ("Sharper AND pixel network above 0.5", "cnn", {**B, "need_sharper": True}),
         ("Sharper AND mean of pixel network and feature ranker above 0.5", "mean", {**B, "need_sharper": True}),
         ("Sharper AND mean of pixel network and feature ranker above 0.2", "mean", {**B, "thr": 0.2, "need_sharper": True}),
         ("Mean of pixel network and feature ranker above 0.5, alone", "mean", B),
         ("Pixel network above 0.5, alone", "cnn", B)]
SCH = [("cv5", "5 folds, all 40 volumes; feature ranker is the order-blind difference-only one, pixel network is the ordinary 5-fold one (NOT order-controlled)"),
       ("xp", "Cross-protocol control: jump, feature ranker, pixel network and stencil all trained only on the 13 raster-ordered volumes; tested on the 27 shell-ordered volumes")]


def ep_task(task):
    v, sch, preds = task
    starts = env.table(v).starts()
    fold = {x: n for n, tr, va in L.splits("cv5") for x in va}
    if sch == "cv5":
        rank = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")["pp_diff_ob_cv5"].astype(float)
        cnn = np.load(G / f"crit_cv5_{fold[v]}_{v}.npz")["pp_cnn"].astype(float)
    else:
        rank = np.load(L.OUT / "j18_xproto" / f"crit_{v}.npz")["pp_diff_xp"].astype(float)
        cnn = np.load(G / f"crit_xp_raster_{v}.npz")["pp_cnn"].astype(float)
    tabs = {"rank": rank, "cnn": cnn, "mean": (rank + cnn) / 2}
    U = L.s1_load(sch, "cross2", "diffonly")[v]
    out = {}
    for ri, (_, tk, cfg) in enumerate(RULES):
        V = L.Vol(v, {"pp_rank": tabs[tk]})
        for sten in (False, True):
            R = np.zeros((len(starts), 12), np.int16)
            for i, s in enumerate(starts):
                R[i] = F.run_ep(V, s, U[i], preds, L.PATTERNS["cross2"], cfg, sten, 50)
            out[f"{ri}|{int(sten)}|{sch}"] = R
    return v, out


def main():
    L.s1_run("xp", ["cross2"], ["diffonly"])
    tasks = [(sch, name, tr, va, "reg2", ax) for sch, _ in SCH for name, tr, va in L.splits(sch) for ax in range(3)]
    preds = {}
    for sch, mk, ax, out, n in L.pmap(JB.fit_task, tasks, 8, "stencil models"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(sch, np.full((len(p), 3), np.nan))[:, ax] = p
    vols = {"cv5": env.ALL_VOLS, "xp": F.SH}
    res = {}
    for v, d in L.pmap(ep_task, [(v, sch, preds[v][sch]) for sch, _ in SCH for v in vols[sch]], 12, "pixel + stencil episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", S)
    body = ("Does the pixel network still help once the stencil second opinion is in the finish? Jump: difference-only. \"Stencil\" = the second opinion after the ring, as in the final frontier (J22). "
            "The change columns compare with the reference rule in the same column on identical episodes.\n\n")
    for sch, lab in SCH:
        body += f"**{lab}:**\n\n"
        rows = []
        for ri, (rl, _, _) in enumerate(RULES):
            r = [rl]
            for st in (0, 1):
                k = f"{ri}|{st}|{sch}"
                r.append(f"{L.pct(S[k]['exact'])} / {S[k]['images']:.2f}")
                if ri:
                    dd = L.boot_diff(res[k], res[f"0|{st}|{sch}"])
                    r.append(f"{100 * dd[0]:+.1f} ({100 * dd[1]:+.1f} to {100 * dd[2]:+.1f}) / {dd[3]:+.2f}")
                else:
                    r.append("reference")
            r += [L.pct(S[f"{ri}|1|{sch}"]["weak8"]), L.pct(S[f"{ri}|1|{sch}"]["other32"])]
            rows.append(r)
        body += L.md_table(["Comparison rule in the ring", "No stencil: exact success / images", "Change vs reference: points (95% interval) / images", "With stencil: exact success / images", "Change vs reference (with stencil)", "Weak 8 (with stencil)", "Other volumes (with stencil)"], rows) + "\n"
    hard = ["vol_10", "vol_14", "vol_16", "vol_17", "vol_21", "vol_24", "vol_36", "vol_38"]
    rows = []
    for v in hard:
        r = [v]
        for sch, _ in SCH:
            for ri in (0, 2):
                k = f"{ri}|1|{sch}"
                r.append(L.pct(S[k]["per_volume"][v], 0) if v in S[k]["per_volume"] else "-")
        rows.append(r)
    body += "**Hard volumes, with stencil:**\n\n" + L.md_table(["Volume", "Reference, 5 folds", "Sharper AND mean 0.5, 5 folds", "Reference, cross-protocol", "Sharper AND mean 0.5, cross-protocol"], rows)
    body += "\nThe 5-fold pixel network is not order-controlled, so only the cross-protocol block is free of the acquisition-order quirk. The cross-protocol models train on 13 volumes, so their absolute level is low; the comparison within the block is what matters. Replay only.\n"
    L.write_section(JOB, 6, "Pixel network combined with the stencil second opinion (J25)", body)


if __name__ == "__main__":
    main()
