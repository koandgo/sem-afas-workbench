"""J16c controls for the second stencil.  (1) Where does its gain come from: raster-ordered or shell-ordered volumes?
(2) Cross-protocol: jump, ranker and stencil trained only on the other acquisition protocol.  (3) The stencil combined
with the ORDER-BLIND ranker.  The stencil itself cannot be trained order-blind: a centre and its six neighbours always
span two acquisition shells."""
import numpy as np
import nlib as L
from nlib import env
import j16_stencil2 as J
import j16b_stencil3 as JB

JOB = "j16c_stencilctl"
RA, SH = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
SCH = [("cv5", "5 folds"), ("lso", "days held out"), ("xp", "other protocol only")]
RKS = [("rank", "ranker"), ("rankob", "order-blind ranker")]


def ep_task(task):
    v, cfgs, preds = task
    starts = env.table(v).starts()
    zx, zo = np.load(L.OUT / "j18_xproto" / f"crit_{v}.npz"), np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")
    out = {}
    for name, sch, rk, proc in cfgs:
        if rk == "rankob" and sch == "xp":
            continue
        pp = zx[f"pp_diff_{sch}"] if rk == "rank" else zo[f"pp_diff_ob_{sch}"]
        V = L.Vol(v, {"pp_rank": pp.astype(float)})
        U = L.s1_load(sch, "cross2", "diffonly")[v]
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            if proc == "none":
                o, st, fin, land, fo, mv, oi = L.episode(V, s, L.PATTERNS["cross2"], U[i], J.RK, 50)
                R[i] = (o, st, *fin, *land, fo, mv, oi, 0)
            else:
                R[i] = JB.run_ep(V, s, U[i], preds[sch], proc, 50)
        out[name] = R
    return v, out


def main():
    tasks = [(sch, name, tr, va, "reg2", ax) for sch, _ in SCH for name, tr, va in L.splits(sch) for ax in range(3)]
    preds = {}
    for sch, mk, ax, out, n in L.pmap(JB.fit_task, tasks, 8, "stencil models"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(sch, np.full((len(p), 3), np.nan))[:, ax] = p
    for sch, _ in SCH:
        L.s1_run(sch, ["cross2"], ["diffonly"])
    PROCS = [("none", "Ring only"), ("ring_stencil", "Ring first, stencil second opinion"), ("ring", "Stencil at the landing, then ring")]
    cfgs = [(f"{proc}|{rk}|{sch}", sch, rk, proc) for proc, _ in PROCS for rk, _ in RKS for sch, _ in SCH]
    res = {}
    for v, d in L.pmap(ep_task, [(v, cfgs, preds[v]) for v in env.ALL_VOLS], 12, "stencil control episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    body = ("**Why.** The second stencil gave the best feature-only result, and much of its gain was in vol_16, where the ranker's own gain turned out to depend on acquisition order. The stencil compares a centre frame with neighbours that are always in a different acquisition shell, so it cannot be trained order-blind. "
            "Three checks instead: where the gain is (raster-ordered volumes cannot benefit from order), what remains when everything is trained on the other protocol, and what the stencil adds on top of the order-blind ranker. "
            "All rankers here are difference-only; sharper AND ranker above 0.2; difference-only jump. Exact success / mean images.\n\n")
    rows, summ = [], {}
    for rk, rl in RKS:
        for proc, pl in PROCS:
            r = [f"{pl} ({rl})"]
            for sch, _ in SCH:
                k = f"{proc}|{rk}|{sch}"
                for gl, vs in (("all", env.ALL_VOLS), ("raster", RA), ("shell", SH)):
                    if k not in res:
                        r.append("-"); continue
                    S = L.summ({v: res[k][v] for v in vs})
                    summ[f"{k}|{gl}"] = {"exact": S["exact"], "images": S["images"]}
                    r.append(f"{L.pct(S['exact'])} / {S['images']:.2f}")
            rows.append(r)
    body += L.md_table(["Finish"] + [f"{g} ({sl})" for _, sl in SCH for g in ("All 40", "Raster 13", "Shell 27")], rows)
    body += "\n**Paired change from adding the stencil second opinion to the ring** (points, 95% interval over volumes / images):\n\n"
    rows = []
    for rk, rl in RKS:
        for sch, sl in SCH:
            a, b = f"ring_stencil|{rk}|{sch}", f"none|{rk}|{sch}"
            if a not in res:
                continue
            r = [rl, sl]
            for vs in (env.ALL_VOLS, RA, SH):
                dd = L.boot_diff({v: res[a][v] for v in vs}, {v: res[b][v] for v in vs})
                r.append(f"{100 * dd[0]:+.1f} ({100 * dd[1]:+.1f} to {100 * dd[2]:+.1f}) / {dd[3]:+.2f}")
            rows.append(r)
    body += L.md_table(["Ranker in the ring", "Training split", "All 40", "Raster-ordered 13", "Shell-ordered 27"], rows)
    hard = ["vol_14", "vol_16", "vol_17", "vol_21", "vol_22", "vol_24", "vol_27", "vol_30", "vol_36", "vol_38", "vol_10"]
    body += "\n**Per volume, exact success: ring → ring + stencil.** " + "; ".join(
        f"{v}: {L.pct((res['none|rank|cv5'][v][:, 0] == 0).mean(), 0)} → {L.pct((res['ring_stencil|rank|cv5'][v][:, 0] == 0).mean(), 0)} (5 folds), "
        f"{L.pct((res['none|rankob|lso'][v][:, 0] == 0).mean(), 0)} → {L.pct((res['ring_stencil|rankob|lso'][v][:, 0] == 0).mean(), 0)} (order-blind ranker, day held out), "
        f"{L.pct((res['none|rank|xp'][v][:, 0] == 0).mean(), 0)} → {L.pct((res['ring_stencil|rank|xp'][v][:, 0] == 0).mean(), 0)} (other protocol only)" for v in hard) + ".\n"
    body += "\nIf the stencil's gain survives in the cross-protocol column for the shell-ordered volumes, it does not come from acquisition order. If it appears only where shell-ordered volumes were in training, treat it as unproven.\n"
    L.save_json(JOB, "summary.json", summ)
    L.write_section(JOB, 4, "Second stencil: acquisition-order controls (J16c)", body)


if __name__ == "__main__":
    main()
