"""J13 end-to-end replay with the raw-pixel network (G01) as the comparison in the finish.  Uses whichever network
splits the GPU job has finished (normal, cross-protocol `xp_`, order-blind `ob_`); rerun after more finish.
Jump: difference-only.  A rule is only evaluated on volumes that have every table it needs."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j13_cnnreplay"
G, XP, OB = L.OUT / "g01_pixrank", L.OUT / "j18_xproto", L.OUT / "j20_orderblind"
BASE = {"fin": "ring", "crit": "lv", "thr": 0.5, "need_sharper": False}
RULES = [("Reference: sharper AND feature ranker above 0.2 (candidate C)", {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.2, "need_sharper": True}),
         ("Sharpness only", {"fin": "ring", "crit": "lv", "pair": None}),
         ("Feature ranker alone above 0.5", {**BASE, "pair": "pp_rank"}),
         ("Pixel network alone above 0.3", {**BASE, "pair": "pp_cnn", "thr": 0.3}),
         ("Pixel network alone above 0.5", {**BASE, "pair": "pp_cnn"}),
         ("Pixel network alone above 0.7", {**BASE, "pair": "pp_cnn", "thr": 0.7}),
         ("Sharper AND pixel network above 0.5", {**BASE, "pair": "pp_cnn", "need_sharper": True}),
         ("Pixel network AND feature ranker both above 0.5", {**BASE, "pair": "pp_both"}),
         ("Mean of pixel network and feature ranker above 0.5", {**BASE, "pair": "pp_mean"}),
         ("Pixel network alone above 0.5, one-sided ring 0.05", {**BASE, "pair": "pp_cnn", "skip_tau": 0.05}),
         ("Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05", {**BASE, "pair": "pp_mean", "skip_tau": 0.05}),
         ("ORDER-BLIND feature ranker alone above 0.5", {**BASE, "pair": "pp_rankob"}),
         ("Sharper AND ORDER-BLIND feature ranker above 0.2", {"fin": "ring", "crit": "lv", "pair": "pp_rankob", "thr": 0.2, "need_sharper": True}),
         ("ORDER-BLIND pixel network alone above 0.5", {**BASE, "pair": "pp_cnnob"}),
         ("Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5", {**BASE, "pair": "pp_meanob"})]
SUF = {"cv5": "", "lso": "_L", "xp": "_X"}


def main():
    d = L.OUT / JOB
    d.mkdir(parents=True, exist_ok=True)
    fold = {v: n for n, tr, va in L.splits("cv5") for v in va}
    avail = {}
    for v in env.ALL_VOLS:
        z = np.load(L.OUT / "j06_ranker" / f"crit_{v}.npz")
        out = {"pp_rank": z["pp_rank"], "pp_rank_L": z["pp_ranklso"]}
        if (XP / f"crit_{v}.npz").exists():
            out["pp_rank_X"] = np.load(XP / f"crit_{v}.npz")["pp_all_xp"]
        if (OB / f"crit_{v}.npz").exists():
            zo = np.load(OB / f"crit_{v}.npz")
            out["pp_rankob"], out["pp_rankob_L"] = zo["pp_all_ob_cv5"], zo["pp_all_ob_lso"]
        prot = "raster" if int(v[-2:]) >= 14 else "shell"          # the xp network that did NOT train on this volume's protocol
        for key, f in (("pp_cnn", G / f"crit_cv5_{fold[v]}_{v}.npz"), ("pp_cnn_L", G / f"crit_lso_{L.DATE_OF[v]}_{v}.npz"), ("pp_cnn_X", G / f"crit_xp_{prot}_{v}.npz"),
                       ("pp_cnnob", G / f"crit_ob_cv5_{fold[v]}_{v}.npz"), ("pp_cnnob_L", G / f"crit_ob_lso_{L.DATE_OF[v]}_{v}.npz")):
            if f.exists():
                out[key] = np.load(f)["pp_cnn"]
        for s in SUF.values():
            if f"pp_cnn{s}" in out and f"pp_rank{s}" in out:
                out[f"pp_both{s}"], out[f"pp_mean{s}"] = np.minimum(out[f"pp_cnn{s}"], out[f"pp_rank{s}"]), (out[f"pp_cnn{s}"] + out[f"pp_rank{s}"]) / 2
            if f"pp_cnnob{s}" in out and f"pp_rankob{s}" in out:
                out[f"pp_meanob{s}"] = (out[f"pp_cnnob{s}"] + out[f"pp_rankob{s}"]) / 2
        for k in out:
            avail.setdefault(k, []).append(v)
        np.savez(d / f"crit_{v}.npz", **out)
    print("tables available (volumes): " + ", ".join(f"{k} {len(v)}" for k, v in sorted(avail.items())), flush=True)
    L.s1_run("cv5", ["cross2"], ["diffonly"]); L.s1_run("lso", ["cross2"], ["diffonly"])
    schs = ["cv5", "lso"] + (["xp"] if "pp_cnn_X" in avail else [])
    if "xp" in schs:
        L.s1_run("xp", ["cross2"], ["diffonly"]); L.pair_run("xp", ["clean"])
    cfgs, need = [], {}
    for i, (n, c) in enumerate(RULES):
        for sch in schs:
            cs = {**c, "pair": c["pair"] + SUF[sch]} if c.get("pair") else c
            need[f"{i}|{sch}"] = cs.get("pair")
            cfgs += [(f"{i}|{sch}|50", sch, "cross2", "diffonly", "", "clean", cs, 50), (f"{i}|{sch}|25", sch, "cross2", "diffonly", "", "clean", cs, 25)]
    res = {}
    for k in range(0, len(cfgs), 30):
        res.update(L.replay(cfgs[k:k + 30], critf=str(d / "crit_{v}.npz"), tag=f"pixel replay {k // 30 + 1}/{(len(cfgs) + 29) // 30}"))
    sub = lambda R, vs: {v: R[v] for v in vs}
    body = ("The pixel network from the GPU job replaces the comparison in the six-neighbour finish. \"Alone\" means a neighbour is accepted when the network says it is closer to the optimum, whether or not it is sharper. The jump is the difference-only jump. "
            "Each row is computed on the volumes that have every table the rule needs (the count is in the row); the change column compares with the reference on the same volumes. "
            "\"ORDER-BLIND\" models were trained, in the shell-ordered volumes, only on frame pairs inside one acquisition shell, so they cannot have learned that earlier frames are closer.\n\n")
    summ = {}
    ra, sh = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
    blocks = [("cv5", env.ALL_VOLS, "5 folds"), ("lso", env.ALL_VOLS, "Whole acquisition days held out (jump, ranker and pixel network)"),
              ("lso", [v for v in sh if v in avail.get("pp_cnnob_L", [])], "Days held out, only the volumes that have an order-blind pixel network"),
              ("xp", sh, "CROSS-PROTOCOL CONTROL: everything trained only on the 13 raster-ordered volumes, tested on the shell-ordered volumes (nothing here can have learned that earlier frames are closer)"),
              ("xp", ra, "Cross-protocol, the reverse: trained on the 27 shell-ordered volumes, tested on the raster-ordered volumes")]
    for sch, pool, lab in blocks:
        if sch not in schs or not pool:
            continue
        rows = []
        for i, (n, _) in enumerate(RULES):
            k = need[f"{i}|{sch}"]
            vs = [v for v in pool if (k is None or v in avail.get(k, [])) and v in avail.get("pp_rank" + SUF[sch], [])]
            if len(vs) < 1:
                continue
            S, S25, S0 = L.summ(sub(res[f"{i}|{sch}|50"], vs)), L.summ(sub(res[f"{i}|{sch}|25"], vs)), L.summ(sub(res[f"0|{sch}|50"], vs))
            summ[f"{i}|{sch}|{lab[:12]}"] = {"exact": S["exact"], "images": S["images"], "n_vols": len(vs)}
            dd = L.boot_diff(sub(res[f"{i}|{sch}|50"], vs), sub(res[f"0|{sch}|50"], vs)) if len(vs) > 3 and i else None
            ch = "reference" if i == 0 else (f"{100 * dd[0]:+.1f} ({100 * dd[1]:+.1f} to {100 * dd[2]:+.1f}) / {dd[3]:+.2f}" if dd is not None else f"{100 * (S['exact'] - S0['exact']):+.1f} / {S['images'] - S0['images']:+.2f}")
            wk = [v for v in vs if v in L.WEAK8]
            rows.append([n, len(vs), L.pct(S["exact"]), L.pct(S["macro"]), L.pct(S["weak8"]) if wk else "-", L.pct(S["other32"]) if len(wk) < len(vs) else "-", f"{S['images']:.2f}", L.pct(S25["exact"]), ch])
        body += f"**{lab}:**\n\n"
        body += L.md_table(["Finish rule", "Volumes", "Exact success", "Mean over volumes", "Weak 8", "Other 32", "Mean images", "Exact at 25 images", "Change vs reference on the same volumes: points (95% interval) / images"], rows) + "\n"
    show = [v for v in env.ALL_VOLS if v in L.WEAK8 or v in ("vol_10", "vol_15", "vol_30", "vol_39")]
    cols = [("ranker ring, 5 folds", "0|cv5"), ("sharpness only", "1|cv5"), ("pixel alone, 5 folds", "4|cv5"), ("pixel alone, day held out", "4|lso"), ("pixel alone, trained on the other protocol", "4|xp"),
            ("order-blind pixel alone, day held out", "13|lso"), ("order-blind feature ranker alone, day held out", "11|lso")]
    rows = []
    for v in show:
        r = [v, L.DATE_OF[v]]
        for _, k in cols:
            sch = k.split("|")[1]
            okv = sch in schs and (need[k] is None or v in avail.get(need[k], []))
            r.append(L.pct((res[f"{k}|50"][v][:, 0] == 0).mean(), 0) if okv else "-")
        rows.append(r)
    body += "**Per-volume exact success** for the hard volumes (a dash means that model has not been trained for that volume):\n\n"
    body += L.md_table(["Volume", "Day"] + [c for c, _ in cols], rows)
    body += ("\nRead the cross-protocol and order-blind columns before trusting the others: in vol_14 to vol_40 a network trained on shell-ordered volumes could gain from recording order (see the quirks section). "
             "Not tested: the pixel network on the real simulator, with diagonal checks, or inside the second stencil.\n")
    L.save_json(JOB, "summary.json", {"rules": [r[0] for r in RULES], "avail": {k: len(v) for k, v in avail.items()}, "S": summ})
    np.savez_compressed(d / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    L.write_section(JOB, 6, "The pixel network as the finish criterion, end to end (J13)", body)


if __name__ == "__main__":
    main()
