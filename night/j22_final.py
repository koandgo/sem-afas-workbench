"""J22 final frontier of the quirk-controlled parts: difference-only jump, order-blind difference-only ranker,
one-sided ring, stencil second opinion; two probe patterns; several budgets; 5 folds and whole days held out;
split by acquisition protocol."""
import numpy as np
import nlib as L
from nlib import env
import j16_stencil2 as J
import j16b_stencil3 as JB

JOB = "j22_final"
RA, SH = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
OBR = {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.2, "need_sharper": True}
FINS = [("a", "Sharpness only", {"fin": "ring", "crit": "lv", "pair": None}, False),
        ("b", "Sharper AND order-blind ranker", OBR, False),
        ("c", "Sharper AND order-blind ranker, one-sided ring", {**OBR, "skip_tau": 0.05}, False),
        ("d", "Sharper AND order-blind ranker + stencil second opinion", OBR, True),
        ("e", "Sharper AND order-blind ranker, one-sided ring + stencil second opinion", {**OBR, "skip_tau": 0.05}, True),
        ("f", "Sharpness only + stencil second opinion", {"fin": "ring", "crit": "lv", "pair": None}, True)]
PATS = [("cross2", "Six probes (current cross), 8 images to landing"), ("xy2_zp", "Five probes (one focus probe dropped), 7 images to landing")]
BUD = {"cv5": [50, 25, 20, 15], "lso": [50, 25]}


def run_ep(V, s, u, P, pat, cfg, sten, ms):
    ep = L.Ep(V, s, ms)
    land = (99, 99, 99)
    try:
        for p in pat:
            ep.move(L.ep_start0(s, p))
        c = tuple(int(q) for q in (np.asarray(s) - np.rint(u)).astype(int))
        land = c
        ep.look(c)
        hint = (-u) - (np.array(c) - np.asarray(s))
        b = c
        if not sten:
            L.ring(ep, b, hint, cfg)
        else:
            seen = set()
            while True:
                info = L.ring(ep, b, hint, {**cfg, "no_final": True})
                b, hint = info["b"], info["hint"]
                if b in seen or len(seen) >= 3 or ep.left <= 1:
                    break
                seen.add(b)
                r = J.stencil(ep, b, hint, P)
                if r is None or np.isnan(r).any():
                    break
                h = np.rint(r).astype(int)
                if not h.any() or ep.left <= 1:
                    break
                b2 = tuple(int(x) for x in np.array(b) - h)
                if b2 in seen:
                    break
                hint = -(r - np.rint(r))
                ep.look(b2); b = b2
            L._finalize(ep, b)
    except L.Done:
        pass
    ep.stop()
    return (L.OUTC[ep.outcome], ep.steps, *ep.abs, *land, 0, 0, 0, int(ep.opt_imaged))


def ep_task(task):
    v, cfgs, preds = task
    starts = env.table(v).starts()
    zo = np.load(L.OUT / "j20_orderblind" / f"crit_{v}.npz")
    out, vc = {}, {}
    for name, sch, pk, fk, ms in cfgs:
        if sch not in vc:
            aux = L.load_aux(sch, "clean", v)
            aux["pp_rank"] = zo[f"pp_diff_ob_{sch}"].astype(float)
            vc[sch] = L.Vol(v, aux)
        U = L.s1_load(sch, pk, "diffonly")[v]
        _, _, cfg, sten = next(f for f in FINS if f[0] == fk)
        R = np.zeros((len(starts), 12), np.int16)
        for i, s in enumerate(starts):
            R[i] = run_ep(vc[sch], s, U[i], preds[sch], L.PATTERNS[pk], cfg, sten, ms)
        out[name] = R
    return v, out


def main():
    for sch in BUD:
        L.s1_run(sch, [p for p, _ in PATS], ["diffonly"]); L.pair_run(sch, ["clean"])
    tasks = [(sch, name, tr, va, "reg2", ax) for sch in BUD for name, tr, va in L.splits(sch) for ax in range(3)]
    preds = {}
    for sch, mk, ax, out, n in L.pmap(JB.fit_task, tasks, 8, "stencil models"):
        for v, p in out.items():
            preds.setdefault(v, {}).setdefault(sch, np.full((len(p), 3), np.nan))[:, ax] = p
    cfgs = [(f"{pk}|{fk}|{sch}|{ms}", sch, pk, fk, ms) for pk, _ in PATS for fk, _, _, _ in FINS for sch in BUD for ms in BUD[sch]]
    res = {}
    for v, d in L.pmap(ep_task, [(v, cfgs, preds[v]) for v in env.ALL_VOLS], 12, "final frontier episodes"):
        for k, R in d.items():
            res.setdefault(k, {})[v] = R
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, dct in res.items() for v, R in dct.items()})
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", S)
    g = lambda k, vs: L.summ({v: res[k][v] for v in vs})
    cell = lambda k, vs: (lambda s: f"{L.pct(s['exact'])} / {s['images']:.2f}")(g(k, vs))
    body = ("Every part here passed tonight's controls: the jump sees only differences between images; the ranker is difference-only and trained order-blind (in shell-ordered volumes only on frame pairs inside one acquisition shell); "
            "the stencil's gain was confirmed with cross-protocol training. No brightness-level features, no context, no edge inference. The jump itself has no order-blind version (see the quirks section). "
            "For comparison: the existing `v2_stencil` scores 82.6% at 17.3 images (5 folds) with brightness and context features; the best baseline in the benchmark summary is 78.9%.\n\n")
    for pk, pl in PATS:
        body += f"**{pl}. Exact success / mean images, 50-image budget:**\n\n"
        rows = []
        for fk, fl, _, _ in FINS:
            rows.append([fl] + [cell(f"{pk}|{fk}|{sch}|50", vs) for sch in BUD for vs in (env.ALL_VOLS, RA, SH)] + [L.pct(S[f"{pk}|{fk}|cv5|50"]["weak8"]), L.pct(S[f"{pk}|{fk}|cv5|50"]["other32"])])
        body += L.md_table(["Finish", "All 40 (5 folds)", "Raster-ordered 13 (5 folds)", "Shell-ordered 27 (5 folds)", "All 40 (days held out)", "Raster-ordered 13 (days held out)", "Shell-ordered 27 (days held out)", "Weak 8 (5 folds)", "Other 32 (5 folds)"], rows) + "\n"
    body += "**Exact success by image budget** (all 40 volumes):\n\n"
    rows = []
    for pk, pl in PATS:
        for fk, fl, _, _ in FINS:
            rows.append([pl.split(",")[0], fl] + [L.pct(S[f"{pk}|{fk}|cv5|{b}"]["exact"]) for b in BUD["cv5"]] + [L.pct(S[f"{pk}|{fk}|lso|{b}"]["exact"]) for b in BUD["lso"]])
    body += L.md_table(["Probes", "Finish"] + [f"{b} images (5 folds)" for b in BUD["cv5"]] + [f"{b} images (days held out)" for b in BUD["lso"]], rows)
    body += "\n**Paired differences, 50-image budget, 5 folds / days held out** (points with 95% interval over volumes, then images):\n\n"
    rows = []
    for lab, a, b in (("Order-blind ranker vs sharpness only (six probes)", "cross2|b", "cross2|a"), ("One-sided ring vs full ring (six probes, ranker)", "cross2|c", "cross2|b"),
                      ("Stencil second opinion vs none (six probes, ranker)", "cross2|d", "cross2|b"), ("Stencil second opinion vs none (six probes, ranker, one-sided ring)", "cross2|e", "cross2|c"),
                      ("Five probes vs six (ranker)", "xy2_zp|b", "cross2|b"), ("Five probes vs six (ranker + stencil)", "xy2_zp|d", "cross2|d"), ("Five probes vs six (ranker, one-sided ring + stencil)", "xy2_zp|e", "cross2|e")):
        r = [lab]
        for sch in BUD:
            dd = L.boot_diff(res[f"{a}|{sch}|50"], res[f"{b}|{sch}|50"])
            r.append(f"{100 * dd[0]:+.1f} ({100 * dd[1]:+.1f} to {100 * dd[2]:+.1f}) / {dd[3]:+.2f}")
        rows.append(r)
    body += L.md_table(["Comparison", "5 folds", "Days held out"], rows)
    k = "cross2|d|cv5|50"
    worst = sorted(env.ALL_VOLS, key=lambda v: S[k]["per_volume"][v])[:10]
    body += "\n**Ten lowest volumes for \"ranker + stencil second opinion\" (5 folds / day held out):** " + "; ".join(f"{v} {L.pct(S[k]['per_volume'][v], 0)} / {L.pct(S['cross2|d|lso|50']['per_volume'][v], 0)}" for v in worst) + ".\n"
    body += "\nThe finishers and thresholds were chosen from earlier sweeps on these same episodes, so the 5-fold columns are somewhat optimistic. Not checked on the real simulator (the models exist only as tables).\n"
    L.write_section(JOB, 5, "Final frontier of the quirk-controlled parts (J22)", body)


if __name__ == "__main__":
    main()
