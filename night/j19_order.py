"""J19 acquisition-order control for the image comparisons.  The row order of each volume's dataset_labels.csv is the
order in which the frames were recorded.  For every adjacent pair of recorded frames near the optimum we know which
frame is closer and which was recorded earlier.  A comparison that had learned "earlier = closer" would fail on the
pairs where the closer frame was recorded LATER.  Nothing here feeds a controller: this is a measurement only."""
import csv
import numpy as np
import nlib as L
from nlib import env, E

JOB = "j19_order"
RA, SH = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
G = L.OUT / "g01_pixrank"
XP = L.OUT / "j18_xproto"
RAD = 2


def acq_index(v):
    t = env.table(v)
    rows = list(csv.DictReader(open(env.DATA / v / "dataset_labels.csv")))
    offs = np.array([(int(r["iz"]), int(r["ix"]), int(r["iy"])) for r in rows])
    idx = np.full(len(t.off), -1)
    idx[t.rows(offs)] = np.arange(len(rows))
    return idx


def pairs(v):
    """Adjacent axis pairs (A, B = A +- e) of recorded frames with A within RAD steps of the optimum."""
    t = env.table(v)
    acq = acq_index(v)
    A = t.off[t.recorded & (np.abs(t.off).max(1) <= RAD)]
    rA = t.rows(A)
    out = []
    for ax in range(3):
        for si, sg in enumerate((1, -1)):
            B = A + sg * E[ax]
            rB = t.rows(B)
            ok = (rB >= 0)
            ok[ok] &= t.recorded[rB[ok]]
            closer = np.abs(B[ok]).sum(1) < np.abs(A[ok]).sum(1)
            earlier = acq[rB[ok]] < acq[rA[ok]]
            same = np.abs(B[ok]).max(1) == np.abs(A[ok]).max(1)
            out.append((rA[ok], rB[ok], np.full(ok.sum(), ax), np.full(ok.sum(), si), closer, closer == earlier, same))
    return [np.concatenate([o[k] for o in out]) for k in range(7)]


def tables(v):
    """name -> (N,3,2) table of P(B closer than A), or None when not available for this volume."""
    fold = {x: n for n, tr, va in L.splits("cv5") for x in va}
    T = {}
    if (XP / f"crit_{v}.npz").exists():
        z = np.load(XP / f"crit_{v}.npz")
        for g, lab in (("all", "Feature ranker (sees the anchor image)"), ("diff", "Feature ranker, difference-only")):
            for sch, sl in (("cv5", "5 folds"), ("lso", "day held out"), ("xp", "trained on the other protocol")):
                T[f"{lab}, {sl}"] = z[f"pp_{g}_{sch}"]
    OB = L.OUT / "j20_orderblind"
    if (OB / f"crit_{v}.npz").exists():
        z = np.load(OB / f"crit_{v}.npz")
        for sch, sl in (("cv5", "5 folds"), ("lso", "day held out")):
            T[f"Feature ranker (sees the anchor image), ORDER-BLIND training, {sl}"] = z[f"pp_all_ob_{sch}"]
    for f, lab in ((G / f"crit_cv5_{fold[v]}_{v}.npz", "Pixel network, 5 folds"), (G / f"crit_lso_{L.DATE_OF[v]}_{v}.npz", "Pixel network, day held out"),
                   (G / f"crit_xp_{'raster' if v in SH else 'shell'}_{v}.npz", "Pixel network, trained on the other protocol"),
                   (G / f"crit_ob_cv5_{fold[v]}_{v}.npz", "Pixel network, ORDER-BLIND training, 5 folds"), (G / f"crit_ob_lso_{L.DATE_OF[v]}_{v}.npz", "Pixel network, ORDER-BLIND training, day held out")):
        if f.exists():
            T[lab] = np.load(f)["pp_cnn"]
    return T


def main():
    acc = {}      # (group, comparator) -> lists
    share = {}
    for gl, vs in (("Raster-ordered (vol_01 to vol_13)", RA), ("Shell-ordered (vol_14 to vol_40)", SH)):
        pr = L.Prog(len(vs), f"order control {gl[:6]}")
        for v in vs:
            rA, rB, ax, si, closer, conc, same = pairs(v)
            lv = env.table(v).F[:, L.LV]
            share.setdefault(gl, []).append((conc.mean(), same.mean(), (conc & same).sum(), ((~conc) & same).sum(), len(conc)))
            preds = {"Sharpness (normalised variance), no training": lv[rB] > lv[rA]}
            for n, tb in tables(v).items():
                preds[n] = tb[rA, ax, si] > 0.5
            for n, p in preds.items():
                hit = p == closer
                d = acc.setdefault((gl, n), {"c": [], "d": [], "sc": [], "sd": [], "x": [], "vols": 0})
                d["c"].append(hit[conc]); d["d"].append(hit[~conc]); d["sc"].append(hit[conc & same]); d["sd"].append(hit[(~conc) & same]); d["x"].append(hit[~same]); d["vols"] += 1
            pr.tick(v)
    f = lambda xs: (L.pct(np.concatenate(xs).mean()) if len(np.concatenate(xs)) else "-")
    body = ("**Question.** In vol_14 to vol_40 the frames were recorded from the optimum outward, so \"recorded earlier\" usually means \"closer\". Does any learned comparison use that instead of the image content? "
            f"**Test.** Take every adjacent pair of recorded frames whose first frame is within {RAD} steps of the optimum. Split the pairs by whether the closer frame was recorded earlier (order agrees with distance) or later (order disagrees). "
            "A comparison that reads acquisition order would score far below 50% on the pairs where the order disagrees. A comparison that reads focus scores about the same on both. "
            "The last two columns repeat this within one acquisition shell (both frames equally far on their worst knob), where the recording order carries no distance information by construction.\n\n")
    rows = []
    for gl in share:
        s = np.array(share[gl], float)
        rows.append([gl, int(s[:, 4].sum()), L.pct((s[:, 0] * s[:, 4]).sum() / s[:, 4].sum()), L.pct((s[:, 1] * s[:, 4]).sum() / s[:, 4].sum()), int(s[:, 2].sum()), int(s[:, 3].sum())])
    body += L.md_table(["Volumes", "Pairs", "Share where the closer frame was recorded earlier", "Share of pairs within one shell", "Same-shell pairs, order agrees", "Same-shell pairs, order disagrees"], rows) + "\n"
    rows = []
    for (gl, n), d in acc.items():
        rows.append([gl, n, d["vols"], f(d["sc"]), f(d["sd"]), f(d["x"])])
    body += L.md_table(["Volumes", "Comparison", "Volumes with a table", "Same shell: correct when the closer frame was recorded EARLIER", "Same shell: correct when the closer frame was recorded LATER", "Different shells: correct"], rows)
    body += ("\n**How to read it.** Within one shell the recording order says nothing about distance, and a rule \"recorded earlier = closer\" would score 100% in the first accuracy column and 0% in the second. "
             "Rows whose two same-shell columns are equal do not use recording order there. "
             "The last column is the part that cannot be tested in the shell-ordered volumes: for pairs in different shells the closer frame was always recorded earlier, so a model trained on such volumes can gain there either by reading focus better or by recognising what drifts with time. "
             "Compare each ranker trained on shell-ordered data with the same ranker trained on the other protocol (raster-ordered volumes only), which cannot know the order: a large gap in the last column, and a small one in the same-shell columns, is what partial use of recording order would look like. "
             "It is also what a real effect of drift on the images, learned and corrected by the model, would look like; the data cannot tell the two apart. "
             "Sharpness is not learned, but drift changes it, which is why it is low in the shell-ordered volumes. This test covers the comparisons only; the jump model has no pairwise equivalent.\n")
    g = lambda n, k: (lambda d: f(d[k]) if d else "-")(acc.get(("Shell-ordered (vol_14 to vol_40)", n)))
    r5, rx = "Feature ranker (sees the anchor image), 5 folds", "Feature ranker (sees the anchor image), trained on the other protocol"
    q = ("**Acquisition order is confounded with distance in vol_14 to vol_40, and learned models may pick it up (J18, J19).** No controller in this report is given the recording order and no rule uses it. "
         "But in these 27 volumes the optimum was recorded first and the rest outward, so anything that drifts with time is also a distance cue, and a model trained on such volumes can learn it from the images. Holding out days does not prevent this. Measured on the shell-ordered volumes: "
         f"within one shell (where order carries no distance information) the feature ranker is right {g(r5, 'sc')} / {g(r5, 'sd')} of the time (closer frame recorded earlier / later), so it is not reading order there; sharpness scores {g('Sharpness (normalised variance), no training', 'sc')} / {g('Sharpness (normalised variance), no training', 'sd')}. "
         f"Across shells the same ranker scores {g(r5, 'x')}, but a ranker trained only on raster-ordered volumes scores {g(rx, 'x')} (same-shell: {g(rx, 'sc')} / {g(rx, 'sd')}). "
         "That gap across shells may be acquisition order learned from drift, a genuine correction for drift, or simply less and different training data; the data cannot separate these. "
         "**Consequence:** success on vol_14 to vol_40 with models trained on shell-ordered volumes (every 5-fold and days-held-out number in this report, and every published baseline) may be optimistic for a real microscope. "
         "Success on vol_01 to vol_13 is free of this, whatever the training set. The cross-protocol column in J18 is the pessimistic bound for vol_14 to vol_40.")
    L.save_json(JOB, "summary.json", {f"{gl}|{n}": {"agree": float(np.concatenate(d["c"]).mean()) if len(np.concatenate(d["c"])) else None, "disagree": float(np.concatenate(d["d"]).mean()) if len(np.concatenate(d["d"])) else None,
                                                    "same_agree": float(np.concatenate(d["sc"]).mean()) if len(np.concatenate(d["sc"])) else None, "same_disagree": float(np.concatenate(d["sd"]).mean()) if len(np.concatenate(d["sd"])) else None, "cross": float(np.concatenate(d["x"]).mean()) if len(np.concatenate(d["x"])) else None, "vols": d["vols"]} for (gl, n), d in acc.items()})
    L.write_section(JOB, 1, "Acquisition-order control: do the comparisons read recording order? (J19)", body, quirks=q)


if __name__ == "__main__":
    main()
