"""J14 candidate controllers.  A short, fixed list that combines the night's clean findings (difference-only jump,
sharper-AND-ranker acceptance, one-sided ring, one diagonal test), each run under the 5 folds, with whole days held
out (jump, pair models and ranker all day-held-out), and at a 25-image budget."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j14_best"
CRITF = str(L.OUT / "j06_ranker" / "crit_{v}.npz")
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
RK = {**REF, "pair": "pp_rank"}
CANDS = [("A. Clean reference (full-image jump, sharper AND old pair check)", "clean", REF),
         ("B. Difference-only jump + sharpness only", "diffonly", {"fin": "ring", "crit": "lv", "pair": None}),
         ("C. Difference-only jump + sharper AND ranker", "diffonly", RK),
         ("D. C + one-sided ring (0.05)", "diffonly", {**RK, "skip_tau": 0.05}),
         ("E. C + one-sided ring (0.2)", "diffonly", {**RK, "skip_tau": 0.2}),
         ("F. C + best diagonal test", "diffonly", {**RK, "diag": 2, "diag_k": 1}),
         ("G. C + one-sided ring (0.05) + best diagonal test", "diffonly", {**RK, "skip_tau": 0.05, "diag": 2, "diag_k": 1}),
         ("H. C + best two diagonal tests", "diffonly", {**RK, "diag": 2, "diag_k": 2}),
         ("I. Difference-only jump + sharpness only + best two diagonal tests", "diffonly", {"fin": "ring", "crit": "lv", "pair": None, "diag": 2, "diag_k": 2})]


def main():
    L.s1_run("cv5", ["cross2"], ["clean", "diffonly"]); L.s1_run("lso", ["cross2"], ["clean", "diffonly"])
    cfgs = []
    for i, (n, arm, c) in enumerate(CANDS):
        cl = {**c, "pair": "pp_ranklso"} if c.get("pair") == "pp_rank" else c
        cfgs += [(f"{i}|cv5", "cv5", "cross2", arm, "", "clean", c, 50), (f"{i}|lso", "lso", "cross2", arm, "", "clean", cl, 50),
                 (f"{i}|b25", "cv5", "cross2", arm, "", "clean", c, 25), (f"{i}|b20", "cv5", "cross2", arm, "", "clean", c, 20), (f"{i}|lso25", "lso", "cross2", arm, "", "clean", cl, 25)]
    res = L.replay(cfgs, critf=CRITF, tag="candidates")
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", {"names": [c[0] for c in CANDS], "S": S})
    np.savez_compressed(L.OUT / JOB / "R.npz", **{f"{k}__{v}": R for k, d in res.items() for v, R in d.items()})
    rows = []
    for i, (n, _, _) in enumerate(CANDS):
        a, l = S[f"{i}|cv5"], S[f"{i}|lso"]
        d, dl = L.boot_diff(res[f"{i}|cv5"], res["0|cv5"]), L.boot_diff(res[f"{i}|lso"], res["0|lso"])
        rows.append([n, f"{L.pct(a['exact'])} / {a['images']:.2f}", f"{L.pct(l['exact'])} / {l['images']:.2f}", L.pct(a["weak8"]), L.pct(a["other32"]), L.pct(S[f"{i}|b25"]["exact"]), L.pct(S[f"{i}|b20"]["exact"]), L.pct(S[f"{i}|lso25"]["exact"]),
                     "reference" if i == 0 else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})", "reference" if i == 0 else f"{100 * dl[0]:+.1f} ({100 * dl[1]:+.1f} to {100 * dl[2]:+.1f})"])
    body = ("A fixed list of nine controllers that combine tonight's clean findings. Every part is clean (no brightness-level features, no context). \"Days held out\" means the jump model, the three-way classifier and the ranker were all trained without any volume from the test volume's acquisition day. "
            "For comparison: the existing `v2_stencil` (which uses brightness and context) scores 82.6% at 17.3 images under the 5 folds and 80.4% at 18.4 with days held out; the best baseline in the benchmark summary is 78.9%.\n\n")
    body += L.md_table(["Controller", "Exact success / mean images (5 folds)", "Exact success / mean images (days held out)", "Weak 8", "Other 32", "Exact at 25 images", "Exact at 20 images", "Exact at 25 images, days held out",
                        "Change vs A, 5 folds (points, 95% interval)", "Change vs A, days held out"], rows)
    body += "\nPer-volume exact success for the weak volumes (5 folds):\n\n"
    body += L.md_table(["Volume"] + [c[0].split(".")[0] for c in CANDS], [[v] + [L.pct(S[f"{i}|cv5"]["per_volume"][v], 0) for i in range(len(CANDS))] for v in L.WEAK8 + ["vol_10", "vol_27", "vol_30", "vol_32"]])
    body += "\nThese candidates were chosen after looking at the sweeps on the same episodes, so the 5-fold column is optimistic; the days-held-out column is less so, because nothing was tuned on it.\n"
    L.write_section(JOB, 5, "Candidate controllers that combine the findings (J14)", body)


if __name__ == "__main__":
    main()
