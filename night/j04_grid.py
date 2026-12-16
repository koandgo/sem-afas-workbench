"""J04 finish grid.  Same clean jump (cross probes), many finish rules, all replayed on identical episodes under the
5 folds and with whole days held out.  Separates 'the comparison score is wrong' from 'the search procedure is wrong'
with an oracle score, and maps the images-versus-success trade-off of shortening the confirmation ring."""
import sys
import numpy as np
import nlib as L
from nlib import env

ROUND2 = len(sys.argv) > 1 and sys.argv[1] in ("2", "3")
ROUND3 = len(sys.argv) > 1 and sys.argv[1] == "3"
JOB = "j04c_grid3" if ROUND3 else ("j04b_grid2" if ROUND2 else "j04_grid")
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}


def crit_files():
    d = L.OUT / JOB
    d.mkdir(parents=True, exist_ok=True)
    for v in env.ALL_VOLS:
        F = env.table(v).F.astype(float)
        rad = F[:, 0:20]
        np.savez(d / f"crit_{v}.npz",
                 hf=rad[:, 10:20].mean(1) - rad[:, 0:5].mean(1),          # high-band minus low-band log power (gain- and offset-free)
                 hfmid=rad[:, 12:20].mean(1) - rad[:, 4:10].mean(1),
                 radhi=rad[:, 10:20].mean(1),                              # high-band power over noise
                 kc=F[:, 132],
                 lvhf=F[:, 133] + 0.5 * (rad[:, 10:20].mean(1) - rad[:, 0:5].mean(1)),
                 ORACLE=-np.abs(env.table(v).off).sum(1).astype(float))
    return str(d / "crit_{v}.npz")


def grid():
    G = []   # (family, label, cfg)
    G.append(("ref", "Clean reference: sharper AND pair check above 0.2, full ring", REF))
    for t in (0.05, 0.1, 0.3, 0.4, 0.5):
        G.append(("A", f"Sharper AND pair check above {t}", {**REF, "thr": t}))
    G.append(("A", "Sharper only (no pair check)", {**REF, "pair": None}))
    G.append(("A", "Pair check only, above 0.5 (ignores sharpness)", {**REF, "need_sharper": False, "thr": 0.5}))
    G.append(("A", "Neighbour order fixed instead of guided by the jump residual", {**REF, "order": "fixed"}))
    for c, n in (("hf", "high-band minus low-band power"), ("hfmid", "upper-band minus mid-band power"), ("radhi", "high-band power over noise"), ("kc", "spectral cut-off"), ("lvhf", "normalised variance + half the band ratio")):
        G.append(("B", f"Score = {n}, no pair check", {"fin": "ring", "crit": c, "pair": None}))
        G.append(("B", f"Score = {n}, with pair check 0.2", {**REF, "crit": c}))
    for dg, dn in ((2, "two-knob diagonals"), (3, "two- and three-knob diagonals")):
        for k in (1, 2, 4, 20):
            G.append(("C", f"Full ring, then test the best {k if k < 20 else 'all'} {dn}; pair check 0.2", {**REF, "diag": dg, "diag_k": k}))
    for k in (2, 4, 20):
        G.append(("C", f"Full ring, then best {k if k < 20 else 'all'} two-knob diagonals; sharper only", {**REF, "pair": None, "diag": 2, "diag_k": k}))
    for t in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.01):
        G.append(("D", f"One-sided ring: skip the opposite neighbour when P(optimum on other side) < {t if t <= 1 else 'always'}", {**REF, "skip_tau": t}))
    for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        G.append(("E", f"Stop at the landing without checking when the jump's rounding residual < {t}", {**REF, "conf_tau": t}))
    for ct in (0.15, 0.25):
        for st in (0.05, 0.2):
            G.append(("F", f"Confident-stop {ct} + one-sided ring {st}", {**REF, "conf_tau": ct, "skip_tau": st}))
    for st in (0.05, 0.2):
        G.append(("F", f"One-sided ring {st} + best 2 two-knob diagonals", {**REF, "skip_tau": st, "diag": 2, "diag_k": 2}))
        G.append(("F", f"One-sided ring {st} + pair check 0.4", {**REF, "skip_tau": st, "thr": 0.4}))
    G.append(("F", "Pair check 0.4 + best 2 two-knob diagonals", {**REF, "thr": 0.4, "diag": 2, "diag_k": 2}))
    G.append(("O", "ORACLE score (true distance), full ring: best any six-neighbour ring can do", {"fin": "ring", "crit": "ORACLE", "pair": None}))
    G.append(("O", "ORACLE score, ring + all two-knob diagonals", {"fin": "ring", "crit": "ORACLE", "pair": None, "diag": 2, "diag_k": 20}))
    G.append(("O", "ORACLE score, ring + all diagonals", {"fin": "ring", "crit": "ORACLE", "pair": None, "diag": 3, "diag_k": 20}))
    G.append(("O", "No finish at all: stop where the jump lands", {"fin": "none"}))
    return G


def grid2():
    """Second round: combinations around the first round's winners (sharpness without the pair check, diagonals, one-sided ring)."""
    LVO = {"fin": "ring", "crit": "lv", "pair": None}
    G = [("ref", "Clean reference: sharper AND pair check above 0.2, full ring", REF), ("A", "Sharper only, full ring", LVO)]
    for st in (0.02, 0.05, 0.1, 0.2, 0.35):
        G.append(("D", f"Sharper only + one-sided ring (skip opposite when P(other side) < {st})", {**LVO, "skip_tau": st}))
    for k in (1, 2, 3, 4, 6):
        G.append(("C", f"Sharper only + best {k} two-knob diagonals", {**LVO, "diag": 2, "diag_k": k}))
    for k in (1, 2, 4):
        for st in (0.05, 0.1, 0.2):
            G.append(("F", f"Sharper only + one-sided ring {st} + best {k} two-knob diagonals", {**LVO, "skip_tau": st, "diag": 2, "diag_k": k}))
    for t in (0.02, 0.05, 0.1):
        for k in (2, 4):
            G.append(("F", f"Sharper AND pair check above {t} + best {k} two-knob diagonals", {**REF, "thr": t, "diag": 2, "diag_k": k}))
    for k in (2, 4):
        G.append(("F", f"Sharper only + best {k} two- and three-knob diagonals", {**LVO, "diag": 3, "diag_k": k}))
    return G


def grid3():
    """Third round: the learned clean ranker (J06) as the agreement check, combined with diagonals and the one-sided ring."""
    RK = {"fin": "ring", "crit": "lv", "pair": "pp_rank", "thr": 0.2, "need_sharper": True}
    LVO = {"fin": "ring", "crit": "lv", "pair": None}
    G = [("ref", "Clean reference: sharper AND pair check above 0.2, full ring", REF), ("A", "Sharper only, full ring", LVO)]
    for t in (0.05, 0.1, 0.2, 0.3, 0.5):
        G.append(("A", f"Sharper AND ranker agrees above {t}", {**RK, "thr": t}))
    for t in (0.1, 0.2, 0.5):
        for k in (1, 2, 4):
            G.append(("C", f"Sharper AND ranker above {t} + best {k} two-knob diagonals", {**RK, "thr": t, "diag": 2, "diag_k": k}))
    for t in (0.1, 0.2):
        for st in (0.05, 0.1, 0.2):
            G.append(("D", f"Sharper AND ranker above {t} + one-sided ring {st}", {**RK, "thr": t, "skip_tau": st}))
    for st in (0.05, 0.1):
        for k in (1, 2):
            G.append(("F", f"Sharper AND ranker above 0.2 + one-sided ring {st} + best {k} two-knob diagonals", {**RK, "skip_tau": st, "diag": 2, "diag_k": k}))
    return G


FAM = {"A": "Acceptance rule (when is a neighbour taken as better)", "B": "Other clean comparison scores", "C": "Adding diagonal (two-knob) checks after the ring",
       "D": "One-sided ring: one image per axis when the model is sure", "E": "Skipping the finish when the jump is confident", "F": "Combinations",
       "O": "Oracles (not controllers: they show what is possible)"}


def main():
    critf = crit_files()
    L.s1_run("cv5", ["cross2"], ["clean"]); L.pair_run("cv5", ["clean"])
    L.s1_run("lso", ["cross2"], ["clean"]); L.pair_run("lso", ["clean"])
    G = grid3() if ROUND3 else (grid2() if ROUND2 else grid())
    if ROUND3:
        critf = str(L.OUT / "j06_ranker" / "crit_{v}.npz")
    cfgs = []
    for i, (fam, lab, cfg) in enumerate(G):
        cfgs.append((f"c{i}_cv5", "cv5", "cross2", "clean", "", "clean", cfg, 50))
        cfg_l = {**cfg, "pair": "pp_ranklso"} if cfg.get("pair") == "pp_rank" else cfg     # ranker trained with the same days held out
        cfgs.append((f"c{i}_lso", "lso", "cross2", "clean", "", "clean", cfg_l, 50))
        cfgs.append((f"c{i}_b25", "cv5", "cross2", "clean", "", "clean", cfg, 25))
    res = {}
    for k in range(0, len(cfgs), 24):          # chunks so progress shows and memory stays small
        res.update(L.replay(cfgs[k:k + 24], critf=critf, tag=f"grid {k // 24 + 1}/{(len(cfgs) + 23) // 24}"))
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", {"labels": {f"c{i}": (f, l) for i, (f, l, _) in enumerate(G)}, "S": S})
    np.savez_compressed(L.OUT / JOB / "R_cv5.npz", **{f"{k}__{v}": R for k, d in res.items() if k.endswith("_cv5") for v, R in d.items()})
    ref = res["c0_cv5"]
    body = "All rows use the same clean jump (six probes at ±2) and differ only in the finish. \"Days held out\" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**\n\n"
    head = ["Finish rule", "Exact success", "Exact, days held out", "Weak 8", "Other 32", "Mean images", "Exact at 25-image budget", "Change vs reference, points", "Images change"]

    def row(i):
        a, b, c = S[f"c{i}_cv5"], S[f"c{i}_lso"], S[f"c{i}_b25"]
        d = L.boot_diff(res[f"c{i}_cv5"], ref)
        return [G[i][1], L.pct(a["exact"]), L.pct(b["exact"]), L.pct(a["weak8"]), L.pct(a["other32"]), f"{a['images']:.2f}", L.pct(c["exact"]),
                "reference" if i == 0 else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})", f"{d[3]:+.2f}"]
    for fam, title in FAM.items():
        idx = [i for i, g in enumerate(G) if g[0] == fam]
        if not idx:
            continue
        body += f"**{title}**\n\n" + L.md_table(head, [row(0)] + [row(i) for i in idx]) + "\n"
    # Pareto front among real controllers
    real = [i for i, g in enumerate(G) if g[0] != "O"]
    pts = [(S[f"c{i}_cv5"]["images"], S[f"c{i}_cv5"]["exact"], i) for i in real]
    front = [p for p in pts if not any((q[0] <= p[0] and q[1] >= p[1]) and (q[0] < p[0] or q[1] > p[1]) for q in pts)]
    body += "**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.\n\n"
    body += L.md_table(head, [row(i) for _, _, i in sorted(front)]) + "\n"
    if ROUND2:
        L.write_section(JOB, 4, "Finish rules, third round: the learned ranker combined with diagonals and the one-sided ring (J04c)" if ROUND3 else "Finish rules, second round: combining the first round's winners (J04b)", "Chosen after seeing the first round, so even more exploratory. The days-held-out column is the safer guide.\n\n" + body)
        return
    o = S[[f"c{i}_cv5" for i, g in enumerate(G) if g[1].startswith("ORACLE score (true")][0]]
    body += ("**Reading the oracles.** With a perfect comparison score the six-neighbour ring reaches {} at {:.2f} images. The gap between that and the clean reference ({}) is what a better *score* could gain; "
             "what the oracle still loses is the *procedure* (budget and area limits). The diagonal oracle rows show whether diagonal moves are needed at all when the score is right.\n").format(L.pct(o["exact"]), o["images"], L.pct(S["c0_cv5"]["exact"]))
    L.write_section(JOB, 4, "Finish rules on identical episodes (J04)", body)


if __name__ == "__main__":
    main()
