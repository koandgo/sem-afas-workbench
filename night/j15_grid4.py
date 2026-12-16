"""J15 fourth finish grid: difference-only jump; ranker threshold; diagonal tests that also need the ranker's agreement."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j15_grid4"
CRITF = str(L.OUT / "j06_ranker" / "crit_{v}.npz")
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
RK = {**REF, "pair": "pp_rank"}


def lso(c):
    c = dict(c)
    if c.get("pair") == "pp_rank":
        c["pair"] = "pp_ranklso"
    if c.get("diag_pair") == "pp_rankdiag":
        c["diag_pair"] = "pp_ranklsodiag"
    return c


def main():
    G = [("Sharper AND ranker above 0.2 (candidate C)", RK)]
    for t in (0.02, 0.05, 0.1, 0.35, 0.5):
        G.append((f"Sharper AND ranker above {t}", {**RK, "thr": t}))
    for t in (0.05, 0.1, 0.2):
        for k in (1, 2, 4):
            G.append((f"Sharper AND ranker above {t}; best {k} diagonal test(s) that also need the ranker (above {t})", {**RK, "thr": t, "diag": 2, "diag_k": k, "diag_pair": "pp_rankdiag"}))
    for k in (1, 2):
        G.append((f"Sharper AND ranker above 0.2; best {k} diagonal(s) needing the ranker above 0.5", {**RK, "diag": 2, "diag_k": k, "diag_pair": "pp_rankdiag", "diag_thr": 0.5}))
        G.append((f"Sharper AND ranker above 0.2; one-sided ring 0.05; best {k} diagonal(s) needing the ranker", {**RK, "skip_tau": 0.05, "diag": 2, "diag_k": k, "diag_pair": "pp_rankdiag"}))
    for t in (0.05, 0.1):
        for st in (0.05, 0.1, 0.2):
            G.append((f"Sharper AND ranker above {t}; one-sided ring {st}", {**RK, "thr": t, "skip_tau": st}))
    cfgs = []
    for i, (n, c) in enumerate(G):
        cfgs += [(f"{i}|cv5", "cv5", "cross2", "diffonly", "", "clean", c, 50), (f"{i}|lso", "lso", "cross2", "diffonly", "", "clean", lso(c), 50), (f"{i}|b25", "cv5", "cross2", "diffonly", "", "clean", c, 25)]
    res = {}
    for k in range(0, len(cfgs), 30):
        res.update(L.replay(cfgs[k:k + 30], critf=CRITF, tag=f"grid4 {k // 30 + 1}/{(len(cfgs) + 29) // 30}"))
    S = {k: L.summ(v) for k, v in res.items()}
    L.save_json(JOB, "summary.json", {"names": [g[0] for g in G], "S": S})
    rows = []
    for i, (n, _) in enumerate(G):
        a, l = S[f"{i}|cv5"], S[f"{i}|lso"]
        d = L.boot_diff(res[f"{i}|cv5"], res["0|cv5"])
        rows.append([n, f"{L.pct(a['exact'])} / {a['images']:.2f}", f"{L.pct(l['exact'])} / {l['images']:.2f}", L.pct(a["weak8"]), L.pct(a["other32"]), L.pct(S[f"{i}|b25"]["exact"]),
                     L.pct(a["per_volume"]["vol_16"], 0), L.pct(a["per_volume"]["vol_38"], 0), L.pct(a["per_volume"]["vol_10"], 0), "reference" if i == 0 else f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"])
    body = ("All rows use the difference-only jump. In the earlier grids a diagonal test moved whenever the diagonal neighbour was sharper, which undid the ranker's gain on vol_16. Here a diagonal move also needs the ranker's agreement. "
            "The ranker's threshold is swept as well, because the ranker blocks correct moves in vol_38 and vol_10. Exploratory sweep; the days-held-out column is the safer guide.\n\n")
    body += L.md_table(["Finish rule", "Exact success / mean images (5 folds)", "Exact success / mean images (days held out)", "Weak 8", "Other 32", "Exact at 25 images", "vol_16", "vol_38", "vol_10", "Change vs candidate C, points (95% interval)"], rows)
    L.write_section(JOB, 4, "Finish rules, fourth round: diagonals that need the ranker's agreement (J15)", body)


if __name__ == "__main__":
    main()
