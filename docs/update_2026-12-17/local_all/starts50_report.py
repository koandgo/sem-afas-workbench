"""Baseline table for the standard starts (outputs/fixed_starts_50.csv): every model, mean ± SD between the 40 per-sample averages.

Our search, their v3_clean and their direction-model finish come from runs on these starts; the classical methods and RL agents come from
their saved per-start runs in the full benchmark (outputs/starts50/baselines_lookup.json).   python -I local/starts50_report.py"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [".", "scripts", "local"]
O = Path("outputs/starts50"); VS = [f"vol_{i:02d}" for i in range(1, 41)]; NUM = np.arange(1, 41)
rows, per = [], {}
def put(name, budget, note, t):
    budget = int(budget)
    per[f"{name} | limit {budget}"] = {v: [float(t[i, 0]), float(t[i, 1])] for i, v in enumerate(VS)}
    rows.append((name, budget, note, t))
# our search, both settings, both signals (25-image limit; the return move is charged)
import two_settings50 as TS
S = TS.fixed(1, 50)
for setting in ("known", "new"):
    for signal in ("raw", "corrected"):
        p = TS.OUT / f"{setting}_{signal}.jsonl"
        if not p.is_file(): continue
        Q = {(q["sample"], q["order"]): q for q in map(json.loads, p.open())}
        if any((v, o) not in Q for v in VS for o, _ in S[v]): print(setting, signal, "unfinished"); continue
        for tau in (.8, .9):
            t = np.array([np.mean(np.array([TS.stop_at(Q[v, o], tau)[:2] for o, _ in S[v]], float), 0) for v in VS])
            put(f"Our search, {setting}, {signal}, stop {int(tau*100)}%", 25, "recorded images only", t)
# their v3_clean
ep = O / "v3_clean_episodes.csv"
if ep.is_file():
    R = list(csv.DictReader(open(ep)))
    for lim in (25, 50):
        t = np.array([np.mean([[r["outcome"] == "success" and int(r["steps"]) <= lim, min(int(r["steps"]), lim)] for r in R if r["volume_id"] == v], 0) for v in VS])
        put("v3_clean (their main entry)", lim, "uses margin frames in the jump; replay", t)
# their direction-model finish
D = Path("local/v3_run/finish")
if (D / "out/fc02_fold4.npz").is_file():
    want = {}
    for r in csv.DictReader(open("outputs/fixed_starts_50.csv")): want.setdefault(r["volume_id"], set()).add((int(r["off_z"]), int(r["off_x"]), int(r["off_y"])))
    res = {}
    for f in range(5):
        z = np.load(D / f"out/fc02_fold{f}.npz")
        for k in z.files: res[k] = z[k]
    for tag, tau, label in (("all", "0.0", "reorder only, trained on all"), ("raster", "0.0", "reorder only, raster-trained"), ("all", "0.02", "stop below 0.02, trained on all"), ("raster", "0.02", "stop below 0.02, raster-trained")):
        for lim in (25, 50):
            T = []
            for v in VS:
                s = np.load(D / f"dump/{v}.npz")["s"]; m = np.array([tuple(int(a) for a in x) in want[v] for x in s])
                ok, n = res[f"{v}|{tag}|{tau}|ok"][m], res[f"{v}|{tag}|{tau}|n"][m]
                assert m.sum() == 50, (v, m.sum())
                T.append(np.mean(np.c_[(ok > 0) & (n <= lim), np.minimum(n, lim)], 0))
            put(f"v3_clean + direction model: {label}", lim, "their candidate; replay only", np.array(T))
# baselines read from saved runs
B = json.load(open(O / "baselines_lookup.json"))
names = {"RL agent as published, 3 seeds (budget 25)": (25, "official folds; trained with simulated images"), "RL agent as published, 3 seeds (budget 50)": (50, "same"),
         "RL retrained, recorded images only: rl_real_block (budget 25)": (25, "raw inputs, 3 seeds"), "RL retrained, recorded images only: rl_real_bright (budget 25)": (25, "brightness-corrected inputs, 3 seeds")}
for k, v in B.items():
    if k in names: b, note = names[k]; nm = k.split(" (budget")[0].replace("rl_real_block", "raw").replace("rl_real_bright", "corrected")
    else: m, b = k.rsplit(" (budget ", 1); b = int(b.rstrip(")")); nm, note = m, "classical / imitation, saved benchmark runs"
    put(nm, b, note, np.array([v["per"][x] for x in VS]))
def cell(t, m): return f"{100*t[m,0].mean():.1f} ± {100*t[m,0].std(ddof=1):.1f}", f"{t[m,1].mean():.1f} ± {t[m,1].std(ddof=1):.1f}"
lines = ["| Method | Limit | Success % (all 40) | Images (all 40) | Success % 1-13 | Success % 14-40 | Note |", "|---|---|---|---|---|---|---|"]
for name, b, note, t in sorted(rows, key=lambda r: (r[1], -r[3][:, 0].mean())):
    a, i = cell(t, NUM > 0); lines.append(f"| {name} | {b} | {a} | {i} | {cell(t, NUM <= 13)[0]} | {cell(t, NUM >= 14)[0]} | {note} |")
(O / "baseline_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); (O / "per_sample_scores.json").write_text(json.dumps(per, indent=1))
with open(O / "per_sample_scores.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "limit", "sample", "success", "images"])
    for name, b, _, t in rows:
        for i, v in enumerate(VS): w.writerow([name, b, v, f"{t[i,0]:.4f}", f"{t[i,1]:.3f}"])
print("\n".join(lines))
