"""Baselines on the standard starts, read from their saved per-start runs (no new compute): the benchmark's classical methods and RL agents
at budgets 25 and 50, and the RL agents retrained on recorded images only (budget 25).  Every standard start is a lattice point, so each was
already run in the full 25,346-start benchmark.   python -I local/baseline_lookup50.py [starts.csv] [out.json]"""
import csv, glob, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else "outputs/fixed_starts_50.csv"; dst = sys.argv[2] if len(sys.argv) > 2 else "outputs/starts50/baselines_lookup.json"
VS = [f"vol_{i:02d}" for i in range(1, 41)]; NUM = np.arange(1, 41)
S = {}
for r in csv.DictReader(open(src, encoding="utf-8")): S[(r["volume_id"], int(r["focus_dac"]), int(r["stig_x_dac"]), int(r["stig_y_dac"]))] = r["volume_id"]
per_n = {v: sum(1 for k in S if k[0] == v) for v in VS}
def read(fh):
    out = {}
    for r in csv.DictReader(fh):
        k = (r["grid_id"], *(int(float(r[c])) for c in ("start_z", "start_x", "start_y")))
        if k in S: out.setdefault(k, []).append((r["outcome"] == "success", int(r["steps"])))
    return out
def merge(parts):
    R = {}
    for p in parts:
        for k, v in p.items(): R.setdefault(k, []).extend(v)
    return R
def table(R, seeds=1):
    miss = [k for k in S if len(R.get(k, [])) != seeds]
    if miss: return None, len(miss)
    by = {v: [] for v in VS}
    for k, v in R.items(): by[k[0]].append(np.mean(np.array(v, float), 0))
    return np.array([np.mean(by[v], 0) for v in VS]), 0
def fmt(t):
    f = lambda m: f"{100*t[m,0].mean():.1f} ± {100*t[m,0].std(ddof=1):.1f}% in {t[m,1].mean():.1f} ± {t[m,1].std(ddof=1):.1f}"
    return f(NUM > 0), f(NUM <= 13), f(NUM >= 14)
res = {}
def add(name, t, miss=0):
    if t is None: print(f"{name:42s} incomplete ({miss} starts missing)"); return
    a, b, c = fmt(t); print(f"{name:42s} {a} | 1-13 {b} | 14-40 {c}")
    res[name] = dict(starts=len(S), per={v: [float(t[i, 0]), float(t[i, 1])] for i, v in enumerate(VS)}, mean=[float(t[:, 0].mean()), float(t[:, 1].mean())], sd=[float(t[:, 0].std(ddof=1)), float(t[:, 1].std(ddof=1))])
print(f"{len(S)} starts, {len(set(k[0] for k in S))} samples. success ± SD between samples, images ± SD\n")
for budget, d in ((25, "methods_b25"), (50, "methods")):
    for m in sorted(p.name for p in Path(f"outputs/baselines/{d}").iterdir() if p.is_dir()):
        R = merge(read(open(f, encoding="utf-8")) for f in glob.glob(f"outputs/baselines/{d}/{m}/fold*/eval_val_final.csv"))
        add(f"{m} (budget {budget})", *table(R))
rl25 = [merge(read(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"outputs/baselines/rl_b25/rl_plain47_s{s}/fold*/eval_val_final.csv"))) for s in range(3)]
rl50 = [merge(read(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"outputs/runs/cv5_plain47_64_64_32/seed{s}/*/eval_val_final.csv"))) for s in range(3)]
for b, L in ((25, rl25), (50, rl50)):
    add(f"RL agent as published, 3 seeds (budget {b})", *table(merge(L), 3))
for z in ("rl_real_block", "rl_real_bright"):
    L = []
    with zipfile.ZipFile(f"{z}.zip") as Z:
        names = [n for n in Z.namelist() if re.search(r"rl_b25/rl_plain47_s\d/fold\d/eval_val_final\.csv$", n)]
        L = [read(io.TextIOWrapper(Z.open(n), encoding="utf-8")) for n in names]
    add(f"RL retrained, recorded images only: {z} (budget 25)", *table(merge(L), 3))
Path(dst).parent.mkdir(parents=True, exist_ok=True); Path(dst).write_text(json.dumps(res, indent=1)); print("written", dst)
