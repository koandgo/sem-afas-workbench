"""Top-5 methods on all 4,000 starts of fixed_starts_100.csv: non-edge (1,794, the earlier runs) + edge (2,206, edge_runs.py).
Mean ± SD between per-sample averages; paired bootstrap over samples (20,000 draws, seed 0).
    .venv/Scripts/python.exe local/edge_score.py   -> outputs/edge/results.txt and results.json"""
import csv, json, sys
sys.path[:0] = [".", "local"]
import numpy as np

DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}
lines = []
def say(x=""):
    print(x, flush=True); lines.append(x)


def boot(d, n=20000):
    return np.percentile(d[np.random.default_rng(0).integers(len(d), size=(n, len(d)))].mean(1), [2.5, 97.5], axis=0)


R = {}                       # method -> {(sample number, "inner"|"edge"): [(right 0/1, images), ...]}
def add(m, v, split, right, images): R.setdefault(m, {}).setdefault((v, split), []).append((100 * int(bool(right)), float(images)))


# 1. calibrated Bayesian search (h2h_ours.py on non-edge, edge_runs.py bayes on edge)
for sig, b in (("corrected", "out"), ("raw", "in")):
    for split, path in (("inner", f"outputs/h2h/ours_fastgym_{sig}.json"), ("edge", f"outputs/edge/bayes_{sig}.json")):
        for r in json.load(open(path)): add(f"Calibrated Bayesian search | {b}", r["sample"], split, r["bayes"]["right"], r["bayes"]["images"])

# 2-3. trained search 4 images then climb, and climb only (the frozen finalists of outputs/model_search, scored as in ms_final_score.py)
import ms_signals, ms_finish as M, ms_round2 as R2
from ms_search import starts
DI = starts("all", 999); DE = {v: [] for v in DI}
for r in csv.DictReader(open("outputs/edge/fixed_starts_edge.csv", encoding="utf-8")):
    DE[r["volume_id"]].append((int(r["order"]), (int(r["iz"]), int(r["ix"]), int(r["iy"]))))
for b, sc in (("out", "lmin1.5/mean2+hmin2/mean2"), ("in", "lmin1.5+hmin2")):
    Q = {**M.load(f"final_{b}"), **M.load(f"edge_{b}")}
    for split, D in (("inner", DI), ("edge", DE)):
        for v, L in D.items():
            for o, a in L:
                x = M.after_search(Q[v, o], .5, sc, cap=4); add(f"Trained search 4 images, then climb | {b}", int(v[4:]), split, x[0], x[1])
                x = R2.go(v, a, sc); add(f"Climb only | {b}", int(v[4:]), split, x[0], x[1])

# 4. two probes, blur-formula jump, then neighbour check (probe_jump.py searches, replayed with the finish: hand over at 30% or 12 images)
from probe_jump_finish import sharp, replay
for sig, b in (("corrected", "out"), ("raw", "in")):
    S = sharp(sig)
    for split, path in (("inner", f"outputs/probe_jump/molab/probe_jump/{sig}_a.jsonl"), ("edge", f"outputs/edge/pj_{sig}.jsonl")):
        for q in map(json.loads, open(path)):
            x = replay(q, S, .3, 12); add(f"Probes, formula jump, neighbour check | {b}", q["vol"], split, x[0], x[1])

# 5. older trained map search at the 50% stop, and the RL agent: saved per-sample averages per split (inner_scores.py)
A = json.load(open("outputs/claude_agents/inner_starts.json")); A = A.get("arms", A)
SAVED = {"Older trained map search, 50% stop | out": "known corrected stop50", "Older trained map search, 50% stop | in": "known raw stop50",
         "RL agent, recorded images only | in": "rl refused", "RL agent as published (simulated frames past the edge) | in": "rl published"}
N = {}
for r in csv.DictReader(open("outputs/fixed_starts_100.csv", encoding="utf-8")):
    k = (int(r["volume_id"][-2:]), "edge" if r["on_edge"] == "1" else "inner"); N[k] = N.get(k, 0) + 1


def table(m, keep, split):
    vs = [v for v in range(1, 41) if keep(v)]
    if m in SAVED:
        a = A[SAVED[m]]; return np.array([a[split]["per"][f"vol_{v:02d}"] for v in vs])
    pick = lambda v: R[m].get((v, "inner"), []) * (split != "edge") + R[m].get((v, "edge"), []) * (split != "inner")
    for v in vs: assert len(pick(v)) == (N.get((v, "inner"), 0) if split != "edge" else 0) + (N.get((v, "edge"), 0) if split != "inner" else 0), (m, v, split)
    return np.array([np.mean(pick(v), 0) for v in vs])


METHODS = ["Trained search 4 images, then climb", "Calibrated Bayesian search", "Climb only", "Probes, formula jump, neighbour check", "Older trained map search, 50% stop"]
fmt = lambda t: f"{t[:, 0].mean():5.1f} ± {t[:, 0].std(ddof=1):4.1f}% in {t[:, 1].mean():4.1f} ± {t[:, 1].std(ddof=1):3.1f}"
out = {}
say("Top-5 methods with edge starts included. Same methods, settings and rules as the non-edge runs (recorded images only,")
say("refusals cost an image, 25 images, nothing told about edges); only the starts differ: fixed_starts_100.csv = 1,794 non-edge")
say("+ 2,206 edge starts (a knob at its first or last recorded position). Mean ± SD between samples; ranges: paired bootstrap.")
for gname, keep in (("30 test samples", lambda v: v not in DEV), ("all 40 samples", lambda v: True)):
    for split, sname in (("all", "all 4,000 starts"), ("edge", "edge starts only (2,206)"), ("inner", "non-edge starts only (1,794, as before)")):
        say(f"\n{gname.upper()}, {sname}")
        say(f"  {'':52s}{'brightness divided out':>32s}{'brightness left in':>32s}")
        for m in METHODS + ["RL agent, recorded images only", "RL agent as published (simulated frames past the edge)"]:
            cells = []
            for b in ("out", "in"):
                k = f"{m} | {b}"
                if k in R or k in SAVED: t = table(k, keep, split); cells.append(fmt(t)); out.setdefault(gname, {}).setdefault(split, {})[k] = t.tolist()
                else: cells.append("same run" if m.startswith("RL") else "-")
            say(f"  {m:52s}{cells[0]:>32s}{cells[1]:>32s}")
    say(f"\n{gname.upper()}, differences (points, images; 95% range over samples)")
    for split in ("all", "edge"):
        for m in METHODS:
            for b in ("out", "in"):
                d = table(f"{m} | {b}", keep, split) - table("RL agent, recorded images only | in", keep, split); c = boot(d)
                say(f"  [{split:4s}] {m+' | '+b:58s} minus RL recorded-only: {d[:, 0].mean():+5.1f} ({c[0, 0]:+.1f} to {c[1, 0]:+.1f}), images {d[:, 1].mean():+.2f}")
        for b in ("out", "in"):
            a_, b_ = f"Trained search 4 images, then climb | {b}", f"Calibrated Bayesian search | {b}"
            d = table(a_, keep, split) - table(b_, keep, split); c = boot(d)
            say(f"  [{split:4s}] trained search + climb minus calibrated Bayesian | {b}: {d[:, 0].mean():+5.1f} ({c[0, 0]:+.1f} to {c[1, 0]:+.1f}), images {d[:, 1].mean():+.2f} ({c[0, 1]:+.2f} to {c[1, 1]:+.2f})")
    for m in METHODS:
        for b in ("out", "in"):
            d = table(f"{m} | {b}", keep, "edge") - table(f"{m} | {b}", keep, "inner"); c = boot(d)
            say(f"  edge minus non-edge, {m+' | '+b:58s} {d[:, 0].mean():+5.1f} ({c[0, 0]:+.1f} to {c[1, 0]:+.1f}), images {d[:, 1].mean():+.2f}")
open("outputs/edge/results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(out, open("outputs/edge/results.json", "w"))
