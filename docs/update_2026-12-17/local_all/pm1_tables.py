"""Exact and +-1-step success for every row of the summary's Tables 1 and 2, from saved runs (plus the reruns that record where
each run stopped: local/v4_inner.py std50, local/rl_fair_pm1.py).
+-1 step: the run stopped (not left the area, not cut off by the limit) within one step of the expert's setting on every knob
(Chebyshev distance <= 1). The benchmark's imitation runs record only the Manhattan distance, so they get no +-1 figure;
Manhattan <= 1 (one knob off by one) is printed for reference.
Mean ± SD between samples.   python -I local/pm1_tables.py  -> outputs/released50/pm1_tables.json"""
import csv, glob, json, sys
sys.path.insert(0, "local")
import numpy as np
import h2h_sim as H

DEV = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}; TEST = [v for v in range(1, 41) if v not in DEV]; ALL = list(range(1, 41))
S, R = H.sharp_sim("raw")
man = lambda p: sum(abs(int(a)) for a in p); che = lambda p: max(abs(int(a)) for a in p)

def table(recs, vols):
    """recs: (vol, exact, stopped, final offset or (manhattan, None), images)."""
    m = []
    for v in vols:
        x = [r for r in recs if r[0] == v]; assert x, v
        m.append([100 * np.mean([r[1] for r in x]), 100 * np.mean([r[2] and r[4] <= 1 for r in x]) if all(r[4] is not None for r in x) else np.nan,
                  100 * np.mean([r[2] and r[3] <= 1 for r in x]), np.mean([r[5] for r in x])])
    m = np.array(m); return dict(mean=m.mean(0).tolist(), sd=m.std(0, ddof=1).tolist())

out = {}
def show(t, name, d):
    out.setdefault(t, {})[name] = d; mu, sd = d["mean"], d["sd"]
    print(f"  {name:34s} exact {mu[0]:5.1f} ± {sd[0]:4.1f} | ±1 {mu[1]:5.1f} ± {sd[1]:4.1f} | one knob {mu[2]:5.1f} | images {mu[3]:4.1f} ± {sd[3]:3.1f}")

# ------------------------------------------------ Table 1: released rules, 2,000 standard starts, 40 samples
S50 = list(csv.DictReader(open("outputs/fixed_starts_50.csv")))
K50 = {(r["volume_id"], int(r["focus_dac"]), int(r["stig_x_dac"]), int(r["stig_y_dac"])) for r in S50}
HALF = {r["volume_id"]: (int(r["grid_size"]) - 1) // 2 for r in S50}
print("Table 1 (released rules, 2,000 starts, 40 samples)")
recs = []
for r in json.load(open("outputs/released50/ours_raw.json")):
    v, st = r["sample"], r["start"]
    if r["outcome"] == "left_area": recs.append((v, 0, False, 99, 99, r["images"])); continue
    b = max(r["trail"], key=lambda x: S[v][tuple(p + q for p, q in zip(st, x))]); f = [p + q for p, q in zip(st, b)]
    assert (man(f) == 0) == r["right"]; recs.append((v, int(r["right"]), True, man(f), che(f), r["images"]))
assert len(recs) == 2000; show("t1", "BO-Focus", table(recs, ALL))
recs = []
for f in range(5):
    for r in csv.DictReader(open(f"outputs/v4_inner/v4_std50_f{f}.csv")):
        fin = list(map(int, r["final"].split())); st = r["outcome"] in ("success", "wrong_stop")
        recs.append((int(r["volume_id"][-2:]), int(r["outcome"] == "success"), st, man(fin), che(fin), int(r["images"])))
assert len(recs) == 2000; show("t1", "Probe-jump v4", table(recs, ALL))

def bench(files, seeds=1):
    recs = []
    for fn in files:
        for r in csv.DictReader(open(fn)):
            k = (r["grid_id"], *(int(float(r[c])) for c in ("start_z", "start_x", "start_y")))
            if k not in K50: continue
            fin = [int(float(r[c])) for c in ("final_iz", "final_ix", "final_iy")] if "final_iz" in r else None
            recs.append((int(r["grid_id"][-2:]), int(r["outcome"] == "success"), r["outcome"] in ("success", "wrong_stop"),
                         int(float(r["final_distance"])), che([a - HALF[r["grid_id"]] for a in fin]) if fin else None, int(r["steps"])))
            if fin and r["outcome"] == "success": assert che([a - HALF[r["grid_id"]] for a in fin]) == 0
    assert len(recs) == 2000 * seeds, (files[0], len(recs)); return recs
RLo = json.load(open("outputs/released50/rl_open_pm1.json")); assert len(RLo) == 3 * 2000
show("t1", "RL agent (PPO, 3 seeds)", table([(int(r["vol"][-2:]), int(r["exact"]), r["stopped"], r["distance"], r["cheb"], r["images"]) for r in RLo], ALL))
show("t1", "  (check: RL saved benchmark runs)", table(bench(sorted(glob.glob("outputs/baselines/rl_b25/rl_plain47_s*/fold*/eval_val_final.csv")), 3), ALL))
for m, lab in (("imitation_dagger_aug", "Imitation (DAgger + aug.)"), ("coordinate_sweep", "Coordinate sweep"), ("hill_climb", "Hill climbing"),
               ("beacon", "BEACON"), ("random_sampling", "Random sampling"), ("mapfost", "MAPFoSt")):
    show("t1", lab, table(bench(sorted(glob.glob(f"outputs/baselines/methods_b25/{m}/fold*/eval_val_final.csv"))), ALL))

# ------------------------------------------------ Table 2: fair rules, 1,794 non-edge starts, 30 test samples
print("Table 2 (fair rules, 1,794 non-edge starts, 30 test samples)")
rows = json.load(open("outputs/h2h/ours_fastgym_raw.json")); assert len(rows) == 1794
recs = []
for r in rows:
    v, st, b = r["sample"], r["start"], r["bayes"]
    rec = [x for x in b["trail"] if tuple(p + q for p, q in zip(st, x)) in R[v]]
    best = max(rec, key=lambda x: S[v][tuple(p + q for p, q in zip(st, x))]); f = [p + q for p, q in zip(st, best)]
    assert (man(f) == 0) == b["right"] and che(f) == b["far"], (v, st)
    recs.append((v, int(b["right"]), True, man(f), che(f), b["images"]))
show("t2", "BO-Focus", table(recs, TEST))
recs = []
for fn in sorted(glob.glob("outputs/v4_fair/fastgym_*.json")):
    for vid, L in json.load(open(fn)).items():
        for r in L: recs.append((int(vid[-2:]), int(r["right"]), True, man(r["answer"]), che(r["answer"]), r["images"]))
assert len(recs) == 1794, len(recs); show("t2", "Probe-jump v4, retrained", table(recs, TEST))
RL = json.load(open("outputs/h2h/rl_fair_pm1.json")); assert len(RL) == 3 * 1794
show("t2", "RL agent", table([(int(r["vol"][-2:]), int(r["exact"]), r["stopped"], r["distance"], r["cheb"], r["images"]) for r in RL], TEST))
rng = np.random.default_rng(0); recs = []
for r in rows:
    v, st = r["sample"], tuple(r["start"]); others = [o for o in R[v] if o != st]
    for _ in range(20):
        seq = [st] + [others[i] for i in rng.choice(len(others), size=23, replace=False)]
        b = max(seq, key=lambda o: S[v][o]); recs.append((v, int(b == (0, 0, 0)), True, man(b), che(b), len(seq) + (b != seq[-1])))
show("t2", "Random search", table(recs, TEST))
json.dump(out, open("outputs/released50/pm1_tables.json", "w"), indent=1)
