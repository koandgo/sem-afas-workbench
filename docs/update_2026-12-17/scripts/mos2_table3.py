"""Summary Table 3, MoS2 part: exact and +-1-step (every knob within one step) success on the 125 non-edge starts, fair rules,
25 images. BO-Focus: outputs/mos2/combined_calibrated.json (Bayesian only, brightness left in); v4: outputs/v4_fair/mos2.json
(model trained on all 40 FASTGym volumes, centre window); RL agent and BEACON: outputs/mos2/rl_beacon.json; random search:
start + 23 distinct recorded settings, keep the sharpest by lmin2, 20 draws per start. One series: no spread between samples;
images are mean ± SD over runs.   python -I local/mos2_table3.py -> outputs/mos2/table3.json"""
import json, numpy as np
Z = np.load("outputs/mos2/scores.npz"); OFF = [tuple(int(a) for a in o) for o in Z["off"]]; S = dict(zip(OFF, Z["raw"]))
che = lambda p: max(map(abs, p)); out = {}
def show(k, L):
    e, p, n = (np.array([x[i] for x in L], float) for i in range(3))
    out[k] = dict(exact=100 * e.mean(), pm1=100 * p.mean(), images=[n.mean(), n.std(ddof=1)], runs=len(L))
    print(f"{k:14s} exact {100*e.mean():5.1f}  ±1 {100*p.mean():5.1f}  images {n.mean():.1f} ± {n.std(ddof=1):.1f}  ({len(L)} runs)")
L = []
for r in json.load(open("outputs/mos2/combined_calibrated.json"))["raw"]:
    st, b = r["start"], r["bayes"]
    if che(st) > 2: continue
    rec = [x for x in b["trail"] if tuple(p + q for p, q in zip(st, x)) in S]
    f = [p + q for p, q in zip(st, max(rec, key=lambda x: S[tuple(p + q for p, q in zip(st, x))]))]
    assert (che(f) == 0) == b["right"] and che(f) == b["far"]; L.append((b["right"], che(f) <= 1, b["images"]))
assert len(L) == 125; show("BO-Focus", L)
show("Probe-jump v4", [(r["right"], che(r["answer"]) <= 1, r["images"]) for r in json.load(open("outputs/v4_fair/mos2.json"))["inner"]])
R = json.load(open("outputs/mos2/rl_beacon.json"))
show("RL agent", [(x["stopped"] and che(x["final"]) == 0, x["stopped"] and che(x["final"]) <= 1, x["images"]) for x in R["rl"]])
show("BEACON", [(x["stopped"] and che(x["final"]) == 0, x["stopped"] and che(x["final"]) <= 1, x["images"]) for x in R["beacon"]])
rng = np.random.default_rng(0); L = []
for st in [o for o in OFF if che(o) <= 2]:
    others = [o for o in OFF if o != st]
    for _ in range(20):
        seq = [st] + [others[i] for i in rng.choice(len(others), size=23, replace=False)]; b = max(seq, key=S.get)
        L.append((b == (0, 0, 0), che(b) <= 1, len(seq) + (b != seq[-1])))
show("Random search", L)
json.dump(out, open("outputs/mos2/table3.json", "w"), indent=1)
