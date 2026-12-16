"""Can Claude tell from one image that no further adjustment would help? 14 samples, 0/1/2/4 steps from best."""
import sys; sys.path[:0]=[".","scripts"]
import numpy as np, json
from baselines.claude_agents import Claude, Images, _object, _number, _text, _setup
ASK = """This is a scanning electron microscope image taken while someone adjusts focus and two astigmatism \
knobs. Decide whether they should stop. They should stop only if this is the sharpest image the knobs can \
give: one notch on any knob would make it blurrier. Judge the finest detail visible, and remember that some \
samples are smooth and some images are noisy. `p_best` is your probability, from 0 to 1, that this is the \
sharpest setting rather than one or more notches away."""
S = _object(p_best=_number(0, 1))
sim, table, center = _setup(); rng = np.random.default_rng(5); cl = Claude(0.40)
vols = [v for v in sim.volume_ids if v not in ("vol_11","vol_20","vol_25","vol_32")]
rows = []
for v in rng.permutation(vols)[:14]:
    c = center(v); im = Images(sim, str(v), c)
    for k in (0, 1, 2, 4):
        while True:
            d = rng.integers(-2, 3, 3)
            if abs(d).sum() == k: break
        a = cl.ask([im.block(c + d), _text(ASK)], S)
        rows.append((str(v), k, a["p_best"] if a else .5))
json.dump(rows, open("outputs/claude_agents/stop_judge.json", "w"))
P = {k: np.array([r[2] for r in rows if r[1] == k]) for k in (0, 1, 2, 4)}
for k, p in P.items(): print(k, "steps off: mean", p.mean().round(2), "says stop (p>0.5)", int((p > .5).sum()), "of", len(p), sorted(p.round(2)))
auc = lambda a, b: np.mean([(x > y) + .5 * (x == y) for x in a for y in b]).round(2)
for k in (1, 2, 4): print("ranks best above", k, "off:", auc(P[0], P[k]), " within same sample:", np.mean((P[0] > P[k]) + .5 * (P[0] == P[k])).round(2))
print(cl.report())
