"""Climb alone on TRAINING volumes, started at every point within Chebyshev 2 of the optimum (no stage 1). ~10 s."""
import numpy as np
from ctrl import *
tr = sorted(env.FOLDS[0]["train"])
g = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
res = {}
for v in tr:
    t = env.table(v)
    for s in g:
        ep = env.TableEp(t, s)
        try:
            climb(ep, {(0, 0, 0): float(ep.feat[LV])})
        except env.Done:
            pass
        ep.stop()
        res.setdefault(int(np.abs(s).max()), []).append((v, ep.outcome == "success", ep.steps - 1, ep._abs))
for d, r in res.items():
    print(f"start distance {d}: exact {100*np.mean([x[1] for x in r]):.1f}%  extra images {np.mean([x[2] for x in r]):.1f}  n={len(r)}", flush=True)
r = res[1]
print("d1 per volume:", "  ".join(f"{v[-2:]}:{100*np.mean([x[1] for x in r if x[0]==v]):.0f}" for v in tr))
from collections import Counter
print("d1 failures end at:", Counter(tuple(int(q) for q in x[3]) for x in r if not x[1]).most_common(12))
