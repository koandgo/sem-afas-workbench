"""Fold 0, ALL starts, table back end, with failure analysis.  python v2_stencil/final.py [mode]  (est. 4-8 min)"""
import sys, time
from collections import Counter
import numpy as np
from ctrl import make_controller, env

mode = sys.argv[1] if len(sys.argv) > 1 else "lvp"
ctrl = make_controller(list(env.FOLDS[0]["train"]), mode)
rows, t0 = [], time.time()
for vid in env.FOLDS[0]["val"]:
    t = env.table(vid)
    for s in t.starts():
        ep = env.TableEp(t, s)
        try:
            ctrl(ep)
        except env.Done:
            pass
        ep.stop()
        rows.append((vid, ep.outcome, ep.steps, ep._abs, tuple(s)))
    r = [x for x in rows if x[0] == vid]
    print(f"{vid}: exact {100 * np.mean([x[1] == 'success' for x in r]):.1f}%  steps {np.mean([x[2] for x in r]):.2f}  n={len(r)}  [{time.time() - t0:.0f}s]", flush=True)
s = env._summ(rows)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "per_volume"})
fail = [x for x in rows if x[1] != "success"]
ch = Counter(int(max(map(abs, x[3]))) for x in fail)
print("failures by Chebyshev distance of final position:", dict(sorted(ch.items())))
print("failures by outcome:", Counter(x[1] for x in fail))
print("failures by volume:", Counter(x[0] for x in fail))
print("axes wrong (z,x,y) among failures:", np.round(np.mean([[c != 0 for c in x[3]] for x in fail], 0), 2))
for v in sorted(set(x[0] for x in fail)):
    print(v, "most common final positions:", Counter(tuple(int(c) for c in x[3]) for x in fail if x[0] == v).most_common(5))
st = np.array([x[2] for x in rows])
print("steps percentiles 10/50/90/max:", np.percentile(st, [10, 50, 90]), st.max())
