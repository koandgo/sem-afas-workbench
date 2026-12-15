"""Fold-0 evaluation with failure analysis.  python v2_local/final_eval.py [max_starts|0=all]"""
import sys, time, json, collections
import numpy as np
import ctrl as C
from ctrl import env

ms = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ms = None if ms <= 0 else ms
t0 = time.time()
c = C.make_controller(list(env.FOLDS[0]["train"]))
rng = np.random.default_rng(0)
rows = []
for vid in env.FOLDS[0]["val"]:
    t = env.table(vid); st = t.starts()
    if ms is not None and ms < len(st):
        st = st[np.sort(rng.choice(len(st), ms, replace=False))]
    for s in st:
        ep = env.TableEp(t, s)
        try: c(ep)
        except env.Done: pass
        ep.stop()
        rows.append((vid, ep.outcome, ep.steps, ep._abs, tuple(int(q) for q in s)))
    r = [x for x in rows if x[0] == vid]
    print(f"{vid}: exact {100 * np.mean([x[1] == 'success' for x in r]):.1f}%  steps {np.mean([x[2] for x in r]):.2f}  n={len(r)}  [{time.time() - t0:.0f}s]", flush=True)
n = len(rows)
fin = np.array([x[3] for x in rows]); ch = np.abs(fin).max(1)
print(f"TOTAL n={n} exact {100 * np.mean(ch == 0):.2f}%  within1 {100 * np.mean(ch <= 1):.2f}%  within2 {100 * np.mean(ch <= 2):.2f}%  steps {np.mean([x[2] for x in rows]):.2f}")
print("outcomes", collections.Counter(x[1] for x in rows))
print("steps histogram", sorted(collections.Counter(x[2] for x in rows).items()))
f = fin[ch > 0]
print("failures: chebyshev", sorted(collections.Counter(ch[ch > 0].tolist()).items()))
print("failures: axis wrong (z,x,y)", (f != 0).sum(0).tolist(), " single-axis", int(((f != 0).sum(1) == 1).sum()), "of", len(f))
print("failures: final offsets (top)", collections.Counter(map(tuple, f.tolist())).most_common(12))
json.dump([(a, b, int(c_), [int(q) for q in d], list(e)) for a, b, c_, d, e in rows], open(C.HERE / f"final_rows_{ms or 'all'}.json", "w"))
