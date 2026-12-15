"""Fold 0, every start, table back end, with progress and failure analysis."""
import sys, time, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import ctrl as C, env
t0 = time.time()
c = C.make_controller(list(env.FOLDS[0]["train"]))
rows = []
for vid in env.FOLDS[0]["val"]:
    t = env.table(vid)
    for s in t.starts():
        ep = env.TableEp(t, s)
        try: c(ep)
        except env.Done: pass
        ep.stop(); rows.append((vid, ep.outcome, ep.steps, ep._abs, tuple(s)))
    vr = [r for r in rows if r[0] == vid]
    fails = collections.Counter(r[3] for r in vr if r[1] != "success")
    print(f"{vid}: n={len(vr)} exact {100*np.mean([r[1]=='success' for r in vr]):.1f}%  steps {np.mean([r[2] for r in vr]):.2f}  "
          f"outcomes {dict(collections.Counter(r[1] for r in vr))}  top failure end points {fails.most_common(4)}  [{time.time()-t0:.0f}s]", flush=True)
s = env._summ(rows)
print({k: v for k, v in s.items() if k != "per_volume"}, flush=True)
f = np.array([r[3] for r in rows if r[1] != "success"])
print("failures n=%d  chebyshev dist counts %s  per-axis nonzero share %s" % (len(f), dict(collections.Counter(np.abs(f).max(1))), (f != 0).mean(0).round(2)), flush=True)
