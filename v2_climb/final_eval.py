import collections
import ctrl as C
from common import *
ctrl = C.make_controller(list(env.FOLDS[0]["train"]))
rng = np.random.default_rng(0); rows = []; t0 = time.time()
for vid in env.FOLDS[0]["val"]:
    t = env.table(vid); st = t.starts(); st = st[np.sort(rng.choice(len(st), 60, replace=False))]
    for s in st:
        ep = env.TableEp(t, s); ctrl(ep); rows.append((vid, ep.outcome, ep.steps, ep._abs))
    r = [x for x in rows if x[0] == vid]
    print(vid, f"exact {100*np.mean([x[1]=='success' for x in r]):.0f}% steps {np.mean([x[2] for x in r]):.1f}", "fail ends:", collections.Counter(x[3] for x in r if x[1] != 'success').most_common(5), f"{time.time()-t0:.0f}s", flush=True)
print("ALL exact", np.mean([x[1]=='success' for x in rows]), "steps", np.mean([x[2] for x in rows]), "n", len(rows), "outcomes", collections.Counter(x[1] for x in rows))
print("steps percentiles 10/50/90", np.percentile([x[2] for x in rows], [10, 50, 90]))
