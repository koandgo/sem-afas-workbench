"""Inner CV (training volumes, starts within Chebyshev 1): accept rule variants combining raw sharpness and the pair model.
   est. 4-6 min"""
import time
import numpy as np
from pair import *

tr = sorted(env.FOLDS[0]["train"])
g1 = np.array([[a, b, c] for a in range(-1, 2) for b in range(-1, 2) for c in range(-1, 2)])
RULES = {"lv": lambda dl, p: dl > 0, "pair": lambda dl, p: p > 0.5, "and": lambda dl, p: (dl > 0) and (p > 0.5), "or": lambda dl, p: (dl > 0) or (p > 0.5),
         "lv&p>.2": lambda dl, p: (dl > 0) and (p > 0.2), "p|(lv&p>.2)": lambda dl, p: p > 0.5 or ((dl > 0) and (p > 0.2))}
res = {r: [] for r in RULES}
t0 = time.time()
for k in range(4):
    te = tr[k::4]
    ms = fit_pair([v for v in tr if v not in te])
    for v in te:
        t = env.table(v); ctx = t.context()[None]
        cache = {}
        for name, rule in RULES.items():
            for s in g1:
                ep = env.TableEp(t, s)
                b, fb, done = (0, 0, 0), ep.feat, {(0, 0, 0)}
                try:
                    while True:
                        todo = [(ax, sg, tuple(np.array(b) + sg * E[ax])) for ax in range(3) for sg in (1, -1)]
                        todo = [q for q in todo if q[2] not in done]
                        if not todo or ep.steps_remaining <= 1:
                            break
                        ax, sg, p = todo[0]
                        fp = ep.move_to(*p); done.add(p)
                        ck = (tuple(ep._abs), ax, sg)
                        if ck not in cache:
                            cache[ck] = ms[ax].predict_proba(xp(fb[None], fp[None], [sg], ctx))[0, 1]
                        if rule(fp[LV] - fb[LV], cache[ck]):
                            b, fb = p, fp
                    if tuple(ep.pos) != b:
                        ep.move_to(*b)
                except env.Done:
                    pass
                ep.stop()
                res[name].append((v, int(np.abs(s).max()), ep.outcome == "success", ep.steps - 1))
    print(f"fold {k + 1}/4 {time.time() - t0:.0f}s", flush=True)
for name, r in res.items():
    d0 = [x for x in r if x[1] == 0]; d1 = [x for x in r if x[1] == 1]
    pv = "  ".join(f"{v[-2:]}:{100 * np.mean([x[2] for x in d1 if x[0] == v]):.0f}" for v in tr)
    print(f"{name:12s} d0 exact {100 * np.mean([x[2] for x in d0]):5.1f}%  d1 exact {100 * np.mean([x[2] for x in d1]):5.1f}%  d1 extra images {np.mean([x[3] for x in d1]):.1f}\n    {pv}", flush=True)
