"""Pairwise step classifier: (image at B, image at B + s*e_axis) -> P(the step moved toward the optimum on that axis).
One binary HistGradientBoosting model per axis; trained on every adjacent pair within Chebyshev RTR+1 of the optimum."""
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from common import *
from feat import SL

E = np.eye(3, dtype=int)
SMALL = np.r_[np.arange(0, 20), np.arange(SL["harm"].start, SL["harm"].stop), 132, 133, 135, 136]
RTR = 3
GT = np.array([[a, b, c] for a in range(-RTR, RTR + 1) for b in range(-RTR, RTR + 1) for c in range(-RTR, RTR + 1)])


def xp(fb, fp, sign, ctx):
    """fb, fp (n,137); sign (n,) = +1/-1 step direction; ctx (n,3)."""
    return np.hstack([fb[:, SMALL], fp[:, SMALL] - fb[:, SMALL], np.asarray(sign, float)[:, None], ctx])


def pair_data(vols, ax):
    X, Y = [], []
    for v in vols:
        t = env.table(v)
        fb = t.F[t.rows(GT)]
        ctx = np.tile(t.context(), (len(GT), 1))
        for sg in (1, -1):
            X.append(xp(fb, t.F[t.rows(GT + sg * E[ax])], np.full(len(GT), sg), ctx))
            Y.append((np.abs(GT[:, ax] + sg) < np.abs(GT[:, ax])).astype(int))
    return np.vstack(X), np.concatenate(Y)


def fit_pair(vols, it=150):
    return [HistGradientBoostingClassifier(max_iter=it, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(*pair_data(vols, ax)) for ax in range(3)]


def pair_models(train_vols, verbose=True):
    train_vols = sorted(train_vols)
    f = CACHE / f"pair_{key(train_vols)}.joblib"
    if f.exists():
        d = joblib.load(f)
        if d["vols"] == train_vols:
            return d["models"]
    t0 = time.time()
    m = fit_pair(train_vols)
    if verbose:
        print(f"[pair] fitted in {time.time() - t0:.0f}s", flush=True)
    joblib.dump({"vols": train_vols, "models": m}, f)
    return m


if __name__ == "__main__":
    # inner GroupKFold(4) on training volumes: pair accuracy + simulated climb from near-optimum starts
    from collections import Counter
    tr = sorted(env.FOLDS[0]["train"])
    g2 = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
    res, acc = {}, []
    t0 = time.time()
    for k in range(4):
        te = tr[k::4]; fitv = [v for v in tr if v not in te]
        ms = fit_pair(fitv)
        print(f"fold {k + 1}/4 fitted {time.time() - t0:.0f}s", flush=True)
        for v in te:
            t = env.table(v)
            for ax in range(3):
                X, Y = pair_data([v], ax)
                p = ms[ax].predict_proba(X)[:, 1]
                near = np.abs(np.tile(GT, (2, 1))).max(1) <= 1
                acc.append((v, ax, ((p > 0.5) == Y)[near].mean(), ((p > 0.5) == Y).mean()))
            for thr in (0.5,):
                for s in g2:
                    ep = env.TableEp(t, s)
                    b, fb, vis, n = (0, 0, 0), ep.feat, {(0, 0, 0)}, 0
                    ctx = t.context()[None]
                    try:
                        while True:
                            todo = [(ax, sg, tuple(np.array(b) + sg * E[ax])) for ax in range(3) for sg in (1, -1)]
                            todo = [q for q in todo if q[2] not in vis]
                            if not todo or ep.steps_remaining <= 1:
                                break
                            ax, sg, p = todo[0]
                            fp = ep.move_to(*p); vis.add(p)
                            if ms[ax].predict_proba(xp(fb[None], fp[None], [sg], ctx))[0, 1] > thr:
                                b, fb = p, fp
                        if tuple(ep.pos) != b:
                            ep.move_to(*b)
                    except env.Done:
                        pass
                    ep.stop()
                    res.setdefault(int(np.abs(s).max()), []).append((v, ep.outcome == "success", ep.steps - 1, ep._abs))
        print(f"fold {k + 1}/4 simulated {time.time() - t0:.0f}s", flush=True)
    for ax in range(3):
        a = [x for x in acc if x[1] == ax]
        print(f"axis {ax}: pair accuracy near optimum {100 * np.mean([x[2] for x in a]):.1f}% (min vol {100 * min(x[2] for x in a):.0f}%)  all {100 * np.mean([x[3] for x in a]):.1f}%")
    for d, r in sorted(res.items()):
        print(f"start distance {d}: exact {100 * np.mean([x[1] for x in r]):.1f}%  extra images {np.mean([x[2] for x in r]):.1f}  n={len(r)}", flush=True)
    r = res[1]
    print("d1 per volume:", "  ".join(f"{v[-2:]}:{100 * np.mean([x[1] for x in r if x[0] == v]):.0f}" for v in tr))
    print("d<=1 failures end at:", Counter(tuple(int(q) for q in x[3]) for x in res[0] + res[1] if not x[1]).most_common(10))
