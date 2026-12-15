"""Near-optimum finish model (v2_stage1): 3 HGB regressors (offset of the current position from the optimum)
+ 1 binary classifier P(current position is exactly the optimum).  Trained on out-of-fold stage-1 landings."""
import time, joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from s1lib import *

C = COMPACT
NP_ = 2                      # previous finish visits used as inputs


def sfeat(fc, cross, crel, prev, m1res, ctx, nvis):
    """fc (n,137) current image; cross: list of 7 (n,137) stage-1 images (start, then 6 probes); crel list of 7 (n,3)
    offsets of those from the current position; prev: list of NP_ (feat (n,137) or None, rel (n,3) or None), most recent
    first; m1res (n,3) stage-1 fractional estimate of the optimum relative to current; ctx (n,3); nvis (n,1)."""
    n = len(fc)
    out = [fc[:, C], fc[:, 132:137]]
    dv = []
    for f, r in zip(cross, crel):
        out += [f[:, C] - fc[:, C], r]
        dv.append(f[:, 133] - fc[:, 133])
    dv = np.stack(dv, 1)
    out += [dv.max(1, keepdims=True), (dv > 0).sum(1, keepdims=True)]
    for f, r in prev:
        if f is None:
            out += [np.full((n, len(C) + 3), np.nan)]
        else:
            out += [f[:, C] - fc[:, C], r]
    out += [m1res, ctx, nvis]
    return np.hstack(out).astype(np.float32)


def gen(vols, oof_by_vol, probes, seed=0):
    """Synthetic finish states around out-of-fold landings. Returns X, Y (current offset from optimum)."""
    rng = np.random.default_rng(seed)
    Xs, Ys = [], []
    nb = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
    ax = np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
    for v in vols:
        t = env.table(v)
        s = t.starts(); r1 = oof_by_vol[v]
        L = s - np.rint(r1).astype(int)
        n = len(s)
        # current positions are drawn near the optimum INDEPENDENTLY of the earlier finish visits, and earlier visits are
        # random neighbours of the current one, so the move geometry carries no (synthetic) hint about being at the optimum
        def draw():
            u = rng.random(n)
            return np.where((u < 0.35)[:, None], 0, np.where((u < 0.75)[:, None], nb[rng.integers(0, 26, n)], L + nb[rng.integers(0, 26, n)]))
        def step():
            return np.where((rng.random(n) < 0.6)[:, None], ax[rng.integers(0, 6, n)], nb[rng.integers(0, 26, n)])
        cb = draw(); pb1 = cb + step()
        cc = draw(); pc1 = cc + step()
        pc2 = np.where((rng.random(n) < 0.3)[:, None], cc, pc1 + step())
        F = lambda p: t.F[t.rows(p)]
        for kind, frac in (("a", 1.0), ("b", 0.6), ("c", 0.45)):
            c, pv = {"a": (L, []), "b": (cb, [pb1]), "c": (cc, [pc1, pc2])}[kind]
            ok = t.in_area(c) & t.in_area(L) & (rng.random(n) < frac)
            for p in pv: ok &= t.in_area(p)
            if not ok.any(): continue
            c_, s_ = c[ok], s[ok]
            cross = [F(s_)] + [F(s_ + p) for p in probes]
            crel = [s_ - c_] + [s_ + p - c_ for p in probes]
            prev = [(F(p[ok]), p[ok] - c_) for p in pv] + [(None, None)] * (NP_ - len(pv))
            m1res = (s_ - r1[ok]) - c_
            Xs.append(sfeat(F(c_), cross, crel, prev, m1res, np.tile(t.context(), (len(c_), 1)), np.full((len(c_), 1), len(pv))))
            Ys.append(c_.astype(float))
    return np.vstack(Xs), np.vstack(Ys)


def fit_finish(X, Y, it=80, log=print):
    t0 = time.time()
    regs = []
    for a in range(3):
        regs.append(HistGradientBoostingRegressor(max_iter=it, learning_rate=0.15, max_leaf_nodes=31, l2_regularization=1.0).fit(X, Y[:, a]))
        log(f"   finish reg {a} fitted {time.time()-t0:.0f}s")
    clf = HistGradientBoostingClassifier(max_iter=it, learning_rate=0.15, max_leaf_nodes=31, l2_regularization=1.0).fit(X, (~Y.any(1)).astype(int))
    log(f"   finish clf fitted {time.time()-t0:.0f}s  (n={len(X)}, d={X.shape[1]}, exact share {100*(~Y.any(1)).mean():.0f}%)")
    return {"regs": regs, "clf": clf}


def make_ctrl(m1, fin, probes, thr=0.8, kmax=5, min_visits=1):
    """m1: list of 3 stage-1 regressors; fin: finish dict. Uses only image features, relative positions, context."""
    probes = [np.asarray(p) for p in probes]

    def ctrl(ep):
        ctx = ep.context()[None].astype(float)
        f0 = ep.feat
        cross = [f0[None]] + [ep.move_to(*p)[None].copy() for p in probes]
        cpos = [np.zeros(3, int)] + probes
        r1 = pred(m1, feats(cross[0], cross[1:], ctx, "hyb"))[0]
        o1 = -r1                                           # stage-1 estimate of the optimum (episode coordinates)
        cur = np.rint(o1).astype(int)
        fcur = ep.move_to(*cur)
        visits, ests, pes = [], [], []                    # finish visits: (pos, feat)
        for k in range(kmax + 1):
            prev = [(f[None], (p - cur)[None]) for p, f in visits[::-1][:NP_]]
            prev += [(None, None)] * (NP_ - len(prev))
            x = sfeat(fcur[None], cross, [(p - cur)[None] for p in cpos], prev, (o1 - cur)[None], ctx, np.array([[min(len(visits), NP_)]]))
            r = np.array([m.predict(x)[0] for m in fin["regs"]])
            pe = fin["clf"].predict_proba(x)[0, 1]
            visits.append((cur.copy(), fcur.copy())); ests.append(cur - r); pes.append(pe)
            obar = np.mean(ests, 0)
            q = np.rint(obar).astype(int)
            at_q = (q == cur).all()
            if at_q and pe >= thr and len(visits) >= min_visits:
                break
            if k == kmax or ep.steps_remaining <= 1:
                if not at_q and ep.steps_remaining >= 1:
                    best = max(range(len(visits)), key=lambda i: pes[i])       # fall back to the most convincing visit
                    tgt = q if pes[best] < 0.5 else visits[best][0]
                    if (tgt != cur).any():
                        ep.move_to(*tgt)
                break
            if at_q:                                       # unsure: look at the runner-up candidate
                a = int(np.abs(obar - q).argmax())
                nxt = q.copy(); nxt[a] += 1 if obar[a] >= q[a] else -1
                # prefer an unvisited neighbour
                if any((nxt == p).all() for p, _ in visits):
                    order = np.argsort(-np.abs(obar - q))
                    for b in order:
                        for sg in ((1, -1) if obar[b] >= q[b] else (-1, 1)):
                            c2 = q.copy(); c2[b] += sg
                            if not any((c2 == p).all() for p, _ in visits):
                                nxt = c2; break
                        else:
                            continue
                        break
            else:
                nxt = q
            cur = nxt
            fcur = ep.move_to(*cur)
        ep.stop()

    return ctrl


def make_ctrl_climb(m1, probes, max_finish=16):
    """Stage-1 jump, then a first-improvement 6-neighbour climb on log normalised variance (feature 133) with memory.
    Stops only when the best position seen has all 6 neighbours measured and none is sharper (then returns to it)."""
    probes = [np.asarray(p) for p in probes]
    NB = [np.array(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]

    def ctrl(ep):
        ctx = ep.context()[None].astype(float)
        cross = [ep.feat[None]] + [ep.move_to(*p)[None].copy() for p in probes]
        sharp = {(0, 0, 0): float(cross[0][0, 133])}
        for p, f in zip(probes, cross[1:]):
            sharp[tuple(int(v) for v in p)] = float(f[0, 133])
        o1 = -pred(m1, feats(cross[0], cross[1:], ctx, "hyb"))[0]          # stage-1 optimum estimate, episode coords
        best = tuple(int(v) for v in np.rint(o1))
        if best not in sharp:
            sharp[best] = float(ep.move_to(*best)[133])
        used = 0
        while used < max_finish and ep.steps_remaining > 1:
            res = o1 - np.array(best)                                       # where stage 1 thinks the optimum still is
            order = sorted(NB, key=lambda d: -float(d @ res))
            todo = [tuple(int(v) for v in np.array(best) + d) for d in order]
            todo = [q for q in todo if q not in sharp]
            if not todo:
                break
            q = todo[0]
            sharp[q] = float(ep.move_to(*q)[133]); used += 1
            if sharp[q] > sharp[best]:
                best = q
        if tuple(ep.pos) != best:
            ep.move_to(*best)
        ep.stop()

    return ctrl
