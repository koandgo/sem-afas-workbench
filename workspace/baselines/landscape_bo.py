"""Bayesian search with a prior learned from real focus landscapes, and a built-in stopping check.

The training samples of the fold give 32 measured landscapes: how (log) sharpness falls off
around the best setting. A hypothesis is (where the best setting is, which landscape shape,
flipped or not, how steep). Every image re-weights all hypotheses, so after n images the
search knows P(best setting = c) for every c. It images the most informative or most likely
setting, and stops once the favourite is probable enough: the early-stop review.

Only images the search asked for are used; the sample's own landscape, size and optimum are not.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

from baselines import bench
from baselines import guided_search as G

REACH = 6   # the best setting is sought within this many positions of the start on each knob
FAR = 13    # landscapes are extended this far from their peak
STEPS = np.array(list(product((-1, 0, 1), repeat=3)))
# Chosen on the 20 tuning samples of ``guided_search.stratified_sets`` and then left alone.
DEFAULTS = dict(measures=("lmin",), noise=(0.1,), grow=0.15, bias=1.0, scales=(0.75, 1.0, 1.33), flips=True, swap=False,
                soft=4.0, tail=3.0, pick="mix", switch=0.5, risk=0.05, temper=0.5, stop=0.8, images=24)


@lru_cache(maxsize=None)
def _landscape(v, measure):
    """Log sharpness around the best setting, extended outward by its edge values."""
    t, c = G.table(v), G.center(v)
    if measure == "net":
        from baselines import agent_net
        f = agent_net.NetGrader(G.fold_of(v), v).score.astype(float)
    else:
        f = np.log(np.asarray(t["measure__" + measure], float) + 1e-12)
    at = c + int(t["margin"])
    f = np.pad(f, [(FAR - int(a), FAR - int(n - 1 - a)) for a, n in zip(at, f.shape)], mode="edge")
    return (f - f[FAR, FAR, FAR]).astype(np.float32)


@lru_cache(maxsize=4)
def _library(fold, measure, scales, flips, swap, only=None):
    train = next(f for f in bench.active().plan()["folds"] if f["fold"] == fold)["train"]
    out = []
    for v in train:
        f = _landscape(v, measure)
        for perm in ((0, 1, 2), (0, 2, 1)) if swap else ((0, 1, 2),):
            g = f.transpose(perm)
            for sg in product((1, -1), repeat=3) if flips else ((1, 1, 1),):
                h = g[::sg[0], ::sg[1], ::sg[2]]
                out += [h * s for s in scales]
    return np.stack(out)


@lru_cache(maxsize=None)
def _outside(fold):
    """P(a setting m positions from the best one, on its worst knob, lies outside the area), from training samples."""
    train = next(f for f in bench.active().plan()["folds"] if f["fold"] == fold)["train"]
    reach = np.array([min(G.center(v)) + int(G.table(v)["margin"]) for v in train])
    return np.array([(reach < m).mean() for m in range(2 * FAR + 2)])


class Belief:
    """P(best setting) given the images so far; offsets are relative to the start.

    Hypotheses are kept as flat lists (landscape index, best setting) and the hopeless ones
    are dropped as evidence comes in, which keeps later steps fast.
    """

    KEEP = {4: 200_000, 8: 50_000, 14: 20_000}

    def __init__(self, fold, p):
        self.p, self.n = p, 2 * REACH + 1
        self.libs = [_library(fold, m, p["scales"], p["flips"], p["swap"]) for m in p["measures"]]
        T = len(self.libs[0])
        ax = np.abs(np.arange(self.n) - REACH)
        edge = -p["tail"] * np.maximum(ax - p["soft"], 0)  # flat near the start, unlikely far away
        prior = (edge[:, None, None] + edge[None, :, None] + edge[None, None, :]).astype(np.float32).ravel()
        self.where = np.stack(np.unravel_index(np.arange(self.n ** 3), (self.n,) * 3), 1) - REACH
        self.t = np.repeat(np.arange(T), self.n ** 3)
        self.c = np.tile(np.arange(self.n ** 3), T)
        self.prior = np.tile(prior, T)
        self.s0, self.s1, self.s2, self.lg = ([np.zeros(len(self.t), np.float32) for _ in self.libs] for _ in range(4))
        self.flat = [lib.reshape(T, -1) for lib in self.libs]
        self.full, self.count, self.out = True, 0, _outside(fold)

    def expected(self, k, x, t, c):
        d = FAR + np.asarray(x) - self.where
        at = (d[:, 0] * (2 * FAR + 1) + d[:, 1]) * (2 * FAR + 1) + d[:, 2]
        return self.flat[k][:, at].ravel() if t is None else self.flat[k][t, at[c]]

    def see(self, x, values):
        self.count += 1
        for k, y in enumerate(values):
            m = self.expected(k, x, None if self.full else self.t, self.c)
            r = float(y) - m
            # Landscapes agree near their peaks and differ further out, so trust falls with the drop.
            q = 1 / (self.p["noise"][k] ** 2 + (self.p["grow"] * m) ** 2)
            self.s0[k] += q
            self.s1[k] += r * q
            self.s2[k] += r * r * q
            self.lg[k] += 0.5 * np.log(q)

    def posterior(self):
        logp = self.prior.copy()
        for k in range(len(self.libs)):
            free = self.s0[k] + self.p["bias"] ** -2  # the overall level of the score is unknown
            logp += self.p["temper"] * (self.lg[k] - 0.5 * np.log(free) - 0.5 * (self.s2[k] - self.s1[k] ** 2 / free))
        w = np.exp(logp - logp.max())
        keep = self.KEEP.get(self.count)
        if keep and keep < len(w):
            i = np.argpartition(w, -keep)[-keep:]
            self.t, self.c, self.prior, w, self.full = self.t[i], self.c[i], self.prior[i], w[i], False
            for a in (self.s0, self.s1, self.s2, self.lg):
                a[:] = [b[i] for b in a]
        self.w = w / w.sum()
        return np.bincount(self.c, self.w, self.n ** 3).reshape((self.n,) * 3)

    def risk(self, xs):
        """P(outside the area) for each setting in xs."""
        pc = np.bincount(self.c, self.w, self.n ** 3)
        return np.array([(pc * self.out[np.abs(np.asarray(x) - self.where).max(1)]).sum() for x in xs])

    def spread(self, xs):
        """How much the guesses about the best setting disagree on what the image at x would score."""
        big = np.argpartition(self.w, -4000)[-4000:]
        t, c, w, out = self.t[big], self.c[big], self.w[big], np.zeros(len(xs))
        ok = w > w.max() * 1e-6
        big, t, c, w = big[ok], t[ok], c[ok], w[ok] / w[ok].sum()
        uc, inv = np.unique(c, return_inverse=True)
        wc = np.bincount(inv, w)
        for k, s in enumerate(self.p["noise"]):
            shift = self.s1[k][big] / (self.s0[k][big] + self.p["bias"] ** -2)
            for j, x in enumerate(xs):
                raw = self.expected(k, x, t, c)
                m, v = raw + shift, s * s + (self.p["grow"] * raw) ** 2
                mc = np.bincount(inv, w * m) / wc
                out[j] += (wc * (mc - (wc * mc).sum()) ** 2).sum() / (w * (v + (m - mc[inv]) ** 2)).sum()
        return out


def search(ep, params, rng, v, trace=None, review=None):
    """Generator with the same protocol as ``guided_search.search``; asks only for reviews."""
    p = {**DEFAULTS, **params}
    start, belief = np.array(ep.pos), Belief(G.fold_of(v), p)
    net = None
    if "net" in p["measures"]:
        from baselines import agent_net
        net = agent_net.NetGrader(G.fold_of(v), v)
    X, level = [], {}

    def image(pos):
        ep.move(pos)
        X.append(tuple(int(a) for a in pos))
        values = [net.at(net.score, X[-1]) if m == "net" else np.log(float(ep.value("measure__" + m, X[-1])) + 1e-12)
                  for m in p["measures"]]
        level[X[-1]] = values[0]
        belief.see(np.subtract(X[-1], start), values)

    image(start)
    while True:
        pc = belief.posterior()
        order = np.argsort(pc, axis=None)[::-1][:60]
        cand = np.stack(np.unravel_index(order, pc.shape), 1) - REACH
        pr, seen = pc.reshape(-1)[order], set(X)
        answer = tuple(int(a) for a in start + cand[0])
        state = dict(X=X, answer=answer, p=float(pr[0]), cand=cand, pr=pr, start=start)
        if trace is not None:
            trace(state)
        if len(X) >= p["images"]:
            return max(level, key=level.get) if p.get("top_last") else answer
        sure = pr[0] >= p["stop"] and (answer in seen or not p.get("confirm", True))
        if sure and p.get("top") and level[answer] < max(level.values()):
            sure = False
        check = None
        if sure and (p.get("rivals") or p.get("sides")):
            # Before stopping, image what could still prove the answer wrong.
            at = lambda c: tuple(int(a) for a in start + c)
            if p.get("rivals"):
                left = [c for c in cand[1:1 + p["rivals"]] if at(c) not in seen]
            else:
                d = [e for e in STEPS if abs(e).sum() == 1]
                if p["sides"] == "axis":  # one image on each knob's more likely side
                    d = [max((e, -e), key=lambda g: pc[tuple(np.clip(cand[0] + g + REACH, 0, pc.shape[0] - 1))]) for e in d[:3]
                         if at(cand[0] + e) not in seen and at(cand[0] - e) not in seen]
                left = [cand[0] + e for e in d if at(cand[0] + e) not in seen and np.abs(cand[0] + e).max() <= REACH]
            if left:
                ok = belief.risk(left) <= max(p["risk"], p.get("check_risk", 0))
                left = [c for c, good in zip(left, ok) if good]
            check = left[0] if left else None
        if sure and check is None:
            return answer
        if check is not None:
            image(start + check)
            continue
        if review is not None and review(state):
            verdict = yield "review", {**state, "X": list(X)}
            if verdict == "stop":
                return answer
            if isinstance(verdict, tuple) and verdict not in set(X):  # the reviewer names the setting to check
                if belief.risk([np.subtract(verdict, start)])[0] <= p["risk"]:
                    image(np.array(verdict))
                    continue
        new = [i for i, c in enumerate(cand) if tuple(int(a) for a in start + c) not in seen]
        # Anything within one position of a likely best setting may be imaged.
        if p["pick"] == "map" or (p["pick"] == "mix" and pr[0] >= p["switch"] and answer not in seen):
            nxt = cand[new[0]]
        else:
            near = {tuple(int(a) for a in c + d) for c in cand[:12] for d in STEPS}
            near = np.array([c for c in sorted(near) if tuple(int(a) for a in start + c) not in seen and np.abs(c).max() <= REACH])
            risk = belief.risk(near)
            near = near[risk <= max(p["risk"], risk.min())]
            nxt = near[int(np.argmax(belief.spread(near)))]
        image(start + nxt)


class Run(G.Run):
    def __init__(self, v, at, cap, params, rng=None, review=None):
        self.v, self.at, self.cap, self.c = v, tuple(at), cap, tuple(int(k) for k in G.center(v))
        self.ep, self.trace = G.Episode(G.table(v), at, cap), []
        self.gen = search(self.ep, params, rng, v, review=review, trace=lambda s: self.trace.append((len(s["X"]), s["answer"], s["answer"] in set(s["X"]), s["p"])))
        self.images = [self.at]  # every setting imaged, in order
        move = self.ep.move

        def noted(pos):
            at = move(pos)
            if at not in self.images:
                self.images.append(at)
            return at

        self.ep.move = noted
        self.question = self.outcome = self.final = None
        self.send(None)
