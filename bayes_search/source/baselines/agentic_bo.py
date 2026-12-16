"""Agent-guided Bayesian optimization (prototype, not registered as a benchmark method).

A Gaussian process models log sharpness over (focus, stig-x, stig-y). Two optional
agents can steer it, and neither ever sees the optimum or the volume's shape:

* ``grader.compare(a, b)`` -> P(a is better focused than b), from the two images at
  visited setpoints. Enters the GP posterior as a probit preference likelihood
  (Chu & Ghahramani 2005), next to the numeric sharpness readings.
* ``advisor.belief(visited)`` -> (mean, sd) of a Gaussian belief over the optimum's
  position. Multiplies the acquisition function and fades as images accumulate
  (the piBO scheme, Hvarfner et al. 2022), so a wrong belief is eventually outvoted.

With both set to ``None`` this is plain GP-BO, the ablation every agent must beat.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.stats import norm

DEFAULTS = dict(measure="normvar", images=24, radius=2, length=3.0, noise=0.05, trend=1.0,
                ucb=1.0, beta=3.0, pairs=1, judge_noise=0.3)


def _kernel(a, b, length, trend):
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)) * np.sqrt(5) / length
    k = (1 + d + d ** 2 / 3) * np.exp(-d)
    # Quadratic trend: sharpness falls off smoothly and roughly symmetrically from best focus.
    u, v = a / 3.0, b / 3.0
    return k + trend * (1 + u @ v.T + (u ** 2) @ (v ** 2).T)


def _posterior(X, y, prefs, p):
    """Laplace posterior of the latent values at X. Returns (K^-1 f, (K + W^-1)^-1 equivalent)."""
    n = len(X)
    K = _kernel(X, X, p["length"], p["trend"]) + 1e-6 * np.eye(n)
    W, g0 = np.eye(n) / p["noise"], y / p["noise"]
    f = K @ np.linalg.solve(K + p["noise"] * np.eye(n), y)
    if prefs:
        i, j = np.array([(a, b) for a, b, _ in prefs]).T
        w = np.array([c for *_, c in prefs])
        D = np.zeros((len(prefs), n))
        D[np.arange(len(prefs)), i], D[np.arange(len(prefs)), j] = 1, -1
        D /= np.sqrt(2) * p["judge_noise"]
        for _ in range(8):
            z = D @ f
            r = np.exp(norm.logpdf(z) - norm.logcdf(z))
            H = D.T @ ((w * r * (z + r))[:, None] * D)
            W = np.eye(n) / p["noise"] + H
            g = g0 - f / p["noise"] + D.T @ (w * r)
            f = K @ np.linalg.solve(np.eye(n) + W @ K, W @ f + g)
    return np.linalg.solve(K, f), np.linalg.solve(np.eye(n) + W @ K, W)


def agentic_bo(ep, params, rng, grader=None, advisor=None):
    p = {**DEFAULTS, **params}
    start = tuple(ep.pos)
    X, y, prefs = [], [], []
    box = np.array(list(product(range(-p["radius"], p["radius"] + 1), repeat=3)))

    def image(pos):
        ep.move(pos)
        X.append(tuple(int(v) for v in pos))
        y.append(np.log(float(ep.value("measure__" + p["measure"], pos)) + 1e-12))

    def scaled():
        ya = np.asarray(y)
        return (ya - ya.mean()) / (ya.std() + 1e-9)

    def predict(cand):
        rel = np.asarray(X, float) - start
        Xc = cand - np.asarray(start, float)
        alpha, A = _posterior(rel, scaled(), prefs, p)
        Ks = _kernel(Xc, rel, p["length"], p["trend"])
        prior = 1 + p["trend"] * (1 + ((Xc / 3) ** 2).sum(1) + ((Xc / 3) ** 4).sum(1))
        return Ks @ alpha, np.sqrt(np.maximum(prior - np.einsum("ij,jk,ik->i", Ks, A, Ks), 1e-9))

    image(start)
    for axis in range(3):  # one small probe per knob, random direction
        q = list(start)
        q[axis] += int(rng.choice((-1, 1)))
        image(q)
    best = start
    while True:
        if grader is not None:  # ask about the newest image against the current favourites
            rank = [i for i in np.argsort(y)[::-1] if i != len(X) - 1][: p["pairs"]]
            for i in rank:
                a = float(grader.compare(X[-1], X[i]))
                hi, lo = (len(X) - 1, i) if a >= 0.5 else (i, len(X) - 1)
                prefs.append((hi, lo, abs(2 * a - 1)))
        mu_seen, _ = predict(np.asarray(X, float))
        best = X[int(np.argmax(mu_seen))]
        cand = np.asarray(best) + box
        mu, sd = predict(cand.astype(float))
        if len(X) >= p["images"]:
            return tuple(int(v) for v in cand[int(np.argmax(mu))])
        acq = mu + p["ucb"] * sd
        if advisor is not None:
            m, s = advisor.belief(X)
            logpi = -0.5 * (((cand - np.asarray(m, float)) / np.asarray(s, float)) ** 2).sum(1)
            acq = acq + p["beta"] / len(X) * logpi
        seen = {t for t in X}
        acq[[tuple(int(v) for v in c) in seen for c in cand]] = -np.inf
        image(cand[int(np.argmax(acq))])
