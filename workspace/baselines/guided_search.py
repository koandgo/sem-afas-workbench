"""Guided search as a coroutine, so many searches can share one batch of Claude questions.

``search`` is ``agentic_bo`` with three optional helpers asked through ``yield`` instead of
called: ("grade", new, old) -> P(new is better focused), ("advise", visited) -> (mean, sd) of
the best setting, and ("review", state) -> "stop", "go on" or "look elsewhere".

``stratified_sets`` splits the 40 samples into tuning and test halves matched on the RL
agent's held-out success, and draws starts evenly across its easy-to-hard range.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from baselines import bench
from baselines.agentic_bo import DEFAULTS, _kernel, _posterior
from baselines.episode import LEFT_AREA, SUCCESS, TRUNCATED, Episode, LeftArea, OutOfFrames, all_starts, grid_shape
from baselines.tables import load_table

REPO = Path(__file__).resolve().parents[1]
DEMO = ("vol_11", "vol_20", "vol_25", "vol_32")
SETTINGS = dict(measure="tenengrad", noise=0.1, ucb=2.0)
SEEDS = range(3)


@lru_cache(maxsize=None)
def table(v) -> dict:
    """The benchmark's measurement table plus the RL agent's two sharpness features.

    ``lmin`` is gradient energy along the weakest direction, so astigmatism cannot hide in it.
    """
    t = dict(load_table(v))
    with np.load(REPO / f"outputs/feature_tables/oob_beam_lmin_ptot/raw/{v}.npz") as z:
        cut = int(z["margin"]) - int(t["margin"])
        inner = (slice(cut, -cut),) * 3
        t["measure__lmin"], t["measure__ptot"] = z["features"][inner][..., 0], z["features"][inner][..., 1]
    return t



def center(v):
    return np.array(grid_shape(table(v))) // 2


def fold_of(v) -> int:
    return next(f["fold"] for f in bench.active().plan()["folds"] if v in f["val"])


# ---------------------------------------------------------------- RL agent results and sets

@lru_cache(maxsize=None)
def rl_results(cap: int) -> dict:
    """{(sample, start index): [(success, steps) per seed]} from the held-out benchmark runs."""
    B, out = bench.active(), defaultdict(list)
    for s, f in product(SEEDS, range(5)):
        p = (B.root / f"rl_b25/rl_plain47_s{s}/fold{f}" if cap == 25
             else REPO / f"outputs/runs/cv5_plain47_64_64_32/seed{s}/cv5_plain47_64_64_32_fold{f}") / "eval_val_final.csv"
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                t = table(r["grid_id"])
                at = tuple(int(np.flatnonzero(np.asarray(t[k]) == int(float(r[c])))[0])
                           for k, c in (("z_vals", "start_z"), ("x_vals", "start_x"), ("y_vals", "start_y")))
                out[r["grid_id"], at].append((r["outcome"] == "success", int(r["steps"])))
    return dict(out)


def difficulty() -> dict:
    """RL success per sample at 25 images, hardest first."""
    g = defaultdict(list)
    for (v, _), rs in rl_results(25).items():
        g[v].append(np.mean([r[0] for r in rs]))
    return dict(sorted(((v, float(np.mean(x))) for v, x in g.items()), key=lambda kv: kv[1]))


def stratified_sets(starts: int = 12, seed: int = 0) -> dict:
    """{"tune": [(sample, start)], "test": [...]}; demo samples always go to the tuning half."""
    rng, hard, out = np.random.default_rng(seed), list(difficulty()), {"tune": [], "test": []}
    halves = {"tune": [], "test": []}
    for a, b in zip(hard[::2], hard[1::2]):
        if (b in DEMO) != (a in DEMO):
            a, b = (a, b) if a in DEMO else (b, a)
        elif rng.random() < 0.5:
            a, b = b, a
        halves["tune"].append(a)
        halves["test"].append(b)
    for half, vs in halves.items():
        for v in vs:
            rs = rl_results(25)
            mine = [at for at in all_starts(table(v))]
            # Hardest to easiest for the RL agent, then every n-th one: covers the range without bias.
            key = {at: (-np.mean([r[0] for r in rs[v, at]]), np.mean([r[1] for r in rs[v, at]]), rng.random()) for at in mine}
            mine.sort(key=key.get)
            step = len(mine) / starts
            at0 = rng.random() * step
            out[half] += [(v, mine[int(at0 + i * step)]) for i in range(starts)]
    return out


# ---------------------------------------------------------------- the search

def search(ep, params, rng, grade=False, advise=False, review=None, trace=None):
    """Generator; yields questions, returns the final answer."""
    p = {**DEFAULTS, **SETTINGS, **params}
    start = tuple(ep.pos)
    X, y, prefs = [], [], []
    box = np.array(list(product(range(-p["radius"], p["radius"] + 1), repeat=3)))

    def image(pos):
        ep.move(pos)
        X.append(tuple(int(v) for v in pos))
        y.append(np.log(float(ep.value("measure__" + p["measure"], pos)) + 1e-12))

    def predict(cand):
        rel = np.asarray(X, float) - start
        Xc = cand - np.asarray(start, float)
        ya = np.asarray(y)
        alpha, A = _posterior(rel, (ya - ya.mean()) / (ya.std() + 1e-9), prefs, p)
        Ks = _kernel(Xc, rel, p["length"], p["trend"])
        prior = 1 + p["trend"] * (1 + ((Xc / 3) ** 2).sum(1) + ((Xc / 3) ** 4).sum(1))
        return Ks @ alpha, np.sqrt(np.maximum(prior - np.einsum("ij,jk,ik->i", Ks, A, Ks), 1e-9))

    image(start)
    for axis in range(3):
        q = list(start)
        q[axis] += int(rng.choice((-1, 1)))
        image(q)
    same, last = 0, None
    while True:
        if grade:
            rank = [i for i in np.argsort(y)[::-1] if i != len(X) - 1][: p["pairs"]]
            for i in rank:
                a = float((yield "grade", X[-1], X[i]))
                hi, lo = (len(X) - 1, i) if a >= 0.5 else (i, len(X) - 1)
                prefs.append((hi, lo, abs(2 * a - 1)))
        mu_seen, _ = predict(np.asarray(X, float))
        best = X[int(np.argmax(mu_seen))]
        cand = np.asarray(best) + box
        mu, sd = predict(cand.astype(float))
        answer = tuple(int(v) for v in cand[int(np.argmax(mu))])
        same = same + 1 if answer == last else 1
        last = answer
        state = dict(X=X, y=y, answer=answer, same=same, mu=mu, sd=sd, cand=cand, mu_seen=mu_seen)
        if trace is not None:
            trace(state)
        if len(X) >= p["images"]:
            return answer
        if review is not None and review(state):
            verdict = yield "review", {**state, "X": list(X), "y": list(y)}
            if verdict == "stop":
                return answer
        acq = mu + p["ucb"] * sd
        if advise:
            m, s = yield "advise", list(X)
            acq = acq + p["beta"] / len(X) * (-0.5 * (((cand - np.asarray(m, float)) / np.asarray(s, float)) ** 2).sum(1))
        seen = set(X)
        acq[[tuple(int(v) for v in c) in seen for c in cand]] = -np.inf
        image(cand[int(np.argmax(acq))])


class Run:
    """One search from one start, advanced question by question."""

    def __init__(self, v, at, cap, params, rng=None, **helpers):
        self.v, self.at, self.cap, self.c = v, tuple(at), cap, tuple(int(k) for k in center(v))
        self.ep = Episode(table(v), at, cap)
        self.trace = []
        t = lambda s: self.trace.append((len(s["X"]), s["answer"], s["answer"] in set(s["X"]), s["same"]))
        self.gen = search(self.ep, params, rng or np.random.default_rng(0), trace=t, **helpers)
        self.question, self.outcome, self.final = None, None, None
        self.send(None)

    def send(self, answer):
        try:
            self.question = self.gen.send(answer)
        except StopIteration as e:
            self.final = e.value
            self.outcome = (LEFT_AREA if not self.ep.in_area(e.value) else SUCCESS if tuple(e.value) == self.c else "wrong_stop")
        except LeftArea as e:
            self.final, self.outcome = e.pos, LEFT_AREA
        except OutOfFrames:
            self.final, self.outcome = self.ep.pos, TRUNCATED
        if self.outcome:
            self.question = None
        return self

    @property
    def ok(self):
        return self.outcome == SUCCESS

    @property
    def steps(self):
        return self.ep.cost


def finish(run, answer):
    """Answer every question locally with ``answer(run, kind, *args)``."""
    while run.question is not None:
        run.send(answer(run, *run.question))
    return run
