"""Bayesian focus/astigmatism search with a prior learned from real sharpness maps. Needs numpy only.

This is a standalone copy of ``baselines/landscape_bo.py`` from our SEM-FASTGym working copy.
``python reproduce.py check`` verifies that it retraces the saved benchmark runs.

Idea
----
Every training sample gives one measured map of how sharpness falls off around its best setting.
A *guess* is: where the best setting is + which map (flipped or not) + how steep. Each new image
re-weights every guess, so after n images the search holds P(best setting = c) for every c.
It images the likeliest setting or the one the guesses disagree on most, and stops when one
setting is probable enough and has itself been imaged.

What the search may see
-----------------------
Only the sharpness of images it asked for, positions relative to its start, and the 32 maps of the
training samples. It never reads the sample's grid size, its edges, its own map or its best setting.
Those live in ``Episode``, which plays the microscope.

Units: one position = one grid step on each knob, in the order (focus, stigmator x, stigmator y).
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MARGIN = 2  # simulated images reach this many positions past the recorded grid
REACH = 6   # the best setting is sought within this many positions of the start on each knob
FAR = 13    # maps are extended (by their edge values) this far from their peak
STEPS = np.array(list(product((-1, 0, 1), repeat=3)))

DEFAULTS = dict(
    measure="lmin",            # which table in tables/ to read, see METRICS.md
    noise=0.1,                 # expected error of a log score at the best setting
    grow=0.15,                 # extra error per unit of log-score drop: maps differ more far from the peak
    bias=1.0,                  # spread of the unknown overall score level
    scales=(0.75, 1.0, 1.33),  # how much steeper or flatter than the training map
    flips=True,                # each map also mirrored along every knob (8 versions)
    soft=4.0, tail=3.0,        # start prior: flat within 4 positions, then exp(-3) per position
    temper=0.5,                # evidence counts half, because the guesses are never exactly right
    switch=0.5,                # image the favourite once it is this probable
    risk=0.05,                 # do not ask for a setting with more than this chance of being out of bounds
    stop=0.8,                  # stop once the favourite is this probable and has been imaged
    images=24,                 # answer after this many images whatever happens
    rivals=0,                  # optional: before stopping, image the next-likeliest k settings
    sides=None,                # optional: "axis" or "all", image neighbours of the answer before stopping
)


# ---------------------------------------------------------------- data

@lru_cache(maxsize=None)
def scores(v: str, measure: str = "lmin") -> np.ndarray:
    """Sharpness at every setting of sample v, including the MARGIN simulated shells around it."""
    with np.load(HERE / "tables" / f"{measure}.npz") as z:
        return z[v]


def samples() -> list[str]:
    return [f"vol_{i:02d}" for i in range(1, 41)]


def grid(v: str) -> int:
    """Recorded settings per knob (7, 9 or 11)."""
    return scores(v).shape[0] - 2 * MARGIN


def best(v: str) -> tuple[int, int, int]:
    """The expert's setting: always the middle of the recorded grid."""
    return (grid(v) // 2,) * 3


def all_starts(v: str) -> list[tuple[int, int, int]]:
    return list(product(range(grid(v)), repeat=3))


@lru_cache(maxsize=None)
def folds() -> list[dict]:
    return json.loads((HERE / "tables" / "folds_cv5.json").read_text(encoding="utf-8"))["folds"]


def training_samples(v: str) -> tuple[str, ...]:
    """The 32 samples of the folds v does not belong to."""
    return tuple(next(f for f in folds() if v in f["val"])["train"])


@lru_cache(maxsize=None)
def sample_info() -> dict:
    with (HERE / "tables" / "volumes.csv").open(encoding="utf-8") as fh:
        return {r["volume_id"]: r for r in csv.DictReader(fh)}


# ---------------------------------------------------------------- the microscope

class LeftArea(Exception):
    """The search asked for a setting more than MARGIN positions outside the recorded grid."""


class OutOfImages(Exception):
    """The search asked for more images than the cap allows."""


class Episode:
    """One run on one sample. Every image costs one step, repeats included; the start image is step 1."""

    def __init__(self, v: str, start, cap: int, measure: str = "lmin"):
        self.v, self.start, self.cap, self.table = v, tuple(start), cap, scores(v, measure)
        self.steps, self.simulated, self.order = 0, 0, []

    def image(self, offset) -> float:
        """Log sharpness at ``offset`` positions from the start."""
        at = tuple(int(a) + int(b) for a, b in zip(self.start, offset))
        size = self.table.shape[0]
        if not all(0 <= a + MARGIN < size for a in at):
            raise LeftArea(at)
        if self.steps >= self.cap:
            raise OutOfImages(at)
        self.steps += 1
        self.order.append(at)
        self.simulated += any(not 0 <= a < size - 2 * MARGIN for a in at)
        return float(np.log(float(self.table[tuple(a + MARGIN for a in at)]) + 1e-12))


# ---------------------------------------------------------------- the prior

@lru_cache(maxsize=None)
def sharpness_map(v: str, measure: str) -> np.ndarray:
    """Log sharpness of v relative to its best setting, extended outward by its edge values."""
    f = np.log(np.asarray(scores(v, measure), float) + 1e-12)
    at = np.array(best(v)) + MARGIN
    f = np.pad(f, [(FAR - int(a), FAR - int(n - 1 - a)) for a, n in zip(at, f.shape)], mode="edge")
    return (f - f[FAR, FAR, FAR]).astype(np.float32)


@lru_cache(maxsize=4)
def library(train: tuple[str, ...], measure: str, scales: tuple, flips: bool) -> np.ndarray:
    """Every map a guess can use: training sample x mirror x steepness."""
    signs = list(product((1, -1), repeat=3)) if flips else [(1, 1, 1)]
    return np.stack([sharpness_map(v, measure)[::a, ::b, ::c] * s
                     for v in train for a, b, c in signs for s in scales])


@lru_cache(maxsize=None)
def chance_outside(train: tuple[str, ...]) -> np.ndarray:
    """P(out of bounds | m positions from the best setting on the worst knob), from the training grids' sizes."""
    reach = np.array([min(best(v)) + MARGIN for v in train])
    return np.array([(reach < m).mean() for m in range(2 * FAR + 2)])


class Belief:
    """P(best setting) given the images so far. Offsets are relative to the start.

    Guesses are flat lists (map t, best setting c). The least likely are dropped after 4, 8 and 14
    images, which only saves time: dropping them earlier cost accuracy.
    """

    KEEP = {4: 200_000, 8: 50_000, 14: 20_000}

    def __init__(self, train, p):
        self.p, self.n, n = p, 2 * REACH + 1, 2 * REACH + 1
        lib = library(train, p["measure"], p["scales"], p["flips"])
        far = -p["tail"] * np.maximum(np.abs(np.arange(n) - REACH) - p["soft"], 0)
        prior = (far[:, None, None] + far[None, :, None] + far[None, None, :]).astype(np.float32).ravel()
        self.where = np.stack(np.unravel_index(np.arange(n ** 3), (n,) * 3), 1) - REACH
        self.t = np.repeat(np.arange(len(lib)), n ** 3)
        self.c = np.tile(np.arange(n ** 3), len(lib))
        self.prior = np.tile(prior, len(lib))
        self.s0, self.s1, self.s2, self.lg = (np.zeros(len(self.t), np.float32) for _ in range(4))
        self.flat, self.full, self.count, self.out = lib.reshape(len(lib), -1), True, 0, chance_outside(train)

    def expected(self, x, t, c):
        """Log score each guess predicts at x, relative to the score at its best setting."""
        d = FAR + np.asarray(x) - self.where
        at = (d[:, 0] * (2 * FAR + 1) + d[:, 1]) * (2 * FAR + 1) + d[:, 2]
        return self.flat[:, at].ravel() if t is None else self.flat[t, at[c]]

    def see(self, x, y: float):
        """Take in one image: offset x scored y."""
        self.count += 1
        m = self.expected(x, None if self.full else self.t, self.c)
        r = y - m
        q = 1 / (self.p["noise"] ** 2 + (self.p["grow"] * m) ** 2)
        self.s0 += q
        self.s1 += r * q
        self.s2 += r * r * q
        self.lg += 0.5 * np.log(q)

    def posterior(self) -> np.ndarray:
        free = self.s0 + self.p["bias"] ** -2  # the overall score level is unknown and integrated out
        logp = self.prior.copy()
        logp += self.p["temper"] * (self.lg - 0.5 * np.log(free) - 0.5 * (self.s2 - self.s1 ** 2 / free))
        w = np.exp(logp - logp.max())
        keep = self.KEEP.get(self.count)
        if keep and keep < len(w):
            i = np.argpartition(w, -keep)[-keep:]
            self.t, self.c, self.prior, w, self.full = self.t[i], self.c[i], self.prior[i], w[i], False
            self.s0, self.s1, self.s2, self.lg = self.s0[i], self.s1[i], self.s2[i], self.lg[i]
        self.w = w / w.sum()
        return np.bincount(self.c, self.w, self.n ** 3).reshape((self.n,) * 3)

    def risk(self, xs) -> np.ndarray:
        """P(out of bounds) for each offset in xs."""
        pc = np.bincount(self.c, self.w, self.n ** 3)
        return np.array([(pc * self.out[np.abs(np.asarray(x) - self.where).max(1)]).sum() for x in xs])

    def disagreement(self, xs) -> np.ndarray:
        """How much the best-setting guesses disagree on the score at each x, relative to the expected error."""
        big = np.argpartition(self.w, -4000)[-4000:]
        t, c, w = self.t[big], self.c[big], self.w[big]
        ok = w > w.max() * 1e-6
        big, t, c, w = big[ok], t[ok], c[ok], w[ok] / w[ok].sum()
        _, inv = np.unique(c, return_inverse=True)
        wc = np.bincount(inv, w)
        shift = self.s1[big] / (self.s0[big] + self.p["bias"] ** -2)
        out = np.zeros(len(xs))
        for j, x in enumerate(xs):
            raw = self.expected(x, t, c)
            m, v = raw + shift, self.p["noise"] ** 2 + (self.p["grow"] * raw) ** 2
            mc = np.bincount(inv, w * m) / wc
            out[j] = (wc * (mc - (wc * mc).sum()) ** 2).sum() / (w * (v + (m - mc[inv]) ** 2)).sum()
        return out


# ---------------------------------------------------------------- the search

def search(image, train, params=None, trace=None):
    """Run one search. ``image(offset)`` takes an image and returns its log sharpness. Returns the answer's offset."""
    p = {**DEFAULTS, **(params or {})}
    belief, seen = Belief(train, p), []

    def look(x):
        x = tuple(int(a) for a in x)
        y = image(x)
        seen.append(x)
        belief.see(x, y)

    look((0, 0, 0))
    while True:
        pc = belief.posterior()
        order = np.argsort(pc, axis=None)[::-1][:60]
        likely = np.stack(np.unravel_index(order, pc.shape), 1) - REACH
        p1, answer, done = float(pc.reshape(-1)[order[0]]), tuple(int(a) for a in likely[0]), set(seen)
        if trace is not None:
            trace.append((len(seen), answer, answer in done, p1))
        if len(seen) >= p["images"]:
            return answer
        if p1 >= p["stop"] and answer in done:
            check = _last_check(p, belief, pc, likely, done)
            if check is None:
                return answer
            look(check)
            continue
        if p1 >= p["switch"] and answer not in done:
            look(answer)
            continue
        near = {tuple(int(a) for a in c + d) for c in likely[:12] for d in STEPS}
        near = np.array([c for c in sorted(near) if c not in done and np.abs(c).max() <= REACH])
        risk = belief.risk(near)
        near = near[risk <= max(p["risk"], risk.min())]
        look(near[int(np.argmax(belief.disagreement(near)))])


def _last_check(p, belief, pc, likely, done):
    """The candidate fix for stopping too early: what could still prove the answer wrong? None = stop."""
    if not (p["rivals"] or p["sides"]):
        return None
    if p["rivals"]:
        left = [c for c in likely[1:1 + p["rivals"]] if tuple(int(a) for a in c) not in done]
    else:
        new = lambda e: tuple(int(a) for a in likely[0] + e) not in done
        d = [e for e in STEPS if abs(e).sum() == 1]
        if p["sides"] == "axis":  # one image on each knob's likelier side, unless that knob was already checked
            d = [max((e, -e), key=lambda g: pc[tuple(np.clip(likely[0] + g + REACH, 0, pc.shape[0] - 1))])
                 for e in d[:3] if new(e) and new(-e)]
        left = [likely[0] + e for e in d if new(e) and np.abs(likely[0] + e).max() <= REACH]
    if left:
        left = [c for c, r in zip(left, belief.risk(left)) if r <= p["risk"]]
    return left[0] if left else None


def run(v: str, start, cap: int = 25, params=None) -> dict:
    """One search on sample v. ``success`` means it stopped exactly on the expert's setting."""
    p = {**DEFAULTS, **(params or {})}
    ep, trace = Episode(v, start, cap, p["measure"]), []
    try:
        offset = search(ep.image, training_samples(v), p, trace)
        final = tuple(a + b for a, b in zip(ep.start, offset))
        outcome = "success" if final == best(v) else "wrong_stop"
        if not all(-MARGIN <= a < grid(v) + MARGIN for a in final):
            outcome = "left_area"
    except LeftArea as e:
        final, outcome = e.args[0], "left_area"
    except OutOfImages:
        final, outcome = ep.order[-1], "truncated"
    return dict(v=v, start=ep.start, final=final, outcome=outcome, success=outcome == "success", images=ep.steps,
                simulated=ep.simulated, settings=ep.order, trace=trace)


if __name__ == "__main__":
    r = run("vol_23", (0, 0, 0))
    for at, (n, answer, imaged, p1) in zip(r["settings"], r["trace"]):
        print(f"image {n:2d} at {at}: best guess {tuple(a + b for a, b in zip(r['start'], answer))}, {100 * p1:3.0f}% sure")
    print(f"{r['outcome']} after {r['images']} images; the expert's setting is {best('vol_23')}")
