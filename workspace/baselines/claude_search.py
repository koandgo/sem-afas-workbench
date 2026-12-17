"""Whole searches with Claude in charge (driver) or checking each proposed stop (reviewer).

    driver    Claude reads every setting tried with its sharpness score, names the next one to
              image and says how sure it is of the best; the search ends when it is sure enough.
    reviewer  ``landscape_bo`` searches; when it has a likely answer Claude gives its own
              probabilities. Both opinions are combined: stop, or image what Claude wants checked.

All searches move in step, so each round's questions go out as one half-price batch.
"""

from __future__ import annotations

import base64
import io
import json
from functools import lru_cache

import numpy as np

from baselines import guided_search as G
from baselines import landscape_bo as L
from baselines.claude_batch import SHORT, Batch

T = lambda s: {"type": "text", "text": s}  # noqa: E731
OFF = lambda q, s: "z{:+d} x{:+d} y{:+d}".format(*(int(a - b) for a, b in zip(q, s)))  # noqa: E731
NUM = {"type": "number"}
INT = {"type": "integer"}


def obj(**p):
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


SETTING = obj(z=INT, x=INT, y=INT)

# Typical numbers measured on the tuning samples only.
FACTS = """A scanning electron microscope has three knobs: focus (z), astigmatism x and astigmatism y, each with \
whole-number positions. Exactly one setting of all three gives the sharpest image, and the job is to find exactly that \
one with few images. Each image gets a sharpness score from a formula.

What is known from other samples:
- The score has one sharp peak at the best setting. One position off in focus typically leaves 70% of the peak score \
(range 60 to 82), two 35%, three 20%, four 14%. One position off on an astigmatism knob leaves 78% (65 to 92), two 47%, \
three 30%, four 20%. Errors on several knobs multiply, and both sides of a knob fall off about equally.
- So comparing the two sides of a knob shows which way the peak leans: equal scores on both sides mean the knob is centred.
- Far from the peak the score is low and nearly flat, so small differences there mean little; close to it, differences \
above about 5% are reliable.
- Sometimes astigmatism and focus errors partly cancel, which makes a diagonal ridge or a small false peak 3 to 6 \
positions away. A false peak scores well below the true one.
- The best setting is within about 4 positions of the start on each knob."""

DRIVE = FACTS + """

You choose the settings. Offsets are from the start, scores are relative to the best so far (100). Settings tried, worst first:
{table}

Lines through the current favourite, {best}:
{lines}

{n} images taken; at most {left} more. Moving more than 5 positions from the best setting on any knob ends the search in failure.

Work out where the peak most likely is. Then give:
- `best`: the offset you believe is exactly the best setting,
- `p_best`: your honest probability, 0 to 1, that it is exactly right,
- `next`: the untried setting to image next, the one that would best confirm or correct your belief. Early on take steps \
of 2 or 3 on the knobs you are unsure about; near the peak check the untried neighbours whose score could still be higher."""

REVIEW = FACTS + """

A search program proposes to stop. Offsets are from its favourite, A (score 100). Settings tried, worst first:
{table}

Lines through the favourite:
{lines}

Candidates for the best setting, with the program's probabilities, which compare the scores with those of 32 other samples:
{names}

The program is right about as often as it says, but it can miss a lean toward an untried neighbour or be caught on a false \
peak. Give your own probability that each candidate is exactly the best setting, and `other` for anything else, adding up \
to 1. In `check`, name the one untried setting (offset from A) that would best settle the remaining doubt."""


@lru_cache(maxsize=8000)
def _image(v, pos):
    from PIL import Image

    from baselines import claude_agents as C
    from sem_fastgym import SEMSimulator

    if not hasattr(_image, "sim"):
        _image.sim = SEMSimulator(str(G.REPO / "data/sem_fastgym_v1"))
    im, b = Image.fromarray(C.Images(_image.sim, v, G.center(v)).array(pos)), io.BytesIO()
    im.save(b, "PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(b.getvalue()).decode()}, "_size": im.size}


def score(v, q):
    t = G.table(v)
    m = int(t["margin"])
    return float(t["measure__lmin"][tuple(int(a) + m for a in q)])


def _table(v, X, origin, top):
    return "\n".join(f"{OFF(q, origin)}: {100 * score(v, q) / score(v, top):.0f}" for q in sorted(X, key=lambda q: score(v, q)))


def _lines(v, X, a):
    out = []
    for k, name in enumerate(("focus z", "astigmatism x", "astigmatism y")):
        on = sorted((q[k] - a[k], 100 * score(v, q) / score(v, a)) for q in X if all(q[j] == a[j] for j in range(3) if j != k))
        lack = [n for n, d in (("-1", -1), ("+1", 1)) if d not in {o[0] for o in on}]
        out.append(f"{name}: " + ", ".join(f"{d:+d}: {x:.0f}" for d, x in on) + (f"  (untried: {' and '.join(lack)})" if lack else ""))
    return "\n".join(out)


# ---------------------------------------------------------------- driver

def drive(ep, v, rng, images=24, sure=0.9, trace=None):
    start, X = tuple(ep.pos), []

    def image(pos):
        ep.move(pos)
        X.append(tuple(int(a) for a in pos))
        ep.value("measure__lmin", pos)  # reading the score is what counts as taking the image

    image(start)
    for axis in range(3):
        q = list(start)
        q[axis] += int(rng.choice((-1, 1)))
        image(q)
    while True:
        a = yield "drive", dict(X=list(X), start=start, left=images - len(X))
        top = max(X, key=lambda q: score(v, q))
        if a is None:  # no usable answer: fall back to the best image so far
            a = dict(best=dict(zip("zxy", np.subtract(top, start))), p_best=0.0, next=dict(zip("zxy", np.subtract(top, start))))
        best, nxt = (tuple(int(start[i] + a[f][k]) for i, k in enumerate("zxy")) for f in ("best", "next"))
        p = float(a["p_best"])
        p = p / 100 if p > 1 else p
        if trace is not None:
            trace((len(X), best, best in set(X), p))
        if len(X) >= images or (p >= sure and best in X):
            return best
        if nxt in X:
            nxt = best
        if nxt in X:  # nothing new named: an untried neighbour of the favourite
            nxt = next((q for q in (tuple(np.add(best, d)) for d in sorted(L.STEPS.tolist(), key=lambda d: np.abs(d).sum())) if q not in X), None)
            if nxt is None:
                return best
        image(nxt)


class Driver(G.Run):
    def __init__(self, v, at, cap, rng, **kw):
        self.v, self.at, self.cap, self.c = v, tuple(at), cap, tuple(int(k) for k in G.center(v))
        self.ep, self.trace = G.Episode(G.table(v), at, cap), []
        self.gen = drive(self.ep, v, rng, trace=self.trace.append, **kw)
        self.question = self.outcome = self.final = None
        self.send(None)


def lean(v, X, top):
    """Peak position from a curve with the typical fall-off, fitted to the scores near the favourite."""
    near = [q for q in X if np.abs(np.subtract(q, top)).max() <= 3]
    d = np.array([np.subtract(q, top) for q in near], float)
    y = np.log([score(v, q) / score(v, top) for q in near])
    b = np.array([0.35, 0.22, 0.22])  # log drop for one position, squared beyond that
    w = 1 / (0.05 + 0.15 * (b * d ** 2).sum(1))
    A = np.c_[np.ones(len(d)), 2 * b * d] * w[:, None]
    P = np.diag([1e-3, 0.3, 0.3, 0.3])  # weak pull to the favourite for knobs not yet tested
    m = np.linalg.solve(A.T @ A + P, A.T @ ((y + (b * d ** 2).sum(1)) * w))[1:]
    return np.clip(m, -4, 4)


def drive_question(v, s, pictures=0, hint=False):
    X, top = s["X"], max(s["X"], key=lambda q: score(v, q))
    c = []
    if pictures:
        for q in sorted(X, key=lambda q: -score(v, q))[:pictures]:
            c += [T(f"Image at {OFF(q, s['start'])}:"), _image(v, q)]
    text = DRIVE.format(table=_table(v, X, s["start"], top), best=OFF(top, s["start"]), lines=_lines(v, X, top), n=len(X), left=s["left"])
    if hint:
        m = lean(v, X, top) + np.subtract(top, s["start"])
        text += ("\n\nA curve with the typical fall-off, fitted to the scores near the favourite, puts the peak at "
                 f"z{m[0]:+.1f} x{m[1]:+.1f} y{m[2]:+.1f} (offset from the start). It is rough, usually within one or two positions, "
                 "and gets better as more settings around the peak are tried. If it rounds to an untried setting, that is often the one to image next.")
    return c + [T(text)], obj(best=SETTING, p_best=NUM, next=SETTING)


# ---------------------------------------------------------------- reviewer

class Asker:
    """Ask when the program has a likely answer it has imaged, and again after the answer or two images change."""

    def __init__(self, ask_from):
        self.at, self.last, self.n = ask_from, None, 0

    def __call__(self, s):
        due = s["p"] >= self.at and s["answer"] in set(s["X"]) and len(s["X"]) >= 5
        if due and (s["answer"] != self.last or len(s["X"]) >= self.n + 2):
            self.last, self.n = s["answer"], len(s["X"])
            return True
        return False


def review_question(v, s, pictures=False):
    X, a = s["X"], s["answer"]
    opts = [tuple(int(k) for k in s["start"] + q) for q in s["cand"][:4]]
    names = "\n".join(f"{n}: offset {OFF(o, a)}, " + (f"score {100 * score(v, o) / score(v, a):.0f}" if o in X else "untried") + f", program says {p:.2f}"
                      for n, o, p in zip("ABCD", opts, s["pr"]))
    c = []
    if pictures:
        for n, o in zip("ABCD", opts):
            if o in X:
                c += [T(f"Candidate {n}:"), _image(v, o)]
    return c + [T(REVIEW.format(table=_table(v, X, a, a), lines=_lines(v, X, a), names=names))], \
        obj(A=NUM, B=NUM, C=NUM, D=NUM, other=NUM, check=SETTING)


def combine(s, a, weight=0.5):
    """Weighted geometric mean of the program's and Claude's probabilities for A, B, C, D, other."""
    F = np.array([*s["pr"][:4], max(1 - float(np.sum(s["pr"][:4])), 1e-3)])
    Z = np.clip([float(a[k]) for k in ("A", "B", "C", "D", "other")], 0.005, None)
    b = F ** (1 - weight) * (Z / Z.sum()) ** weight
    return b / b.sum()


# ---------------------------------------------------------------- lock-step runner

def play(runs, model, effort, batch: Batch, live=False, tag="", pictures=0, sure=0.8, weight=0.5, rounds=60, use_check=True, hint=False):
    """Advance every run together until all are finished."""
    for k in range(rounds):
        open_ = [r for r in runs if r.question is not None]
        if not open_:
            break
        qs = []
        for r in open_:
            kind, s = r.question
            qs.append((SHORT[model], effort, *(drive_question(r.v, s, pictures, hint) if kind == "drive" else review_question(r.v, s, pictures))))
        answers = batch.ask(qs, live=live, tag=f"{tag} round {k + 1}")
        for r, a in zip(open_, answers):
            kind, s = r.question
            if kind == "drive":
                r.send(a)
                continue
            if a is None:
                r.send("stop" if s["p"] >= sure else "go on")
                continue
            b = combine(s, a, weight)
            r.reviews = getattr(r, "reviews", []) + [(len(s["X"]), s["answer"], float(s["p"]), a, float(b[0]))]
            check = tuple(int(s["answer"][i] + a["check"][n]) for i, n in enumerate("zxy"))
            r.send("stop" if b[0] >= sure else check if use_check else "go on")
    return runs


def summary(runs):
    return dict(n=len(runs), success=float(np.mean([r.ok for r in runs])), images=float(np.mean([r.steps for r in runs])),
                left=float(np.mean([r.outcome == G.LEFT_AREA for r in runs])))


def dump(runs):
    return json.loads(json.dumps([dict(v=r.v, at=r.at, c=r.c, outcome=r.outcome, final=r.final, steps=r.steps, trace=r.trace,
                                       reviews=getattr(r, "reviews", [])) for r in runs], default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o)))
