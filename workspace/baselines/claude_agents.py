"""Claude as the grader and advisor for ``baselines.agentic_bo`` (runs locally, needs a key).

    python scripts/set_claude_key.py                              # once
    python -m baselines.claude_agents check                       # one comparison
    python -m baselines.claude_agents calibrate --pairs 60        # how accurate is the grader?
    python -m baselines.claude_agents demo                        # the four demo samples
    python -m baselines.claude_agents demo --history              # ... showing Claude every image so far
    python -m baselines.claude_agents demo --trained              # ... with the trained model's advice

Claude sees only images and knob offsets relative to the start: never the optimum, the
sample's name or the size of the search range. Answers are cached on disk, so a stopped run
resumes without paying twice, and every command stops at ``--max-usd``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

MODEL = "claude-opus-5-5"
USD_IN, USD_OUT = 4.0 / 1e6, 20.0 / 1e6
USD_CACHE_WRITE, USD_CACHE_READ = 5.0 / 1e6, 0.2 / 1e6  # repeated images are billed as cache reads
STORE = REPO / "outputs/claude_agents"

GRADE = """These are two scanning electron microscope images, A then B, of the same area of one \
sample. Only the focus and astigmatism settings differ. Which image is closer to perfect focus?

Judge fine detail: crisp edges and small features that are resolved in one image and smeared in \
the other. Directional smearing means astigmatism and counts as worse. Ignore brightness, contrast \
and noise grain, which do not indicate focus. `confidence` is your probability, from 0.5 to 1, \
that your choice is right; use 0.5 when you cannot tell."""

ADVISE = """A scanning electron microscope has three knobs: focus (z), astigmatism x and astigmatism y. \
Each has whole-number positions, and one unknown setting of all three gives the sharpest image. \
Wrong focus blurs in all directions; wrong astigmatism smears detail along one direction, and the \
smear direction turns by 90 degrees when focus passes through its best value.

Below are images of one sample area, each labelled with its knob offsets from where the search \
started. Estimate the offsets of the sharpest setting. It is usually within about 4 positions of \
the start on each knob, and may lie outside the settings shown. For each knob also give `sd`, your \
honest standard deviation in positions: about 1 if the images clearly show it, 3 if you are guessing."""


HISTORY = """A scanning electron microscope has three knobs: focus (z), astigmatism x and astigmatism y. \
Each has whole-number positions, and one unknown setting of all three gives the sharpest image. \
Wrong focus blurs in all directions; wrong astigmatism smears detail along one direction, and the \
smear direction turns by 90 degrees when focus passes through its best value.

Below is every image taken so far of one sample area, in order. Each has its knob offsets from where \
the search started and a sharpness score from a formula (the first image is 1.00, higher is sharper). \
The score is reliable near best focus but can mislead when images are very blurry or noisy."""

GRADE_HISTORY = """Which is closer to the sharpest setting: the newest image (image {new}) or image {old}? \
Judge the fine detail in the two images, and use the other images, settings and scores as evidence about \
where the sharpest setting lies. `confidence` is your probability, from 0.5 to 1, that your choice is \
right; use 0.5 when you cannot tell."""

ADVISE_HISTORY = """Using all the images, settings and scores, estimate the offsets of the sharpest setting \
from the start. It is usually within about 4 positions of the start on each knob, and may lie outside the \
settings shown. For each knob also give `sd`, your honest standard deviation in positions: about 1 if the \
evidence clearly shows it, 3 if you are guessing."""


class BudgetReached(RuntimeError):
    pass


def _number(lo, hi):
    return {"type": "number", "description": f"from {lo} to {hi}"}


def _object(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


GRADE_SCHEMA = _object(sharper={"type": "string", "enum": ["A", "B"]}, confidence=_number(0.5, 1))
GRADE_HISTORY_SCHEMA = _object(closer={"type": "string", "enum": ["newest", "earlier"]}, confidence=_number(0.5, 1))
ADVISE_SCHEMA = _object(**{k: _object(offset=_number(-9, 9), sd=_number(0.5, 5)) for k in ("z", "x", "y")})


class Claude:
    """Cached, spend-capped structured calls."""

    def __init__(self, max_usd: float, effort: str = "low", client=None, store: Path = STORE):
        self.max_usd, self.effort, self.store = max_usd, effort, store
        self.spent, self.calls, self.reused, self.unanswered = 0.0, 0, 0, 0
        self.models: set[str] = set()
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            import keyring

            key = keyring.get_password("sem-fastgym", "anthropic-api-key")
            url = "https://api.anthropic.com"  # ignore any proxy set for other tools
            self._client = anthropic.Anthropic(api_key=key or None, base_url=url)
        return self._client

    def ask(self, content: list, schema: dict) -> dict | None:
        """Return the parsed answer, or None if Claude gave no usable one."""
        blob = json.dumps([MODEL, self.effort, content, schema], sort_keys=True).encode()
        path = self.store / "cache" / f"{hashlib.sha256(blob).hexdigest()[:32]}.json"
        if path.is_file():
            self.reused += 1
            return json.loads(path.read_text(encoding="utf-8"))["answer"]
        if self.spent >= self.max_usd:
            raise BudgetReached(f"stopped at the ${self.max_usd:.2f} limit")
        # "default" lets another Claude model answer if a safety filter declines; it is recorded.
        r = self.client.beta.messages.create(
            model=MODEL, max_tokens=4000, messages=[{"role": "user", "content": content}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        written = getattr(r.usage, "cache_creation_input_tokens", 0) or 0
        read = getattr(r.usage, "cache_read_input_tokens", 0) or 0
        usd = (r.usage.input_tokens * USD_IN + r.usage.output_tokens * USD_OUT
               + written * USD_CACHE_WRITE + read * USD_CACHE_READ)
        self.spent, self.calls = self.spent + usd, self.calls + 1
        self.models.add(r.model)
        answer = None
        if r.stop_reason == "end_turn":
            answer = json.loads(next(b.text for b in r.content if b.type == "text"))
        else:
            self.unanswered += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"answer": answer, "model": r.model, "stop": r.stop_reason, "usd": usd}),
                        encoding="utf-8")
        with (self.store / "spend.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"usd": usd, "in": r.usage.input_tokens, "out": r.usage.output_tokens,
                                 "cache_write": written, "cache_read": read}) + "\n")
        return answer

    def report(self) -> str:
        other = sorted(self.models - {MODEL})
        return (f"{self.calls} paid calls, {self.reused} reused, about ${self.spent:.2f} spent"
                + (f", {self.unanswered} unanswered" if self.unanswered else "")
                + (f", some answered by {', '.join(other)}" if other else ""))


class Images:
    """PNG images of one sample at grid positions; hides the sample's identity from the agents."""

    def __init__(self, sim, volume: str, center):
        self.sim, self.volume, self.center = sim, volume, np.asarray(center)

    def array(self, pos) -> np.ndarray:
        """The image as 8-bit grey with its contrast stretched."""
        if self.sim._volume_id != self.volume:
            self.sim.reset(volume_id=self.volume)
        a = np.asarray(self.sim._render_at(tuple(int(v) for v in np.asarray(pos) - self.center)), float)
        lo, hi = np.percentile(a, (0.5, 99.5))
        return np.uint8(np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255)

    def block(self, pos) -> dict:
        from PIL import Image

        im = Image.fromarray(self.array(pos))
        buf = io.BytesIO()
        im.resize((2 * im.width, 2 * im.height), Image.BICUBIC).save(buf, "PNG")
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def _text(t):
    return {"type": "text", "text": t}


class ClaudeGrader:
    def __init__(self, claude: Claude, images: Images):
        self.claude, self.images = claude, images

    def compare(self, a, b) -> float:
        # Fixed but arbitrary A/B order, so a preference for one side cannot help or hurt.
        swap = hashlib.sha256(repr((tuple(map(int, a)), tuple(map(int, b)))).encode()).digest()[0] % 2 == 1
        first, second = (b, a) if swap else (a, b)
        ans = self.claude.ask([_text("Image A:"), self.images.block(first), _text("Image B:"),
                               self.images.block(second), _text(GRADE)], GRADE_SCHEMA)
        if ans is None:
            return 0.5
        p = float(np.clip(ans["confidence"], 0.5, 0.99))
        p_first = p if ans["sharper"] == "A" else 1 - p
        return 1 - p_first if swap else p_first


class ClaudeAdvisor:
    """Asked after 4, 8 and 14 images; its latest belief is used in between."""

    def __init__(self, claude: Claude, images: Images, ask_at=(4, 8, 14), show=5):
        self.claude, self.images, self.ask_at, self.show = claude, images, ask_at, show
        self.latest = None

    def _ask(self, visited):
        start, content = np.asarray(visited[0]), []
        for p in [visited[0]] + [p for p in visited[1:]][-(self.show - 1):]:
            z, x, y = (int(v) for v in np.asarray(p) - start)
            content += [_text(f"Offsets: focus {z:+d}, astigmatism x {x:+d}, astigmatism y {y:+d}"),
                        self.images.block(p)]
        return self.claude.ask([*content, _text(ADVISE)], ADVISE_SCHEMA)

    def belief(self, visited):
        start = np.asarray(visited[0])
        if len(visited) in self.ask_at or self.latest is None:
            ans = self._ask(visited)
            if ans is not None:
                self.latest = (start + [ans[k]["offset"] for k in "zxy"],
                               np.clip([ans[k]["sd"] for k in "zxy"], 0.5, 5))
            elif self.latest is None:
                self.latest = (start.astype(float), np.full(3, 5.0))
        return self.latest


class History:
    """Every image so far with its offsets from the start and its formula score.

    Only ever grows at the end, so Claude's prompt cache covers the images it has already seen.
    """

    def __init__(self, images: Images):
        self.images, self.positions, self.scores, self._blocks = images, [], [], []

    def add(self, pos, score: float):
        pos = tuple(int(v) for v in pos)
        if pos in self.positions:
            return
        self.positions.append(pos)
        self.scores.append(float(score))
        z, x, y = (int(v) for v in np.asarray(pos) - self.positions[0])
        self._blocks += [_text(f"Image {len(self.positions)}: focus {z:+d}, astigmatism x {x:+d}, astigmatism y {y:+d}, "
                               f"sharpness {self.scores[-1] / self.scores[0]:.2f}"), self.images.block(pos)]

    def ask(self, claude: Claude, question: str, schema: dict):
        last = {**self._blocks[-1], "cache_control": {"type": "ephemeral"}}
        return claude.ask([_text(HISTORY), *self._blocks[:-1], last, _text(question)], schema)

    def number(self, pos) -> int:
        return self.positions.index(tuple(int(v) for v in pos)) + 1


class HistoryGrader:
    def __init__(self, claude: Claude, history: History):
        self.claude, self.history = claude, history

    def compare(self, a, b) -> float:
        h = self.history
        assert h.number(a) == len(h.positions), "the first image must be the newest"
        ans = h.ask(self.claude, GRADE_HISTORY.format(new=h.number(a), old=h.number(b)), GRADE_HISTORY_SCHEMA)
        if ans is None:
            return 0.5
        p = float(np.clip(ans["confidence"], 0.5, 0.99))
        return p if ans["closer"] == "newest" else 1 - p


class HistoryAdvisor(ClaudeAdvisor):
    def __init__(self, claude: Claude, history: History, ask_at=(4, 8, 14)):
        super().__init__(claude, history.images, ask_at)
        self.history = history

    def _ask(self, visited):
        return self.history.ask(self.claude, ADVISE_HISTORY, ADVISE_SCHEMA)


def _setup():
    import run_baselines
    from baselines.episode import grid_shape
    from sem_fastgym import SEMSimulator

    sim = SEMSimulator(REPO / "data/sem_fastgym_v1")
    return sim, run_baselines.table, lambda v: np.array(grid_shape(run_baselines.table(v))) // 2


def make_pairs(sim, shape_of, n: int, seed: int = 0):
    """Half one-step pairs at best focus, half random pairs at unequal distances from it."""
    rng, out = np.random.default_rng(seed), []
    volumes = rng.permutation(sim.volume_ids)
    for i in range(n):
        v = str(volumes[i % len(volumes)])
        c = shape_of(v)
        if i % 2 == 0:
            step = np.zeros(3, int)
            step[rng.integers(3)] = rng.choice((-1, 1))
            a, b = np.zeros(3, int), step
        else:
            while True:
                a, b = (rng.integers(-c, c + 1) for _ in range(2))
                if np.abs(a).sum() != np.abs(b).sum():
                    break
        if np.abs(a).sum() > np.abs(b).sum():
            a, b = b, a
        out.append((v, a + c, b + c, "one step from best" if i % 2 == 0 else "random"))  # a is better
    return out


def calibrate(claude, n):
    sim, table, center = _setup()
    rows = []
    try:
        for v, a, b, kind in make_pairs(sim, center, n):
            p = ClaudeGrader(claude, Images(sim, v, center(v))).compare(a, b)
            t, m = table(v), int(table(v)["margin"])
            at = lambda name, q: float(t["measure__" + name][tuple(int(k) + m for k in q)])
            rows.append((kind, p, *(at(k, a) > at(k, b) for k in ("normvar", "tenengrad"))))
            print(f"\r{len(rows)}/{n}", end="", flush=True)
    except BudgetReached as e:
        print(f"\n{e}")
    print()
    for kind in sorted({r[0] for r in rows}):
        r = [x for x in rows if x[0] == kind]
        pct = lambda hits: f"{100 * np.mean(hits):.0f}%"
        print(f"{kind} ({len(r)} pairs): Claude {pct([x[1] > 0.5 for x in r])}, "
              f"normvar {pct([x[2] for x in r])}, tenengrad {pct([x[3] for x in r])}")
    if rows:
        conf = np.array([max(p, 1 - p) for _, p, *_ in rows])
        right = np.array([p > 0.5 for _, p, *_ in rows])
        for lo, hi in ((0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
            k = (conf >= lo) & (conf < hi)
            if k.any():
                print(f"confidence {lo:.1f}-{min(hi, 1):.1f}: right {100 * right[k].mean():.0f}% of {k.sum()}")


def recorded_search(sim, table, center, volume, start, claude, grade, advise, images, cap,
                    history=False, trained=""):
    """Run one search and keep everything a viewer needs, as offsets from the best setting."""
    from baselines.agentic_bo import agentic_bo
    from baselines.episode import run_episode

    c, path, grades, advice = center(volume), [], [], []
    im = Images(sim, volume, c)
    seen = History(im) if history else None
    grader = (HistoryGrader(claude, seen) if history else ClaudeGrader(claude, im)) if grade else None
    advisor = (HistoryAdvisor(claude, seen) if history else ClaudeAdvisor(claude, im)) if advise else None
    if trained:  # "grader", "advisor" or both, replaced by the trained image model
        from baselines import agent_net, bench

        fold = next(f["fold"] for f in bench.active().plan()["folds"] if volume in f["val"])
        grader = agent_net.NetGrader(fold, volume) if "grader" in trained else grader
        advisor = agent_net.NetAdvisor(fold, volume) if "advisor" in trained else advisor
    rel = lambda q: [round(float(v), 2) for v in np.asarray(q) - c]

    class Grader:
        def compare(self, a, b):
            p = grader.compare(a, b)
            grades.append({"new": rel(a), "old": rel(b), "p_new": round(p, 3)})
            return p

    class Advisor:
        def belief(self, visited):
            before = advisor.latest
            mean, sd = advisor.belief(visited)
            if advisor.latest is not before:
                advice.append({"after": len(visited), "guess": rel(mean), "sd": [round(float(v), 2) for v in sd]})
            return mean, sd

    def method(ep, params, rng):
        read = ep.value

        def value(name, pos):
            path.append(rel(pos))
            score = read(name, pos)
            if seen is not None:
                seen.add(pos, score)
            return score

        ep.value = value
        return agentic_bo(ep, params, rng, Grader() if grade else None, Advisor() if advise else None)

    params = dict(measure="tenengrad", noise=0.1, ucb=2.0, images=images)
    r = run_episode(method, params, volume, table(volume), tuple(c + start), cap, np.random.default_rng(0))
    return {"volume": volume, "grade": grade, "advise": advise, "history": history, "trained": trained, "outcome": r.outcome, "images": r.frames,
            "final": rel(r.final), "steps_off": r.distance(r.final), "path": path, "grades": grades, "advice": advice}


def demo(claude, images=24, history=False, trained=False):
    sim, table, center = _setup()
    starts = {"vol_11": (-3, -3, 1), "vol_20": (-3, -1, 4), "vol_25": (3, 0, -4), "vol_32": (2, -4, -1)}
    runs, modes = [], [(False, False, ""), (True, False, ""), (False, True, ""), (True, True, "")][int(history):]
    if trained:
        modes = [(True, True, "grader+advisor"), (True, True, "advisor")]
    try:
        for grade, advise, net in modes:
            for v, s in starts.items():
                r = recorded_search(sim, table, center, v, s, claude, grade, advise, images, 25, history, net)
                runs.append(r)
                (claude.store / ("demo_trained.json" if trained else "demo_history.json" if history else "demo.json")).write_text(json.dumps(runs), encoding="utf-8")
                name = {(0, 0): "no Claude", (1, 0): "grader", (0, 1): "advisor", (1, 1): "both"}[grade, advise]
                name += f" (trained {net})" if net else ""
                print(f"{v} {name:10s} {r['outcome']:10s} {r['images']} images, {r['steps_off']} steps off, "
                      f"${claude.spent:.2f} so far", flush=True)
    except BudgetReached as e:
        print(e)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("check", "calibrate", "demo"))
    p.add_argument("--pairs", type=int, default=60)
    p.add_argument("--max-usd", type=float, default=2.0, help="stop before another call once this is spent")
    p.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    p.add_argument("--history", action="store_true", help="demo: show Claude every image, setting and score so far")
    p.add_argument("--trained", action="store_true", help="demo: use the trained image model (baselines.agent_net) as advisor")
    args = p.parse_args(argv)
    import anthropic

    claude = Claude(args.max_usd, args.effort)
    try:
        if args.command == "demo":
            demo(claude, history=args.history, trained=args.trained)
        else:
            calibrate(claude, 1 if args.command == "check" else args.pairs)
    except anthropic.AuthenticationError:
        print("The key was not accepted. Run scripts/set_claude_key.py again.")
    except anthropic.RateLimitError:
        print("Rate limited. Wait a minute and run the same command; finished answers are kept.")
    except anthropic.APIStatusError as e:
        print(f"Claude returned an error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        print("Could not reach Claude. Check the internet connection.")
    except TypeError as e:  # raised by the SDK when no credentials are found
        if "authentication" not in str(e).lower():
            raise
        print("No key found. Run scripts/set_claude_key.py first.")
    print(claude.report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
