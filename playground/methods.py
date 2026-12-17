"""Adapters: run each team's search unchanged on one volume and record every image it asks for.

Positions inside this file are grid indices (z, x, y) = (focus, stigmator x, stigmator y). The search code works in
offsets: from the label (v4 tables, Bayes score maps) or from the start. Conversions happen here only.

Image count: one rule for every method, the team's (night/SCORING.md): each image asked for costs 1, the start
included, and going back to the final setting costs 1 if it was not the last image taken.
"""
import csv
import importlib.util
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
DATA = Path(os.environ["SEM_DATA"])            # set by serve.py
MARGIN = 2                                     # simulated frames the benchmark adds around each recorded grid
sys.path[:0] = [str(HERE / "kyle_dfd"), str(VENDOR / "koandgo_untrained-search" / "untrained_search" / "code")]

import numpy as np

import bench                                   # kyle's DfD policy and volume loader
import combined                                # Kohen's untrained Bayesian search
import rl_agent                                # the benchmark's pretrained agent and simulator
from train_v4_heldout import day_of, train_vols


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MAPS = _load("bayes_maps_search", VENDOR / "koandgo_untrained-search" / "bayes_search" / "search.py")
V4 = _load("v4_ctrl", VENDOR / "jmgerac_night-survey" / "v4" / "ctrl.py")
ENV = sys.modules["env"]                       # v4's episode interface, imported by ctrl.py
LOCK = threading.Lock()                        # the recorders below patch module state, so one run at a time

METHODS = {
    "bayes": {"name": "Bayesian search", "by": "Kohen", "cap": 25},
    "v4": {"name": "Probe-jump v4", "by": "jclmb7", "cap": 50},
    "rl": {"name": "RL agent (benchmark baseline)", "by": "SEM-FASTGym", "cap": rl_agent.MAX_IMAGES},
    "dfd": {"name": "Depth from defocus", "by": "kyle", "cap": None, "experimental": True},
    "bayes80": {"name": "Bayesian search with maps, 80% stop", "by": "Kohen", "cap": 25},
}


# ---------------------------------------------------------------- volumes
@lru_cache(maxsize=None)
def info():
    with open(DATA / "volumes.csv", encoding="utf-8") as f:
        rows = {r["volume_id"]: r for r in csv.DictReader(f)}
    return {v: r for v, r in rows.items() if (DATA / v / "dataset_labels.csv").is_file()}


@lru_cache(maxsize=None)
def volume(v):
    if v not in info():
        raise KeyError(f"unknown volume {v}")
    return bench.Volume(DATA / v)              # no cache_dir: spectra are kept in memory only


@lru_cache(maxsize=None)
def sharpness(v):
    """Kohen's score (lmin, blur 2 px) on the recorded grid, from his table."""
    s = MAPS.scores(v)[MARGIN:-MARGIN, MARGIN:-MARGIN, MARGIN:-MARGIN]
    if s.shape != volume(v).shape:
        raise ValueError(f"{v}: score table {s.shape} does not match the grid {volume(v).shape}")
    return s


def knobs(vol, moves):
    """Knob changes from the start in DAC units, given in (fractional) steps. Never counted from the label: the search does not know it."""
    return ", ".join(f"{n} {i * d:+.0f}" for n, i, d in
                     zip(("focus", "stig X", "stig Y"), moves, (vol.zstep, vol.xstep, vol.ystep))) + " from the start"


def recorded(vol, at):
    return tuple(at) in vol.files


# ---------------------------------------------------------------- the searches: each returns (steps, final, outcome, badge)
def step(at, kind, note=""):
    return {"at": tuple(int(a) for a in at), "kind": kind, "note": note}


def run_bayes(v, start):
    vol = volume(v)
    S = combined._C.setdefault(("fastgym", "raw"), dict(S={}, D=None))["S"]      # what combined.env() would load
    if v not in S:
        S[v] = {tuple(int(a - o) for a, o in zip(i, vol.opt)): float(np.log(s + 1e-12)) for i, s in np.ndenumerate(sharpness(v))}
    steps = []

    class Rec(combined.Play):
        chance = None

        def step(self):
            r = super().step()
            self.chance = r[1]
            return r

        def image(self, x):
            super().image(x)
            at = [a + b + o for a, b, o in zip(self.st, x, vol.opt)]
            kind, note = (("start", "") if len(steps) == 0 else ("probe", "Fixed focus probe") if len(steps) < 3 else
                          ("check", f"{100 * self.chance:.0f}% chance of beating the sharpest so far"))
            if x in self.bad:
                note += ". Not recorded: refused, still costs an image"
            steps.append(step(at, kind, note))

    p = Rec("fastgym", "raw", (v, tuple(a - o for a, o in zip(start, vol.opt))))
    r = p.finish()
    final = tuple(int(a + b + o) for a, b, o in zip(p.st, p.best(), vol.opt))
    assert r["right"] == (final == vol.opt)
    return steps, final, "stopped", {"text": "No training", "ok": True}


def run_bayes80(v, start):
    r = MAPS.run(v, start)                     # defaults: stop 0.8, cap 25
    steps = []
    for i, at in enumerate(r["settings"]):
        note = ""
        if i < len(r["trace"]):
            _, guess, imaged, p = r["trace"][i]
            note = f"Afterwards {100 * p:.0f}% sure the best is {knobs(volume(v), guess)}"
        steps.append(step(at, "check" if i else "start", note))
    outcome = {"left_area": "left the area", "truncated": "ran out of images"}.get(r["outcome"], "stopped")
    return steps, tuple(int(a) for a in r["final"]), outcome, {
        "text": "Held out by fold: its maps exclude this volume but can include others recorded the same day", "ok": True}


@lru_cache(maxsize=None)
def v4_models(v):
    tr = train_vols(day_of(v))
    f, g = V4._find("models", tr), V4._find("dir_all", tr)
    if f and g:                                # fit_models only reads these two files when both exist
        return V4.fit_models(tr, verbose=False), {"text": f"Held out: model never saw this volume or any other from {day_of(v)}", "ok": True}
    return V4.joblib.load(V4.FINAL), {"text": "Trained on this volume: score is optimistic. Run train_v4_heldout.py for held-out models", "ok": False}


class _Jump:
    """Passes predict() through and keeps the answer, so the page can show which image was the jump."""
    def __init__(self, model, out):
        self.model, self.out = model, out

    def predict(self, X):
        r = self.model.predict(X)
        self.out.append(float(r[0]))
        return r


def run_v4(v, start):
    vol, t = volume(v), ENV.table(v)
    if t.half != tuple(n // 2 for n in vol.shape):
        raise ValueError(f"{v}: feature table does not match the grid")
    models, badge = v4_models(v)
    u, steps = [], [step(start, "start")]

    class Rec(ENV.TableEp):
        def move_to(self, rz, rx, ry):
            rel = (int(rz), int(rx), int(ry))
            n = self.steps
            try:
                return super().move_to(*rel)
            finally:
                if self.steps > n:
                    at = tuple(a + b for a, b in zip(start, rel))
                    land = tuple(int(q) for q in -np.rint(u)) if len(u) == 3 else None
                    seen = {s["at"] for s in steps}
                    if not u:
                        s = step(at, "probe", "Probe two steps from the start")
                    elif at in seen:
                        s = step(at, "return", "Back to the best setting")
                    elif rel == land:
                        s = step(at, "jump", "Jump: predicted best is " + knobs(vol, [-a for a in u]))
                    else:
                        s = step(at, "check", "Neighbour check")
                    steps.append(s)

    ep = Rec(t, tuple(a - o for a, o in zip(start, vol.opt)))
    V4.controller({**models, "jump": [_Jump(m, u) for m in models["jump"]]})(ep)
    outcome = {"left_area": "left the area", "truncated": "ran out of images"}.get(ep.outcome, "stopped")
    return steps, tuple(int(a + o) for a, o in zip(ep._abs, vol.opt)), outcome, badge


def run_dfd(v, start):
    order = []

    class Rec(bench.Episode):
        def look(self, key):
            key = tuple(int(a) for a in key)
            if key not in self.seen:
                order.append(key)
            return super().look(key)

    old, bench.Episode = bench.Episode, Rec
    try:
        final, n, hist = bench.dfd_policy(volume(v), start)
    finally:
        bench.Episode = old
    assert n == len(order)
    vol, trip = volume(v), {}
    for i, (zs, x, y, z0, _) in enumerate(hist, 1):
        for z in zs:
            trip.setdefault((z, x, y), f"Focus triplet {i}" + (f": best focus estimated at {(z0 - start[0]) * vol.zstep:+.0f} from the start" if np.isfinite(z0) else ": no usable estimate"))
    steps = [step(a, "start" if i == 0 else "probe" if a in trip else "check", trip.get(a, "Polish: compare one step either side") if i else "")
             for i, a in enumerate(order)]
    return steps, tuple(int(a) for a in final), "stopped", {"text": "No training. Work in progress", "ok": True}


@lru_cache(maxsize=1)
def rl_heldout():
    """The benchmark's own test for every start: 3 agents retrained without that sample's fold, limit 50. From Kohen's branch."""
    with open(VENDOR / "koandgo_untrained-search" / "bayes_search" / "results" / "per_start.csv", encoding="utf-8") as f:
        return {(r["volume_id"], int(r["start_z"]), int(r["start_x"]), int(r["start_y"])):
                [(int(r[f"rl_cap50_seed{s}_ok"]), int(r[f"rl_cap50_seed{s}_images"])) for s in range(3)] for r in csv.DictReader(f)}


def run_rl(v, start):
    vol = volume(v)
    end, rec = rl_agent.play(DATA, v, tuple(a - o for a, o in zip(start, vol.opt)))
    steps = []
    for i, (rel, f, move, p) in enumerate(rec):
        if f is None:
            note = "Moved past the simulated range, which ends the run"
        else:
            note = "" if i == 0 else f"Its two sharpness scores: {f[0] / rec[0][1][0]:.2f} and {f[1] / rec[0][1][1]:.2f} times the start's. "
            if move is None:
                note += f"Picks stop ({100 * p:.0f}% weight)"
            else:
                a = next(j for j, m in enumerate(move) if m)
                note += f"Picks {('focus', 'stig X', 'stig Y')[a]} {move[a] * (vol.zstep, vol.xstep, vol.ystep)[a]:+.0f} next ({100 * p:.0f}% weight)"
        steps.append(step([a + b for a, b in zip(start, rel)], "check" if i else "start", note))
    outcome = {"left_area": "left the area", "truncated": "ran out of images"}.get(end, "stopped")
    return steps, steps[-1]["at"], outcome, {"text": "Trained on this sample: score is optimistic", "ok": False}


RUN = {"bayes": run_bayes, "v4": run_v4, "rl": run_rl, "dfd": run_dfd, "bayes80": run_bayes80}


# ---------------------------------------------------------------- what the page gets
def run(v, start, method):
    vol = volume(v)
    start = tuple(int(a) for a in start)
    if method not in RUN:
        raise KeyError(f"unknown method {method}")
    if not recorded(vol, start):
        raise ValueError(f"start {start} is outside the {vol.shape} grid of {v}")
    with LOCK:
        steps, final, outcome, badge = RUN[method](v, start)
    if outcome == "stopped" and steps[-1]["at"] != final:
        steps.append(step(final, "return", "Back to the best setting"))
    out = []
    for n, s in enumerate(steps, 1):
        at = s["at"]
        near = bench.clipk(vol, at)
        out.append({**s, "n": n, "recorded": recorded(vol, at), "img": f"/img/{v}/{near[0]}/{near[1]}/{near[2]}.png",
                    "off": [int(a - o) for a, o in zip(at, vol.opt)]})
    off = [int(a - o) for a, o in zip(final, vol.opt)]
    extra = {"heldout": rl_heldout()[(v, *start)]} if method == "rl" else {}
    return {**extra, "vol": v, "method": method, **METHODS[method], "badge": badge, "start": start, "label": vol.opt, "final": final,
            "offset": off, "exact": outcome == "stopped" and not any(off), "outcome": outcome, "images": len(steps), "steps": out}
