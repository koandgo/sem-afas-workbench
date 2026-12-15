"""Shared episode interface + evaluator for jump-and-finish controllers.

A controller is built per fold from TRAINING volumes only and then driven through episodes:

    def make_controller(train_vols: list[str]) -> Callable[[Ep], None]

Inside an episode the controller may use ONLY:  ep.feat, ep.pos, ep.steps, ep.steps_remaining, ep.mag, ep.dac,
ep.move_to(), ep.stop().  It must not look at the volume id, the absolute lattice position, or the lattice size.

Semantics copied from sem_fastgym.SEMSimulator (open world, margin 2, max_steps 50):
  * the start image is step 1; EVERY move_to (even to the current position) acquires an image and costs 1 step;
  * moving more than 2 steps outside the recorded lattice ends the episode as 'left_area';
  * asking for a move when steps == max_steps ends it as 'truncated';
  * stop() scores the CURRENT position: 'success' only if it is exactly the expert optimum, else 'wrong_stop'.

Two back ends with the same interface:
  TableEp     fast, reads precomputed features (tables/*.npz, built by build_table.py from the official renderer)
  OfficialEp  wraps the real SEMSimulator and extracts features from the served image (slow; final numbers)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import os

HERE = Path(__file__).resolve().parent
# The fast (table) evaluator needs nothing outside this repo.  Only the official simulator and build_table.py need the
# SEM-FASTGym checkout and its dataset: set SEM_FASTGYM_DIR, or clone it next to this repo (../SEM-FASTGym).
REPO = Path(os.environ.get("SEM_FASTGYM_DIR", HERE.parent / "SEM-FASTGym"))
DATA = REPO / "data" / "sem_fastgym_v1"
FOLDS = json.loads((HERE / "configs" / "folds_cv5.json").read_text())["folds"]      # copied from SEM-FASTGym/configs
MARGIN = 2
ALL_VOLS = [f"vol_{i:02d}" for i in range(1, 41)]


class Done(Exception):
    pass


class Table:
    """Features of one volume over the open-world lattice. Offsets are absolute (optimum = (0, 0, 0))."""

    def __init__(self, vid):
        z = np.load(HERE / "tables" / f"{vid}.npz")
        self.vid, self.off, self.F = vid, z["off"].astype(int), z["F"]
        self.half = tuple(int(h) for h in z["half"])
        self.mag, self.dac, self.has_mag = float(z["mag"]), z["dac"].astype(float), bool(z["has_mag"])
        self.ext = np.array(self.half) + MARGIN
        shape = tuple(2 * self.ext + 1)
        self.lut = np.full(shape, -1, int)
        self.lut[tuple((self.off + self.ext).T)] = np.arange(len(self.off))
        self.recorded = (np.abs(self.off) <= np.array(self.half)).all(1)      # False = synthetic margin image

    def in_area(self, offs):
        return (np.abs(np.asarray(offs)) <= self.ext).all(-1)

    def rows(self, offs):
        """Row index for each absolute offset (N, 3); -1 where outside the open-world area."""
        offs = np.asarray(offs, int)
        ok = self.in_area(offs)
        idx = np.full(offs.shape[:-1], -1, int)
        idx[ok] = self.lut[tuple((offs[ok] + self.ext).T)]
        return idx

    def starts(self):
        """Recorded lattice points = legal episode starts, as absolute offsets."""
        return self.off[self.recorded]

    def context(self):
        """Per-volume context a controller is allowed to see: log10 mag (25000 default when unrecorded), log10 DAC steps."""
        return np.array([np.log10(self.mag), np.log10(self.dac[0]), np.log10(self.dac[1])], np.float32)


_TABLES: dict[str, Table] = {}


def table(vid) -> Table:
    if vid not in _TABLES:
        _TABLES[vid] = Table(vid)
    return _TABLES[vid]


class TableEp:
    def __init__(self, tab: Table, start, max_steps=50):
        self._t, self._start, self._abs = tab, tuple(int(c) for c in start), tuple(int(c) for c in start)
        self.max_steps, self.steps, self.done, self.outcome = max_steps, 1, False, None
        self.mag, self.dac = tab.mag, tab.dac.copy()
        self.feat = tab.F[tab.rows([self._abs])[0]]

    @property
    def pos(self):
        return tuple(a - s for a, s in zip(self._abs, self._start))

    @property
    def steps_remaining(self):
        return max(0, self.max_steps - self.steps)

    def context(self):
        return self._t.context()

    def _end(self, outcome):
        self.done, self.outcome = True, outcome

    def move_to(self, rz, rx, ry):
        if self.done:
            raise Done
        if self.steps >= self.max_steps:
            self._end("truncated")
            raise Done
        target = (self._start[0] + int(rz), self._start[1] + int(rx), self._start[2] + int(ry))
        self._abs = target
        self.steps += 1
        if not self._t.in_area([target])[0]:
            self._end("left_area")
            raise Done
        self.feat = self._t.F[self._t.rows([target])[0]]
        return self.feat

    def stop(self):
        if not self.done:
            self._end("success" if self._abs == (0, 0, 0) else "wrong_stop")


class OfficialEp:
    """Same interface on top of the real SEMSimulator (features extracted from the served image)."""

    def __init__(self, sim):
        from feat import extract
        self._sim, self._x = sim, extract
        self.max_steps = sim.max_steps
        self.mag, self.dac = sim.get_mag(), np.array(sim._dac_steps, float)
        self.feat = extract(sim.image)

    pos = property(lambda self: self._sim.rel_pos)
    steps = property(lambda self: self._sim.steps)
    steps_remaining = property(lambda self: self._sim.steps_remaining)
    done = property(lambda self: self._sim.done)

    def context(self):
        return np.array([np.log10(self.mag), np.log10(self.dac[0]), np.log10(self.dac[1])], np.float32)

    def move_to(self, rz, rx, ry):
        if self._sim.done:
            raise Done
        img, done, _ = self._sim.move_to(rz, rx, ry)
        if done:
            raise Done
        self.feat = self._x(img)
        return self.feat

    def stop(self):
        self._sim.stop()


def _summ(rows):
    """rows: list of (vid, outcome, steps, final_abs, start_abs)."""
    n = len(rows)
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    rate = lambda rs, o: sum(r[1] == o for r in rs) / len(rs)
    fail = [sum(map(abs, r[3])) for r in rows if r[1] != "success"]
    return {
        "n_episodes": n,
        "exact_success": rate(rows, "success"),
        "macro_success": float(np.mean([rate(v, "success") for v in by.values()])),
        "within1": sum(max(map(abs, r[3])) <= 1 for r in rows) / n,
        "mean_steps": float(np.mean([r[2] for r in rows])),
        "wrong_stop": rate(rows, "wrong_stop"), "left_area": rate(rows, "left_area"), "truncated": rate(rows, "truncated"),
        "failure_distance": float(np.mean(fail)) if fail else 0.0,
        "per_volume": {v: {"exact_success": rate(rs, "success"), "mean_steps": float(np.mean([r[2] for r in rs])), "n": len(rs)} for v, rs in sorted(by.items())},
    }


def evaluate(make_controller, folds=(0,), max_starts=None, seed=0, max_steps=50, verbose=True):
    """Fast offline evaluation on the feature tables. Returns a summary pooled over the requested folds' held-out volumes."""
    import time
    rows = []
    for fi, f in enumerate(folds):
        if verbose:
            print(f"[fold {f}: {fi + 1} of {len(folds)}] training on {len(FOLDS[f]['train'])} volumes (cached after the first run) ...", flush=True)
        t0 = time.time()
        ctrl = make_controller(list(FOLDS[f]["train"]))
        if verbose:
            print(f"[fold {f}] models ready in {time.time() - t0:.0f}s; evaluating {len(FOLDS[f]['val'])} held-out volumes", flush=True)
        rng = np.random.default_rng(seed)
        frows = []
        plan = []
        for vid in FOLDS[f]["val"]:
            starts = table(vid).starts()
            if max_starts is not None and max_starts < len(starts):
                starts = starts[np.sort(rng.choice(len(starts), max_starts, replace=False))]
            plan.append((vid, starts))
        total, done, t0 = sum(len(s) for _, s in plan), 0, time.time()
        for vid, starts in plan:
            t = table(vid)
            vrows = []
            for s in starts:
                ep = TableEp(t, s, max_steps)
                try:
                    ctrl(ep)
                except Done:
                    pass
                ep.stop()
                vrows.append((vid, ep.outcome, ep.steps, ep._abs, tuple(s)))
            frows += vrows
            done += len(vrows)
            if verbose:
                el = time.time() - t0
                print(f"  {vid}: exact {100 * sum(r[1] == 'success' for r in vrows) / len(vrows):5.1f}%  images {np.mean([r[2] for r in vrows]):5.2f}  "
                      f"n={len(vrows)}   [{done}/{total} episodes, {el:.0f}s elapsed, ~{el / done * (total - done):.0f}s left]", flush=True)
        if verbose:
            s = _summ(frows)
            print(f"fold {f}: exact {100 * s['exact_success']:.1f}%  macro {100 * s['macro_success']:.1f}%  within1 {100 * s['within1']:.1f}%  "
                  f"steps {s['mean_steps']:.2f}  wrong {100 * s['wrong_stop']:.1f}%  left {100 * s['left_area']:.1f}%  n={s['n_episodes']}", flush=True)
        rows += frows
    return _summ(rows)


def evaluate_official(make_controller, fold=0, max_starts=20, seed=0, max_steps=50):
    if not DATA.exists():
        raise SystemExit(f"SEM-FASTGym dataset not found at {DATA}. Clone SEM-FASTGym next to this repo or set SEM_FASTGYM_DIR.")
    """Same controller through sem_fastgym.evaluate_controller (real simulator, real images). Slow: use for final numbers."""
    from sem_fastgym import evaluate_controller
    ctrl = make_controller(list(FOLDS[fold]["train"]))

    def run(sim):
        ep = OfficialEp(sim)
        try:
            ctrl(ep)
        except Done:
            return
        if not sim.done:
            sim.stop()

    return evaluate_controller(run, DATA, fold=fold, max_steps=max_steps, max_starts_per_volume=max_starts, seed=seed)
