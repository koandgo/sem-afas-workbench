"""Reproduce our results. Needs numpy only; run from this folder.

python reproduce.py score             headline tables from results/per_start.csv            (seconds)
python reproduce.py rules             any stopping rule on the saved full-benchmark runs   (seconds)
python reproduce.py brightness        the recording-order / brightness check                (seconds)
python reproduce.py check [N]         re-run N random starts, compare with the saved runs   (about 1 s per start per core)
python reproduce.py run OUT.csv [key=value ...] [--starts K] [--cap 25]
                                      run the search with other settings on K starts per sample (default: all)
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import search as S

VS = S.samples()
NUM = np.arange(1, 41)
GROUPS = {"all 40": NUM > 0, "1-13": NUM <= 13, "14-40": NUM >= 14, "without 14, 16, 17": ~np.isin(NUM, (14, 16, 17))}


def per_start() -> dict[str, np.ndarray]:
    with (S.HERE / "results" / "per_start.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([r[k] for r in rows]) if k == "volume_id" else np.array([float(r[k]) for r in rows]) for k in rows[0]}


def report(name, volume, ok, images):
    """One line: success / images per sample for each group, then per start."""
    t = np.array([[ok[volume == v].mean(), images[volume == v].mean()] for v in VS])
    cells = " ".join(f"{100 * t[m, 0].mean():9.1f} /{t[m, 1].mean():5.1f}" for m in GROUPS.values())
    print(f"{name:30s}{cells} {100 * ok.mean():9.1f} /{images.mean():5.1f}")
    return t


def header():
    print(f"{'success % / images':30s}" + " ".join(f"{g:>16s}" for g in GROUPS) + f" {'per start':>16s}")


def score():
    d = per_start()
    v = d["volume_id"]
    print(f"{len(v)} starts. The first four columns average per sample, the last one per start.\n")
    header()
    for cap in (25, 50):
        ok, n = (np.mean([d[f"rl_cap{cap}_seed{s}_{k}"] for s in range(3)], 0) for k in ("ok", "images"))
        rl = report(f"RL agent, cap {cap}", v, ok, n)
        for name, col in (("search, stop at 80%", "search80"), ("search, stop at 90%", "search90")):
            t = report(f"{name}, cap {cap}", v, d[f"{col}_cap{cap}_ok"], d[f"{col}_cap{cap}_images"])
            gain = t[:, 0] - rl[:, 0]
            b = gain[np.random.default_rng(0).integers(40, size=(10000, 40))].mean(1)
            print(f"{'':30s}vs RL {100 * gain.mean():+.1f} points (95% range over samples {100 * np.percentile(b, 2.5):+.0f} to "
                  f"{100 * np.percentile(b, 97.5):+.0f}), better on {(gain > 0).sum()} of 40 samples")
        if cap == 25:
            report("GP search without maps, cap 25", v, d["gp_cap25_ok"], d["gp_cap25_images"])


def rules():
    z = np.load(S.HERE / "results" / "traces.npz")
    volume = np.array([f"vol_{i:02d}" for i in z["volume"]])
    first = np.r_[0, np.cumsum(z["length"].astype(int))]
    sure, answer, ended = z["sure"].astype(float), z["answer"], z["outcome"]
    imaged = np.unpackbits(z["imaged"])[: first[-1]].astype(bool)
    centre = {v: np.array(S.best(v)) for v in VS}
    print("Stop once the favourite is this sure and imaged, or answer at the image limit:\n")
    header()
    for limit in (16, 20, 24, 48):
        for tau in (0.6, 0.7, 0.8, 0.9, 0.95):
            ok, n = np.zeros(len(volume)), np.zeros(len(volume))
            for i in range(len(volume)):
                a, b = first[i], first[i + 1]
                if b - a == 0:
                    continue
                hit = np.flatnonzero(imaged[a:b] & (sure[a:b] >= tau))
                j = min(hit[0] if len(hit) else b - a - 1, limit - 1, b - a - 1)
                left = ended[i] in ("left_area", "truncated") and j == b - a - 1 and not (len(hit) and hit[0] == j)
                ok[i], n[i] = (answer[a + j] == centre[volume[i]]).all() and not left, j + 1
            report(f"limit {limit}, {100 * tau:.0f}% sure", volume, ok, n)


def brightness():
    """Does the score know the answer through brightness drift? Recorded images only."""
    inner = (slice(S.MARGIN, -S.MARGIN),) * 3
    near = [e for e in S.STEPS if abs(e).sum() == 1]
    tables = {"lmin": "raw", "lmin_over_mean2": "/ mean^2", "lmin_over_variance": "/ variance"}
    print("Rank of the expert's setting among all recorded settings (neighbours beaten, of 6)\n")
    print("sample    grid  " + " ".join(f"{n:>14s}" for n in tables.values()) + "   brightness: best vs far edge")
    top, beats = {k: [] for k in tables}, {k: [] for k in tables}
    for v in VS:
        c, cells = S.best(v), []
        for k in tables:
            a = S.scores(v, k)[inner]
            rank, won = int((a > a[c]).sum()) + 1, sum(a[c] > a[tuple(np.add(c, e))] for e in near)
            top[k].append(rank == 1)
            beats[k].append(won == 6)
            cells.append(f"{rank:9d} ({won})")
        mean = np.sqrt(S.scores(v, "lmin")[inner] / S.scores(v, "lmin_over_mean2")[inner])
        d = np.abs(np.stack(np.indices(mean.shape), -1) - np.array(c)).max(-1)
        print(f"{v}  {S.grid(v):4d}^3  " + " ".join(f"{x:>14s}" for x in cells) + f"   {100 * (mean[c] / np.median(mean[d == d.max()]) - 1):+6.1f}%")
    for k, n in tables.items():
        print(f"{n:12s} the best setting ranks first on {sum(top[k])} of 40 samples and beats all 6 neighbours on {sum(beats[k])} of 40")


def _one(job):
    v, start, cap, params = job
    r = S.run(v, start, cap, params)
    return v, start, r["success"], r["images"], r["simulated"], r["outcome"]


def _pool(jobs):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t = time.time()
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 1))) as pool:
        for i, r in enumerate(pool.map(_one, jobs, chunksize=4), 1):
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i} of {len(jobs)} starts, {time.time() - t:.0f} s", file=sys.stderr, flush=True)
            yield r


def check(n=100):
    d = per_start()
    pick = np.sort(np.random.default_rng(7).choice(len(d["volume_id"]), n, replace=False))
    jobs = [(str(d["volume_id"][i]), tuple(int(d[f"start_{a}"][i]) for a in "zxy"), 25, {}) for i in pick]
    bad = 0
    for i, (v, start, ok, images, *_ , outcome) in zip(pick, _pool(jobs)):
        want = (bool(d["search80_cap25_ok"][i]), int(d["search80_cap25_images"][i]))
        if (ok, images) != want:
            bad += 1
            print(f"DIFFERENT {v} from {start}: now {outcome} in {images}, saved {'success' if want[0] else 'failure'} in {want[1]}")
    print(f"{n - bad} of {n} starts gave the saved result and the saved number of images")
    return bad


def run(out, *args):
    params, per, cap, args = {}, None, 25, list(args)
    while args:
        a = args.pop(0)
        if a == "--starts":
            per = int(args.pop(0))
        elif a == "--cap":
            cap = int(args.pop(0))
        else:
            k, v = a.split("=", 1)
            if k not in S.DEFAULTS:
                raise SystemExit(f"unknown setting {k!r}; choose from {', '.join(S.DEFAULTS)}")
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
            params[k] = tuple(v) if isinstance(v, list) else v
    rng, jobs = np.random.default_rng(0), []
    for v in VS:
        at = S.all_starts(v)
        at = at if per is None else [at[i] for i in np.sort(rng.choice(len(at), per, replace=False))]
        jobs += [(v, s, cap, params) for s in at]
    rows = list(_pool(jobs))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["volume_id", "start_z", "start_x", "start_y", "ok", "images", "simulated_images", "outcome"])
        w.writerows([v, *s, int(ok), n, sim, o] for v, s, ok, n, sim, o in rows)
    header()
    report(f"cap {cap} {params or ''}"[:30], np.array([r[0] for r in rows]), np.array([r[2] for r in rows], float), np.array([r[3] for r in rows], float))
    print(f"searches that used at least one simulated image: {100 * np.mean([r[4] > 0 for r in rows]):.1f}%. Saved to {out}")


if __name__ == "__main__":
    name, *rest = sys.argv[1:] or ["help"]
    if name == "check":
        sys.exit(1 if check(*map(int, rest)) else 0)
    elif name in ("score", "rules", "brightness"):
        globals()[name]()
    elif name == "run" and rest:
        run(*rest)
    else:
        print(__doc__)
