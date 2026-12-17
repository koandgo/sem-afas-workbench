"""Learning curve: how does v3_clean score when it is trained on fewer volumes?

    python curve/learning_curve.py                 all jobs (about 20-30 min on 16 cores), table printed as it fills
    python curve/learning_curve.py --report        the table again from the saved results (seconds)
    python curve/learning_curve.py --quick         smoke test: fold 0, sizes 2 and 4, one draw, 20 starts per volume

For each of the 5 official folds the 8 held-out volumes are scored by v3_clean (unchanged: same jump, ranker, finish
and settings) trained on a random subset of that fold's 32 training volumes: 2, 4, 8, 16 or all 32.  The subsets are
nested (the 4 contain the 2, the 8 contain the 4, ...) and drawn 3 times per fold.  Draw 1 of every size runs first so
the main answer arrives early; draws 2 and 3 only tighten it.

Scoring: 150 random starts per held-out volume (the same starts for every size), 50-image budget, table evaluator.
"Exact" weights each volume by its full number of starts, so the 32-volume row is comparable to the 85.2% of the full
run.  Results are appended to curve/out/results.jsonl; a rerun skips jobs already there.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
SIZES = [2, 4, 8, 16, 32]
DRAWS = 3
DAY = {**{i: "03-29" for i in range(1, 8)}, **{i: "04-03" for i in range(8, 14)}, 14: "08-24", 15: "08-24", 16: "08-27",
       17: "08-27", **{i: "10-08" for i in range(18, 25)}, **{i: "10-29" for i in range(25, 32)},
       **{i: "10-31" for i in range(32, 41)}}


def subset(fold, n, draw):
    import numpy as np
    sys.path.insert(0, str(ROOT))
    import env
    tr = sorted(env.FOLDS[fold]["train"])
    if n >= len(tr):
        return tr
    perm = np.random.default_rng(1000 * fold + draw).permutation(len(tr))
    return sorted(tr[i] for i in perm[:n])


def job(fold, n, draw, max_starts):
    """Train on the subset, score the fold's held-out volumes.  Runs in a worker process."""
    os.environ["OMP_NUM_THREADS"] = "2"
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean"))
    import numpy as np
    import env
    import ctrl as C
    t0 = time.time()
    tr = subset(fold, n, draw)
    if n < 32:
        C.CACHE = HERE / "cache"
    models = C.fit_models(tr, verbose=False)
    t_fit = time.time() - t0
    run = C.controller(models)
    rng = np.random.default_rng(0)                       # same starts as env.evaluate(seed=0)
    vols = {}
    for vid in env.FOLDS[fold]["val"]:
        t = env.table(vid)
        allst = t.starts()
        st = allst
        if max_starts is not None and max_starts < len(st):
            st = st[np.sort(rng.choice(len(st), max_starts, replace=False))]
        ok, steps = 0, 0
        for s in st:
            ep = env.TableEp(t, s, 50)
            try:
                run(ep)
            except env.Done:
                pass
            ep.stop()
            ok += ep.outcome == "success"
            steps += ep.steps
        X, Y = C.jump_data([vid])                        # where the jump lands, every start of the volume
        err = np.abs(Y - np.rint(np.column_stack([m.predict(X) for m in models["jump"]]))).max(1)
        vols[vid] = {"n": len(st), "ok": int(ok), "steps": int(steps), "n_full": len(allst),
                     "jump0": float((err == 0).mean()), "jump1": float((err <= 1).mean())}
    return {"fold": fold, "size": n, "draw": draw, "train": tr, "max_starts": max_starts, "vols": vols,
            "t_fit": round(t_fit, 1), "t_all": round(time.time() - t0, 1)}


def load(max_starts):
    f = OUT / "results.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return [r for r in rows if r["max_starts"] == max_starts]


def report(rows, sizes, folds):
    import numpy as np

    def pooled(rs, pick=lambda v: True):
        v = [(vid, d) for r in rs for vid, d in r["vols"].items() if pick(vid)]
        if not v:
            return None
        w = np.array([d["n_full"] for _, d in v], float)
        rate = np.array([d["ok"] / d["n"] for _, d in v])
        return (100 * (rate * w).sum() / w.sum(), 100 * rate.mean(), (np.array([d["steps"] / d["n"] for _, d in v]) * w).sum() / w.sum(),
                100 * (np.array([d["jump1"] for _, d in v]) * w).sum() / w.sum())

    raster = lambda vid: int(vid[-2:]) <= 13
    print(f"\nLEARNING CURVE, v3_clean, held-out volumes of folds {folds}")
    print("  train    draws   exact (range over draws)    mean over   images   jump within   raster     outward    days in the")
    print("  volumes  done                                 volumes              one step      vol 01-13  vol 14-40  training set")
    for n in sizes:
        per = []
        for d in range(DRAWS if n < 32 else 1):
            rs = [r for r in rows if r["size"] == n and r["draw"] == d and r["fold"] in folds]
            if len(rs) == len(folds):                    # only complete draws: every fold present
                per.append((pooled(rs), pooled(rs, raster), pooled(rs, lambda v: not raster(v)),
                            np.mean([len({DAY[int(v[-2:])] for v in r["train"]}) for r in rs])))
        if not per:
            print(f"  {n:>4}     0       (no complete draw yet)")
            continue
        a = np.array([p[0] for p in per])
        ex = a[:, 0]
        rng_ = f"({ex.min():.1f} to {ex.max():.1f})" if len(ex) > 1 else ""
        ra = np.mean([p[1][0] for p in per if p[1]]); ou = np.mean([p[2][0] for p in per if p[2]])
        print(f"  {n:>4}     {len(per)}       {ex.mean():5.1f}%  {rng_:<17}    {a[:, 1].mean():5.1f}%     {a[:, 2].mean():5.2f}    "
              f"{a[:, 3].mean():5.1f}%       {ra:5.1f}%     {ou:5.1f}%     {np.mean([p[3] for p in per]):.1f} of 7")
    print("  (exact = volumes weighted by their full number of starts; the full v3_clean run on every start is 85.2%)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2 - 1))
    ap.add_argument("--starts", type=int, default=150)
    a = ap.parse_args()
    folds, sizes, draws, ms = [0, 1, 2, 3, 4], SIZES, DRAWS, a.starts
    if a.quick:
        folds, sizes, draws, ms = [0], [2, 4], 1, 20
    if a.report:
        return report(load(ms), sizes, folds)
    OUT.mkdir(exist_ok=True)
    done = {(r["fold"], r["size"], r["draw"]) for r in load(ms)}
    jobs = [(f, n, d) for d in range(draws) for n in sorted(sizes, reverse=True) for f in folds
            if not (n == 32 and d > 0) and (f, n, d) not in done]
    cost = lambda j: 1.5 + 5.0 * j[1] / 32 * (j[1] < 32)                  # rough process-minutes: scoring + training
    total = sum(cost(j) for j in jobs)
    print(f"{len(jobs)} jobs ({len(done)} already saved), {a.workers} worker processes x 2 threads, {ms} starts per volume.", flush=True)
    print(f"First estimate: about {total / a.workers:.0f} min in all; draw 1 of every size (the main answer) after about "
          f"{sum(cost(j) for j in jobs if j[2] == 0) / a.workers:.0f} min.  The estimate is refreshed after every job.", flush=True)
    t0, spent, first_shown = time.time(), 0.0, False
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, f, n, d, ms): (f, n, d) for f, n, d in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            j = futs[fu]
            r = fu.result()
            with open(OUT / "results.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            spent += cost(j)
            el = time.time() - t0
            left = el / spent * (total - spent)
            ok = sum(v["ok"] for v in r["vols"].values()); nn = sum(v["n"] for v in r["vols"].values())
            print(f"[{k}/{len(jobs)}] fold {j[0]}, {j[1]:>2} volumes, draw {j[2] + 1}: {100 * ok / nn:5.1f}% of {nn} episodes "
                  f"(trained in {r['t_fit']:.0f}s, job {r['t_all']:.0f}s)   elapsed {el / 60:.1f} min, about {left / 60:.1f} min left", flush=True)
            if not first_shown and all(futs[x][2] > 0 or x.done() for x in futs):
                first_shown = True
                print("\n=== MAIN ANSWER: draw 1 of every size is complete; draws 2 and 3 are still running ===")
                report(load(ms), sizes, folds)
    print(f"\n=== FINAL ({(time.time() - t0) / 60:.1f} min) ===")
    report(load(ms), sizes, folds)


if __name__ == "__main__":
    main()
