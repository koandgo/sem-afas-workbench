"""Their v4 entry (jmgerac/night-survey, unmodified, walk limit 3) on our non-edge starts, for a like-for-like comparison.

    .venv/Scripts/python.exe local/v4_inner.py inner F   # fold F of 0-4: outputs/fixed_starts_inner.csv, 25- and 50-image limits
    .venv/Scripts/python.exe local/v4_inner.py check F   # fold F of their own headline (all starts, 50 images), to check the setup
    .venv/Scripts/python.exe local/v4_inner.py merge     # join the per-fold files
    .venv/Scripts/python.exe local/v4_inner.py std50 F   # fold F on the benchmark's 2,000 standard starts (fixed_starts_50.csv), 25 images
One process per fold, one thread each (8 cores; the models are small trees, so threads only add contention).

Code: local/v4_run (git archive of origin/jmgerac/night-survey at 5c5d824) with the feature tables and the five official-fold
models copied from local/v3_run (the same cache keys their code looks up, so nothing is retrained).  Each held-out volume is
run with the models of the official fold that holds it out (their cv5).  Their replay semantics: the start image counts, every
move counts, positions up to 2 steps off the recorded grid return a synthetic blurred copy of the edge frame.  We log, per run,
whether it imaged such a synthetic frame (our rules would refuse that setting) and also score a run that hits the limit while
sitting on the best setting as a success (their replay calls it 'truncated')."""
import csv, json, os, sys, time, importlib.util
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
REPO = Path(__file__).resolve().parent / "v4_run"
sys.path[:0] = [str(REPO)]
import numpy as np, env

spec = importlib.util.spec_from_file_location("v4_ctrl", REPO / "v4" / "ctrl.py"); V4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V4)
OUT = Path(__file__).resolve().parents[1] / "outputs" / "v4_inner"; OUT.mkdir(parents=True, exist_ok=True)
mode = sys.argv[1] if len(sys.argv) > 1 else "inner"
FOLDS = [int(sys.argv[2])] if len(sys.argv) > 2 else [0, 1, 2, 3, 4]
if mode == "merge":
    rows = [r for f in range(5) for r in csv.DictReader(open(OUT / f"v4_inner_f{f}.csv", encoding="utf-8"))]
    with open(OUT / "v4_inner_episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    C =[json.load(open(OUT / f"check_f{f}.json")) for f in range(5) if (OUT / f"check_f{f}.json").exists()]
    if len(C) == 5:
        n = sum(c["n_episodes"] for c in C)
        print(f"their headline rerun: {n} episodes, exact {100*sum(c['exact_success']*c['n_episodes'] for c in C)/n:.2f}%, "
              f"{sum(c['mean_steps']*c['n_episodes'] for c in C)/n:.2f} images (published: 87.53% / 16.50)")
    print(len(rows), "episodes merged"); sys.exit()
t0 = time.time()

if mode == "check":
    s = env.evaluate(lambda tr: V4.make_controller(tr, verbose=False), folds=tuple(FOLDS), max_starts=None, max_steps=50, verbose=False)
    json.dump(s, open(OUT / f"check_f{FOLDS[0]}.json", "w"), indent=1, default=float)
    print(json.dumps({k: s[k] for k in s if not isinstance(s[k], (list, dict))}, default=float), f"[{time.time()-t0:.0f}s]")
    sys.exit()

starts = {}
SRC, LIMS, TAG = ("fixed_starts_50.csv", (25,), "v4_std50") if mode == "std50" else ("fixed_starts_inner.csv", (25, 50), "v4_inner")
for r in csv.DictReader(open(REPO.parents[1] / "outputs" / SRC, encoding="utf-8")):
    starts.setdefault(r["volume_id"], []).append((int(r["order"]), (int(r["iz"]), int(r["ix"]), int(r["iy"]))))
rows = []
for f in FOLDS:
    c = V4.make_controller(list(env.FOLDS[f]["train"]), verbose=False)
    print(f"fold {f}: models ready [{time.time()-t0:.0f}s]", flush=True)
    for vid in env.FOLDS[f]["val"]:
        t = env.table(vid); h = t.half
        for order, ix in starts[vid]:
            s = tuple(i - hh for i, hh in zip(ix, h))
            assert t.recorded[t.rows([s])[0]], (vid, s)
            for lim in LIMS:
                ep = env.TableEp(t, s, lim); seen = [s]; mv = ep.move_to
                def move(rz, rx, ry, ep=ep, mv=mv, seen=seen):
                    try: return mv(rz, rx, ry)
                    finally: seen.append(ep._abs)
                ep.move_to = move
                try: c(ep)
                except env.Done: pass
                ep.stop()
                inside = [p for p in seen if t.in_area([p])[0]]
                synth = int(sum(not t.recorded[t.rows([p])[0]] for p in inside))
                rows.append(dict(volume_id=vid, order=order, limit=lim, outcome=ep.outcome, images=ep.steps,
                                 at_best=int(ep._abs == (0, 0, 0)), synthetic_images=synth, final=" ".join(map(str, ep._abs))))
    n = [r for r in rows if r["limit"] == 25]
    print(f"fold {f} done: {len(n)} starts, exact at 25 {100*np.mean([r['outcome']=='success' for r in n]):.1f}% [{time.time()-t0:.0f}s]", flush=True)
with open(OUT / f"{TAG}_f{FOLDS[0]}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("written fold", FOLDS[0])
