"""Train and score one controller.  Run from the repo root.

    python run.py                                 v3_clean, fold 0, 20 starts per held-out volume, fast table evaluator
    python run.py v3_clean --starts all           every start of every held-out volume
    python run.py v3_clean --folds 0 1 2 3 4      all 40 volumes, each scored by a model that never saw it
    python run.py v3_clean --official             same episodes through the real SEM-FASTGym simulator (needs the dataset)

Controllers: v3_clean (the main entry: no brightness, no acquisition context) and v4_reorder (v3_clean with a guided
final check: best result so far, same inputs; its models take 10-15 min to train per fold).  Older, kept for comparison:
v2_stencil, v2_climb, v2_stage1 (use brightness and context features; see night/CHEATS.md), v2_local (a negative result).
The first run of a fold trains its models (a few minutes) and caches them in <controller>/cache/; later runs reuse them.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["v3_clean", "v4_reorder", "v2_stencil", "v2_climb", "v2_stage1", "v2_local"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("controller", nargs="?", default="v3_clean", choices=NAMES)
    ap.add_argument("--folds", type=int, nargs="+", default=[0], help="cross-validation folds to score (0-4)")
    ap.add_argument("--starts", default="20", help="starts per held-out volume, or 'all'")
    ap.add_argument("--official", action="store_true", help="use the real simulator instead of the feature tables")
    ap.add_argument("--max-steps", type=int, default=50, help="image budget per episode")
    ap.add_argument("--out", help="write the summary as JSON to this file")
    a = ap.parse_args()
    starts = None if a.starts == "all" else int(a.starts)

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / a.controller))
    import env
    from ctrl import make_controller

    t0 = time.time()
    if a.official:
        per = {}
        for f in a.folds:
            print(f"[fold {f}] official simulator, {starts or 'all'} starts per volume (about 0.7 s per episode, no progress output from the harness)", flush=True)
            r = env.evaluate_official(make_controller, fold=f, max_starts=starts, max_steps=a.max_steps)
            per[f] = {k: v for k, v in r.items() if k not in ("episodes", "per_volume")}
            print(f"[fold {f}] {per[f]}   [{time.time() - t0:.0f}s]", flush=True)
        out = {"controller": a.controller, "backend": "official", "folds": per}
    else:
        s = env.evaluate(make_controller, folds=tuple(a.folds), max_starts=starts, max_steps=a.max_steps)
        print(f"\n{a.controller}, folds {a.folds}, {s['n_episodes']} episodes, {a.max_steps}-image budget   [{time.time() - t0:.0f}s]")
        print(f"  exact success      {100 * s['exact_success']:.1f}%   (average over volumes: {100 * s['macro_success']:.1f}%)")
        print(f"  within one step    {100 * s['within1']:.1f}%")
        print(f"  mean images        {s['mean_steps']:.2f}")
        print(f"  wrong stop {100 * s['wrong_stop']:.1f}%   left area {100 * s['left_area']:.1f}%   ran out of images {100 * s['truncated']:.1f}%")
        worst = sorted(s["per_volume"].items(), key=lambda kv: kv[1]["exact_success"])[:5]
        print("  weakest volumes    " + "  ".join(f"{v}: {100 * r['exact_success']:.0f}%" for v, r in worst))
        out = {"controller": a.controller, "backend": "table", "folds": a.folds, **s}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print("written to", a.out)


if __name__ == "__main__":
    main()
