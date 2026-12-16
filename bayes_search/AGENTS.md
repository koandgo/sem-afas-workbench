# Guide for coding agents: bayes_search/

Self-contained package. It changes nothing outside this folder. The repository's root AGENTS.md says Python files stay empty during planning; this folder is finished reference work added at the owner's request, and the placeholders in `src/` are untouched.

## Facts to keep straight

- Axis order is always (focus z, stigmator x, stigmator y). One position = one grid step.
- Grid index 0 is the lowest recorded setting. The best setting is the grid's middle: `n // 2` on each axis, n = 7, 9 or 11.
- Tables have 2 extra simulated positions on every side. Table index = grid index + 2.
- The start image counts as image 1. Every request costs one image, repeats included.
- "Success" means the final answer equals the best setting exactly.
- "Per sample" = mean of 40 sample means (our default). "Per start" = mean over 25,346 starts (used in `night/`). Never compare one with the other.
- A controller must not use: the grid's size or edges, the fact that the best setting is in the middle, sample IDs, recording order, or absolute brightness.

## Status labels in results/claims.csv

| status | meaning |
|---|---|
| measured | full or stated-size run; the script exists; safe to quote with its caveat |
| provisional | one early run or an unfinished correction; quote only with that word |
| replay | computed from saved results of `jmgerac/night-survey`, not run by us |

Every "published rules" score is affected by the brightness leak and by simulated images. Say so when quoting one. Do not state a recorded-images-only score for our search: the first version of that mode is faulty and its numbers were withdrawn.

## Files

| Path | Content |
|---|---|
| `search.py` | The search, the episode rules and data loading. Entry points: `run(v, start, cap, params)`, `search(image, train, params, trace)`. numpy only |
| `reproduce.py` | Commands `score`, `rules`, `brightness`, `check`, `run` |
| `tables/lmin.npz` | key `vol_01`..`vol_40`, float32 array (n+4)^3: the sharpness score at each setting |
| `tables/lmin_over_mean2.npz`, `tables/lmin_over_variance.npz` | Same shape: score divided by mean brightness squared, or by image variance |
| `tables/folds_cv5.json` | The benchmark's 5 folds: `folds[i].train`, `folds[i].val` |
| `tables/volumes.csv` | Per-sample metadata from the dataset (recording date, grid size, step sizes, magnification) |
| `results/claims.csv` | One row per number we report: id, value, images, averaging, limit, starts, status, script, caveat |
| `results/per_start.csv` | 25,346 rows: start, then `<method>_ok` and `<method>_images` for our search (80/90% stop, limit 25/50), the GP search, and RL (3 seeds, limit 25/50) |
| `results/per_sample.csv` | 40 rows: the same per sample, plus the `night/` controllers |
| `results/traces.npz` | Every step of every full-benchmark run, see below |
| `source/` | The original experiment scripts, for reading. They need the SEM-FASTGym repository around them |
| `view/` | Human-readable summary page and its table |

`traces.npz`: run i has `length[i]` steps; its steps start at `sum(length[:i])` in the flat arrays. `answer` (grid index of the favourite), `sure` (its probability), `imaged` (packed bits, use `np.unpackbits`), and per run `volume`, `start`, `outcome`. Runs were made with limit 48 and stop at 98%, so any earlier stopping rule can be replayed without searching again.

## To use the search on new data

`search(image, train)` needs a function that takes an offset from the start and returns log sharpness, plus the list of training samples whose maps form the prior. To add a training sample, add its table to `tables/lmin.npz` (best setting in the middle, 2 margin positions).

## If you change something

1. Run `python reproduce.py check` first. It must report no differences with the default settings.
2. Choose settings on training folds only, then score the held-out fold. Differences under 2 points on 400-600 starts are noise.
3. Report success and images together, the averaging, the limit, the number of starts, and how many searches used simulated images.
