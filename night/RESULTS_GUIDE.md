# Using the saved results

Everything from the overnight run that you need is in `out/` in this repo. **You do not need to rerun anything.** Reading results takes seconds; replaying a controller from the saved tables takes a few seconds per volume.

Quick start (about 10 seconds, needs the feature tables in `../tables/`):

```
cd probe-jump/night
python example_load_results.py vol_10
```

It prints the saved result for one volume, the jump's landing accuracy, and replays the controller from the saved tables to confirm it reproduces the saved episodes. Copy from it.

## What is saved

| You want | Where | Format |
|---|---|---|
| A number from the report | `REPORT.md`, or `out/<job>/summary.json` (has per-volume values) | text / JSON |
| Per-volume table of the main controllers | `RESULTS_BY_VOLUME.md` | text |
| Every episode of a controller | `out/<job>/R.npz` | one array per controller and volume, one row per start |
| The jump's output for every start | `out/s1/<scheme>__<probes>__<inputs>.npz` | key `<vol>_u`: predicted offset of the start from the optimum, shape (starts, 3) |
| Ranker answers for every frame and move | `out/j20_orderblind/crit_<vol>.npz` (order-blind and normal), `out/j06_ranker/`, `out/j18_xproto/` (cross-protocol) | probability that the neighbour is closer, shape (frames, 3 knobs, 2 directions) |
| Three-way classifier used by the one-sided ring | `out/pairtables/<scheme>__clean__<vol>.npz` | keys `pp`, `tri` |
| Pixel-network answers | `out/g01_pixrank/crit_<split>_<vol>.npz`, key `pp_cnn` | same shape as the ranker tables |
| Which jobs ran and how long | `out/ledger.jsonl` | one JSON line per job |

Every table is "held out": the values for a volume come from a model that did not train on it. `<scheme>` says how: `cv5` (the five official folds), `lso` (the volume's whole acquisition day held out), `xp` (trained only on volumes of the other recording order).

## Episode arrays (`R.npz`)

One row per start, in the order of `env.table(vol).starts()`.

| Column | Meaning |
|---|---|
| 0 | Outcome: 0 success, 1 stopped in the wrong place, 2 left the allowed area, 3 ran out of steps |
| 1 | Steps used (start image is step 1) |
| 2–4 | Final position relative to the optimum (focus, stig x, stig y) |
| 5–7 | Landing position after the jump, relative to the optimum (99 if not reached) |
| 8–10 | Job-specific counters; see the job's script |
| 11 | 1 if the optimum was imaged at any point |

In `out/j22_final/R.npz` (the controllers in the README table) the key is `<probes>|<finish>|<scheme>|<budget>__<vol>`:

- probes: `cross2` (six probes) or `xy2_zp` (five);
- finish: `a` sharpness only, `b` sharper AND order-blind ranker (**the "new, no stencil" controller**), `c` = b with one-sided ring, `d` = b plus stencil second opinion, `e` = c plus stencil, `f` = a plus stencil;
- scheme: `cv5` or `lso`; budget: 50, 25, 20 or 15 steps.

Other jobs' keys are listed at the top of their scripts (`j<NN>_*.py`).

## The interface between jump work and final-search work

- **Working on the final search:** take the landings from `out/s1/cv5__cross2__diffonly.npz` (and the `lso` file) as fixed input. `nlib.landing(vol, U)` turns them into positions. You never need to train a jump.
- **Working on the jump:** write your predictions in the same format (`<vol>_u`, shape (starts, 3), NaN where a probe is not allowed) and score them with the existing finish, as `example_load_results.py` does in its step 3.

## Not in the repo

- Logs, and tables for the old brightness and context feature sets (about 40 MB; not needed for new work).
- The raw-pixel frame dump (3.6 GB) and trained pixel-network weights. Recreate with `g00_dump.py` and `g01_pixrank.py` on a GPU if you want to retrain; the network's answers for every frame are saved, so replay does not need them.
- The stencil model's predictions are not saved as a table. They are refitted inside `j22_final.py` (about 1 minute on 8 cores).
