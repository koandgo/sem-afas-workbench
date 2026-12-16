# Overnight survey (16 December 2026): results and next steps

This folder holds an overnight survey of the probe-jump method: what was tested, what it showed, how we score from here on, and how the remaining work can be split.

| File | What it is |
|---|---|
| `README.md` (this file) | Results in brief, cautions, how to rerun |
| [`SCORING.md`](SCORING.md) | The scoring rules everyone should use from now on |
| [`QUIRKS.md`](QUIRKS.md) | Dataset quirks found. **None may be exploited.** |
| [`CHEATS.md`](CHEATS.md) | What each shortcut is worth, kept for the "everything allowed" comparison at the end |
| [`PLAN.md`](PLAN.md) | The seven priorities and a split into four work tracks |
| [`RESULTS_BY_VOLUME.md`](RESULTS_BY_VOLUME.md) | Per-volume results for the main controllers |
| [`RESULTS_GUIDE.md`](RESULTS_GUIDE.md) | **How to use the saved results without rerunning anything** |
| [`REPORT.md`](REPORT.md) | The full report (2,200 lines): every table from every job |

## Read these cautions first

1. **Everything new here is a replay, not a real run.** The new models exist as lookup tables. Two simpler finishers were checked against the official simulator (320 episodes, identical). The no-stencil controller has since been built as live code and run there on every start: identical to the replay, episode for episode (J31, 16 December). The stencil version has not.
2. **There is no untouched test set.** All 40 volumes were used for cross-validated scoring, and settings were chosen on those same episodes. The "days held out" numbers are the more honest ones.
3. **Leakage is not fully ruled out.** See `QUIRKS.md`. The jump model has no acquisition-order control, the stencil has only a partial one, and the jump may benefit from synthetic margin frames.
4. **`REPORT.md` was written during the night and has three statements we now consider too strong.** They are listed under "Corrections" below.
5. **"Images" in the report means steps.** The benchmark budget is a step budget: the start image is step 1 and every move is one step.

## The method in one paragraph

Each episode starts at an unknown offset from the best setting of three knobs (focus, stigmator x, stigmator y). The controller takes the start image and six probe images (two steps each way on each knob), a model jumps to its estimate of the optimum, and a finishing search checks the six neighbours and moves until none is better. Success means stopping exactly on the optimum within 50 steps.

## Results in brief

All 40 volumes, every start (25,346 episodes), 50-step budget. Exact success / mean steps.

| Controller | 5 folds | Days held out | Without vol_14, 16, 17 (5 folds) |
|---|---|---|---|
| Best baseline in the benchmark summary (RL agent) | 78.9% | not run | not run |
| Existing `v2_stencil` (uses brightness and context features) | 82.6% / 17.3 | 80.4% / 18.4 | 92% / 16.6 |
| Same recipe with those features removed | 79.7% / 18.0 | 74.3% / 19.1 | not run |
| **New, no stencil** (the number to quote) | **85.2% / 17.9** | **83.0% / 18.7** | 94.6% / 16.8 |
| New, with stencil second opinion (provisional) | 88.1% / 18.7 | 86.0% / 20.1 | 97.9% / 17.4 |

"New" means:

- **Jump:** the model sees only differences between probe images and the start image, never an image's own feature values.
- **Ring:** move to a neighbour only if it is sharper AND a learned ranker agrees. The ranker is trained "order-blind" (see `QUIRKS.md`).
- **Stencil second opinion:** before stopping, a model looks at the current position and its six neighbours together and may propose one more correction. It adds about 3 points for about 1 step, but its leakage checks are incomplete, so treat it as provisional.

No brightness-level features, no acquisition context, no inference of the lattice edge.

## What the survey found

**Probes**
- Removing probes costs success in almost every variant: one focus probe dropped costs 1.0 to 1.6 points; one-sided stigmator probes about 4 points.
- Adding two diagonal stigmator probes before the jump did not help (−0.1 points, +1.9 steps).
- Choosing the probe pattern from the start image never helped.
- Probes of three steps land better but would leave the allowed area for 40 to 54% of starts.

**Jump**
- A jump is the right move: the best controller without one reaches 47%.
- It lands exactly on the optimum about 30% of the time, within one step 86%, within two steps 97%.
- Difference-only inputs gain 3.3 points with days held out.
- A second model at the landing, jumping twice, and stopping on the jump's own confidence all failed or were poor value.

**Final search**
- With a perfect image comparison the plain ring reaches 100%. The comparison is the limit, not the search.
- "Sharper AND ranker" beats sharpness alone by 1.6 points and 0.6 steps.
- Pooling all pairwise comparisons in a graph was worse than the ring (68 to 77%).
- Diagonal checks at the end help a little (+0.5 to +1.3 points for 1.2 to 4.5 steps).
- No episode ran out of steps. Failures are confident stops in the wrong place.

**Where it fails**
- `vol_16` and `vol_17`: 0%. In more than half the episodes the optimum was imaged and then left; sharpness ranks the labelled optimum 184th and 466th of 729 frames.
- `vol_14`: 19%. The jump's focus estimate is scattered, and a second peak two focus steps away scores slightly higher.
- These three are 10 of the 12 missing points. Without them the new controllers score 95 to 98%.
- `vol_10`: 84% (48% with its day held out). The ranker vetoes correct moves; sharpness alone gets 100% there.
- With the stencil, 0.8% of episodes leave the allowed area, all in `vol_14`.

**Pixel network (GPU)**
- A small network comparing two raw image crops trains at about 830 pairs per second on an RTX 4070 laptop GPU (30 minutes per split, 2 GB).
- Trained on the other acquisition protocol it beats the feature ranker by 7 to 15 points end to end. Under the 5 folds and with days held out it is no better. A lead, not a result.

## Corrections to `REPORT.md`

- The report calls scores on `vol_01` to `vol_13` free of acquisition-order effects. They are free of the "earlier means closer" cue only. Time could still reveal position there (see `QUIRKS.md`, item 2).
- The report presents the stencil's cross-protocol control as settling its leakage. It does not: a direct order test on the stencil has not been run.
- The report lists "focus first" as a possible follow-up. We are dropping it: astigmatism makes a focus-only first step unreliable, and the measured gain was not distinguishable from zero.

## Using the results

You do not need to rerun the overnight jobs. The episode results, the jump's output for every start and the ranker tables are saved in `out/` (about 185 MB in this repo). See [`RESULTS_GUIDE.md`](RESULTS_GUIDE.md), or run:

```
cd probe-jump/night
python example_load_results.py vol_10
```

## Rerunning (only if you change a model)

Requirements: the `sem-fastgym` conda environment and the feature tables in `../tables/` (built by `../build_table.py`; see the top-level README).

`python -u nq.py cpu` runs every job listed in `jobs/` in name order, with a time limit and a stall check per job, and rebuilds `REPORT.md` after each. The whole CPU queue took about 4 hours on 16 threads. Single jobs can be run directly, for example `python -u j22_final.py`; a job reuses any saved table it finds in `out/` and trains only what is missing.

| To reproduce | Run, in the order they ran overnight |
|---|---|
| Check of the replay against stored results | `j00_reference.py` |
| The "new" controllers in the table above | `j01_clean.py`, `j06_ranker.py`, `j18_xproto.py`, `j20_orderblind.py`, `j22_final.py` |
| Per-volume table | `make_volume_table.py` (seconds) |
| Pixel network | `g00_dump.py`, then `g01_pixrank.py` (GPU), then `j13_cnnreplay.py` |

Shared code is in `nlib.py` (episode replay, ring search, training helpers, bootstrap).
