# Where we are (16 December 2026, 3:30 pm)

All numbers are exact success / mean images over all 40 volumes and every start (25,346 episodes, 50-image
budget), each volume scored by models that never saw it. Best baseline we were given: RL agent, 78.9%.

## Later the same day (10:45 pm): `v4_reorder`, 88.0% in 16.5 images

- **New best: `v4_reorder`, 88.0% / 16.46** on all 40 volumes, as a real controller (`python run.py v4_reorder`). It
  matches its table replay on every volume. Official simulator, 200 episodes: 90.5% at 16.1 images.
- It is the "reorder only" candidate below (87.2% / 16.55) plus two changes to the ranker found this evening:
  training pairs weighted towards the optimum (+0.4 points) and a move forced when the ranker alone gives more than
  0.97 (+0.5 points). Together +0.8 (95% over volumes: +0.4 to +1.4). No early stopping, no new inputs.
- Still open for it: days held out, and settings chosen on the choosing days only.
- Also measured this evening (details in [`finish/README.md`](finish/README.md)): probes one step out are worse (83.1%);
  the only episodes that hold the optimum and then leave it are in `vol_16` and `vol_17`; the ranker threshold is flat
  from 0.1 to 0.35; the ranker is right on 91% of single comparisons against 75% for sharpness.
- Correction to the sweep notes below: with early stopping at 0.02, `vol_10` falls from 86.6% to 60.9% (the -26 in the
  table), not "84% down to 40%"; 40% is the figure at threshold 0.10.

The rest of this file is the 3:30 pm status, unchanged.

## The short version

- **Main entry, `v3_clean`: 85.2% in 17.9 images.** Trustworthy (no brightness features, no acquisition context) and
  reproduced on the official simulator. 83.0% with each acquisition day held out.
- **Best candidate, direction-model finish: 87.2% in 16.6 images** with nothing skipped, or about **86% in 14 to 15
  images** with early stopping at threshold 0.02. Not yet in `v3_clean`: the threshold was read off the scoring
  volumes, and it has not been run with days held out or on the official simulator.
- **New concern found today:** the jump depends on synthetic frames outside the recorded lattice (see below).

## Best current models

| Model | Exact success | Mean images | Success at a 25-image budget | Status |
|---|---|---|---|---|
| RL agent (best baseline) | 78.9% | | 46.6% (best baseline at 25) | given to us |
| `v2_stencil` | 82.6% | 17.3 | | uses brightness and context; comparison only |
| **`v3_clean`** | **85.2%** | **17.9** | 83.1% | **main entry**, committed, verified on the official simulator |
| `v3_clean` + direction model, reorder only | 87.2% | 16.6 | 87.1% | candidate; replay only |
| `v3_clean` + direction model, stop below 0.02 | 86.6% | 14.1 | 86.6% | candidate; replay only; threshold not yet chosen fairly |
| Same, direction model trained on raster volumes only | 86.1% | 14.8 | 86.0% | the recording-order control of the row above |
| Stencil second opinion (overnight survey) | 88.1% | | | partly reads recording order; not usable as is |

The direction model is one classifier per direction that rates, from the neighbours already imaged, how likely the
optimum is on each unchecked side. The finish images the highest-rated side next and can stop when the highest rating
falls below a threshold. Moves still use `v3_clean`'s rule. Details: [`finish/README.md`](finish/README.md).

Against `v3_clean`, with 95% ranges over volumes (`finish/fc07.log`):

| Finish | Change in success | Change in images |
|---|---|---|
| Reorder only, trained on all | +2.0 points (+0.7 to +3.6) | -1.30 (-2.01 to -0.66) |
| Stop below 0.02, trained on all | +1.4 points (-0.3 to +3.2) | -3.73 (-4.58 to -2.96) |
| Reorder only, raster-trained | +2.0 points (+0.5 to +4.1) | -1.08 (-1.79 to -0.44) |
| Stop below 0.02, raster-trained | +0.9 points (-1.4 to +3.2) | -3.05 (-4.02 to -2.19) |

So reordering is a real gain on both counts. Early stopping is a real saving of 3 to 4 images; its effect on success
is not distinguishable from zero.

## How they change with the stop threshold

![Threshold sweep](finish/threshold_sweep.png)

| Threshold | Trained on all volumes | Trained on raster volumes only | Volumes losing more than 2 points (trained on all) |
|---|---|---|---|
| 0 (never stop early) | 87.2% / 16.55 | 87.2% / 16.78 | none |
| 0.02 | 86.6% / 14.12 | 86.1% / 14.80 | `vol_10` -26, `vol_36` -8 |
| 0.05 | 85.9% / 13.16 | 83.5% / 13.86 | 7 volumes, `vol_10` -32 |
| 0.10 | 84.6% / 12.46 | 80.8% / 12.90 | 10 volumes, `vol_10` -46, `vol_36` -24 |
| 0.15 | 82.7% / 12.08 | 78.1% / 12.30 | 16 volumes |
| 0.20 | 80.8% / 11.76 | 76.3% / 11.93 | 20 volumes |
| 0.30 | 78.4% / 11.25 | 71.2% / 11.24 | 24 volumes |

`v3_clean` for reference: 85.2% / 17.85.

- **Most of the saving comes at the first step.** Going from 0 to 0.02 saves 2.0 to 2.4 images for 0.6 to 1.1
  points. Going from 0.02 to 0.3 saves about 3 more images and costs 8 to 15 points.
- **Up to 0.05 (trained on all) the finish still beats `v3_clean`** on success while using 4.7 fewer images. Above
  0.1 it falls below `v3_clean`; at 0.3 it is at or below the RL baseline.
- **The loss is not spread evenly.** At 0.02 nearly all of it is `vol_10` (84% down to 40%, or to 13% raster-trained)
  and `vol_36`. The other 38 volumes barely move. A rating of 2% is not reliable on every specimen.
- **The raster-trained model degrades faster.** The two agree at threshold 0, so the reordering gain is not recording
  order. The gap that opens with early stopping could be recording order or simply three times more training data;
  that is not separated yet.
- **By recording style at 0.02 (trained on all):** raster volumes 98.3% to 96.4% (16.1 to 13.4 images); outward
  volumes 82.4% to 84.5% (18.2 to 14.3 images).
- **On the scoring days only** (the 15 volumes set aside in `night/SCORING.md`; 5-fold models, not days held out):
  `v3_clean` 79.5% / 18.5; reorder only 80.3% / 17.3; stop below 0.02 79.3% / 15.1 (78.1% / 15.6 raster-trained). The
  gain in success is smaller there than on the choosing days (88.2% to 90.7%).

**Recommendation.** Adopt reorder-only now (no threshold to choose, gains on both counts). Treat early stopping as a
second setting: pick the threshold on the choosing days only, then score once.

## New today: the jump relies on synthetic margin frames

The simulator serves synthetic frames up to 2 steps outside the recorded lattice, and 83.6% of starts have at least
one of their six probes on such a frame. `fc07_marginfree.py` trained the same jump only on starts whose probes are
all recorded frames.

| Jump | Starts | Lands exactly | Within 1 step | End to end with `v3_clean`'s finish |
|---|---|---|---|---|
| As in `v3_clean` | all | 31.3% | 86.6% | 85.2% / 17.85 |
| Margin-free training | all | 8.2% | 38.7% | 66.0% / 23.72 |
| As in `v3_clean` | no probe in the margin (4,162) | 31.4% | 87.1% | 83.3% / 17.29 |
| Margin-free training | no probe in the margin (4,162) | 38.6% | 88.2% | 84.3% / 16.84 |
| Margin-free training | a probe in the margin (21,184) | 2.3% | 29.0% | 62.4% / 25.07 |

- On real frames the margin-free jump is as good or slightly better, so the jump itself is sound.
- It cannot handle synthetic frames it never trained on, and these are most of the benchmark. `v3_clean` has learned
  to read them. Whether that counts as using the lattice edge (a synthetic frame says "the edge is here", and the
  optimum is at the centre) is **not yet settled**, and it affects how the 85.2% should be described.
- The direction-model finish recovers part of a bad jump (66.0% to 70.0%, in 4.8 fewer images).

## What is still open

1. **Margin frames:** decide whether learning from them is allowed, and measure how much of the jump's accuracy near
   the edge comes from them.
2. **Choose the stop threshold fairly** (choosing days only), then run the chosen finish with days held out and on
   the official simulator. Until then the direction-model rows above are replay numbers with a threshold seen on the
   scoring volumes.
3. **`vol_10` under early stopping:** why a 2% rating is wrong there.
4. **The failing volumes** `vol_16`, `vol_17` (0%), `vol_14` (19%), `vol_21` (53%): unchanged by anything above.
5. **Stencil second opinion** (88.1%): still needs the recording-order control before it can be used.

## Where things are

- `v3_clean/ctrl.py`: the main entry. `python run.py --folds 0 1 2 3 4 --starts all` reproduces 85.2% (about 12 min
  as 5 parallel processes).
- `finish/`: the image-cutting experiments (`fc01` to `fc07`; `fc08_onestep.py`, probes one step out, is in progress with no result yet), logs in `finish/logs/` and `finish/fc07.log`.
  `chart_threshold.py` redraws the chart above.
- `night/`: the overnight survey, scoring plan, dataset quirks and the list of shortcuts (`night/CHEATS.md`).
