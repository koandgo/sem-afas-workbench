# J1: v3_clean (A) and reorder (B) under cv5, lso, r2o

All 40 volumes, every start (25,346 episodes), 50-image budget, table replay. Budget columns are true reruns at that budget, not truncation. Within 1 or 2 means the largest offset on any knob. r2o: vol_01-13 use cv5 models (the raster column repeats cv5) and vol_14-40 use models trained on vol_01-13 only.

| split | ctrl | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cv5 | A | 85.2% | 17.85 / 24 | 89.0% | 93.4% | 45.7% | 64.4% | 77.0% | 83.1% | 84.8% | 98.3% / 16.07 | 82.4% / 18.23 | 88.2% / 17.51 |
| cv5 | B | 87.2% | 16.55 / 19 | 90.4% | 93.7% | 46.0% | 75.6% | 85.9% | 87.1% | 87.2% | 98.4% / 15.66 | 84.8% / 16.74 | 90.7% / 16.15 |
| lso | A | 83.0% | 18.74 / 25 | 87.2% | 92.6% | 30.6% | 50.9% | 69.4% | 80.3% | 82.7% | 94.2% / 18.31 | 80.6% / 18.83 | 86.1% / 18.36 |
| lso | B | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 |
| r2o | A | 70.9% | 22.38 / 31 | 77.4% | 85.6% | 13.9% | 22.0% | 35.8% | 57.5% | 67.9% | (cv5) | 65.1% / 23.72 | 72.4% / 22.44 |
| r2o | B | 75.8% | 19.08 / 24 | 81.2% | 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | (cv5) | 71.0% / 19.81 | 78.6% / 18.71 |

B minus A (paired on the same episodes, 95% interval from resampling volumes 2000 times): cv5 **+1.96 points (+0.75 to +3.60), -1.30 images (-2.02 to -0.67)**; lso **+1.86 (+0.93 to +2.90), -1.76 (-2.52 to -1.11)**; r2o **+4.88 (+2.59 to +7.31), -3.30 (-4.24 to -2.49)**.

Checks: cv5 A 85.22% / 17.851 and B 87.19% / 16.553 match the references; lso A 83.02% / 18.742 is the same as last night's `new` lso on every episode of all 40 volumes. Rebuilt cv5 dumps equal `finish/dump`; the copied `simulate` equals `fc02_skip.simulate` on cv5 fold 0.

**Where B's images go.** Landing distance is the sum of steps over the three knobs. "After optimum" counts images taken after the current best first became the optimum, return move included, in episodes that ever held it.

| split | landing | share | success | images | finish images | after optimum |
|---|---|---|---|---|---|---|
| cv5 | 0 / 1 / 2 / 3+ | 31.3 / 34.8 / 19.2 / 14.7% | 97.3 / 93.2 / 82.5 / 57.4% | 15.1 / 16.1 / 17.4 / 19.6 | 7.1 / 8.1 / 9.4 / 11.6 | 7.1 / 6.1 / 6.0 / 5.9 |
| lso | 0 / 1 / 2 / 3+ | 19.3 / 33.3 / 26.4 / 20.9% | 97.6 / 93.5 / 83.6 / 61.0% | 15.0 / 16.1 / 17.5 / 19.6 | 7.1 / 8.1 / 9.5 / 11.6 | 7.1 / 6.0 / 6.0 / 5.9 |

Images after the optimum is held, averaged over all episodes: 5.71 of 16.55 (cv5) and 5.37 of 16.98 (lso). Episode length for B: median 16 under both, 90th percentile 19 (cv5) and 20 (lso), over 25 images 2.7% (cv5) and 2.3% (lso).

**Outcomes, B under lso** (share of the row's episodes; misses split into held then left / imaged, not taken / never imaged): all 40: exact 84.9%, within 1 88.8%, within 2 93.2%, misses 1.5 / 1.7 / 12.0%, none left the area. Raster: 94.0%, 99.8%, 100%, misses 0.0 / 4.1 / 1.9%. Outward: 82.9%, 86.4%, 91.7%, misses 1.8 / 1.1 / 14.1%. Choosing days: 88.3%, 89.8%, 96.3%, misses 0.0 / 0.1 / 11.6%.

**Per volume, lso, choosing days (exact / images, A then B):** 01 100/18.4, 100/16.7 · 02 85.4/18.1, 84.3/16.7 · 03 94.2/17.8, 93.6/16.5 · 04 100/18.3, 100/16.7 · 05 100/17.3, 100/16.1 · 06 100/17.4, 100/16.3 · 07 100/18.0, 100/16.5 · 14 18.3/27.6, 24.3/20.4 · 15 98.0/22.4, 99.8/17.6 · 18 100/16.6, 100/15.7 · 19 100/16.7, 100/15.8 · 20 98.5/17.6, 99.7/16.3 · 21 42.2/20.5, 52.1/18.4 · 22 73.1/16.7, 81.1/16.0 · 23 87.4/16.0, 93.1/15.6 · 24 77.5/17.4, 86.8/15.9 · 32 97.0/17.3, 97.0/16.1 · 33 100/16.1, 100/15.6 · 34 96.6/16.9, 97.4/16.1 · 35 100/16.7, 100/16.2 · 36 99.9/16.8, 100/16.0 · 37 100/16.2, 100/15.7 · 38 95.7/17.1, 98.1/16.0 · 39 75.0/16.6, 76.0/16.5 · 40 100/15.8, 100/15.5.

## What it shows
- B beats A under all three splits, in both success and images, and every interval excludes zero. The reorder gain is not a cv5 artifact, and it holds when the direction model has never seen an outward-recorded volume (r2o).
- With days held out, both controllers lose about 2 points (A 85.2 to 83.0, B 87.2 to 84.9). B's images barely change (16.55 to 16.98), while A's rise by 0.9. The jump lands exactly less often (31% to 19%). Raster volumes suffer most, because holding out a raster day leaves only 6 or 7 raster training volumes.
- r2o is much harder: outward exact falls to 65% (A) and 71% (B), and 12 of 27 outward volumes lose more than 5 points for B against cv5. The cause is the jump. Per knob it lands exactly 22-26% of the time (cv5: 60-65%), and only 1.9% of landings are exact on all three knobs. The landings show no systematic offset (mean signed error under 0.12 steps), so they are scattered, not shifted. The finish recovers much of this, which is why B's gain is largest here.
- The largest image cost is confirmation: once B holds the optimum it still spends about 6 images (the remaining neighbour checks plus the return), 5.4-5.7 per episode on average, a third of all images. Landing exactly saves only about 1 image per episode against landing 1 off. This is the target for J3's early stop.
- At budget 12, B gains 11-16 points over A. At 15 images, B is within about 1.5 points of its full score under cv5 and lso.

## Limits
- Replay only. Thresholds were not changed (ranker 0.2, tau 0). Scoring-day numbers are included in the all-40 totals but not shown separately.
- The r2o raster rows are cv5 results. The reverse direction (train outward, test raster) was not run.
- "After optimum" counts from the first time the optimum was held. Episodes that held it and then left it (1.5% under lso) count all images after that point.

## Saved arrays
`night2/out/j1/{cv5,lso,r2o}.npz`, keys `<A|B>|<budget>|<vol>`. In budget 50, one row per start in `env.table(vol).starts()` order. Columns: 0 success, 1 images, 2-4 final offset (99 = left the area), 5-7 landing offset, 8 images when the finish starts, 9 image count when the best first became the optimum (-1 = never), 10 optimum imaged, 11 optimum held. Budgets 10/12/15/20/25 have columns 0-1 only. r2o raster volumes are copies of cv5. Dumps (`s`, `u`, `P`, `train_key`) are in `dump/<split>/` on Jess, models in `cache/` on Jess, logs in `run.log` and `report.log`, and the full report tables in `tables.md`.
