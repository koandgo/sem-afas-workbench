# J10: a level-free ranker (reorder + walk limit 3, only the ranker changes)

**Conclusion: no. Neither variant passes.** The current ranker is already differences-only (neighbour minus current on
columns 0..133, plus the move; nothing absolute), so R1 = R0 and only R2 and R3 were run. R2 (adds current-minus-start
and neighbour-minus-start) is flat: +0.18 points under lso (interval crosses zero), -0.36 under r2o. R3 (differences
divided by the episode's probe spread) is clearly worse under every split, and breaks vol_38 and vol_10.

All 40 volumes, 25,346 episodes, budget 50, table replay on identical episodes. J1's dumps, jump and direction models;
only the ranker retrained, per split on that split's training volumes. Budget columns are true reruns. r2o: vol_01-13
are the cv5 results (J1's convention). R0 equals J4's `ref_R3` on every column and budget, 40/40 volumes in all 3 splits.

| split | ranker | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lso | R0 | 85.63% | 16.89 / 20 | 89.6% | 93.3% | 31.0% | 66.5% | 83.3% | 85.6% | 85.6% | 94.0% / 16.76 | 83.8% / 16.92 | 89.5% / 16.55 |
| lso | R2 | 85.80% | 16.84 / 20 | 90.1% | 94.1% | 30.9% | 66.7% | 83.5% | 85.8% | 85.8% | 95.4% / 16.78 | 83.8% / 16.86 | 89.7% / 16.51 |
| lso | R3 | 84.08% | 16.87 / 20 | 89.6% | 93.8% | 30.8% | 65.2% | 81.8% | 84.0% | 84.1% | 90.5% / 16.73 | 82.7% / 16.90 | 88.2% / 16.55 |
| r2o | R0 | 76.24% | 18.72 / 23 | 81.7% | 87.8% | 14.5% | 34.1% | 63.6% | 75.4% | 76.2% | (cv5) | 71.5% / 19.37 | 79.3% / 18.49 |
| r2o | R2 | 75.89% | 18.74 / 23 | 81.8% | 88.1% | 14.4% | 33.9% | 63.4% | 75.1% | 75.9% | (cv5) | 71.4% / 19.41 | 79.2% / 18.52 |
| r2o | R3 | 74.06% | 18.79 / 23 | 81.1% | 87.3% | 14.3% | 33.3% | 61.5% | 73.3% | 74.0% | (cv5) | 70.1% / 19.48 | 77.6% / 18.60 |
| cv5 | R0 | 87.53% | 16.50 / 19 | 90.9% | 93.7% | 46.0% | 75.6% | 86.0% | 87.5% | 87.5% | 98.4% / 15.66 | 85.2% / 16.68 | 91.3% / 16.10 |
| cv5 | R2 | 87.06% | 16.47 / 19 | 91.1% | 94.0% | 45.9% | 75.3% | 85.5% | 87.0% | 87.1% | 96.7% / 15.63 | 85.0% / 16.65 | 91.0% / 16.09 |
| cv5 | R3 | 85.23% | 16.45 / 19 | 90.8% | 94.1% | 45.7% | 74.1% | 83.7% | 85.1% | 85.2% | 92.4% / 15.54 | 83.7% / 16.64 | 89.3% / 16.11 |

Against R0, paired, 95% interval from resampling volumes (2000 draws). Choosing days = 03-29, 08-24, 10-08, 10-31.

| split | ranker | all 40: points | images | choosing days: points | scoring days: points (NOT clean) | volumes losing > 5 points | entry rule |
|---|---|---|---|---|---|---|---|
| lso | R2 | +0.18 (-0.47 to +0.96) | -0.05 (-0.14 to +0.03) | +0.21 (-0.55 to +1.13) | +0.12 | none | gain |
| lso | R3 | -1.55 (-3.62 to -0.07) | -0.02 (-0.09 to +0.04) | -1.33 (-3.79 to +0.07) | -1.96 | 10* -39.1, 38 -25.2, 02 -5.2 | no |
| r2o | R2 | -0.36 (-1.33 to +0.26) | +0.02 (-0.06 to +0.12) | -0.13 (-0.76 to +0.27) | -0.79 | 10* -25.1 (cv5 row), 38 -5.9 | no |
| r2o | R3 | -2.18 (-5.09 to -0.23) | +0.07 (-0.08 to +0.27) | -1.66 (-3.81 to -0.14) | -3.20 | 10* -77.0 (cv5 row), 37 -18.1, 38 -13.9 | no |
| cv5 | R2 | -0.48 (-1.57 to +0.25) | -0.04 (-0.11 to +0.01) | -0.22 (-1.33 to +0.45) | -0.99 | 10* -25.1, 37 -10.4 | |
| cv5 | R3 | -2.30 (-5.64 to +0.03) | -0.05 (-0.15 to +0.02) | -1.95 (-5.54 to +0.11) | -2.98 | 10* -77.0, 38 -36.5, 39 -7.4 | |

**R2: FAIL** (lso: small gain, no volume below -5; r2o: -0.36 and vol_38 -5.9). **R3: FAIL** (loses under both).

The scoring-day row is NOT a clean test: those days were already opened tonight and this idea came from a scoring-day
volume (vol_10). The clean evidence is the choosing-day column and r2o; both show no gain.

## What it shows
- The hypothesis's premise is wrong for this ranker: it never saw absolute levels. Its inputs were already
  neighbour-minus-current differences; what shifts on vol_10 is the size of those differences, not a level.
- Adding the episode's start as a reference (R2) is a wash on the clean evidence: choosing days +0.21 points under lso,
  -0.13 under r2o, images unchanged (within 0.05). It does fix vol_10 under lso (48 -> 62%, scoring day, not clean),
  but makes it worse when vol_10's day is in training (cv5 87 -> 62%), so even there it is not a stable repair.
- Dividing by the episode's probe spread (R3) hurts: -1.3 to -1.7 points on choosing days, vol_38 loses 14-37 points,
  vol_10 collapses (9% lso, 10% cv5). A likely reason (not measured): the spread of seven images two steps apart is a
  noisy yardstick, and dividing by it removes the step size that the raw differences carry.
- Images do not move for any variant (all within 0.07 images of R0, intervals cross zero).

## Limits
- One draw of random starts for the R2/R3 training pairs (seed per volume); no repeat with other seeds.
- Floor for R3 fixed in advance at 0.1 x the training median spread per column; not varied. Threshold 0.2 not tuned.
- Replay only. No feature-level analysis of why vol_38 breaks under R3.
- Arrays: `night2/out/j10/{lso,r2o,cv5}.npz`, keys `<R0|R2|R3>|<budget>|<vol>`, J1's column layout (saved for all
  variants although none passes). Logs `lso.log`, `r2o_cv5.log`, full tables `tables.md`. Rankers in `cache/` on Jess.
