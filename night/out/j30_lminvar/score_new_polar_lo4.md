# Score: new_polar_lo4 compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **81.5%** (65.0% to 96.2%) | 85.7% | 18.31 | 80.8% | 0.00% | 9.3% |
| Choosing days | 5 folds | 16,727 / 25 | **81.8%** (65.5% to 96.3%) | 85.9% | 17.49 | 80.8% | 0.00% | 9.8% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.02 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 78.4% (59.9% to 95.3%) | 80.2% | 18.36 | 0.00% | 10.8% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 86.9% (71.7% to 99.9%) | 88.5% | 17.64 | 0.00% | 10.0% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 88.0% | 16.40 |
| 1 | 650 | 86.9% | 15.30 |
| 2 | 2,450 | 85.9% | 17.38 |
| 3 | 5,450 | 85.5% | 17.44 |
| 4 | 6,948 | 80.7% | 18.09 |
| 5 | 1,204 | 56.3% | 27.14 |

## new_polar_lo4 minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -4.5 points (-18.4 to +6.0) | -0.05 (-0.35 to +0.23) | 11 / 3 | not distinguishable |
| Choosing days | 5 folds | -6.4 points (-19.8 to +3.5) | -0.02 (-0.26 to +0.19) | 10 / 3 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.13 (-0.00 to +0.32) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (+0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -5.8 points (-21.7 to +6.4) | -0.08 (-0.44 to +0.21) | 9 / 3 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -7.6 points (-23.2 to +3.8) | -0.03 (-0.30 to +0.21) | 9 / 3 | not distinguishable |

