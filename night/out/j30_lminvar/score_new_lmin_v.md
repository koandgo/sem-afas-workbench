# Score: new_lmin_v compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **64.9%** (49.9% to 80.1%) | 70.0% | 18.11 | 63.6% | 0.00% | 24.1% |
| Choosing days | 5 folds | 16,727 / 25 | **64.8%** (49.8% to 80.1%) | 69.8% | 17.45 | 63.6% | 0.00% | 25.9% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.02 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 59.0% (41.5% to 77.0%) | 58.3% | 18.13 | 0.00% | 28.1% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 67.6% (50.6% to 82.3%) | 71.5% | 17.42 | 0.00% | 26.1% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 80.0% | 16.12 |
| 1 | 650 | 74.6% | 15.29 |
| 2 | 2,450 | 69.6% | 17.19 |
| 3 | 5,450 | 70.6% | 17.29 |
| 4 | 6,948 | 58.1% | 17.73 |
| 5 | 1,204 | 63.2% | 27.53 |

## new_lmin_v minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -21.2 points (-38.9 to -5.5) | -0.25 (-0.60 to +0.10) | 8 / 9 | new better |
| Choosing days | 5 folds | -23.4 points (-40.8 to -7.9) | -0.06 (-0.47 to +0.38) | 7 / 9 | new better |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.14 (+0.01 to +0.32) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (-0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -25.2 points (-45.8 to -6.6) | -0.31 (-0.72 to +0.10) | 6 / 9 | new better |
| Shell-ordered, choosing days | 5 folds | -27.4 points (-48.9 to -9.0) | -0.08 (-0.55 to +0.46) | 6 / 9 | new better |

