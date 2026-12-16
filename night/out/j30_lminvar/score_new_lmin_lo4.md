# Score: new_lmin_lo4 compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **78.7%** (63.0% to 92.8%) | 82.7% | 18.31 | 77.4% | 0.00% | 13.1% |
| Choosing days | 5 folds | 16,727 / 25 | **79.0%** (64.0% to 92.7%) | 83.0% | 17.49 | 77.8% | 0.00% | 13.5% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.02 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 75.1% (57.5% to 91.0%) | 75.9% | 18.36 | 0.00% | 15.3% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 82.7% (67.3% to 95.6%) | 84.8% | 17.68 | 0.00% | 14.2% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 88.0% | 16.48 |
| 1 | 650 | 82.3% | 15.28 |
| 2 | 2,450 | 81.5% | 17.39 |
| 3 | 5,450 | 82.6% | 17.45 |
| 4 | 6,948 | 76.9% | 18.10 |
| 5 | 1,204 | 63.2% | 26.95 |

## new_lmin_lo4 minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -7.4 points (-21.9 to +2.9) | -0.05 (-0.42 to +0.23) | 9 / 5 | not distinguishable |
| Choosing days | 5 folds | -9.2 points (-23.2 to +0.9) | -0.02 (-0.30 to +0.22) | 7 / 5 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.14 (+0.01 to +0.31) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (-0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -9.2 points (-24.9 to +3.2) | -0.08 (-0.51 to +0.23) | 7 / 5 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -10.9 points (-26.2 to +1.4) | -0.02 (-0.36 to +0.24) | 6 / 5 | not distinguishable |

