# Score: new_polar_v compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **66.8%** (50.6% to 83.1%) | 71.9% | 18.03 | 66.0% | 0.00% | 21.2% |
| Choosing days | 5 folds | 16,727 / 25 | **67.5%** (52.0% to 83.7%) | 72.6% | 17.36 | 66.6% | 0.00% | 21.8% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 97.4% (92.3% to 100.0%) | 97.4% | 17.95 | 0.00% | 2.6% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 61.7% (42.5% to 79.9%) | 62.0% | 18.05 | 0.00% | 24.4% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 71.2% (53.9% to 85.8%) | 74.3% | 17.38 | 0.00% | 21.0% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 80.0% | 16.08 |
| 1 | 650 | 72.6% | 15.08 |
| 2 | 2,450 | 70.1% | 17.09 |
| 3 | 5,450 | 72.4% | 17.29 |
| 4 | 6,948 | 62.6% | 17.68 |
| 5 | 1,204 | 56.1% | 27.00 |

## new_polar_v minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -19.3 points (-35.9 to -5.1) | -0.33 (-0.69 to +0.03) | 8 / 10 | new better |
| Choosing days | 5 folds | -20.7 points (-36.3 to -6.7) | -0.15 (-0.49 to +0.16) | 7 / 10 | new better |
| Raster-ordered, choosing days | Days held out | +0.3 points (-6.9 to +6.2) | +0.07 (-0.14 to +0.30) | 2 / 1 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | -1.6 points (-6.9 to +2.1) | +0.00 (-0.03 to +0.04) | 1 / 1 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -22.5 points (-42.7 to -5.3) | -0.40 (-0.82 to -0.02) | 6 / 9 | new better |
| Shell-ordered, choosing days | 5 folds | -23.9 points (-44.2 to -7.0) | -0.18 (-0.57 to +0.18) | 6 / 9 | new better |

