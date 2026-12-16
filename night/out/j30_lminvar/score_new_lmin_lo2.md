# Score: new_lmin_lo2 compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **77.9%** (62.1% to 92.3%) | 82.0% | 18.30 | 76.7% | 0.00% | 13.6% |
| Choosing days | 5 folds | 16,727 / 25 | **78.6%** (63.2% to 92.5%) | 82.6% | 17.48 | 77.4% | 0.00% | 13.9% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.02 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 74.2% (56.5% to 90.3%) | 75.0% | 18.35 | 0.00% | 15.9% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 81.9% (66.0% to 95.0%) | 84.1% | 17.61 | 0.00% | 14.8% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 88.0% | 16.48 |
| 1 | 650 | 82.5% | 15.26 |
| 2 | 2,450 | 80.7% | 17.32 |
| 3 | 5,450 | 82.0% | 17.39 |
| 4 | 6,948 | 75.8% | 18.03 |
| 5 | 1,204 | 63.2% | 27.63 |

## new_lmin_lo2 minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -8.2 points (-22.8 to +2.3) | -0.06 (-0.36 to +0.19) | 9 / 5 | not distinguishable |
| Choosing days | 5 folds | -9.6 points (-23.8 to +0.7) | -0.03 (-0.31 to +0.22) | 8 / 5 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.14 (+0.01 to +0.32) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (-0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -10.0 points (-25.8 to +2.5) | -0.10 (-0.44 to +0.18) | 7 / 5 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -11.3 points (-26.7 to +1.0) | -0.04 (-0.37 to +0.24) | 7 / 5 | not distinguishable |

