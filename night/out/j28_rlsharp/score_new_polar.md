# Score: new_polar compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **85.7%** (72.3% to 97.0%) | 89.1% | 18.29 | 84.2% | 0.00% | 4.4% |
| Choosing days | 5 folds | 16,727 / 25 | **86.2%** (73.1% to 97.3%) | 89.5% | 17.47 | 84.6% | 0.00% | 4.4% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.01 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 83.2% (67.5% to 95.8%) | 84.9% | 18.34 | 0.00% | 5.2% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 90.3% (79.0% to 98.5%) | 91.5% | 17.61 | 0.00% | 4.8% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 92.0% | 16.56 |
| 1 | 650 | 91.7% | 15.39 |
| 2 | 2,450 | 87.8% | 17.48 |
| 3 | 5,450 | 88.8% | 17.40 |
| 4 | 6,948 | 85.6% | 17.98 |
| 5 | 1,204 | 63.7% | 27.39 |

## new_polar minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -0.4 points (-10.4 to +6.3) | -0.07 (-0.35 to +0.15) | 11 / 3 | not distinguishable |
| Choosing days | 5 folds | -2.0 points (-11.5 to +4.1) | -0.04 (-0.24 to +0.12) | 10 / 3 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.13 (+0.00 to +0.29) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (-0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -1.0 points (-14.1 to +7.0) | -0.11 (-0.43 to +0.14) | 9 / 3 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -2.5 points (-14.9 to +4.9) | -0.05 (-0.30 to +0.14) | 9 / 3 | not distinguishable |

## By volume

Exact success / mean steps.

| Volume | Day | Role | Fold | Order | Episodes | Days held out | 5 folds | Days held out, 25 steps |
|---|---|---|---|---|---|---|---|---|
| vol_01 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.4 | 100% / 15.3 | 100% / 18.4 |
| vol_02 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.7 | 100% / 15.7 | 100% / 18.6 |
| vol_03 | 03-29 | choosing | f4 | raster | 343 | 100% / 18.0 | 100% / 15.0 | 100% / 18.0 |
| vol_04 | 03-29 | choosing | f2 | raster | 343 | 100% / 18.3 | 100% / 15.3 | 100% / 18.3 |
| vol_05 | 03-29 | choosing | f0 | raster | 343 | 100% / 17.3 | 100% / 15.0 | 100% / 17.3 |
| vol_06 | 03-29 | choosing | f2 | raster | 343 | 100% / 17.4 | 100% / 15.1 | 100% / 17.4 |
| vol_07 | 03-29 | choosing | f3 | raster | 343 | 100% / 18.0 | 100% / 15.1 | 100% / 18.0 |
| vol_14 | 08-24 | choosing | f4 | shell | 1331 | 31% / 26.1 | 33% / 24.7 | 20% / 21.7 |
| vol_15 | 08-24 | choosing | f3 | shell | 1331 | 100% / 22.7 | 100% / 23.2 | 94% / 21.6 |
| vol_18 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.6 | 100% / 16.4 | 100% / 16.6 |
| vol_19 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.7 | 100% / 16.3 | 100% / 16.7 |
| vol_20 | 10-08 | choosing | f0 | shell | 729 | 100% / 17.7 | 100% / 17.1 | 100% / 17.7 |
| vol_21 | 10-08 | choosing | f1 | shell | 729 | 57% / 20.8 | 64% / 19.9 | 56% / 19.9 |
| vol_22 | 10-08 | choosing | f2 | shell | 729 | 71% / 17.2 | 79% / 15.9 | 71% / 17.1 |
| vol_23 | 10-08 | choosing | f4 | shell | 729 | 100% / 16.5 | 100% / 15.4 | 100% / 16.5 |
| vol_24 | 10-08 | choosing | f2 | shell | 729 | 71% / 16.1 | 65% / 16.1 | 71% / 16.1 |
| vol_32 | 10-31 | choosing | f3 | shell | 729 | 98% / 17.3 | 98% / 18.0 | 98% / 17.3 |
| vol_33 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.1 | 100% / 15.4 | 100% / 16.1 |
| vol_34 | 10-31 | choosing | f3 | shell | 729 | 100% / 16.9 | 99% / 16.7 | 100% / 16.9 |
| vol_35 | 10-31 | choosing | f2 | shell | 729 | 0% / 16.2 | 0% / 16.3 | 0% / 16.2 |
| vol_36 | 10-31 | choosing | f4 | shell | 729 | 100% / 16.9 | 100% / 15.9 | 100% / 16.8 |
| vol_37 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.2 | 100% / 15.6 | 100% / 16.2 |
| vol_38 | 10-31 | choosing | f4 | shell | 729 | 100% / 17.2 | 100% / 16.5 | 100% / 17.1 |
| vol_39 | 10-31 | choosing | f0 | shell | 729 | 100% / 16.9 | 99% / 16.2 | 100% / 16.8 |
| vol_40 | 10-31 | choosing | f3 | shell | 729 | 100% / 15.8 | 100% / 15.5 | 100% / 15.8 |

