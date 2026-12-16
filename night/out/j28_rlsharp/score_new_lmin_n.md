# Score: new_lmin_n compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **86.1%** (72.7% to 97.7%) | 89.5% | 18.39 | 84.7% | 0.00% | 6.3% |
| Choosing days | 5 folds | 16,727 / 25 | **86.3%** (73.2% to 97.8%) | 89.7% | 17.53 | 85.1% | 0.00% | 6.7% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.02 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 83.7% (68.0% to 97.2%) | 85.4% | 18.46 | 0.00% | 7.4% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 90.8% (78.7% to 99.6%) | 91.9% | 17.70 | 0.00% | 6.8% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 88.0% | 16.40 |
| 1 | 650 | 91.7% | 15.39 |
| 2 | 2,450 | 88.6% | 17.55 |
| 3 | 5,450 | 89.5% | 17.43 |
| 4 | 6,948 | 85.8% | 18.12 |
| 5 | 1,204 | 63.9% | 27.75 |

## new_lmin_n minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -0.0 points (-11.2 to +7.4) | +0.03 (-0.21 to +0.25) | 12 / 3 | not distinguishable |
| Choosing days | 5 folds | -1.9 points (-12.6 to +5.0) | +0.02 (-0.19 to +0.21) | 11 / 3 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.14 (+0.01 to +0.32) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (-0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -0.5 points (-13.3 to +8.4) | +0.01 (-0.28 to +0.27) | 10 / 3 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -2.3 points (-15.0 to +5.9) | +0.02 (-0.22 to +0.23) | 10 / 3 | not distinguishable |

## By volume

Exact success / mean steps.

| Volume | Day | Role | Fold | Order | Episodes | Days held out | 5 folds | Days held out, 25 steps |
|---|---|---|---|---|---|---|---|---|
| vol_01 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.4 | 100% / 15.3 | 100% / 18.4 |
| vol_02 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.7 | 100% / 15.7 | 100% / 18.7 |
| vol_03 | 03-29 | choosing | f4 | raster | 343 | 100% / 18.1 | 100% / 15.0 | 100% / 18.0 |
| vol_04 | 03-29 | choosing | f2 | raster | 343 | 100% / 18.3 | 100% / 15.3 | 100% / 18.3 |
| vol_05 | 03-29 | choosing | f0 | raster | 343 | 100% / 17.3 | 100% / 15.0 | 100% / 17.3 |
| vol_06 | 03-29 | choosing | f2 | raster | 343 | 100% / 17.4 | 100% / 15.1 | 100% / 17.4 |
| vol_07 | 03-29 | choosing | f3 | raster | 343 | 100% / 18.0 | 100% / 15.1 | 100% / 18.0 |
| vol_14 | 08-24 | choosing | f4 | shell | 1331 | 32% / 26.4 | 33% / 24.8 | 23% / 22.1 |
| vol_15 | 08-24 | choosing | f3 | shell | 1331 | 100% / 22.9 | 100% / 23.3 | 92% / 21.7 |
| vol_18 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.6 | 100% / 16.5 | 100% / 16.6 |
| vol_19 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.7 | 100% / 16.3 | 100% / 16.7 |
| vol_20 | 10-08 | choosing | f0 | shell | 729 | 100% / 17.7 | 100% / 17.1 | 100% / 17.6 |
| vol_21 | 10-08 | choosing | f1 | shell | 729 | 54% / 20.1 | 63% / 19.1 | 54% / 19.3 |
| vol_22 | 10-08 | choosing | f2 | shell | 729 | 99% / 17.3 | 100% / 16.0 | 99% / 17.2 |
| vol_23 | 10-08 | choosing | f4 | shell | 729 | 100% / 16.6 | 100% / 15.4 | 100% / 16.5 |
| vol_24 | 10-08 | choosing | f2 | shell | 729 | 57% / 16.9 | 51% / 16.7 | 57% / 16.8 |
| vol_32 | 10-31 | choosing | f3 | shell | 729 | 100% / 17.4 | 100% / 18.1 | 100% / 17.4 |
| vol_33 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.1 | 100% / 15.4 | 100% / 16.1 |
| vol_34 | 10-31 | choosing | f3 | shell | 729 | 99% / 16.9 | 99% / 16.7 | 99% / 16.9 |
| vol_35 | 10-31 | choosing | f2 | shell | 729 | 96% / 16.6 | 96% / 15.9 | 96% / 16.6 |
| vol_36 | 10-31 | choosing | f4 | shell | 729 | 100% / 16.8 | 100% / 15.9 | 100% / 16.8 |
| vol_37 | 10-31 | choosing | f1 | shell | 729 | 0% / 17.3 | 0% / 16.8 | 0% / 17.3 |
| vol_38 | 10-31 | choosing | f4 | shell | 729 | 100% / 17.2 | 100% / 16.5 | 99% / 17.2 |
| vol_39 | 10-31 | choosing | f0 | shell | 729 | 100% / 16.8 | 100% / 16.3 | 100% / 16.8 |
| vol_40 | 10-31 | choosing | f3 | shell | 729 | 100% / 15.9 | 100% / 15.5 | 100% / 15.9 |

