# Score: new_lmin compared with new

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **87.6%** (74.2% to 99.5%) | 91.0% | 18.41 | 86.3% | 0.00% | 4.3% |
| Choosing days | 5 folds | 16,727 / 25 | **88.1%** (74.7% to 99.8%) | 91.4% | 17.57 | 86.9% | 0.00% | 4.4% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.02 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 85.5% (69.4% to 99.3%) | 87.5% | 18.47 | 0.00% | 5.0% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 92.7% (81.5% to 99.9%) | 93.6% | 17.70 | 0.00% | 4.6% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 92.0% | 16.44 |
| 1 | 650 | 92.9% | 15.45 |
| 2 | 2,450 | 91.1% | 17.57 |
| 3 | 5,450 | 90.7% | 17.45 |
| 4 | 6,948 | 87.8% | 18.10 |
| 5 | 1,204 | 62.0% | 27.84 |

## new_lmin minus new

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | +1.5 points (-8.8 to +8.8) | +0.04 (-0.20 to +0.27) | 12 / 2 | not distinguishable |
| Choosing days | 5 folds | -0.1 points (-9.6 to +6.2) | +0.06 (-0.15 to +0.26) | 12 / 1 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +2.9 points (+0.0 to +7.1) | +0.14 (+0.01 to +0.32) | 2 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.7 points (+0.0 to +2.1) | +0.01 (-0.00 to +0.04) | 1 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | +1.3 points (-12.1 to +9.8) | +0.03 (-0.26 to +0.29) | 10 / 2 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -0.2 points (-12.7 to +7.3) | +0.07 (-0.18 to +0.31) | 11 / 1 | not distinguishable |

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
| vol_14 | 08-24 | choosing | f4 | shell | 1331 | 28% / 26.6 | 29% / 25.1 | 20% / 22.1 |
| vol_15 | 08-24 | choosing | f3 | shell | 1331 | 100% / 22.8 | 100% / 23.3 | 92% / 21.7 |
| vol_18 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.6 | 100% / 16.5 | 100% / 16.6 |
| vol_19 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.7 | 100% / 16.3 | 100% / 16.7 |
| vol_20 | 10-08 | choosing | f0 | shell | 729 | 100% / 17.7 | 100% / 17.1 | 100% / 17.6 |
| vol_21 | 10-08 | choosing | f1 | shell | 729 | 52% / 19.4 | 60% / 18.6 | 52% / 18.7 |
| vol_22 | 10-08 | choosing | f2 | shell | 729 | 99% / 17.5 | 100% / 16.1 | 99% / 17.5 |
| vol_23 | 10-08 | choosing | f4 | shell | 729 | 100% / 16.5 | 100% / 15.4 | 100% / 16.5 |
| vol_24 | 10-08 | choosing | f2 | shell | 729 | 100% / 17.2 | 100% / 17.3 | 100% / 17.2 |
| vol_32 | 10-31 | choosing | f3 | shell | 729 | 100% / 17.4 | 100% / 18.1 | 100% / 17.4 |
| vol_33 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.1 | 100% / 15.4 | 100% / 16.1 |
| vol_34 | 10-31 | choosing | f3 | shell | 729 | 99% / 16.9 | 99% / 16.7 | 99% / 16.9 |
| vol_35 | 10-31 | choosing | f2 | shell | 729 | 0% / 17.9 | 0% / 17.4 | 0% / 17.8 |
| vol_36 | 10-31 | choosing | f4 | shell | 729 | 100% / 16.8 | 100% / 15.9 | 100% / 16.8 |
| vol_37 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.2 | 100% / 15.6 | 100% / 16.2 |
| vol_38 | 10-31 | choosing | f4 | shell | 729 | 95% / 17.0 | 98% / 16.5 | 95% / 17.0 |
| vol_39 | 10-31 | choosing | f0 | shell | 729 | 100% / 16.8 | 100% / 16.3 | 100% / 16.8 |
| vol_40 | 10-31 | choosing | f3 | shell | 729 | 100% / 15.9 | 100% / 15.5 | 100% / 15.9 |

