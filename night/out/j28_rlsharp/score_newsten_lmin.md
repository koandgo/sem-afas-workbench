# Score: newsten_lmin compared with new_stencil

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **88.7%** (75.3% to 100.0%) | 92.0% | 18.79 | 87.0% | 0.00% | 4.4% |
| Choosing days | 5 folds | 16,727 / 25 | **89.0%** (75.7% to 100.0%) | 92.2% | 17.98 | 87.5% | 0.00% | 4.4% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.12 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 86.8% (70.8% to 99.9%) | 88.8% | 18.90 | 0.00% | 5.1% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 93.9% (83.3% to 100.0%) | 94.6% | 18.06 | 0.00% | 4.8% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 92.0% | 16.76 |
| 1 | 650 | 93.8% | 15.67 |
| 2 | 2,450 | 92.2% | 17.93 |
| 3 | 5,450 | 91.7% | 17.79 |
| 4 | 6,948 | 89.1% | 18.53 |
| 5 | 1,204 | 62.5% | 28.34 |

## newsten_lmin minus new_stencil

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -0.7 points (-10.5 to +5.6) | -0.57 (-1.03 to -0.20) | 7 / 1 | not distinguishable |
| Choosing days | 5 folds | -2.6 points (-12.3 to +3.0) | -0.29 (-0.55 to -0.07) | 7 / 1 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +0.0 points (+0.0 to +0.0) | -0.05 (-0.14 to +0.00) | 0 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.0 points (+0.0 to +0.0) | -0.03 (-0.08 to +0.00) | 0 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -0.8 points (-13.3 to +6.8) | -0.65 (-1.14 to -0.24) | 7 / 1 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -3.0 points (-15.3 to +3.6) | -0.34 (-0.65 to -0.10) | 7 / 1 | not distinguishable |

## By volume

Exact success / mean steps.

| Volume | Day | Role | Fold | Order | Episodes | Days held out | 5 folds | Days held out, 25 steps |
|---|---|---|---|---|---|---|---|---|
| vol_01 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.4 | 100% / 15.3 | 100% / 18.4 |
| vol_02 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.7 | 100% / 16.5 | 100% / 18.7 |
| vol_03 | 03-29 | choosing | f4 | raster | 343 | 100% / 18.1 | 100% / 15.0 | 100% / 18.0 |
| vol_04 | 03-29 | choosing | f2 | raster | 343 | 100% / 18.3 | 100% / 15.3 | 100% / 18.3 |
| vol_05 | 03-29 | choosing | f0 | raster | 343 | 100% / 17.3 | 100% / 15.0 | 100% / 17.3 |
| vol_06 | 03-29 | choosing | f2 | raster | 343 | 100% / 17.4 | 100% / 17.0 | 100% / 17.4 |
| vol_07 | 03-29 | choosing | f3 | raster | 343 | 100% / 18.7 | 100% / 15.1 | 100% / 18.7 |
| vol_14 | 08-24 | choosing | f4 | shell | 1331 | 29% / 27.2 | 29% / 26.4 | 20% / 22.5 |
| vol_15 | 08-24 | choosing | f3 | shell | 1331 | 100% / 22.9 | 100% / 23.4 | 92% / 21.7 |
| vol_18 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.6 | 100% / 16.5 | 100% / 16.6 |
| vol_19 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.7 | 100% / 16.3 | 100% / 16.7 |
| vol_20 | 10-08 | choosing | f0 | shell | 729 | 100% / 17.7 | 100% / 17.1 | 100% / 17.6 |
| vol_21 | 10-08 | choosing | f1 | shell | 729 | 71% / 22.6 | 77% / 22.1 | 69% / 20.8 |
| vol_22 | 10-08 | choosing | f2 | shell | 729 | 100% / 19.2 | 100% / 16.1 | 97% / 19.1 |
| vol_23 | 10-08 | choosing | f4 | shell | 729 | 100% / 16.5 | 100% / 15.4 | 100% / 16.5 |
| vol_24 | 10-08 | choosing | f2 | shell | 729 | 100% / 17.2 | 100% / 17.3 | 100% / 17.2 |
| vol_32 | 10-31 | choosing | f3 | shell | 729 | 100% / 17.4 | 100% / 18.1 | 100% / 17.4 |
| vol_33 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.1 | 100% / 15.4 | 100% / 16.1 |
| vol_34 | 10-31 | choosing | f3 | shell | 729 | 100% / 16.9 | 99% / 16.7 | 99% / 16.9 |
| vol_35 | 10-31 | choosing | f2 | shell | 729 | 0% / 18.1 | 0% / 17.7 | 0% / 18.1 |
| vol_36 | 10-31 | choosing | f4 | shell | 729 | 100% / 16.8 | 100% / 16.8 | 100% / 16.8 |
| vol_37 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.2 | 100% / 16.4 | 100% / 16.2 |
| vol_38 | 10-31 | choosing | f4 | shell | 729 | 100% / 19.1 | 100% / 16.5 | 97% / 19.0 |
| vol_39 | 10-31 | choosing | f0 | shell | 729 | 100% / 16.8 | 100% / 16.3 | 100% / 16.8 |
| vol_40 | 10-31 | choosing | f3 | shell | 729 | 100% / 15.9 | 100% / 15.5 | 100% / 15.9 |

