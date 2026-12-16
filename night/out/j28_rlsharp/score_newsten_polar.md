# Score: newsten_polar compared with new_stencil

Choosing days only (25 volumes). Tune on these; run --final once at the end.

## Headline

The number to quote is the first 'Choosing days, days held out' row. 50-step budget.

| Volumes | Held out | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Success at 25 steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|---|---|
| Choosing days | Days held out | 16,727 / 25 | **86.6%** (73.6% to 97.7%) | 90.0% | 18.85 | 84.8% | 0.22% | 5.7% |
| Choosing days | 5 folds | 16,727 / 25 | **87.9%** (75.0% to 99.0%) | 91.1% | 18.01 | 86.2% | 0.37% | 4.4% |

## Breakdowns (days held out, 50 steps, choosing days)

| Group | Episodes / volumes | Exact success (95% interval) | Mean over volumes | Mean steps | Left area | Imaged optimum, still failed |
|---|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 13) | 2,401 / 7 | 100.0% (100.0% to 100.0%) | 100.0% | 18.11 | 0.00% | 0.0% |
| Shell-ordered (vol_14 to 40) | 14,326 / 18 | 84.4% (69.0% to 96.9%) | 86.1% | 18.97 | 0.26% | 6.6% |
| Without vol_14, 16, 17 (information only) | 15,396 / 24 | 91.4% (80.6% to 98.8%) | 92.4% | 18.12 | 0.00% | 6.1% |

| Start distance (steps) | Episodes | Exact success | Mean steps |
|---|---|---|---|
| 0 | 25 | 92.0% | 16.88 |
| 1 | 650 | 91.8% | 15.74 |
| 2 | 2,450 | 88.9% | 17.91 |
| 3 | 5,450 | 89.9% | 17.86 |
| 4 | 6,948 | 86.8% | 18.63 |
| 5 | 1,204 | 63.7% | 28.21 |

## newsten_polar minus new_stencil

Same episodes. Intervals are 95%, from resampling volumes.

| Volumes | Held out | Exact success | Mean steps | Volumes better / worse | Verdict |
|---|---|---|---|---|---|
| Choosing days | Days held out | -2.7 points (-12.8 to +4.1) | -0.51 (-0.84 to -0.20) | 5 / 3 | not distinguishable |
| Choosing days | 5 folds | -3.7 points (-13.8 to +2.9) | -0.26 (-0.54 to -0.04) | 5 / 2 | not distinguishable |
| Raster-ordered, choosing days | Days held out | +0.0 points (+0.0 to +0.0) | -0.06 (-0.16 to +0.00) | 0 / 0 | not distinguishable |
| Raster-ordered, choosing days | 5 folds | +0.0 points (+0.0 to +0.0) | -0.03 (-0.08 to +0.00) | 0 / 0 | not distinguishable |
| Shell-ordered, choosing days | Days held out | -3.1 points (-16.3 to +5.0) | -0.59 (-1.00 to -0.25) | 5 / 3 | not distinguishable |
| Shell-ordered, choosing days | 5 folds | -4.3 points (-17.2 to +3.8) | -0.30 (-0.65 to -0.05) | 5 / 2 | not distinguishable |

## By volume

Exact success / mean steps.

| Volume | Day | Role | Fold | Order | Episodes | Days held out | 5 folds | Days held out, 25 steps |
|---|---|---|---|---|---|---|---|---|
| vol_01 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.4 | 100% / 15.3 | 100% / 18.4 |
| vol_02 | 03-29 | choosing | f0 | raster | 343 | 100% / 18.7 | 100% / 16.5 | 100% / 18.6 |
| vol_03 | 03-29 | choosing | f4 | raster | 343 | 100% / 18.0 | 100% / 15.0 | 100% / 18.0 |
| vol_04 | 03-29 | choosing | f2 | raster | 343 | 100% / 18.3 | 100% / 15.3 | 100% / 18.3 |
| vol_05 | 03-29 | choosing | f0 | raster | 343 | 100% / 17.3 | 100% / 15.0 | 100% / 17.3 |
| vol_06 | 03-29 | choosing | f2 | raster | 343 | 100% / 17.4 | 100% / 17.0 | 100% / 17.4 |
| vol_07 | 03-29 | choosing | f3 | raster | 343 | 100% / 18.7 | 100% / 15.1 | 100% / 18.7 |
| vol_14 | 08-24 | choosing | f4 | shell | 1331 | 31% / 27.3 | 33% / 27.6 | 20% / 22.5 |
| vol_15 | 08-24 | choosing | f3 | shell | 1331 | 100% / 22.7 | 100% / 23.2 | 94% / 21.6 |
| vol_18 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.6 | 100% / 16.4 | 100% / 16.6 |
| vol_19 | 10-08 | choosing | f2 | shell | 729 | 100% / 16.7 | 100% / 16.3 | 100% / 16.7 |
| vol_20 | 10-08 | choosing | f0 | shell | 729 | 100% / 17.7 | 100% / 17.1 | 100% / 17.7 |
| vol_21 | 10-08 | choosing | f1 | shell | 729 | 77% / 21.9 | 81% / 21.3 | 70% / 20.7 |
| vol_22 | 10-08 | choosing | f2 | shell | 729 | 71% / 22.9 | 100% / 16.9 | 71% / 22.3 |
| vol_23 | 10-08 | choosing | f4 | shell | 729 | 100% / 16.5 | 100% / 15.4 | 100% / 16.5 |
| vol_24 | 10-08 | choosing | f2 | shell | 729 | 71% / 16.3 | 65% / 16.1 | 71% / 16.3 |
| vol_32 | 10-31 | choosing | f3 | shell | 729 | 100% / 17.5 | 100% / 18.1 | 100% / 17.5 |
| vol_33 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.1 | 100% / 15.4 | 100% / 16.1 |
| vol_34 | 10-31 | choosing | f3 | shell | 729 | 100% / 17.0 | 99% / 16.7 | 100% / 16.9 |
| vol_35 | 10-31 | choosing | f2 | shell | 729 | 0% / 16.5 | 0% / 17.7 | 0% / 16.5 |
| vol_36 | 10-31 | choosing | f4 | shell | 729 | 100% / 16.9 | 100% / 16.8 | 100% / 16.8 |
| vol_37 | 10-31 | choosing | f1 | shell | 729 | 100% / 16.2 | 100% / 16.5 | 100% / 16.2 |
| vol_38 | 10-31 | choosing | f4 | shell | 729 | 100% / 20.0 | 100% / 16.5 | 97% / 19.8 |
| vol_39 | 10-31 | choosing | f0 | shell | 729 | 100% / 16.9 | 99% / 16.3 | 100% / 16.9 |
| vol_40 | 10-31 | choosing | f3 | shell | 729 | 100% / 15.8 | 100% / 15.5 | 100% / 15.8 |

