<!-- theme: 1 -->
### What is left: anatomy of the remaining failures (J17)

Where the remaining failures of three of tonight's controllers come from. All starts, 50-image budget.

**Kind of failure (5 folds).** Shares are of the failed episodes.

| Controller | Episodes | Failed | Stopped 1 step away on one knob | Stopped 1 step away on two or three knobs (diagonal) | Stopped 2 or more steps away | Had imaged the optimum and left it | Ran out of images | Left the area |
|---|---|---|---|---|---|---|---|---|
| A. Clean reference | 25346 | 5137 | 21.6% | 26.8% | 51.5% | 36.4% | 0.0% | 0.0% |
| C. Difference-only jump + sharper AND ranker | 25346 | 3943 | 24.1% | 21.1% | 54.7% | 33.8% | 0.0% | 0.0% |
| I. Difference-only jump + sharpness only + two diagonal tests | 25346 | 3821 | 0.0% | 15.6% | 84.3% | 19.9% | 0.0% | 0.1% |

**Kind of failure (whole days held out).** Shares are of the failed episodes.

| Controller | Episodes | Failed | Stopped 1 step away on one knob | Stopped 1 step away on two or three knobs (diagonal) | Stopped 2 or more steps away | Had imaged the optimum and left it | Ran out of images | Left the area |
|---|---|---|---|---|---|---|---|---|
| A. Clean reference | 25346 | 6515 | 22.0% | 28.0% | 50.0% | 32.2% | 0.0% | 0.0% |
| C. Difference-only jump + sharper AND ranker | 25346 | 4929 | 24.2% | 22.9% | 52.9% | 38.6% | 0.0% | 0.0% |
| I. Difference-only jump + sharpness only + two diagonal tests | 25346 | 4353 | 0.0% | 15.9% | 84.1% | 15.0% | 0.0% | 0.1% |

**Ten volumes with the most failures: A. Clean reference** (5137 failures in total, 5 folds).

| Volume | Acquisition day | Episodes | Exact success (5 folds) | Exact success (day held out) | Failures | Share of all failures | Running share |
|---|---|---|---|---|---|---|---|
| vol_14 | 08-24 | 1331 | 20.1% | 17.3% | 1064 | 20.7% | 20.7% |
| vol_16 | 08-27 | 729 | 0.0% | 0.0% | 729 | 14.2% | 34.9% |
| vol_17 | 08-27 | 729 | 0.0% | 0.0% | 729 | 14.2% | 49.1% |
| vol_38 | 10-31 | 729 | 28.1% | 15.5% | 524 | 10.2% | 59.3% |
| vol_21 | 10-08 | 729 | 49.8% | 38.0% | 366 | 7.1% | 66.4% |
| vol_24 | 10-08 | 729 | 70.4% | 64.7% | 216 | 4.2% | 70.6% |
| vol_10 | 04-03 | 343 | 41.1% | 65.3% | 202 | 3.9% | 74.6% |
| vol_36 | 10-31 | 729 | 72.7% | 22.6% | 199 | 3.9% | 78.4% |
| vol_22 | 10-08 | 729 | 75.4% | 65.3% | 179 | 3.5% | 81.9% |
| vol_35 | 10-31 | 729 | 75.6% | 67.4% | 178 | 3.5% | 85.4% |

**Ten volumes with the most failures: C. Difference-only jump + sharper AND ranker** (3943 failures in total, 5 folds).

| Volume | Acquisition day | Episodes | Exact success (5 folds) | Exact success (day held out) | Failures | Share of all failures | Running share |
|---|---|---|---|---|---|---|---|
| vol_14 | 08-24 | 1331 | 19.4% | 18.5% | 1073 | 27.2% | 27.2% |
| vol_17 | 08-27 | 729 | 0.0% | 0.0% | 729 | 18.5% | 45.7% |
| vol_16 | 08-27 | 729 | 29.5% | 0.0% | 514 | 13.0% | 58.7% |
| vol_38 | 10-31 | 729 | 33.3% | 22.1% | 486 | 12.3% | 71.1% |
| vol_21 | 10-08 | 729 | 62.4% | 53.4% | 274 | 6.9% | 78.0% |
| vol_10 | 04-03 | 343 | 43.1% | 38.5% | 195 | 4.9% | 83.0% |
| vol_22 | 10-08 | 729 | 82.2% | 79.3% | 130 | 3.3% | 86.3% |
| vol_36 | 10-31 | 729 | 83.0% | 77.9% | 124 | 3.1% | 89.4% |
| vol_27 | 10-29 | 729 | 86.3% | 84.4% | 100 | 2.5% | 91.9% |
| vol_30 | 10-29 | 729 | 88.1% | 81.1% | 87 | 2.2% | 94.1% |

**Ten volumes with the most failures: I. Difference-only jump + sharpness only + two diagonal tests** (3821 failures in total, 5 folds).

| Volume | Acquisition day | Episodes | Exact success (5 folds) | Exact success (day held out) | Failures | Share of all failures | Running share |
|---|---|---|---|---|---|---|---|
| vol_14 | 08-24 | 1331 | 18.0% | 17.4% | 1091 | 28.6% | 28.6% |
| vol_16 | 08-27 | 729 | 0.0% | 0.0% | 729 | 19.1% | 47.6% |
| vol_17 | 08-27 | 729 | 0.0% | 0.0% | 729 | 19.1% | 66.7% |
| vol_21 | 10-08 | 729 | 49.7% | 42.0% | 367 | 9.6% | 76.3% |
| vol_24 | 10-08 | 729 | 76.5% | 74.5% | 171 | 4.5% | 80.8% |
| vol_30 | 10-29 | 729 | 77.1% | 62.4% | 167 | 4.4% | 85.2% |
| vol_39 | 10-31 | 729 | 81.3% | 71.1% | 136 | 3.6% | 88.7% |
| vol_22 | 10-08 | 729 | 81.6% | 72.0% | 134 | 3.5% | 92.2% |
| vol_15 | 08-24 | 1331 | 93.5% | 97.4% | 86 | 2.3% | 94.5% |
| vol_31 | 10-29 | 729 | 90.3% | 80.7% | 71 | 1.9% | 96.3% |

**Candidate C by true start distance** (largest offset on any knob; not known to the controller):

| Start distance | Episodes | Exact success | Mean images | Median images | 90th percentile images |
|---|---|---|---|---|---|
| 0 | 40 | 90.0% | 15.1 | 14 | 18 |
| 1 | 1040 | 90.4% | 15.6 | 15 | 18 |
| 2 | 3920 | 87.1% | 16.4 | 15 | 20 |
| 3 | 8720 | 88.0% | 16.7 | 15 | 20 |
| 4 | 10422 | 83.1% | 17.5 | 16 | 22 |
| 5 | 1204 | 56.6% | 27.4 | 26 | 39 |

**Candidate C, images per episode:** median 15, 90th percentile 23, maximum 50; 4.0% of episodes finish within 14 images, 50.6% of episodes finish within 15 images, 70.7% of episodes finish within 17 images, 85.4% of episodes finish within 20 images, 93.6% of episodes finish within 25 images, 97.3% of episodes finish within 30 images.

**Cost of confirming.** In candidate C the jump lands exactly in 31.3% of episodes; those episodes still use 15.0 images on average (8 to land, the rest to confirm), and 98.3% of them end in success. Episodes that land 1 step off use 17.3 images and succeed 85.6% of the time.

