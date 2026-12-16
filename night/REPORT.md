# Overnight survey report

Last updated 2026-12-16 06:50:03 (rebuilt automatically after every job).

**Start with `README.md` in this folder: it has the short version, three corrections to this report, and the scoring plan.** "Images" in this report means steps.

**The synthesis (what to take away, and what to do next) is the last section of this file.** The section before it lists the dataset quirks. The protocol directly below applies to every number.

## Protocol (applies to every number unless a row says otherwise)

- **Metric.** Exact success: the controller stops exactly on the expert optimum. All 40 volumes, every start (25,346 episodes), each volume scored by models that never trained on it (the benchmark's 5 folds). Budget 50 images unless stated. "Weak 8" = vol_14, 16, 17, 21, 22, 24, 36, 38; "Other 32" = the rest.
- **Clean protocol.** Models and controllers in this survey do not use brightness-level features (mean brightness, total power), do not use acquisition context (magnification, DAC step size), and do not infer the lattice edge. Rows labelled *legacy* are the existing `v2_stencil`, which does use brightness and context; they are shown only as the reference.
- **Session check.** Volumes recorded on the same day look alike. Headline comparisons are repeated with whole acquisition days held out ("leave-session-out", 7 days). A gain that appears only under the 5 folds is not trusted.
- **Uncertainty.** Failures cluster by volume, so intervals come from resampling the 40 volumes (paired on identical episodes), not from episode counts. With 40 volumes, differences under about 1.5 points are usually not distinguishable.
- **Exploratory versus confirmed.** Tables that sweep many variants are exploratory: the best row of a sweep is biased upward. The synthesis says which findings were checked a second way.
- **Where things ran.** All production runs on the GPU machine (8 cores / 16 threads, RTX 4070); code in `probe-jump/night/`; raw outputs in `night/out/<job>/` on that machine, copied back at the end.


## Job status

| Job | Lane | State | Started | Ended | Minutes | Limit (min) |
|---|---|---|---|---|---|---|
| cpu_00_reference | cpu | done | 23:14:01 | 23:14:21 | 0.3 | 10 |
| cpu_01_clean | cpu | done | 23:19:52 | 23:36:13 | 16.4 | 50 |
| cpu_015_grid | cpu | done | 23:36:13 | 23:39:19 | 3.1 | 30 |
| cpu_016_ranker | cpu | done | 23:39:19 | 23:42:19 | 3.0 | 60 |
| cpu_017_grid2 | cpu | done | 23:42:19 | 23:44:57 | 2.6 | 30 |
| cpu_018_grid3 | cpu | done | 23:44:57 | 23:47:07 | 2.2 | 30 |
| cpu_02_patterns | cpu | done | 23:47:07 | 00:14:31 | 27.4 | 80 |
| cpu_019_official | cpu | done | 00:14:31 | 00:27:07 | 12.6 | 60 |
| cpu_025_jumpfeat | cpu | done | 00:27:08 | 00:50:54 | 23.8 | 60 |
| cpu_026_graph | cpu | done | 00:50:55 | 00:54:40 | 3.8 | 40 |
| cpu_0265_best | cpu | done | 00:54:40 | 00:55:35 | 0.9 | 20 |
| cpu_027_frontier | cpu | done | 00:55:35 | 01:06:52 | 11.3 | 60 |
| cpu_028_grid4 | cpu | done | 01:06:52 | 01:08:27 | 1.6 | 20 |
| cpu_03_second | cpu | done | 01:08:28 | 01:18:58 | 10.5 | 60 |
| cpu_04_zfirst | cpu | done | 01:18:59 | 01:25:04 | 6.1 | 60 |
| cpu_05_marginfree | cpu | done | 01:25:04 | 01:35:16 | 10.2 | 45 |
| cpu_295_anatomy | cpu | done | 01:35:16 | 01:35:21 | 0.1 | 10 |
| cpu_29_stencil2 | cpu | done | 01:35:21 | 01:41:47 | 6.4 | 45 |
| cpu_30_seconddiff | cpu | done | 01:41:47 | 02:01:24 | 19.6 | 90 |
| cpu_296_stencil3 | cpu | done | 02:01:24 | 02:27:08 | 25.7 | 60 |
| cpu_297_xproto | cpu | done | 02:27:08 | 02:31:38 | 4.5 | 75 |
| cpu_31_zfirst_lso | cpu | done | 02:31:38 | 02:39:59 | 8.3 | 90 |
| cpu_32_obranker | cpu | done | 02:42:30 | 02:45:55 | 3.4 | 60 |
| cpu_33_stencilctl | cpu | done | 02:49:25 | 02:53:05 | 3.7 | 40 |
| cpu_34_final | cpu | done | 02:55:51 | 03:03:06 | 7.3 | 60 |
| cpu_35_rejump | cpu | done | 03:12:07 | 03:15:32 | 3.4 | 40 |
| gpu_01_pixrank | gpu | done | 00:09:51 | 03:37:05 | 207.2 | 235 |
| gpu_02_cnnreplay | gpu | done | 03:37:05 | 03:38:15 | 1.2 | 20 |
| cpu_36_pixstencil | cpu | done | 03:58:48 | 04:00:58 | 2.2 | 40 |
| gpu_03_pixrank_lso | gpu | done | 03:38:15 | 06:45:51 | 187.6 | 200 |
| gpu_04_cnnreplay2 | gpu | done | 06:45:51 | 06:47:32 | 1.7 | 20 |
| gpu_05_order | gpu | done | 06:47:32 | 06:47:37 | 0.1 | 10 |

## 1. Ground truth and ceilings: where the points and the images go

### Reference run and harness check (J00)

**Gate: PASS.** The fast replay harness gives 82.55% exact success at 17.31 images on all 25346 episodes; the repo's stored result is 82.55% at 17.31. Largest per-volume difference: 0.0e+00 in success, 0.0e+00 in images.

This row is the existing `v2_stencil` with its cached models. It uses brightness and context features, so it is the *legacy* reference, not the clean one (see the audit below).

**Success against image budget (true reruns at each budget, legacy reference):**

| Budget | Exact success | Weak 8 | Other 32 | Mean images | Ran out of images |
|---|---|---|---|---|---|
| 15 | 75.0% | 36.8% | 88.0% | 14.86 | 0.0% |
| 17 | 78.3% | 37.5% | 92.1% | 15.77 | 0.0% |
| 20 | 80.8% | 38.3% | 95.3% | 16.52 | 0.0% |
| 25 | 82.2% | 39.2% | 96.8% | 17.01 | 0.0% |
| 30 | 82.5% | 39.4% | 97.1% | 17.18 | 0.0% |
| 50 | 82.6% | 39.7% | 97.1% | 17.31 | 0.0% |

**Where the jump lands (legacy reference, all episodes):**

| Episodes | n | Lands exactly | 1 step off | 2 off | More | Final success | Mean images |
|---|---|---|---|---|---|---|---|
| All | 25346 | 32.1% | 55.0% | 9.9% | 3.1% | 82.6% | 17.31 |
| Weak 8 volumes | 6434 | 18.5% | 51.0% | 19.8% | 10.7% | 39.7% | 19.45 |
| Other 32 | 18912 | 36.7% | 56.3% | 6.5% | 0.5% | 97.1% | 16.59 |

By distance of the start from the optimum (largest offset on any axis):

| Start distance | n | Lands exactly | Within 1 | Final success | Mean images |
|---|---|---|---|---|---|
| 0 | 40 | 25.0% | 87.5% | 85.0% | 15.55 |
| 1 | 1040 | 44.0% | 97.5% | 88.6% | 15.59 |
| 2 | 3920 | 40.5% | 93.6% | 86.1% | 16.09 |
| 3 | 8720 | 38.5% | 92.5% | 86.9% | 16.62 |
| 4 | 10422 | 26.1% | 85.7% | 80.1% | 17.52 |
| 5 | 1204 | 0.0% | 28.9% | 55.6% | 26.11 |

Per axis: focus exact 65.1%, mean error +0.07, stig x exact 64.1%, mean error +0.01, stig y exact 64.1%, mean error -0.01.

**Where the finish images go:**

| Landing error | Share of episodes | Mean finish images | Success |
|---|---|---|---|
| 0 | 32.1% | 7.05 | 97.3% |
| 1 | 55.0% | 9.31 | 83.5% |
| 2 | 9.9% | 14.19 | 50.8% |
| 3+ | 3.1% | 17.32 | 13.7% |

In successful episodes, 6.26 images on average are taken after the controller's best position is already the optimum (pure confirmation), which is 37.7% of all images in successful episodes.

**Failures** (4422 episodes, 3877 in the weak 8 volumes):

| Kind | Share of failures |
|---|---|
| Optimum never imaged | 71.0% |
| Optimum imaged but not kept | 29.0% |
| Stopped 1 step away (any axis) | 52.3% |
| Final error on one axis only | 31.5% |
| Final error on two or three axes (diagonal) | 68.5% |
| Left the area | 0.0% |
| Ran out of images | 0.0% |

**Ceilings implied by the landing (legacy reference):** a perfect finish whenever the jump lands within 1 step would give 87.0%; within 2 steps, 96.9%. The optimum is among the imaged positions in 87.6% of episodes.

**Per-volume success (legacy reference), lowest 12:** vol_17 0%, vol_16 0%, vol_14 20%, vol_21 48%, vol_22 57%, vol_38 66%, vol_36 70%, vol_24 73%, vol_30 82%, vol_10 85%, vol_27 86%, vol_39 88%.

### Clean reference and what the quirks are worth (J01)

This job retrains the existing recipe (6 probes at ±2, jump, six-neighbour finish) with the suspect inputs removed, so every later experiment has a clean baseline.

**The jump, by feature set** (5 folds, all starts):

| Feature set | Lands exactly | Within 1 step | Within 2 steps | Focus exact | Stig x exact | Stig y exact |
|---|---|---|---|---|---|---|
| Legacy features (brightness + context), retrained | 32.1% | 87.0% | 96.9% | 65.1% | 64.1% | 64.1% |
| No brightness features | 32.5% | 87.2% | 96.9% | 65.5% | 64.2% | 64.2% |
| No context | 28.8% | 86.5% | 97.0% | 64.8% | 60.4% | 60.1% |
| Clean (neither) | 29.2% | 86.2% | 96.9% | 65.3% | 60.9% | 60.4% |
| Clean (neither), whole days held out | 14.2% | 80.1% | 96.4% | 50.4% | 47.5% | 46.5% |
| Legacy features (brightness + context), retrained, whole days held out | 19.1% | 82.1% | 96.2% | 52.0% | 55.7% | 54.3% |

**End to end** (jump plus the unchanged six-neighbour finish, 50-image budget):

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area |
|---|---|---|---|---|---|---|---|
| Existing v2_stencil, cached models (legacy) | 82.6% | 86.2% | 39.7% | 97.1% | 17.31 | 91.7% | 0.00% |
| Legacy features (brightness + context), retrained | 82.6% | 86.2% | 39.7% | 97.1% | 17.31 | 91.7% | 0.00% |
| No brightness features | 80.7% | 84.4% | 37.1% | 95.6% | 17.77 | 89.5% | 0.00% |
| No context | 82.2% | 85.8% | 40.2% | 96.6% | 17.52 | 91.8% | 0.00% |
| Clean (neither) | 79.7% | 83.2% | 37.7% | 94.0% | 17.96 | 89.6% | 0.00% |
| Clean, sharpness only (no pair check) | 83.1% | 86.9% | 47.4% | 95.2% | 18.56 | 86.6% | 0.02% |
| Clean, whole days held out | 74.3% | 78.0% | 26.9% | 90.4% | 19.09 | 87.1% | 0.00% |
| Legacy, whole days held out | 80.4% | 83.8% | 39.5% | 94.2% | 18.40 | 90.2% | 0.00% |
| Clean, 25-image budget | 79.0% | 82.8% | 37.2% | 93.3% | 17.24 | 89.5% | 0.00% |
| Legacy, 25-image budget | 82.2% | 86.1% | 39.2% | 96.8% | 17.01 | 91.7% | 0.00% |

- Clean versus legacy (both retrained, same episodes): -2.8 points (95% interval -6.1 to +0.0; better in 4 volumes, worse in 11).
- Clean with whole days held out versus clean under the 5 folds: -5.4 points (95% interval -9.2 to -2.2; better in 3 volumes, worse in 20).
- Legacy with whole days held out versus legacy under the 5 folds: -2.2 points (95% interval -4.8 to +0.2; better in 3 volumes, worse in 16).
- Pair check on versus off (clean): -3.3 points (95% interval -8.5 to +0.8; better in 11 volumes, worse in 5).

**The clean reference for the rest of this report is the row "Clean (neither)": 79.7% exact success at 17.96 images.** Later tables compare against it on identical episodes.

Per-volume success for the weak volumes and the largest movers (legacy retrained / clean / clean with days held out):

| Volume | Legacy | Clean | Clean, days held out |
|---|---|---|---|
| vol_14 | 20% | 20% | 17% |
| vol_16 | 0% | 0% | 0% |
| vol_17 | 0% | 0% | 0% |
| vol_21 | 48% | 50% | 38% |
| vol_22 | 57% | 75% | 65% |
| vol_24 | 73% | 70% | 65% |
| vol_36 | 70% | 73% | 23% |
| vol_38 | 66% | 28% | 16% |
| vol_10 | 85% | 41% | 65% |
| vol_35 | 100% | 76% | 67% |
| vol_34 | 98% | 80% | 92% |
| vol_25 | 98% | 89% | 80% |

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

### Cross-protocol control: does anything learn acquisition order? (J18)

**Why.** In vol_14 to vol_40 the optimum was recorded first and the rest outward, shell by shell; in vol_01 to vol_13 the frames were recorded in raster order. In the first group anything that drifts with time (brightness, noise, contamination) also tells how close a frame is to the optimum. Holding out days does not remove this: a model can learn it on one shell-ordered day and use it on another. So here each learned part is trained only on volumes of the *other* protocol. The "other protocol only" column for shell-ordered volumes is the one that cannot use acquisition order: its models were trained on 13 raster-ordered volumes. It also has far less and different training data (13 volumes from two days, all with the small lattice), so a drop there can have two causes; no drop is the clean result.

**The jump: lands exactly / within 1 step.**

| Jump model | Test volumes | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|---|
| Whole-image jump | Raster-ordered volumes (vol_01 to vol_13) | 38.9% / 98.7% | 9.6% / 84.8% | 4.8% / 74.8% |
| Whole-image jump | Shell-ordered volumes (vol_14 to vol_40) | 27.2% / 83.6% | 15.2% / 79.1% | 1.8% / 48.3% |
| Difference-only jump | Raster-ordered volumes (vol_01 to vol_13) | 42.7% / 98.0% | 12.7% / 88.0% | 5.6% / 75.9% |
| Difference-only jump | Shell-ordered volumes (vol_14 to vol_40) | 28.8% / 84.2% | 20.8% / 81.6% | 1.9% / 51.3% |

**Image comparison: share of adjacent pairs near the optimum ranked correctly** (mean over volumes).

| Comparison | Test volumes | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|---|
| Sharpness (no training) | Raster-ordered volumes (vol_01 to vol_13) | 89.8% | 89.8% | 89.8% |
| Ranker that sees the anchor image | Raster-ordered volumes (vol_01 to vol_13) | 98.1% | 97.6% | 97.3% |
| Difference-only ranker | Raster-ordered volumes (vol_01 to vol_13) | 98.1% | 97.2% | 97.0% |
| Sharpness (no training) | Shell-ordered volumes (vol_14 to vol_40) | 79.9% | 79.9% | 79.9% |
| Ranker that sees the anchor image | Shell-ordered volumes (vol_14 to vol_40) | 93.3% | 93.1% | 84.5% |
| Difference-only ranker | Shell-ordered volumes (vol_14 to vol_40) | 93.0% | 92.7% | 86.0% |

**End to end: exact success / mean images.**

| Controller | Test volumes | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|---|
| A. Clean reference (whole-image jump, old pair check) | Raster-ordered volumes (vol_01 to vol_13) | 94.8% / 15.92 | 92.3% / 18.92 | 91.7% / 19.90 |
| A. Clean reference (whole-image jump, old pair check) | Shell-ordered volumes (vol_14 to vol_40) | 76.5% / 18.39 | 70.5% / 19.13 | 62.6% / 24.18 |
| B. Difference-only jump + sharpness only | Raster-ordered volumes (vol_01 to vol_13) | 98.6% / 16.13 | 94.1% / 18.64 | 92.0% / 20.06 |
| B. Difference-only jump + sharpness only | Shell-ordered volumes (vol_14 to vol_40) | 80.4% / 18.95 | 78.3% / 19.71 | 60.8% / 25.04 |
| C. Difference-only jump + sharper AND ranker (ranker sees the anchor image) | Raster-ordered volumes (vol_01 to vol_13) | 95.1% / 15.98 | 93.2% / 18.30 | 92.3% / 19.64 |
| C. Difference-only jump + sharper AND ranker (ranker sees the anchor image) | Shell-ordered volumes (vol_14 to vol_40) | 82.2% / 17.79 | 77.8% / 18.49 | 64.0% / 24.10 |
| D. Difference-only jump + sharper AND difference-only ranker | Raster-ordered volumes (vol_01 to vol_13) | 93.2% / 15.94 | 93.5% / 18.31 | 91.0% / 19.61 |
| D. Difference-only jump + sharper AND difference-only ranker | Shell-ordered volumes (vol_14 to vol_40) | 82.4% / 17.86 | 80.8% / 18.49 | 65.1% / 23.72 |
| E. Difference-only jump + difference-only ranker alone (above 0.5) | Raster-ordered volumes (vol_01 to vol_13) | 91.9% / 16.23 | 91.0% / 18.62 | 89.6% / 19.81 |
| E. Difference-only jump + difference-only ranker alone (above 0.5) | Shell-ordered volumes (vol_14 to vol_40) | 79.6% / 17.71 | 72.3% / 18.37 | 61.0% / 23.84 |
| F. Difference-only jump + ranker (anchor image) alone (above 0.5) | Raster-ordered volumes (vol_01 to vol_13) | 92.3% / 15.95 | 92.1% / 18.40 | 92.0% / 19.76 |
| F. Difference-only jump + ranker (anchor image) alone (above 0.5) | Shell-ordered volumes (vol_14 to vol_40) | 73.9% / 17.78 | 73.3% / 18.31 | 63.2% / 24.22 |

**All 40 volumes** (for the 5 folds and days held out; the cross-protocol column mixes the two directions):

| Controller | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|
| A. Clean reference (whole-image jump, old pair check) | 79.7% / 17.96 | 74.3% / 19.09 | 67.7% / 23.42 |
| B. Difference-only jump + sharpness only | 83.6% / 18.45 | 81.0% / 19.53 | 66.3% / 24.17 |
| C. Difference-only jump + sharper AND ranker (ranker sees the anchor image) | 84.4% / 17.47 | 80.6% / 18.46 | 69.0% / 23.31 |
| D. Difference-only jump + sharper AND difference-only ranker | 84.3% / 17.53 | 83.0% / 18.46 | 69.6% / 23.00 |
| E. Difference-only jump + difference-only ranker alone (above 0.5) | 81.8% / 17.45 | 75.6% / 18.41 | 66.0% / 23.13 |
| F. Difference-only jump + ranker (anchor image) alone (above 0.5) | 77.1% / 17.46 | 76.6% / 18.33 | 68.3% / 23.44 |

**Hard shell-ordered volumes, controller D, exact success:** vol_14: 19% (5 folds), 18% (day held out), 15% (raster-trained); vol_16: 29% (5 folds), 26% (day held out), 0% (raster-trained); vol_17: 0% (5 folds), 0% (day held out), 0% (raster-trained); vol_21: 60% (5 folds), 51% (day held out), 14% (raster-trained); vol_22: 82% (5 folds), 76% (day held out), 21% (raster-trained); vol_24: 89% (5 folds), 90% (day held out), 39% (raster-trained); vol_36: 100% (5 folds), 100% (day held out), 97% (raster-trained); vol_38: 33% (5 folds), 22% (day held out), 74% (raster-trained).

### Acquisition-order control: do the comparisons read recording order? (J19)

**Question.** In vol_14 to vol_40 the frames were recorded from the optimum outward, so "recorded earlier" usually means "closer". Does any learned comparison use that instead of the image content? **Test.** Take every adjacent pair of recorded frames whose first frame is within 2 steps of the optimum. Split the pairs by whether the closer frame was recorded earlier (order agrees with distance) or later (order disagrees). A comparison that reads acquisition order would score far below 50% on the pairs where the order disagrees. A comparison that reads focus scores about the same on both. The last two columns repeat this within one acquisition shell (both frames equally far on their worst knob), where the recording order carries no distance information by construction.

| Volumes | Pairs | Share where the closer frame was recorded earlier | Share of pairs within one shell | Same-shell pairs, order agrees | Same-shell pairs, order disagrees |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to vol_13) | 9750 | 50.0% | 64.0% | 3120 | 3120 |
| Shell-ordered (vol_14 to vol_40) | 20250 | 66.9% | 64.0% | 6264 | 6696 |

| Volumes | Comparison | Volumes with a table | Same shell: correct when the closer frame was recorded EARLIER | Same shell: correct when the closer frame was recorded LATER | Different shells: correct |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to vol_13) | Sharpness (normalised variance), no training | 13 | 77.5% | 76.0% | 93.9% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), 5 folds | 13 | 94.8% | 94.9% | 99.2% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), day held out | 13 | 92.2% | 92.7% | 98.2% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), trained on the other protocol | 13 | 91.8% | 91.6% | 98.3% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker, difference-only, 5 folds | 13 | 94.2% | 94.7% | 98.7% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker, difference-only, day held out | 13 | 91.7% | 91.6% | 97.2% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker, difference-only, trained on the other protocol | 13 | 90.2% | 91.0% | 97.4% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), ORDER-BLIND training, 5 folds | 13 | 94.8% | 95.5% | 99.1% |
| Raster-ordered (vol_01 to vol_13) | Feature ranker (sees the anchor image), ORDER-BLIND training, day held out | 13 | 93.8% | 93.0% | 97.5% |
| Raster-ordered (vol_01 to vol_13) | Pixel network, 5 folds | 13 | 92.3% | 92.0% | 98.2% |
| Raster-ordered (vol_01 to vol_13) | Pixel network, ORDER-BLIND training, 5 folds | 4 | 96.5% | 95.0% | 99.5% |
| Shell-ordered (vol_14 to vol_40) | Sharpness (normalised variance), no training | 27 | 68.0% | 72.6% | 71.2% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), 5 folds | 27 | 90.6% | 90.3% | 97.7% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), day held out | 27 | 89.4% | 89.8% | 97.0% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), trained on the other protocol | 27 | 82.8% | 84.0% | 74.3% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker, difference-only, 5 folds | 27 | 90.1% | 90.5% | 96.8% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker, difference-only, day held out | 27 | 89.4% | 90.2% | 95.5% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker, difference-only, trained on the other protocol | 27 | 83.5% | 85.5% | 77.5% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), ORDER-BLIND training, 5 folds | 27 | 90.3% | 90.9% | 90.1% |
| Shell-ordered (vol_14 to vol_40) | Feature ranker (sees the anchor image), ORDER-BLIND training, day held out | 27 | 88.7% | 89.0% | 89.7% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, 5 folds | 27 | 90.8% | 88.6% | 98.3% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, day held out | 27 | 89.3% | 87.5% | 97.0% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, trained on the other protocol | 27 | 84.2% | 84.1% | 91.8% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, ORDER-BLIND training, day held out | 4 | 79.4% | 80.1% | 98.9% |
| Shell-ordered (vol_14 to vol_40) | Pixel network, ORDER-BLIND training, 5 folds | 4 | 85.7% | 80.8% | 96.9% |

**How to read it.** Within one shell the recording order says nothing about distance, and a rule "recorded earlier = closer" would score 100% in the first accuracy column and 0% in the second. Rows whose two same-shell columns are equal do not use recording order there. The last column is the part that cannot be tested in the shell-ordered volumes: for pairs in different shells the closer frame was always recorded earlier, so a model trained on such volumes can gain there either by reading focus better or by recognising what drifts with time. Compare each ranker trained on shell-ordered data with the same ranker trained on the other protocol (raster-ordered volumes only), which cannot know the order: a large gap in the last column, and a small one in the same-shell columns, is what partial use of recording order would look like. It is also what a real effect of drift on the images, learned and corrected by the model, would look like; the data cannot tell the two apart. Sharpness is not learned, but drift changes it, which is why it is low in the shell-ordered volumes. This test covers the comparisons only; the jump model has no pairwise equivalent.

### Order-blind ranker: trained without the acquisition-order shortcut (J20)

**Why.** The acquisition-order control (J19) could not rule out that rankers trained on shell-ordered volumes use recording order for pairs in different shells. This job removes the possibility at training time: in the shell-ordered training volumes only pairs inside one acquisition shell are used, where order carries no distance information. If an order-blind ranker still ranks cross-shell pairs well in held-out shell-ordered volumes, the ranker's skill there is real. If it drops to the level of sharpness, the earlier cross-shell accuracy came from recording order (or from drift that goes with it).

**Pair accuracy near the optimum** (adjacent pairs, first frame within 2 steps):

| Test volumes | Comparison | Training split | Same shell: correct when the closer frame was recorded earlier | Same shell: correct when recorded later | Different shells: correct |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to vol_13) | Sharpness, no training | - | 77.5% | 76.0% | 93.9% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image) | 5 folds | 94.8% | 94.9% | 99.2% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image) | days held out | 92.2% | 92.7% | 98.2% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image), order-blind training | 5 folds | 94.8% | 95.5% | 99.1% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image), order-blind training | days held out | 93.8% | 93.0% | 97.5% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker | 5 folds | 94.2% | 94.7% | 98.7% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker | days held out | 91.7% | 91.6% | 97.2% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker, order-blind training | 5 folds | 94.7% | 95.1% | 99.0% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker, order-blind training | days held out | 93.0% | 92.9% | 97.6% |
| Shell-ordered (vol_14 to vol_40) | Sharpness, no training | - | 68.0% | 72.6% | 71.2% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image) | 5 folds | 90.6% | 90.3% | 97.7% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image) | days held out | 89.4% | 89.8% | 97.0% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image), order-blind training | 5 folds | 90.3% | 90.9% | 90.1% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image), order-blind training | days held out | 88.7% | 89.0% | 89.7% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker | 5 folds | 90.1% | 90.5% | 96.8% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker | days held out | 89.4% | 90.2% | 95.5% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker, order-blind training | 5 folds | 90.0% | 90.5% | 86.5% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker, order-blind training | days held out | 88.6% | 89.8% | 87.1% |

**End to end** (difference-only jump, six-neighbour ring; exact success / mean images). The jump model is unchanged here and has no order-blind version.

| Finish rule | All 40 (5 folds) | Raster-ordered 13 (5 folds) | Shell-ordered 27 (5 folds) | All 40 (days held out) | Raster-ordered 13 (days held out) | Shell-ordered 27 (days held out) |
|---|---|---|---|---|---|---|
| Sharpness only | 83.6% / 18.45 | 98.6% / 16.13 | 80.4% / 18.95 | 81.0% / 19.53 | 94.1% / 18.64 | 78.3% / 19.71 |
| Sharper AND ranker (sees the anchor image) above 0.2 | 84.4% / 17.47 | 95.1% / 15.98 | 82.2% / 17.79 | 80.6% / 18.46 | 93.2% / 18.30 | 77.8% / 18.49 |
| Sharper AND ranker (sees the anchor image), order-blind training above 0.2 | 83.2% / 17.89 | 96.3% / 16.03 | 80.4% / 18.29 | 81.1% / 18.61 | 93.8% / 18.32 | 78.4% / 18.68 |
| Sharper AND difference-only ranker above 0.2 | 84.3% / 17.53 | 93.2% / 15.94 | 82.4% / 17.86 | 83.0% / 18.46 | 93.5% / 18.31 | 80.8% / 18.49 |
| Sharper AND difference-only ranker, order-blind training above 0.2 | 85.2% / 17.85 | 98.3% / 16.07 | 82.4% / 18.23 | 83.0% / 18.74 | 94.2% / 18.31 | 80.6% / 18.83 |
| Ranker (sees the anchor image), order-blind training alone above 0.5 | 79.8% / 17.49 | 92.3% / 16.17 | 77.2% / 17.78 | 80.7% / 18.39 | 92.2% / 18.41 | 78.3% / 18.38 |
| Difference-only ranker, order-blind training alone above 0.5 | 82.1% / 17.69 | 91.8% / 16.30 | 80.0% / 17.99 | 78.7% / 18.75 | 92.2% / 18.40 | 75.8% / 18.82 |

**Hard shell-ordered volumes, exact success (5 folds):** vol_14: ranker 19%, order-blind ranker 20%, sharpness only 18%; vol_16: ranker 29%, order-blind ranker 0%, sharpness only 0%; vol_17: ranker 0%, order-blind ranker 0%, sharpness only 0%; vol_21: ranker 62%, order-blind ranker 53%, sharpness only 47%; vol_22: ranker 82%, order-blind ranker 86%, sharpness only 81%; vol_24: ranker 89%, order-blind ranker 77%, sharpness only 77%; vol_36: ranker 83%, order-blind ranker 100%, sharpness only 100%; vol_38: ranker 33%, order-blind ranker 33%, sharpness only 95%.

### The three failing volumes (J23)

vol_14, vol_16 and vol_17 are 10 of the 12 missing points. This section only describes them (vol_21 and the healthy vol_15 are shown for comparison). Positions are (focus, stigmator x, stigmator y) in lattice steps from the labelled optimum.

**Where the clean scores peak:**

| Volume | Score | Position of the highest score in the recorded lattice | Rank of the labelled optimum, all recorded frames | Rank among the 27 frames within one step | Neighbours (of six) that score higher than the optimum |
|---|---|---|---|---|---|
| vol_14 | Sharpness (normalised variance) | (+2, +0, +0) | 2 of 1331 | 1 of 27 | 0 of 6 |
| vol_14 | Spectrum cut-off frequency | (+2, +0, +0) | 2 of 1331 | 1 of 27 | 0 of 6 |
| vol_16 | Sharpness (normalised variance) | (+1, +4, -2) | 184 of 729 | 4 of 27 | 2 of 6 |
| vol_16 | Spectrum cut-off frequency | (+0, -1, -1) | 5 of 729 | 4 of 27 | 1 of 6 |
| vol_17 | Sharpness (normalised variance) | (+0, -3, -1) | 466 of 729 | 7 of 27 | 3 of 6 |
| vol_17 | Spectrum cut-off frequency | (+0, -1, +0) | 15 of 729 | 6 of 27 | 2 of 6 |
| vol_21 | Sharpness (normalised variance) | (-1, -4, +1) | 121 of 729 | 1 of 27 | 0 of 6 |
| vol_21 | Spectrum cut-off frequency | (-2, -3, +1) | 3 of 729 | 1 of 27 | 0 of 6 |
| vol_15 | Sharpness (normalised variance) | (+0, +0, +0) | 1 of 1331 | 1 of 27 | 0 of 6 |
| vol_15 | Spectrum cut-off frequency | (+0, +0, +0) | 1 of 1331 | 1 of 27 | 0 of 6 |

**The order-blind ranker at the optimum:**

| Volume | Neighbours the ranker would move to from the optimum (should be 0) | Neighbours from which it would move back to the optimum (should be 6) |
|---|---|---|
| vol_14 | 0 of 6 | 6 of 6 |
| vol_16 | 0 of 6 | 6 of 6 |
| vol_17 | 2 of 6 | 4 of 6 |
| vol_21 | 0 of 6 | 6 of 6 |
| vol_15 | 0 of 6 | 6 of 6 |

**Where the recommended controller ends up** (difference-only jump, sharper AND order-blind ranker, stencil second opinion; 5 folds):

| Volume | Episodes | Exact success | Most common final positions (share of episodes) | Jump lands exactly | Jump lands within 1 step | Episodes that imaged the optimum at some point |
|---|---|---|---|---|---|---|
| vol_14 | 1331 | 19.5% | (+2, +0, +0) 58%; (+0, +0, +0) 19%; (+8, +0, -2) 11%; (+5, -2, -2) 5% | 1.4% | 17.0% | 19.8% |
| vol_16 | 729 | 0.0% | (+0, -1, -1) 57%; (+1, +4, -2) 13%; (+0, -2, +3) 10%; (+1, -3, -1) 9% | 10.4% | 70.4% | 57.5% |
| vol_17 | 729 | 0.0% | (+0, -3, -1) 52%; (+0, -2, -4) 17%; (+0, -4, +0) 13%; (+0, +4, +1) 8% | 18.7% | 82.0% | 53.1% |
| vol_21 | 729 | 66.8% | (+0, +0, +0) 67%; (-1, -4, +1) 33%; (+0, -4, +1) 0% | 12.2% | 61.2% | 67.2% |
| vol_15 | 1331 | 98.9% | (+0, +0, +0) 99%; (+0, -1, +5) 1%; (+1, -4, +1) 0% | 3.6% | 52.7% | 98.9% |

**How to read it.** If nearly all episodes of a volume end on the same position next to the optimum, the controller is consistent and the images simply look best there: either the label is one step off the best-looking frame, or drift has changed the frames since the optimum was recorded (it was the first frame). Neither can be fixed by a better search. If the final positions are scattered, the problem is the jump or the comparison, and better models could help.

**Sharpness along the focus axis through the optimum** (stigmators at the optimum; value minus the value at the optimum, so the optimum is 0.000 and a positive number means that frame scores higher):

| Volume | focus -5 | focus -4 | focus -3 | focus -2 | focus -1 | focus +0 | focus +1 | focus +2 | focus +3 | focus +4 | focus +5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vol_14 | -2.059 | -1.703 | -1.486 | -1.060 | -0.640 | +0.000 | -0.094 | +0.119 | -0.148 | -1.234 | -1.146 |
| vol_16 |  | -0.228 | -0.194 | -0.414 | -0.261 | +0.000 | -0.132 | -0.138 | -0.233 | -0.041 |  |
| vol_17 |  | -0.062 | +0.011 | -0.161 | -0.002 | +0.000 | -0.126 | -0.069 | -0.130 | +0.001 |  |
| vol_21 |  | -0.322 | -0.367 | -0.510 | -0.302 | +0.000 | -0.234 | -0.364 | -0.505 | +0.096 |  |
| vol_15 | -0.828 | -0.920 | -0.773 | -0.654 | -0.320 | +0.000 | -0.269 | -0.624 | -0.845 | -0.475 | -0.606 |

**Where the difference-only jump lands on the focus axis** (landing focus minus the optimum, share of episodes; 5 folds):

| Volume | -3 | -2 | -1 | +0 | +1 | +2 | +3 | beyond ±3 | mean error (steps) |
|---|---|---|---|---|---|---|---|---|---|
| vol_14 | 4% | 18% | 15% | 7% | 10% | 14% | 4% | 26% | +1.08 |
| vol_16 | 0% | 2% | 12% | 55% | 29% | 2% | 0% | 0% | +0.16 |
| vol_17 | 0% | 1% | 24% | 62% | 14% | 0% | 0% | 0% | -0.11 |
| vol_21 | 2% | 11% | 25% | 48% | 12% | 2% | 0% | 0% | -0.36 |
| vol_15 | 1% | 8% | 29% | 27% | 27% | 8% | 0% | 0% | -0.05 |

A jump that lands on a second peak of the sharpness profile, rather than scattered around the optimum, is following what the images look like.

## 2. What each frame tells us (initial exploration)

### Probe patterns: fewer probes, one-sided probes, bigger steps, combined moves (J02)

Each pattern below is the set of probe images taken around the start before the jump. "Images to landing" counts the start, the probes and the landing image. All models are clean and trained per fold; the finish is the unchanged clean six-neighbour ring, so differences come from the probe stage only.

**Where the jump lands.** Step-3 probes can fall outside the allowed area from an edge start, which ends the episode; "probes legal" is the share of starts where that does not happen, and the accuracy columns are for those starts only.

| Probe pattern | Images to landing | Probes legal | Lands exactly | Within 1 step | Within 2 steps | Focus exact | Stig x exact | Stig y exact |
|---|---|---|---|---|---|---|---|---|
| +2 focus only | 3 | 100.0% | 5.9% | 52.8% | 81.4% | 49% | 31% | 31% |
| ±2 focus only | 4 | 100.0% | 8.4% | 61.5% | 87.0% | 61% | 34% | 33% |
| +2 focus, two diagonal stigmator probes | 5 | 100.0% | 14.9% | 71.8% | 90.8% | 56% | 45% | 44% |
| +2 on each of the three knobs | 5 | 100.0% | 15.8% | 72.5% | 90.9% | 56% | 47% | 46% |
| four probes moving all three knobs at once (tetrahedron) | 6 | 100.0% | 18.9% | 75.5% | 93.0% | 58% | 50% | 49% |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 6 | 100.0% | 17.9% | 75.9% | 92.5% | 64% | 48% | 45% |
| ±2 on both stigmators, no focus probe | 6 | 100.0% | 19.6% | 77.1% | 93.4% | 45% | 59% | 60% |
| ±2 focus, +2 on each stigmator (one-sided) | 6 | 100.0% | 18.7% | 77.1% | 93.0% | 64% | 49% | 48% |
| ±2 focus, −2 on each stigmator (one-sided) | 6 | 100.0% | 19.3% | 77.0% | 93.1% | 64% | 49% | 49% |
| +2 focus, ±2 both stigmators | 7 | 100.0% | 25.4% | 83.5% | 95.7% | 58% | 60% | 60% |
| ±2 focus, ±2 stig x, +2 stig y | 7 | 100.0% | 23.2% | 81.5% | 95.1% | 64% | 60% | 49% |
| ±2 on focus, stig x, stig y (current) | 8 | 100.0% | 29.2% | 86.2% | 96.9% | 65% | 61% | 60% |
| ±2 focus, four diagonal stigmator probes | 8 | 100.0% | 26.5% | 85.7% | 96.6% | 65% | 57% | 57% |
| ±1 on all three knobs | 8 | 100.0% | 15.0% | 71.6% | 91.3% | 55% | 47% | 47% |
| ±2 focus, ±1 both stigmators | 8 | 100.0% | 18.3% | 76.0% | 93.0% | 64% | 49% | 48% |
| ±2 focus, ±3 both stigmators | 8 | 59.5% | 37.9% | 91.7% | 97.9% | 67% | 68% | 69% |
| ±3 focus, ±2 both stigmators | 8 | 77.1% | 34.4% | 89.4% | 98.0% | 71% | 64% | 63% |
| ±3 on all three knobs | 8 | 46.0% | 45.2% | 94.4% | 99.2% | 73% | 72% | 71% |
| current cross plus two diagonal stigmator probes | 10 | 100.0% | 30.2% | 86.5% | 97.0% | 66% | 61% | 61% |

**End to end with the same finish** (all starts; an illegal probe counts as a failure). The last column is the paired difference in exact success against the current cross, resampling volumes.

| Probe pattern | Images to landing | Exact success (50) | Weak 8 | Other 32 | Mean images | Left area | Exact success (25 budget) | Change vs current cross, points (95% interval) |
|---|---|---|---|---|---|---|---|---|
| +2 focus only | 3 | 66.5% | 16.4% | 83.5% | 16.24 | 0.5% | 65.4% | -13.3 (-18.3 to -8.7) |
| ±2 focus only | 4 | 69.7% | 19.7% | 86.7% | 16.21 | 0.2% | 69.1% | -10.0 (-14.2 to -6.2) |
| +2 focus, two diagonal stigmator probes | 5 | 72.7% | 24.9% | 88.9% | 16.41 | 0.4% | 71.8% | -7.0 (-9.8 to -4.4) |
| +2 on each of the three knobs | 5 | 73.0% | 24.9% | 89.4% | 16.27 | 0.1% | 72.4% | -6.7 (-9.6 to -4.2) |
| four probes moving all three knobs at once (tetrahedron) | 6 | 73.9% | 25.8% | 90.3% | 16.94 | 0.1% | 73.3% | -5.8 (-8.8 to -3.4) |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 6 | 74.4% | 25.8% | 90.9% | 16.90 | 0.0% | 73.6% | -5.4 (-8.0 to -3.1) |
| ±2 on both stigmators, no focus probe | 6 | 76.1% | 31.8% | 91.2% | 17.00 | 0.7% | 75.2% | -3.6 (-5.6 to -1.7) |
| ±2 focus, +2 on each stigmator (one-sided) | 6 | 75.4% | 28.7% | 91.2% | 16.87 | 0.0% | 74.7% | -4.4 (-6.5 to -2.5) |
| ±2 focus, −2 on each stigmator (one-sided) | 6 | 76.0% | 29.2% | 92.0% | 16.77 | 0.0% | 75.4% | -3.7 (-5.4 to -2.0) |
| +2 focus, ±2 both stigmators | 7 | 78.2% | 35.0% | 92.9% | 17.26 | 0.4% | 77.5% | -1.6 (-2.6 to -0.7) |
| ±2 focus, ±2 stig x, +2 stig y | 7 | 77.6% | 33.2% | 92.7% | 17.46 | 0.0% | 77.0% | -2.1 (-3.5 to -1.0) |
| ±2 on focus, stig x, stig y (current) | 8 | 79.7% | 37.7% | 94.0% | 17.96 | 0.0% | 79.0% | reference |
| ±2 focus, four diagonal stigmator probes | 8 | 78.5% | 34.1% | 93.6% | 18.04 | 0.0% | 77.8% | -1.2 (-2.2 to -0.4) |
| ±1 on all three knobs | 8 | 74.0% | 26.9% | 90.0% | 19.37 | 0.1% | 72.4% | -5.8 (-8.2 to -3.6) |
| ±2 focus, ±1 both stigmators | 8 | 75.2% | 27.9% | 91.2% | 18.87 | 0.0% | 74.0% | -4.6 (-6.6 to -2.8) |
| ±2 focus, ±3 both stigmators | 8 | 48.8% | 26.2% | 56.5% | 12.56 | 40.5% | 48.5% | -30.9 (-35.6 to -26.3) |
| ±3 focus, ±2 both stigmators | 8 | 62.7% | 31.8% | 73.2% | 14.18 | 22.9% | 62.5% | -17.0 (-19.8 to -14.2) |
| ±3 on all three knobs | 8 | 38.6% | 23.9% | 43.7% | 10.14 | 54.0% | 38.5% | -41.1 (-47.3 to -34.7) |
| current cross plus two diagonal stigmator probes | 10 | 79.6% | 37.5% | 94.0% | 19.84 | 0.0% | 78.7% | -0.1 (-0.5 to +0.3) |

A pattern that saves probe images but lands worse makes the finish longer; "Mean images" is the net effect.

**By how distorted the start image looks** (ellipticity of the start image's spectrum, quartiles; quartile 1 = least elongated). Each cell: exact success / mean images.

| Start ellipticity | ±2 on focus, stig x, stig y (current) | +2 focus only | ±2 focus, +2 on each stigmator (one-sided) | +2 focus, ±2 both stigmators | ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | four probes moving all three knobs at once (tetrahedron) | ±2 focus only | ±2 focus, ±3 both stigmators | ±3 on all three knobs |
|---|---|---|---|---|---|---|---|---|---|
| Quartile 1 | 78.6% / 18.1 | 66.2% / 16.6 | 73.6% / 17.3 | 77.5% / 17.6 | 73.1% / 17.4 | 73.6% / 17.4 | 68.1% / 16.5 | 50.7% / 12.7 | 36.8% / 9.7 |
| Quartile 2 | 78.0% / 17.8 | 65.9% / 16.2 | 72.9% / 16.7 | 77.5% / 17.1 | 72.2% / 16.9 | 72.7% / 16.9 | 68.0% / 16.1 | 51.1% / 12.7 | 39.9% / 10.1 |
| Quartile 3 | 77.5% / 18.0 | 63.4% / 15.9 | 72.8% / 16.7 | 74.9% / 17.2 | 72.0% / 16.7 | 71.4% / 16.7 | 67.7% / 15.9 | 48.9% / 13.1 | 40.3% / 10.8 |
| Quartile 4 | 84.9% / 17.9 | 70.3% / 16.2 | 82.0% / 16.7 | 82.7% / 17.1 | 80.2% / 16.7 | 77.8% / 16.7 | 75.1% / 16.4 | 44.6% / 11.8 | 37.6% / 10.0 |

**By true distance of the start from the optimum** (largest offset on any axis; not known to the controller, shown to see where each pattern breaks). Each cell: exact success / mean images.

| Start distance | ±2 on focus, stig x, stig y (current) | +2 focus only | ±2 focus, +2 on each stigmator (one-sided) | +2 focus, ±2 both stigmators | ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | four probes moving all three knobs at once (tetrahedron) | ±2 focus only | ±2 focus, ±3 both stigmators | ±3 on all three knobs |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 83.8% / 16.0 | 78.4% / 14.1 | 79.9% / 14.8 | 85.8% / 15.2 | 80.3% / 14.6 | 81.0% / 14.7 | 78.0% / 13.8 | 84.1% / 16.0 | 85.4% / 16.0 |
| 2 | 82.6% / 16.6 | 74.5% / 14.5 | 80.0% / 15.6 | 81.7% / 16.0 | 79.2% / 15.5 | 78.2% / 15.5 | 76.1% / 14.6 | 86.5% / 16.5 | 89.6% / 16.3 |
| 3 | 84.7% / 17.0 | 73.2% / 15.2 | 81.1% / 15.8 | 83.0% / 16.3 | 80.1% / 16.1 | 79.3% / 16.1 | 76.5% / 15.2 | 62.2% / 14.1 | 56.4% / 12.7 |
| 4 | 76.9% / 18.3 | 60.5% / 16.9 | 71.0% / 17.2 | 74.8% / 17.6 | 69.9% / 17.2 | 69.7% / 17.3 | 64.4% / 16.9 | 23.7% / 9.6 | 4.2% / 5.8 |
| 5 | 55.4% / 28.1 | 31.9% / 25.6 | 52.2% / 28.0 | 53.4% / 27.2 | 50.2% / 27.0 | 50.9% / 27.1 | 38.7% / 25.7 | 14.7% / 11.6 | 0.0% / 4.2 |

**Choosing the pattern from the start image.** Policy: if the start image's ellipticity is above (or below) a cut, use pattern A, otherwise the current cross. Cuts are quartile boundaries of start ellipticity. This is exploratory: several policies were tried on the evaluation data.

| Pattern A | Used when the start image is in the | Exact success | Mean images | Success change (points) | Images change |
|---|---|---|---|---|---|
| ±2 focus, +2 on each stigmator (one-sided) | most elongated quarter | 79.0% | 17.66 | -0.7 | -0.30 |
| ±2 focus, +2 on each stigmator (one-sided) | most elongated half | 77.8% | 17.35 | -1.9 | -0.60 |
| ±2 focus, +2 on each stigmator (one-sided) | least elongated quarter | 78.5% | 17.75 | -1.2 | -0.21 |
| ±2 focus, +2 on each stigmator (one-sided) | least elongated half | 77.2% | 17.48 | -2.5 | -0.48 |
| +2 focus, ±2 both stigmators | most elongated quarter | 79.2% | 17.76 | -0.5 | -0.20 |
| +2 focus, ±2 both stigmators | most elongated half | 78.5% | 17.56 | -1.2 | -0.40 |
| +2 focus, ±2 both stigmators | least elongated quarter | 79.5% | 17.82 | -0.3 | -0.14 |
| +2 focus, ±2 both stigmators | least elongated half | 79.4% | 17.65 | -0.4 | -0.30 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | most elongated quarter | 78.6% | 17.64 | -1.2 | -0.32 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | most elongated half | 77.2% | 17.31 | -2.6 | -0.64 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | least elongated quarter | 78.4% | 17.76 | -1.4 | -0.19 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | least elongated half | 76.9% | 17.54 | -2.8 | -0.41 |
| four probes moving all three knobs at once (tetrahedron) | most elongated quarter | 78.0% | 17.64 | -1.8 | -0.31 |
| four probes moving all three knobs at once (tetrahedron) | most elongated half | 76.4% | 17.34 | -3.3 | -0.62 |
| four probes moving all three knobs at once (tetrahedron) | least elongated quarter | 78.5% | 17.77 | -1.2 | -0.18 |
| four probes moving all three knobs at once (tetrahedron) | least elongated half | 77.2% | 17.56 | -2.5 | -0.40 |
| ±2 focus only | most elongated quarter | 77.3% | 17.57 | -2.4 | -0.38 |
| ±2 focus only | most elongated half | 74.8% | 17.04 | -4.9 | -0.91 |
| ±2 focus only | least elongated quarter | 77.1% | 17.55 | -2.6 | -0.41 |
| ±2 focus only | least elongated half | 74.6% | 17.12 | -5.1 | -0.84 |
| ±2 focus, ±3 both stigmators | most elongated quarter | 69.7% | 16.43 | -10.1 | -1.53 |
| ±2 focus, ±3 both stigmators | most elongated half | 62.5% | 15.22 | -17.2 | -2.74 |
| ±2 focus, ±3 both stigmators | least elongated quarter | 72.8% | 16.59 | -7.0 | -1.37 |
| ±2 focus, ±3 both stigmators | least elongated half | 66.0% | 15.30 | -13.7 | -2.66 |
| ±3 on all three knobs | most elongated quarter | 67.9% | 15.98 | -11.8 | -1.98 |
| ±3 on all three knobs | most elongated half | 58.6% | 14.17 | -21.1 | -3.78 |
| ±3 on all three knobs | least elongated quarter | 69.3% | 15.84 | -10.4 | -2.12 |
| ±3 on all three knobs | least elongated half | 59.8% | 13.92 | -20.0 | -4.04 |
| ±3 focus, ±2 both stigmators | most elongated quarter | 74.5% | 17.05 | -5.2 | -0.91 |
| ±3 focus, ±2 both stigmators | most elongated half | 70.8% | 16.17 | -9.0 | -1.79 |
| ±3 focus, ±2 both stigmators | least elongated quarter | 75.6% | 16.94 | -4.1 | -1.02 |
| ±3 focus, ±2 both stigmators | least elongated half | 71.7% | 15.97 | -8.0 | -1.99 |

Upper bound for any pattern-choosing rule: if an oracle picked, per episode, the cheapest pattern that succeeds among those in the first table, success would be 90.7% at 14.01 images.

### Probe patterns without synthetic frames (J03)

**Margin-free view of the probe patterns.** Evaluated only on the 4162 starts (16.4% of all) whose ±2 probes all stay on recorded frames. These are starts close to the optimum (largest offset: 0 steps 1%, 1 steps 25%, 2 steps 64%, 3 steps 10%), so absolute numbers are not comparable with the all-starts tables; compare rows within this table. "Trained margin-free" models never saw a synthetic frame; "trained on all starts" are the models from the main table.

| Probe pattern | Images to landing | Lands exactly (trained margin-free) | Within 1 (margin-free) | Exact success end to end (margin-free) | Mean images (margin-free) | Lands exactly (trained on all starts) | Within 1 (all starts) | Exact success end to end (all starts) | Mean images (all starts) |
|---|---|---|---|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) | 8 | 38.0% | 87.7% | 80.2% | 17.05 | 31.2% | 88.2% | 77.4% | 17.18 |
| ±2 focus only | 4 | 15.7% | 74.7% | 71.3% | 14.71 | 13.5% | 72.3% | 69.8% | 14.94 |
| ±2 on both stigmators, no focus probe | 6 | 28.3% | 85.6% | 78.6% | 15.65 | 24.1% | 86.5% | 77.5% | 15.78 |
| ±2 focus, +2 on each stigmator (one-sided) | 6 | 26.7% | 84.3% | 76.2% | 15.95 | 20.8% | 81.9% | 74.0% | 16.18 |
| +2 focus, ±2 both stigmators | 7 | 31.3% | 86.3% | 77.6% | 16.04 | 28.9% | 88.6% | 77.6% | 16.25 |
| +2 on each of the three knobs | 5 | 20.4% | 80.1% | 74.3% | 15.26 | 17.5% | 79.7% | 73.7% | 15.42 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 6 | 29.0% | 85.2% | 77.4% | 15.83 | 21.5% | 81.8% | 73.0% | 16.20 |
| four probes moving all three knobs at once (tetrahedron) | 6 | 28.7% | 85.3% | 76.6% | 15.73 | 21.4% | 80.5% | 73.3% | 16.31 |
| ±1 on all three knobs | 8 | 24.5% | 87.9% | 77.0% | 17.09 | 18.2% | 84.2% | 74.1% | 17.69 |
| ±2 focus, ±1 both stigmators | 8 | 27.3% | 86.7% | 77.1% | 17.22 | 21.7% | 84.8% | 74.4% | 17.64 |

If the ranking of patterns here matches the all-starts ranking, the conclusions about probe patterns do not depend on reading the lattice edge.

### Focus first, then stigmators; and not jumping at all

**What was asked.** (A) The reference controller photographs a cross of six probes around the start (two steps along focus and along each stigmator), then a model predicts the whole offset and the stage jumps: the jump is image 8. Here the probing is done in two rounds instead. First the start and two focus probes (3 images) feed a focus model. The controller moves to the corrected focus plane (image 4), takes four stigmator probes there (images 5 to 8), and a second "plane" model predicts the remaining offset on all three axes; the jump is image 9 (image 8 when the corrected plane is one already photographed). Two plane models were tried: one that sees only the five images taken in the corrected plane, and one that also sees the three earlier focus frames, as differences to the new centre, together with how far along focus each of them is from the new centre. The second one is trained on centres produced by a focus model that never saw the training volume in question (an inner 4-way split by volume), so it learns from realistic focus errors. (B) Controllers that never jump: they only walk to sharper neighbours.

After the jump, every jumping controller uses the same clean reference finisher: it photographs neighbours one step away, moves to one that has a higher sharpness score (the logarithm of the normalised image variance) unless a learned image-pair check says the step went away from the optimum, and stops when no neighbour is accepted. No model here sees brightness-level features, magnification or step size, the volume, the absolute position, or the size of the recorded lattice.

**The no-jump controllers.** "Hill climb with step 1" photographs the six neighbours of the best position one at a time, moves as soon as one has a higher sharpness score (trying the last successful direction first), and stops when all six are rejected. "Step 2, then step 1" does the same with two-step moves until none improves, then with one-step moves. "Reference neighbour finisher run from the start" is the reference's own finisher (sharpness plus the learned pair check) with no probes and no jump. "Step-2 hill climb, then reference neighbour finisher" combines the two. A move that leaves the imaging area ends the episode as a failure; no controller looks for the edge.

**Short answer.**

- (the five official folds) At 50 images: the clean reference reaches 79.7% in 18.0 images. The better focus-first variant (Focus first, plane model with the three focus frames, jump, neighbour finish) reaches 80.8% in 18.0 images, a difference of +1.0 points (-0.8 to +3.2). The best controller without a jump (No jump: reference neighbour finisher run from the start) reaches 47.0% in 24.2 images, a difference of -32.7 points (-43.2 to -22.9).
- (the five official folds) At 25 images: the clean reference reaches 79.0% in 17.2 images. The better focus-first variant (Focus first, plane model with the three focus frames, jump, neighbour finish) reaches 80.1% in 17.3 images, a difference of +1.1 points (-0.8 to +3.2). The best controller without a jump (No jump: hill climb with step 1) reaches 38.1% in 18.7 images, a difference of -40.9 points (-50.7 to -30.9).
- (leave one acquisition day out (7 days)) At 50 images: the clean reference reaches 74.3% in 19.1 images. The better focus-first variant (Focus first, plane model with the three focus frames, jump, neighbour finish) reaches 76.2% in 19.1 images, a difference of +1.9 points (-0.0 to +3.9). The best controller without a jump (No jump: hill climb with step 2, then step 1) reaches 45.1% in 20.1 images, a difference of -29.2 points (-40.7 to -18.4).
- Focus first versus the cross (budget 50, the five official folds): without history it is not distinguishable from the reference, with history it is not distinguishable from the reference, judged by the 95% interval of the paired difference.
- Jump versus no jump (budget 50): the best no-jump controller is worse than the reference (-32.7 points (-43.2 to -22.9) in exact success, +6.24 (+4.09 to +8.36) images). The equal-budget table below gives the same comparison at every image count.

#### Results with the five official folds

This table shows where the jump lands, before any finishing, for the three probing schemes on the same 25346 episodes (models scored on volumes they never trained on; scheme: the five official folds). "Lands exactly" means the jump lands on the optimum on all three axes. Distances are the largest error on any axis, in lattice steps. A focus-first episode whose corrected focus plane falls outside the imaging area counts as a miss.

| Probing scheme | Lands exactly | Lands within 1 step | Lands within 2 steps | Focus axis exact | Stigmator x exact | Stigmator y exact | Lands exactly, weak 8 volumes | Lands exactly, other 32 |
|---|---|---|---|---|---|---|---|---|
| Clean 8-image cross (jump is image 8) | 29.2% | 86.2% | 96.9% | 65.3% | 60.9% | 60.4% | 17.4% | 33.3% |
| Focus first, plane model without history (jump is image 9) | 26.3% | 85.4% | 96.6% | 55.7% | 64.1% | 62.9% | 15.7% | 29.9% |
| Focus first, plane model with the three focus frames (jump is image 9) | 36.1% | 87.3% | 96.6% | 66.8% | 68.1% | 66.1% | 19.0% | 41.9% |

After only the start and the two focus probes (3 images), the focus model puts the new centre on the correct focus plane in 61.4% of episodes and within one step in 91.9%. The corrected plane falls outside the imaging area in 0.00% of episodes; those episodes fail.

This table splits the focus-first episodes by how far the corrected centre still is from the true focus plane, and shows how often both stigmators are then predicted exactly. The last column is the 8-image cross on the same episodes, for comparison.

| Focus error of the new centre | Share of episodes | Both stigmators exact, without history | Whole landing exact, without history | Both stigmators exact, with history | Whole landing exact, with history | Both stigmators exact, 8-image cross on the same episodes |
|---|---|---|---|---|---|---|
| 0 (correct focus plane) | 61.4% | 46.1% | 31.1% | 54.6% | 46.5% | 43.8% |
| 1 step | 30.4% | 41.1% | 22.6% | 45.4% | 24.7% | 37.6% |
| 2 or more steps | 8.1% | 20.2% | 3.7% | 16.1% | 0.3% | 15.6% |

If probing the stigmators in focus helps, the first row should beat the cross in the last column, and the rows below should be worse.

This table shows the landing by how far the start is from the optimum (largest offset on any axis, in steps).

| Start distance | Episodes | Exact: 8-image cross | Exact: focus first, no history | Exact: focus first, with history | Within 1: 8-image cross | Within 1: focus first, no history | Within 1: focus first, with history |
|---|---|---|---|---|---|---|---|
| 0 | 40 | 35.0% | 27.5% | 42.5% | 92.5% | 92.5% | 97.5% |
| 1 | 1040 | 42.8% | 31.6% | 46.2% | 98.7% | 95.9% | 98.1% |
| 2 | 3920 | 30.1% | 23.3% | 37.6% | 93.4% | 88.7% | 93.4% |
| 3 | 8720 | 37.7% | 29.9% | 41.1% | 92.5% | 90.8% | 92.3% |
| 4 | 10422 | 23.8% | 26.7% | 34.4% | 85.6% | 85.0% | 88.2% |
| 5 | 1204 | 0.0% | 1.6% | 0.7% | 12.1% | 28.3% | 12.7% |

Far starts are where a cross taken out of focus has the least stigmator information, so this is where focus-first should gain if it gains at all.

This table shows complete episodes with a budget of 50 images (25346 episodes, 40 volumes, the five official folds). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area | Ran out of images | Exact success minus reference | Mean images minus reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 79.7% | 83.2% | 37.7% | 94.0% | 17.96 | 89.6% | 0.00% | 0.0% | reference | reference |
| Focus first, plane model without history, jump, neighbour finish | 79.2% | 82.4% | 35.7% | 93.9% | 18.52 | 88.4% | 0.17% | 0.0% | -0.6 points (-2.2 to +1.1) | +0.56 (+0.03 to +1.06) |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 80.8% | 83.9% | 39.2% | 94.9% | 18.01 | 89.4% | 0.01% | 0.0% | +1.0 points (-0.8 to +3.2) | +0.05 (-0.22 to +0.34) |
| No jump: hill climb with step 1 | 42.7% | 50.9% | 7.8% | 54.6% | 19.78 | 45.1% | 0.84% | 0.0% | -37.0 points (-48.1 to -26.0) | +1.82 (-0.13 to +3.67) |
| No jump: hill climb with step 2, then step 1 | 45.1% | 53.2% | 8.1% | 57.7% | 20.12 | 47.6% | 20.80% | 0.0% | -34.6 points (-46.0 to -23.7) | +2.17 (-0.20 to +4.55) |
| No jump: reference neighbour finisher run from the start | 47.0% | 55.4% | 5.5% | 61.2% | 24.20 | 53.4% | 0.00% | 0.0% | -32.7 points (-43.2 to -22.9) | +6.24 (+4.09 to +8.36) |
| No jump: step-2 hill climb, then reference neighbour finisher | 42.9% | 50.6% | 3.8% | 56.2% | 20.36 | 48.0% | 20.80% | 0.0% | -36.8 points (-48.0 to -26.6) | +2.40 (-0.01 to +4.85) |

A row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.

This table shows complete episodes with a budget of 25 images (25346 episodes, 40 volumes, the five official folds). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area | Ran out of images | Exact success minus reference | Mean images minus reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 79.0% | 82.8% | 37.2% | 93.3% | 17.24 | 89.5% | 0.00% | 0.0% | reference | reference |
| Focus first, plane model without history, jump, neighbour finish | 78.8% | 82.0% | 35.3% | 93.5% | 17.81 | 88.4% | 0.17% | 0.0% | -0.3 points (-2.1 to +1.6) | +0.57 (+0.28 to +0.88) |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 80.1% | 83.6% | 38.7% | 94.2% | 17.34 | 89.3% | 0.01% | 0.0% | +1.1 points (-0.8 to +3.2) | +0.10 (-0.11 to +0.33) |
| No jump: hill climb with step 1 | 38.1% | 46.2% | 7.5% | 48.5% | 18.71 | 43.8% | 0.61% | 0.0% | -40.9 points (-50.7 to -30.9) | +1.47 (+0.29 to +2.61) |
| No jump: hill climb with step 2, then step 1 | 37.9% | 44.7% | 7.3% | 48.4% | 18.71 | 47.1% | 20.79% | 0.0% | -41.1 points (-50.9 to -31.6) | +1.47 (-0.33 to +3.27) |
| No jump: reference neighbour finisher run from the start | 29.2% | 36.3% | 4.4% | 37.6% | 20.10 | 43.3% | 0.00% | 0.0% | -49.9 points (-57.4 to -42.0) | +2.87 (+1.70 to +4.05) |
| No jump: step-2 hill climb, then reference neighbour finisher | 34.1% | 40.3% | 3.7% | 44.4% | 18.68 | 47.1% | 20.79% | 0.0% | -45.0 points (-53.9 to -36.1) | +1.45 (-0.41 to +3.26) |

A row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.

This table shows exact success when every controller gets the same hard image budget (true reruns at each budget, not truncated logs).

| Controller | 10 images | 12 images | 15 images | 20 images | 25 images | 30 images | 50 images |
|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 42.6% | 59.9% | 71.7% | 77.1% | 79.0% | 79.5% | 79.7% |
| Focus first, plane model without history, jump, neighbour finish | 30.6% | 51.9% | 67.1% | 76.7% | 78.8% | 79.0% | 79.2% |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 41.0% | 61.1% | 72.3% | 78.5% | 80.1% | 80.5% | 80.8% |
| No jump: hill climb with step 1 | 6.9% | 11.4% | 19.3% | 31.3% | 38.1% | 41.4% | 42.7% |
| No jump: hill climb with step 2, then step 1 | 3.2% | 5.3% | 10.4% | 24.9% | 37.9% | 43.1% | 45.1% |
| No jump: reference neighbour finisher run from the start | 4.2% | 6.5% | 11.1% | 20.1% | 29.2% | 36.5% | 47.0% |
| No jump: step-2 hill climb, then reference neighbour finisher | 3.1% | 4.9% | 9.0% | 21.1% | 34.1% | 40.0% | 42.9% |

Reading down a column compares jumping and not jumping at equal image counts.

#### Results with leave one acquisition day out (7 days)

This table shows where the jump lands, before any finishing, for the three probing schemes on the same 25346 episodes (models scored on volumes they never trained on; scheme: leave one acquisition day out (7 days)). "Lands exactly" means the jump lands on the optimum on all three axes. Distances are the largest error on any axis, in lattice steps. A focus-first episode whose corrected focus plane falls outside the imaging area counts as a miss.

| Probing scheme | Lands exactly | Lands within 1 step | Lands within 2 steps | Focus axis exact | Stigmator x exact | Stigmator y exact | Lands exactly, weak 8 volumes | Lands exactly, other 32 |
|---|---|---|---|---|---|---|---|---|
| Clean 8-image cross (jump is image 8) | 14.2% | 80.1% | 96.4% | 50.4% | 47.5% | 46.5% | 10.2% | 15.6% |
| Focus first, plane model without history (jump is image 9) | 16.3% | 76.9% | 91.8% | 51.5% | 51.3% | 51.4% | 10.8% | 18.1% |
| Focus first, plane model with the three focus frames (jump is image 9) | 20.4% | 79.6% | 95.4% | 59.6% | 53.8% | 50.6% | 13.2% | 22.9% |

After only the start and the two focus probes (3 images), the focus model puts the new centre on the correct focus plane in 46.7% of episodes and within one step in 90.1%. The corrected plane falls outside the imaging area in 0.00% of episodes; those episodes fail.

This table shows complete episodes with a budget of 50 images (25346 episodes, 40 volumes, leave one acquisition day out (7 days)). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area | Ran out of images | Exact success minus reference | Mean images minus reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 74.3% | 78.0% | 26.9% | 90.4% | 19.09 | 87.1% | 0.00% | 0.0% | reference | reference |
| Focus first, plane model without history, jump, neighbour finish | 73.2% | 76.4% | 23.6% | 90.1% | 19.45 | 84.4% | 0.24% | 0.0% | -1.1 points (-3.9 to +1.4) | +0.36 (-0.23 to +0.99) |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 76.2% | 79.6% | 28.9% | 92.3% | 19.11 | 86.5% | 0.02% | 0.0% | +1.9 points (-0.0 to +3.9) | +0.02 (-0.42 to +0.53) |
| No jump: hill climb with step 1 | 42.7% | 50.9% | 7.8% | 54.6% | 19.78 | 45.1% | 0.84% | 0.0% | -31.6 points (-42.6 to -20.6) | +0.69 (-1.07 to +2.27) |
| No jump: hill climb with step 2, then step 1 | 45.1% | 53.2% | 8.1% | 57.7% | 20.12 | 47.6% | 20.80% | 0.0% | -29.2 points (-40.7 to -18.4) | +1.03 (-1.29 to +3.19) |
| No jump: reference neighbour finisher run from the start | 44.9% | 53.3% | 1.8% | 59.6% | 24.16 | 52.2% | 0.00% | 0.0% | -29.4 points (-38.8 to -20.4) | +5.07 (+3.19 to +6.97) |
| No jump: step-2 hill climb, then reference neighbour finisher | 42.2% | 50.1% | 1.7% | 55.9% | 20.33 | 47.9% | 20.80% | 0.0% | -32.1 points (-42.8 to -22.0) | +1.24 (-1.10 to +3.50) |

A row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.

**What this means for the controller.** The better focus-first variant changes exact success by +1.0 points (-0.8 to +3.2) and mean images by +0.05 (-0.22 to +0.34) against the clean reference at a 50-image budget. Adopt it only if that success interval is above zero in both split schemes; otherwise the extra image is not paid back. The best no-jump controller changes exact success by -32.7 points (-43.2 to -22.9) and mean images by +6.24 (+4.09 to +8.36); if that is clearly negative, the learned jump is worth keeping at equal image counts.

**Not tested.** Probe steps other than 2. Re-probing focus after the stigmator correction (a third round). Using the plane model's confidence to skip the finisher. A plane model trained separately for each size of focus error. The no-jump controllers use only the normalised-variance sharpness score and the reference pair check; other clean sharpness scores are covered elsewhere in the survey. The inner split used for the history model groups by volume, not by acquisition day, so under the leave-one-day-out scheme its training centres are slightly more accurate than the ones it meets at test time.

**Side observation (not used by any controller).** Where the no-jump climbs leave the area, the sharpness score rises outward at the edge of the lattice: the synthetic margin frames score higher than the recorded edge frame they were copied from in 9 of 40 volumes for more than a quarter of their margin frames. This is the known brightness-drift weakness of the normalised-variance score, not a property a real microscope would necessarily share.

## 3. The position estimate and its confidence (the jump)

### Second opinion after the jump

**Question.** After the jump the controller has 8 images: the start, six probes two steps away on each axis, and the landing. The current controller forgets the first seven once it has landed. A second model that sees all eight could (a) correct the landing with one extra move (a hop), and (b) recognise that the landing already is the optimum, so the six-image confirmation ring can be skipped.

**Method.** The second-opinion model gets the stage-1 inputs, the landing image's features, the landing-minus-start feature difference, the stage-1 prediction and its rounding residual, and the jump vector. It uses no brightness-level features, no acquisition context, and no absolute position. Three regressors predict the remaining offset per axis; one classifier predicts whether the landing is exactly the optimum. The training landings come from stage-1 models that had not seen the training volume in question (an inner grouped split), so they are as imperfect as real ones.

**Split: the benchmark's 5 folds.** 25346 episodes on 40 volumes. The landing is inside the imaged area, so a second opinion exists, in 100.00% of episodes; the tables on landing accuracy use those episodes. Each second-opinion model trained on about 20276 landings. Honesty check: the stage-1 jump lands exactly in 27.5% of training-volume episodes when predicted by inner models that did not train on that volume, against 29.2% on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.

This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).

| Episodes | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| All episodes | 25346 | 29.2% | 21.6% | 86.2% | 80.6% | 52.4% | 4.2% | 11.9% |
| Weak 8 volumes | 6434 | 17.4% | 9.9% | 69.6% | 66.8% | 59.5% | 2.3% | 9.8% |
| Other 32 volumes | 18912 | 33.3% | 25.6% | 91.9% | 85.2% | 49.9% | 4.9% | 12.6% |

The hop changes exactness by -7.6 points for one extra image in 52.4% of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.

The same, by how far the start was from the optimum (largest offset on any axis, in lattice steps).

| Start distance | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 35.0% | 32.5% | 92.5% | 92.5% | 50.0% | 5.0% | 7.5% |
| 1 | 1040 | 42.8% | 28.1% | 98.7% | 90.9% | 50.4% | 4.1% | 18.8% |
| 2 | 3920 | 30.1% | 22.7% | 93.4% | 85.9% | 53.1% | 5.4% | 12.9% |
| 3 | 8720 | 37.7% | 25.8% | 92.5% | 87.2% | 51.9% | 4.3% | 16.3% |
| 4 | 10422 | 23.8% | 19.5% | 85.6% | 79.6% | 49.4% | 4.2% | 8.5% |
| 5 | 1204 | 0.0% | 0.2% | 12.1% | 13.8% | 80.2% | 0.2% | 0.0% |

This shows whether the hop helps mainly for far starts, where the first jump is least accurate.

Per axis: share of episodes with zero error on that axis before and after the hop, and the mean absolute error of the predicted remaining offset.

| Axis | Exact on this axis before hop | Exact after hop | Mean landing error before (steps) | Mean error of the predicted remaining offset (steps) |
|---|---|---|---|---|
| focus | 65.3% | 56.5% | 0.455 | 0.662 |
| stigmator x | 60.9% | 59.3% | 0.459 | 0.544 |
| stigmator y | 60.4% | 56.3% | 0.461 | 0.578 |

An axis where the predicted remaining offset is no more accurate than the landing error itself gains nothing from the hop.

Skipping the confirmation ring: the share of all episodes that would stop at the landing with 8 images, and how many of those stops are wrong (the landing is not the optimum). First the second-opinion classifier at several probability thresholds, then the simple rule on the stage-1 rounding residual (the largest distance of the three predicted offsets from a whole number). This is a full sweep, so it is exploratory.

| Stop rule | Share of episodes that stop at 8 images | Wrong among those stops | Share stopping, weak 8 volumes | Wrong among stops, weak 8 volumes |
|---|---|---|---|---|
| Classifier, P(landing exact) > 0.5 | 15.2% | 41.28% | 6.4% | 100.00% |
| Classifier, P(landing exact) > 0.7 | 9.8% | 44.53% | 6.4% | 100.00% |
| Classifier, P(landing exact) > 0.8 | 8.8% | 42.02% | 6.4% | 100.00% |
| Classifier, P(landing exact) > 0.9 | 7.5% | 41.68% | 6.2% | 100.00% |
| Classifier, P(landing exact) > 0.95 | 7.2% | 40.36% | 6.1% | 100.00% |
| Classifier, P(landing exact) > 0.98 | 4.3% | 58.24% | 5.5% | 100.00% |
| Classifier, P(landing exact) > 0.99 | 4.0% | 56.29% | 4.9% | 100.00% |
| Simple rule, rounding residual < 0.05 | 0.1% | 54.84% | 0.1% | 100.00% |
| Simple rule, rounding residual < 0.1 | 0.9% | 53.42% | 0.7% | 75.00% |
| Simple rule, rounding residual < 0.15 | 3.0% | 52.44% | 2.6% | 73.37% |
| Simple rule, rounding residual < 0.2 | 6.9% | 56.04% | 6.3% | 75.62% |
| Simple rule, rounding residual < 0.3 | 22.8% | 59.99% | 21.5% | 76.41% |

At equal share of early stops, the rule with fewer wrong stops is better. Every wrong stop is a failed episode, so a rule is only useful where its wrong share is well below the reference controller's failure rate.

End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.

| Controller | Exact success | Weak 8 volumes | Other 32 volumes | Mean images | Episodes finished in 8 images | Change in exact success vs reference, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (jump, then ring) | 79.73% | 37.7% | 94.0% | 17.96 | 0.0% | - | - | - |
| Second opinion: corrective hop, then ring | 74.33% | 27.1% | 90.4% | 19.25 | 0.0% | -5.41 (-9.49 to -2.07) | +1.30 (+0.96 to +1.66) | 2 / 14 |
| Second opinion: stop at landing if P(exact) > 0.90, else hop, then ring | 72.96% | 27.1% | 88.5% | 18.68 | 7.5% | -6.77 (-10.84 to -3.26) | +0.72 (+0.13 to +1.30) | 1 / 18 |
| Second opinion: stop at landing if P(exact) > 0.95, else hop, then ring | 73.11% | 27.1% | 88.7% | 18.71 | 7.2% | -6.62 (-10.64 to -3.09) | +0.75 (+0.17 to +1.31) | 1 / 18 |
| Second opinion: stop at landing if P(exact) > 0.98, else hop, then ring | 73.34% | 27.1% | 89.1% | 18.92 | 4.3% | -6.40 (-10.56 to -2.85) | +0.96 (+0.47 to +1.46) | 1 / 16 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.1 | 79.41% | 37.7% | 93.6% | 17.87 | 0.9% | -0.32 (-0.45 to -0.21) | -0.09 (-0.11 to -0.07) | 0 / 13 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.15 | 78.69% | 37.4% | 92.8% | 17.67 | 3.0% | -1.04 (-1.31 to -0.79) | -0.29 (-0.33 to -0.24) | 1 / 32 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.2 | 77.16% | 36.7% | 90.9% | 17.29 | 6.9% | -2.57 (-3.17 to -2.02) | -0.66 (-0.77 to -0.57) | 2 / 37 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.3 | 70.29% | 34.0% | 82.6% | 15.74 | 22.8% | -9.45 (-11.27 to -7.61) | -2.22 (-2.52 to -1.94) | 2 / 37 |

A row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.

**Leave-session-out.** Not done (switched off with --no-lso).

**Not tested.** A second hop; a hop size other than the rounded prediction; stop thresholds chosen on training volumes; using the second opinion to order or shorten the ring rather than skip it entirely; budgets other than 50 images. In the replay the landing image is not reused after a hop, which can cost at most one image in rare episodes.

### Second opinion after the jump, difference-only inputs (J07b)

**This is the difference-only repeat of the second-opinion experiment.** The first version (above or below this section) gave the second model the start and landing images' own features and made the landing worse. Here the jump model and the second-opinion model see only differences between images (probe minus start, landing minus start) plus the jump's own prediction; nothing describes a single image on its own. The reference row uses the difference-only jump. Everything else is as described for the first version.

**Split: the benchmark's 5 folds.** 25346 episodes on 40 volumes. The landing is inside the imaged area, so a second opinion exists, in 100.00% of episodes; the tables on landing accuracy use those episodes. Each second-opinion model trained on about 20276 landings. Honesty check: the stage-1 jump lands exactly in 29.9% of training-volume episodes when predicted by inner models that did not train on that volume, against 31.3% on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.

This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).

| Episodes | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| All episodes | 25346 | 31.3% | 35.1% | 86.6% | 86.8% | 36.9% | 7.4% | 3.6% |
| Weak 8 volumes | 6434 | 19.8% | 20.0% | 70.5% | 71.3% | 42.6% | 4.2% | 3.9% |
| Other 32 volumes | 18912 | 35.2% | 40.2% | 92.1% | 92.1% | 34.9% | 8.5% | 3.5% |

The hop changes exactness by +3.8 points for one extra image in 36.9% of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.

The same, by how far the start was from the optimum (largest offset on any axis, in lattice steps).

| Start distance | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 35.0% | 50.0% | 95.0% | 100.0% | 55.0% | 20.0% | 5.0% |
| 1 | 1040 | 43.3% | 49.9% | 97.5% | 98.3% | 45.7% | 14.1% | 7.5% |
| 2 | 3920 | 33.4% | 41.0% | 93.1% | 93.1% | 41.3% | 11.7% | 4.0% |
| 3 | 8720 | 37.9% | 41.9% | 91.7% | 92.4% | 33.6% | 8.0% | 3.9% |
| 4 | 10422 | 27.3% | 29.6% | 86.4% | 85.9% | 34.0% | 5.5% | 3.2% |
| 5 | 1204 | 0.0% | 0.1% | 21.2% | 24.0% | 62.9% | 0.1% | 0.0% |

This shows whether the hop helps mainly for far starts, where the first jump is least accurate.

Per axis: share of episodes with zero error on that axis before and after the hop, and the mean absolute error of the predicted remaining offset.

| Axis | Exact on this axis before hop | Exact after hop | Mean landing error before (steps) | Mean error of the predicted remaining offset (steps) |
|---|---|---|---|---|
| focus | 67.2% | 68.8% | 0.434 | 0.495 |
| stigmator x | 62.0% | 64.5% | 0.444 | 0.486 |
| stigmator y | 61.7% | 64.9% | 0.446 | 0.480 |

An axis where the predicted remaining offset is no more accurate than the landing error itself gains nothing from the hop.

Skipping the confirmation ring: the share of all episodes that would stop at the landing with 8 images, and how many of those stops are wrong (the landing is not the optimum). First the second-opinion classifier at several probability thresholds, then the simple rule on the stage-1 rounding residual (the largest distance of the three predicted offsets from a whole number). This is a full sweep, so it is exploratory.

| Stop rule | Share of episodes that stop at 8 images | Wrong among those stops | Share stopping, weak 8 volumes | Wrong among stops, weak 8 volumes |
|---|---|---|---|---|
| Classifier, P(landing exact) > 0.5 | 21.5% | 23.40% | 20.4% | 47.98% |
| Classifier, P(landing exact) > 0.7 | 18.3% | 20.79% | 17.3% | 46.67% |
| Classifier, P(landing exact) > 0.8 | 16.4% | 19.24% | 15.7% | 45.38% |
| Classifier, P(landing exact) > 0.9 | 13.9% | 17.62% | 14.0% | 42.06% |
| Classifier, P(landing exact) > 0.95 | 11.5% | 16.19% | 12.6% | 38.96% |
| Classifier, P(landing exact) > 0.98 | 9.0% | 14.70% | 10.9% | 33.85% |
| Classifier, P(landing exact) > 0.99 | 7.1% | 13.76% | 9.6% | 30.97% |
| Simple rule, rounding residual < 0.05 | 0.1% | 58.06% | 0.1% | 71.43% |
| Simple rule, rounding residual < 0.1 | 0.9% | 52.21% | 0.7% | 73.33% |
| Simple rule, rounding residual < 0.15 | 3.3% | 51.31% | 3.1% | 71.07% |
| Simple rule, rounding residual < 0.2 | 7.5% | 53.49% | 6.8% | 73.86% |
| Simple rule, rounding residual < 0.3 | 23.9% | 56.92% | 22.8% | 74.15% |

At equal share of early stops, the rule with fewer wrong stops is better. Every wrong stop is a failed episode, so a rule is only useful where its wrong share is well below the reference controller's failure rate.

End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.

| Controller | Exact success | Weak 8 volumes | Other 32 volumes | Mean images | Episodes finished in 8 images | Change in exact success vs reference, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (jump, then ring) | 80.83% | 40.0% | 94.7% | 17.92 | 0.0% | - | - | - |
| Second opinion: corrective hop, then ring | 80.24% | 38.5% | 94.4% | 18.28 | 0.0% | -0.59 (-1.68 to +0.46) | +0.37 (+0.25 to +0.49) | 8 / 10 |
| Second opinion: stop at landing if P(exact) > 0.90, else hop, then ring | 79.57% | 38.9% | 93.4% | 17.26 | 13.9% | -1.26 (-2.63 to +0.00) | -0.66 (-1.15 to -0.21) | 7 / 14 |
| Second opinion: stop at landing if P(exact) > 0.95, else hop, then ring | 79.88% | 38.9% | 93.8% | 17.44 | 11.5% | -0.95 (-2.16 to +0.18) | -0.47 (-0.93 to -0.06) | 7 / 13 |
| Second opinion: stop at landing if P(exact) > 0.98, else hop, then ring | 80.13% | 39.2% | 94.1% | 17.63 | 9.0% | -0.71 (-1.76 to +0.31) | -0.28 (-0.69 to +0.08) | 7 / 13 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.1 | 80.50% | 39.9% | 94.3% | 17.83 | 0.9% | -0.34 (-0.47 to -0.21) | -0.09 (-0.10 to -0.07) | 0 / 13 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.15 | 79.64% | 39.4% | 93.3% | 17.61 | 3.3% | -1.20 (-1.50 to -0.89) | -0.31 (-0.36 to -0.26) | 2 / 30 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.2 | 77.99% | 38.5% | 91.4% | 17.21 | 7.4% | -2.84 (-3.42 to -2.24) | -0.70 (-0.79 to -0.62) | 2 / 37 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.3 | 71.23% | 35.5% | 83.4% | 15.63 | 23.9% | -9.61 (-11.43 to -7.71) | -2.29 (-2.59 to -2.03) | 2 / 37 |

A row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.

**Split: leave one acquisition day out (7 days).** 25346 episodes on 40 volumes. The landing is inside the imaged area, so a second opinion exists, in 100.00% of episodes; the tables on landing accuracy use those episodes. Each second-opinion model trained on about 21725 landings. Honesty check: the stage-1 jump lands exactly in 17.4% of training-volume episodes when predicted by inner models that did not train on that volume, against 19.3% on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.

This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).

| Episodes | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| All episodes | 25346 | 19.3% | 19.4% | 82.7% | 82.8% | 51.6% | 6.4% | 6.3% |
| Weak 8 volumes | 6434 | 13.5% | 13.0% | 66.6% | 67.7% | 52.7% | 4.9% | 5.4% |
| Other 32 volumes | 18912 | 21.3% | 21.6% | 88.2% | 87.9% | 51.2% | 6.9% | 6.6% |

The hop changes exactness by +0.0 points for one extra image in 51.6% of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.

End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.

| Controller | Exact success | Weak 8 volumes | Other 32 volumes | Mean images | Episodes finished in 8 images | Change in exact success vs reference, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (jump, then ring) | 77.58% | 30.4% | 93.6% | 18.61 | 0.0% | - | - | - |
| Second opinion: corrective hop, then ring | 76.73% | 30.0% | 92.6% | 19.22 | 0.0% | -0.84 (-1.77 to -0.05) | +0.61 (+0.42 to +0.81) | 5 / 15 |
| Second opinion: stop at landing if P(exact) > 0.90, else hop, then ring | 76.67% | 30.8% | 92.3% | 18.68 | 6.9% | -0.90 (-1.88 to -0.04) | +0.07 (-0.28 to +0.41) | 8 / 16 |
| Second opinion: stop at landing if P(exact) > 0.95, else hop, then ring | 76.69% | 30.5% | 92.4% | 18.80 | 5.5% | -0.88 (-1.87 to -0.06) | +0.19 (-0.14 to +0.51) | 6 / 16 |
| Second opinion: stop at landing if P(exact) > 0.98, else hop, then ring | 76.73% | 30.3% | 92.5% | 18.94 | 3.8% | -0.85 (-1.79 to -0.06) | +0.32 (+0.02 to +0.63) | 6 / 15 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.1 | 77.12% | 30.3% | 93.0% | 18.52 | 0.8% | -0.46 (-0.59 to -0.34) | -0.09 (-0.11 to -0.07) | 0 / 20 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.15 | 76.04% | 30.0% | 91.7% | 18.32 | 2.8% | -1.54 (-1.87 to -1.22) | -0.30 (-0.34 to -0.26) | 0 / 35 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.2 | 73.97% | 29.6% | 89.1% | 17.91 | 6.7% | -3.61 (-4.38 to -2.88) | -0.71 (-0.80 to -0.61) | 2 / 36 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.3 | 65.74% | 27.3% | 78.8% | 16.29 | 21.9% | -11.84 (-13.87 to -9.78) | -2.33 (-2.62 to -2.06) | 2 / 36 |

A row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.

**Leave-session-out.** Done: the second block of tables above repeats the headline with whole acquisition days held out, including the inner split (by day).

**Not tested.** A second hop; a hop size other than the rounded prediction; stop thresholds chosen on training volumes; using the second opinion to order or shorten the ring rather than skip it entirely; budgets other than 50 images. In the replay the landing image is not reused after a hop, which can cost at most one image in rare episodes.

### What the jump model should see (J11)

Same six probes at ±2, same finishers; only the inputs of the jump model change. "Days held out" means no volume from the test volume's acquisition day was in training.

**Where the jump lands:**

| Jump model input | Lands exactly (5 folds) | Within 1 (5 folds) | Within 2 (5 folds) | Lands exactly (days held out) | Within 1 (days held out) | Within 2 (days held out) |
|---|---|---|---|---|---|---|
| Full start image (135 clean features) + probe differences (current clean jump) | 29.2% | 86.2% | 96.9% | 14.2% | 80.1% | 96.4% |
| Start image: only ellipse terms, cut-off and normalised variance (18 features) + probe differences | 30.6% | 86.6% | 96.9% | 17.6% | 81.8% | 96.5% |
| Start image: only ellipse terms (16 features) + probe differences | 30.7% | 86.6% | 96.9% | 18.7% | 82.5% | 96.4% |
| Probe differences only (nothing about the start image itself) | 31.3% | 86.6% | 96.7% | 19.3% | 82.7% | 96.4% |
| Full start image, three times more boosting rounds (600) | 31.0% | 86.6% | 97.0% | 14.6% | 80.3% | 96.5% |

**End to end.** Finish A = sharpness only, full ring. Finish B = sharper AND the learned clean ranker agrees (above 0.2), full ring.

| Jump model input | Finish A, 5 folds (success / images) | Finish A, days held out | Finish B, 5 folds | Finish B, days held out | Change vs full start image, finish A, days held out (points, 95% interval) |
|---|---|---|---|---|---|
| Full start image (135 clean features) + probe differences (current clean jump) | 83.1% / 18.56 | 77.7% / 20.15 | 83.9% / 17.51 | 79.1% / 18.96 | reference |
| Start image: only ellipse terms, cut-off and normalised variance (18 features) + probe differences | 83.1% / 18.55 | 79.6% / 19.73 | 83.9% / 17.43 | 79.6% / 18.58 | +1.9 (+0.7 to +3.3) |
| Start image: only ellipse terms (16 features) + probe differences | 83.5% / 18.42 | 80.6% / 19.49 | 84.4% / 17.43 | 80.2% / 18.44 | +2.9 (+1.4 to +4.8) |
| Probe differences only (nothing about the start image itself) | 83.6% / 18.45 | 81.0% / 19.53 | 84.4% / 17.47 | 80.6% / 18.46 | +3.3 (+1.8 to +5.3) |
| Full start image, three times more boosting rounds (600) | 83.4% / 18.48 | 77.6% / 20.09 | 84.1% / 17.43 | 79.1% / 18.89 | -0.1 (-0.4 to +0.1) |

If a slimmer input loses little under the 5 folds and gains with days held out, the full start image was being used to recognise the session rather than to measure the offset.

### Jumping twice: a second cross and a second jump (J24)

The jump model sees only differences between images, so it can be reused at the landing: six more probes around the landing, then a second jump (7 more images). This tests whether that is a better use of images than going straight to the finish, either always or only after a long first jump. The controller knows the length of its own jump, so the rule uses nothing it should not know. A second cross taken from a landing near the edge can leave the allowed area; those episodes count as failures. Jump: difference-only; ranker: order-blind.

| Finish | Rule | Episodes that jump twice | Exact success / images (5 folds) | Exact success / images (days held out) | Exact at 25 images | Raster-ordered 13 | Shell-ordered 27 | Starts 4 or 5 steps away | Left the area | vol_14 | Change vs one jump, 5 folds: points (95% interval) / images | Change vs one jump, days held out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sharper AND order-blind ranker | One jump (as in J22) | 0.0% | 85.2% / 17.85 | 83.0% / 18.74 | 84.8% | 98.3% / 16.07 | 82.4% / 18.23 | 81.1% | 0.00% | 19% | reference | reference |
| Sharper AND order-blind ranker | Always jump twice | 100.0% | 85.6% / 22.51 | 85.7% / 23.35 | 85.1% | 98.9% / 21.50 | 82.8% / 22.73 | 82.3% | 0.13% | 34% | +0.4 (-4.3 to +4.3) / +4.66 | +2.7 (-0.4 to +5.9) / +4.61 |
| Sharper AND order-blind ranker | Jump twice if the first jump is 3 steps or more on any knob | 80.0% | 85.5% / 21.55 | 85.3% / 22.47 | 85.0% | 98.9% / 20.18 | 82.6% / 21.84 | 82.1% | 0.13% | 31% | +0.3 (-3.8 to +3.5) / +3.70 | +2.3 (-0.4 to +5.1) / +3.73 |
| Sharper AND order-blind ranker | Jump twice if the first jump is 4 steps or more | 39.5% | 85.0% / 19.67 | 84.1% / 20.48 | 84.6% | 98.3% / 16.36 | 82.2% / 20.38 | 80.1% | 0.07% | 20% | -0.2 (-2.6 to +1.6) / +1.82 | +1.1 (-0.4 to +2.5) / +1.74 |
| Sharper AND order-blind ranker | Jump twice if the first jump is 5 steps or more | 0.2% | 85.3% / 17.86 | 83.0% / 18.75 | 84.8% | 98.3% / 16.07 | 82.5% / 18.24 | 81.1% | 0.00% | 19% | +0.0 (-0.0 to +0.1) / +0.01 | +0.0 (-0.0 to +0.0) / +0.01 |
| Sharper AND order-blind ranker + stencil second opinion | One jump (as in J22) | 0.0% | 88.1% / 18.69 | 86.0% / 20.09 | 87.4% | 98.8% / 16.36 | 85.9% / 19.19 | 84.4% | 0.81% | 19% | reference | reference |
| Sharper AND order-blind ranker + stencil second opinion | Always jump twice | 100.0% | 89.1% / 23.18 | 87.6% / 24.37 | 86.1% | 98.9% / 21.70 | 87.0% / 23.50 | 86.1% | 1.25% | 34% | +1.0 (-0.1 to +2.5) / +4.49 | +1.6 (-0.2 to +3.7) / +4.28 |
| Sharper AND order-blind ranker + stencil second opinion | Jump twice if the first jump is 3 steps or more on any knob | 80.0% | 88.9% / 22.24 | 87.4% / 23.54 | 86.3% | 99.0% / 20.39 | 86.7% / 22.63 | 86.0% | 1.18% | 31% | +0.7 (-0.1 to +2.0) / +3.55 | +1.3 (-0.1 to +3.1) / +3.45 |
| Sharper AND order-blind ranker + stencil second opinion | Jump twice if the first jump is 4 steps or more | 39.5% | 88.2% / 20.42 | 86.4% / 21.68 | 86.5% | 98.7% / 16.65 | 85.9% / 21.22 | 84.5% | 1.02% | 20% | +0.0 (-0.2 to +0.2) / +1.72 | +0.4 (-0.1 to +1.0) / +1.59 |
| Sharper AND order-blind ranker + stencil second opinion | Jump twice if the first jump is 5 steps or more | 0.2% | 88.1% / 18.69 | 86.0% / 20.09 | 87.4% | 98.8% / 16.36 | 85.9% / 19.19 | 84.4% | 0.81% | 19% | -0.0 (-0.0 to +0.0) / +0.00 | +0.0 (+0.0 to +0.0) / +0.01 |

A second jump pays only if its row gains more success than the same images would buy elsewhere (the stencil second opinion buys about 3 points for about 1 image).

## 4. Comparing images and deciding to stop (final search)

### Finish rules on identical episodes (J04)

All rows use the same clean jump (six probes at ±2) and differ only in the finish. "Days held out" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**

**Acceptance rule (when is a neighbour taken as better)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND pair check above 0.05 | 80.8% | 74.9% | 39.1% | 95.0% | 18.06 | 80.2% | +1.1 (-0.8 to +3.3) | +0.11 |
| Sharper AND pair check above 0.1 | 80.9% | 74.9% | 37.6% | 95.6% | 17.96 | 80.2% | +1.2 (-0.4 to +3.2) | +0.01 |
| Sharper AND pair check above 0.3 | 79.5% | 73.4% | 38.0% | 93.5% | 17.70 | 78.8% | -0.3 (-1.5 to +0.7) | -0.26 |
| Sharper AND pair check above 0.4 | 78.4% | 72.1% | 37.6% | 92.3% | 17.53 | 77.8% | -1.3 (-3.7 to +0.7) | -0.43 |
| Sharper AND pair check above 0.5 | 77.0% | 72.4% | 37.1% | 90.6% | 17.30 | 76.4% | -2.8 (-6.2 to +0.2) | -0.65 |
| Sharper only (no pair check) | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Pair check only, above 0.5 (ignores sharpness) | 69.6% | 68.3% | 28.3% | 83.6% | 18.01 | 68.8% | -10.1 (-20.8 to -1.0) | +0.06 |
| Neighbour order fixed instead of guided by the jump residual | 79.9% | 75.2% | 36.7% | 94.6% | 17.96 | 79.4% | +0.1 (-0.9 to +1.1) | +0.01 |

**Other clean comparison scores**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Score = high-band minus low-band power, no pair check | 63.1% | 54.8% | 25.9% | 75.7% | 18.93 | 62.3% | -16.6 (-28.7 to -5.6) | +0.97 |
| Score = high-band minus low-band power, with pair check 0.2 | 69.8% | 61.5% | 29.4% | 83.5% | 17.12 | 69.2% | -9.9 (-17.5 to -3.4) | -0.84 |
| Score = upper-band minus mid-band power, no pair check | 49.5% | 39.7% | 22.8% | 58.5% | 21.93 | 49.5% | -30.3 (-44.6 to -15.9) | +3.97 |
| Score = upper-band minus mid-band power, with pair check 0.2 | 59.5% | 48.5% | 21.6% | 72.4% | 16.71 | 59.5% | -20.2 (-29.7 to -11.3) | -1.24 |
| Score = high-band power over noise, no pair check | 65.8% | 59.8% | 37.2% | 75.5% | 17.38 | 64.9% | -14.0 (-26.0 to -3.1) | -0.58 |
| Score = high-band power over noise, with pair check 0.2 | 72.5% | 65.6% | 34.3% | 85.5% | 17.19 | 71.6% | -7.2 (-16.0 to -0.1) | -0.77 |
| Score = spectral cut-off, no pair check | 52.0% | 40.4% | 40.5% | 56.0% | 16.84 | 51.9% | -27.7 (-40.9 to -14.2) | -1.12 |
| Score = spectral cut-off, with pair check 0.2 | 58.2% | 46.7% | 32.5% | 67.0% | 16.56 | 57.9% | -21.5 (-31.8 to -11.8) | -1.40 |
| Score = normalised variance + half the band ratio, no pair check | 73.4% | 68.4% | 39.6% | 84.9% | 18.89 | 72.6% | -6.3 (-16.9 to +3.0) | +0.94 |
| Score = normalised variance + half the band ratio, with pair check 0.2 | 76.3% | 70.1% | 31.4% | 91.6% | 17.55 | 75.6% | -3.4 (-8.8 to +0.6) | -0.41 |

**Adding diagonal (two-knob) checks after the ring**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Full ring, then test the best 1 two-knob diagonals; pair check 0.2 | 80.8% | 76.2% | 37.8% | 95.4% | 19.63 | 80.0% | +1.1 (+0.2 to +2.3) | +1.67 |
| Full ring, then test the best 2 two-knob diagonals; pair check 0.2 | 81.1% | 76.8% | 37.8% | 95.8% | 20.78 | 80.3% | +1.4 (+0.2 to +2.8) | +2.82 |
| Full ring, then test the best 4 two-knob diagonals; pair check 0.2 | 81.9% | 78.2% | 40.2% | 96.1% | 23.15 | 80.8% | +2.2 (+0.6 to +4.2) | +5.19 |
| Full ring, then test the best all two-knob diagonals; pair check 0.2 | 82.0% | 78.6% | 40.2% | 96.2% | 29.80 | 80.9% | +2.3 (+0.7 to +4.3) | +11.84 |
| Full ring, then test the best 1 two- and three-knob diagonals; pair check 0.2 | 80.8% | 76.3% | 37.8% | 95.4% | 19.63 | 80.0% | +1.1 (+0.2 to +2.3) | +1.67 |
| Full ring, then test the best 2 two- and three-knob diagonals; pair check 0.2 | 81.2% | 76.9% | 38.2% | 95.8% | 20.77 | 80.4% | +1.5 (+0.3 to +3.0) | +2.81 |
| Full ring, then test the best 4 two- and three-knob diagonals; pair check 0.2 | 81.7% | 77.8% | 39.4% | 96.1% | 22.97 | 80.7% | +2.0 (+0.6 to +3.7) | +5.02 |
| Full ring, then test the best all two- and three-knob diagonals; pair check 0.2 | 82.1% | 78.7% | 40.6% | 96.2% | 37.02 | 80.9% | +2.4 (+0.8 to +4.4) | +19.06 |
| Full ring, then best 2 two-knob diagonals; sharper only | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Full ring, then best 4 two-knob diagonals; sharper only | 85.0% | 81.7% | 48.8% | 97.3% | 22.91 | 84.3% | +5.3 (+1.1 to +10.3) | +4.95 |
| Full ring, then best all two-knob diagonals; sharper only | 85.1% | 82.3% | 48.8% | 97.5% | 29.54 | 84.4% | +5.4 (+1.2 to +10.4) | +11.58 |

**One-sided ring: one image per axis when the model is sure**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.02 | 79.7% | 73.0% | 37.9% | 93.9% | 17.55 | 79.0% | -0.1 (-0.4 to +0.1) | -0.41 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.05 | 79.7% | 73.1% | 37.9% | 94.0% | 17.15 | 79.1% | -0.0 (-0.3 to +0.2) | -0.81 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.1 | 79.0% | 73.3% | 37.8% | 93.1% | 16.69 | 78.5% | -0.7 (-1.9 to +0.1) | -1.27 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.2 | 78.6% | 73.1% | 37.3% | 92.7% | 16.33 | 78.1% | -1.1 (-2.4 to -0.0) | -1.63 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.35 | 78.5% | 72.8% | 37.6% | 92.4% | 15.88 | 78.0% | -1.3 (-2.6 to -0.0) | -2.08 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.5 | 78.3% | 71.4% | 38.2% | 91.9% | 15.61 | 77.8% | -1.5 (-3.2 to +0.0) | -2.35 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < always | 65.2% | 47.1% | 32.7% | 76.2% | 13.63 | 65.2% | -14.6 (-22.6 to -8.9) | -4.32 |

**Skipping the finish when the jump is confident**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Stop at the landing without checking when the jump's rounding residual < 0.05 | 79.7% | 74.2% | 37.7% | 94.0% | 17.94 | 79.0% | -0.0 (-0.1 to -0.0) | -0.01 |
| Stop at the landing without checking when the jump's rounding residual < 0.1 | 79.4% | 74.0% | 37.7% | 93.6% | 17.87 | 78.7% | -0.3 (-0.5 to -0.2) | -0.09 |
| Stop at the landing without checking when the jump's rounding residual < 0.15 | 78.7% | 73.1% | 37.4% | 92.8% | 17.67 | 78.0% | -1.0 (-1.3 to -0.8) | -0.29 |
| Stop at the landing without checking when the jump's rounding residual < 0.2 | 77.2% | 71.2% | 36.7% | 90.9% | 17.29 | 76.5% | -2.6 (-3.2 to -2.0) | -0.66 |
| Stop at the landing without checking when the jump's rounding residual < 0.25 | 74.4% | 67.8% | 35.6% | 87.6% | 16.65 | 73.8% | -5.3 (-6.5 to -4.3) | -1.30 |
| Stop at the landing without checking when the jump's rounding residual < 0.3 | 70.3% | 62.6% | 34.0% | 82.6% | 15.74 | 69.7% | -9.4 (-11.3 to -7.6) | -2.22 |
| Stop at the landing without checking when the jump's rounding residual < 0.4 | 55.3% | 44.9% | 28.4% | 64.5% | 12.71 | 55.0% | -24.4 (-28.8 to -19.8) | -5.25 |

**Combinations**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Confident-stop 0.15 + one-sided ring 0.05 | 78.7% | 72.0% | 37.5% | 92.7% | 16.89 | 78.1% | -1.0 (-1.5 to -0.7) | -1.06 |
| Confident-stop 0.15 + one-sided ring 0.2 | 77.6% | 72.0% | 37.0% | 91.5% | 16.10 | 77.1% | -2.1 (-3.6 to -0.9) | -1.86 |
| Confident-stop 0.25 + one-sided ring 0.05 | 74.4% | 66.7% | 35.8% | 87.6% | 15.97 | 73.8% | -5.3 (-6.5 to -4.2) | -1.98 |
| Confident-stop 0.25 + one-sided ring 0.2 | 73.6% | 66.7% | 35.3% | 86.6% | 15.27 | 73.1% | -6.2 (-8.1 to -4.6) | -2.68 |
| One-sided ring 0.05 + best 2 two-knob diagonals | 81.0% | 75.9% | 38.0% | 95.6% | 19.92 | 80.3% | +1.2 (+0.3 to +2.5) | +1.96 |
| One-sided ring 0.05 + pair check 0.4 | 78.5% | 71.2% | 37.7% | 92.3% | 16.66 | 77.9% | -1.3 (-3.6 to +0.8) | -1.30 |
| One-sided ring 0.2 + best 2 two-knob diagonals | 80.2% | 76.0% | 37.4% | 94.8% | 19.23 | 79.6% | +0.5 (-0.9 to +1.9) | +1.27 |
| One-sided ring 0.2 + pair check 0.4 | 77.4% | 71.1% | 37.1% | 91.1% | 15.87 | 77.0% | -2.3 (-5.0 to +0.0) | -2.09 |
| Pair check 0.4 + best 2 two-knob diagonals | 79.9% | 74.7% | 37.7% | 94.3% | 20.68 | 79.3% | +0.2 (-2.3 to +2.6) | +2.72 |

**Oracles (not controllers: they show what is possible)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| ORACLE score (true distance), full ring: best any six-neighbour ring can do | 100.0% | 100.0% | 100.0% | 100.0% | 17.67 | 97.2% | +20.3 (+10.6 to +31.3) | -0.29 |
| ORACLE score, ring + all two-knob diagonals | 100.0% | 100.0% | 100.0% | 100.0% | 28.20 | 97.2% | +20.3 (+10.6 to +31.3) | +10.24 |
| ORACLE score, ring + all diagonals | 100.0% | 100.0% | 100.0% | 100.0% | 35.85 | 97.2% | +20.3 (+10.6 to +31.3) | +17.90 |
| No finish at all: stop where the jump lands | 29.2% | 14.2% | 17.4% | 33.3% | 8.00 | 29.2% | -50.5 (-59.2 to -41.4) | -9.96 |

**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Stop at the landing without checking when the jump's rounding residual < 0.4 | 55.3% | 44.9% | 28.4% | 64.5% | 12.71 | 55.0% | -24.4 (-28.8 to -19.8) | -5.25 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < always | 65.2% | 47.1% | 32.7% | 76.2% | 13.63 | 65.2% | -14.6 (-22.6 to -8.9) | -4.32 |
| Confident-stop 0.25 + one-sided ring 0.2 | 73.6% | 66.7% | 35.3% | 86.6% | 15.27 | 73.1% | -6.2 (-8.1 to -4.6) | -2.68 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.5 | 78.3% | 71.4% | 38.2% | 91.9% | 15.61 | 77.8% | -1.5 (-3.2 to +0.0) | -2.35 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.35 | 78.5% | 72.8% | 37.6% | 92.4% | 15.88 | 78.0% | -1.3 (-2.6 to -0.0) | -2.08 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.2 | 78.6% | 73.1% | 37.3% | 92.7% | 16.33 | 78.1% | -1.1 (-2.4 to -0.0) | -1.63 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.1 | 79.0% | 73.3% | 37.8% | 93.1% | 16.69 | 78.5% | -0.7 (-1.9 to +0.1) | -1.27 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.05 | 79.7% | 73.1% | 37.9% | 94.0% | 17.15 | 79.1% | -0.0 (-0.3 to +0.2) | -0.81 |
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Neighbour order fixed instead of guided by the jump residual | 79.9% | 75.2% | 36.7% | 94.6% | 17.96 | 79.4% | +0.1 (-0.9 to +1.1) | +0.01 |
| Sharper AND pair check above 0.1 | 80.9% | 74.9% | 37.6% | 95.6% | 17.96 | 80.2% | +1.2 (-0.4 to +3.2) | +0.01 |
| Sharper only (no pair check) | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Full ring, then best 2 two-knob diagonals; sharper only | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Full ring, then best 4 two-knob diagonals; sharper only | 85.0% | 81.7% | 48.8% | 97.3% | 22.91 | 84.3% | +5.3 (+1.1 to +10.3) | +4.95 |
| Full ring, then best all two-knob diagonals; sharper only | 85.1% | 82.3% | 48.8% | 97.5% | 29.54 | 84.4% | +5.4 (+1.2 to +10.4) | +11.58 |

**Reading the oracles.** With a perfect comparison score the six-neighbour ring reaches 100.0% at 17.67 images. The gap between that and the clean reference (79.7%) is what a better *score* could gain; what the oracle still loses is the *procedure* (budget and area limits). The diagonal oracle rows show whether diagonal moves are needed at all when the score is right.

### Finish rules, second round: combining the first round's winners (J04b)

Chosen after seeing the first round, so even more exploratory. The days-held-out column is the safer guide.

All rows use the same clean jump (six probes at ±2) and differ only in the finish. "Days held out" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**

**Acceptance rule (when is a neighbour taken as better)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only, full ring | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |

**Adding diagonal (two-knob) checks after the ring**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only + best 1 two-knob diagonals | 84.1% | 79.8% | 47.5% | 96.5% | 19.72 | 83.5% | +4.4 (+0.2 to +9.6) | +1.76 |
| Sharper only + best 2 two-knob diagonals | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Sharper only + best 3 two-knob diagonals | 84.7% | 81.1% | 48.1% | 97.2% | 21.81 | 84.0% | +5.0 (+0.8 to +10.1) | +3.85 |
| Sharper only + best 4 two-knob diagonals | 85.0% | 81.7% | 48.8% | 97.3% | 22.91 | 84.3% | +5.3 (+1.1 to +10.3) | +4.95 |
| Sharper only + best 6 two-knob diagonals | 85.0% | 82.1% | 48.8% | 97.4% | 24.96 | 84.3% | +5.3 (+1.2 to +10.3) | +7.01 |

**One-sided ring: one image per axis when the model is sure**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.02) | 82.7% | 76.2% | 47.6% | 94.7% | 18.07 | 82.2% | +3.0 (-0.9 to +7.9) | +0.11 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.05) | 82.8% | 76.4% | 47.6% | 94.8% | 17.60 | 82.3% | +3.1 (-0.8 to +8.0) | -0.36 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.1) | 82.1% | 76.3% | 47.5% | 93.8% | 17.04 | 81.6% | +2.3 (-1.7 to +7.4) | -0.92 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.2) | 81.5% | 76.0% | 46.2% | 93.5% | 16.60 | 81.1% | +1.8 (-2.2 to +6.8) | -1.36 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.35) | 81.2% | 75.1% | 46.1% | 93.1% | 16.23 | 80.8% | +1.4 (-2.4 to +6.5) | -1.72 |

**Combinations**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only + one-sided ring 0.05 + best 1 two-knob diagonals | 83.5% | 78.5% | 47.6% | 95.7% | 18.79 | 83.0% | +3.8 (-0.1 to +8.9) | +0.83 |
| Sharper only + one-sided ring 0.1 + best 1 two-knob diagonals | 82.9% | 78.4% | 47.5% | 95.0% | 18.31 | 82.4% | +3.2 (-0.8 to +8.4) | +0.35 |
| Sharper only + one-sided ring 0.2 + best 1 two-knob diagonals | 82.5% | 77.9% | 46.3% | 94.8% | 18.01 | 82.0% | +2.7 (-1.1 to +7.9) | +0.05 |
| Sharper only + one-sided ring 0.05 + best 2 two-knob diagonals | 84.2% | 79.3% | 47.8% | 96.5% | 19.85 | 83.6% | +4.4 (+0.4 to +9.5) | +1.90 |
| Sharper only + one-sided ring 0.1 + best 2 two-knob diagonals | 83.5% | 79.3% | 47.7% | 95.6% | 19.42 | 83.0% | +3.7 (-0.4 to +8.8) | +1.46 |
| Sharper only + one-sided ring 0.2 + best 2 two-knob diagonals | 83.2% | 79.1% | 46.7% | 95.6% | 19.14 | 82.7% | +3.4 (-0.6 to +8.6) | +1.18 |
| Sharper only + one-sided ring 0.05 + best 4 two-knob diagonals | 84.7% | 80.9% | 48.7% | 97.0% | 21.90 | 84.1% | +5.0 (+0.9 to +9.9) | +3.94 |
| Sharper only + one-sided ring 0.1 + best 4 two-knob diagonals | 84.5% | 80.9% | 48.7% | 96.7% | 21.51 | 83.9% | +4.8 (+0.7 to +9.8) | +3.56 |
| Sharper only + one-sided ring 0.2 + best 4 two-knob diagonals | 84.2% | 80.7% | 47.6% | 96.7% | 21.27 | 83.7% | +4.5 (+0.5 to +9.4) | +3.32 |
| Sharper AND pair check above 0.02 + best 2 two-knob diagonals | 83.9% | 78.4% | 44.8% | 97.2% | 20.78 | 83.1% | +4.1 (+0.8 to +7.9) | +2.82 |
| Sharper AND pair check above 0.02 + best 4 two-knob diagonals | 84.7% | 79.9% | 46.7% | 97.6% | 23.09 | 83.6% | +4.9 (+1.6 to +8.7) | +5.13 |
| Sharper AND pair check above 0.05 + best 2 two-knob diagonals | 82.3% | 77.5% | 39.2% | 97.0% | 20.75 | 81.5% | +2.6 (+0.3 to +5.1) | +2.80 |
| Sharper AND pair check above 0.05 + best 4 two-knob diagonals | 83.2% | 79.1% | 41.6% | 97.4% | 23.07 | 82.0% | +3.5 (+1.1 to +6.2) | +5.11 |
| Sharper AND pair check above 0.1 + best 2 two-knob diagonals | 82.3% | 77.4% | 37.7% | 97.5% | 20.67 | 81.5% | +2.6 (+0.5 to +5.1) | +2.71 |
| Sharper AND pair check above 0.1 + best 4 two-knob diagonals | 83.3% | 79.0% | 40.2% | 98.0% | 23.05 | 82.1% | +3.6 (+1.3 to +6.2) | +5.09 |
| Sharper only + best 2 two- and three-knob diagonals | 84.6% | 80.8% | 48.2% | 97.0% | 20.77 | 84.0% | +4.9 (+0.5 to +10.3) | +2.81 |
| Sharper only + best 4 two- and three-knob diagonals | 85.0% | 81.6% | 48.7% | 97.3% | 22.85 | 84.3% | +5.3 (+0.9 to +10.6) | +4.90 |

**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.35) | 81.2% | 75.1% | 46.1% | 93.1% | 16.23 | 80.8% | +1.4 (-2.4 to +6.5) | -1.72 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.2) | 81.5% | 76.0% | 46.2% | 93.5% | 16.60 | 81.1% | +1.8 (-2.2 to +6.8) | -1.36 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.1) | 82.1% | 76.3% | 47.5% | 93.8% | 17.04 | 81.6% | +2.3 (-1.7 to +7.4) | -0.92 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.05) | 82.8% | 76.4% | 47.6% | 94.8% | 17.60 | 82.3% | +3.1 (-0.8 to +8.0) | -0.36 |
| Sharper only + one-sided ring 0.1 + best 1 two-knob diagonals | 82.9% | 78.4% | 47.5% | 95.0% | 18.31 | 82.4% | +3.2 (-0.8 to +8.4) | +0.35 |
| Sharper only, full ring | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Sharper only + one-sided ring 0.05 + best 1 two-knob diagonals | 83.5% | 78.5% | 47.6% | 95.7% | 18.79 | 83.0% | +3.8 (-0.1 to +8.9) | +0.83 |
| Sharper only + best 1 two-knob diagonals | 84.1% | 79.8% | 47.5% | 96.5% | 19.72 | 83.5% | +4.4 (+0.2 to +9.6) | +1.76 |
| Sharper only + one-sided ring 0.05 + best 2 two-knob diagonals | 84.2% | 79.3% | 47.8% | 96.5% | 19.85 | 83.6% | +4.4 (+0.4 to +9.5) | +1.90 |
| Sharper only + best 2 two-knob diagonals | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Sharper only + best 2 two- and three-knob diagonals | 84.6% | 80.8% | 48.2% | 97.0% | 20.77 | 84.0% | +4.9 (+0.5 to +10.3) | +2.81 |
| Sharper only + best 3 two-knob diagonals | 84.7% | 81.1% | 48.1% | 97.2% | 21.81 | 84.0% | +5.0 (+0.8 to +10.1) | +3.85 |
| Sharper only + best 4 two- and three-knob diagonals | 85.0% | 81.6% | 48.7% | 97.3% | 22.85 | 84.3% | +5.3 (+0.9 to +10.6) | +4.90 |
| Sharper only + best 6 two-knob diagonals | 85.0% | 82.1% | 48.8% | 97.4% | 24.96 | 84.3% | +5.3 (+1.2 to +10.3) | +7.01 |

### Finish rules, third round: the learned ranker combined with diagonals and the one-sided ring (J04c)

Chosen after seeing the first round, so even more exploratory. The days-held-out column is the safer guide.

All rows use the same clean jump (six probes at ±2) and differ only in the finish. "Days held out" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**

**Acceptance rule (when is a neighbour taken as better)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only, full ring | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Sharper AND ranker agrees above 0.05 | 83.1% | 79.1% | 42.6% | 96.9% | 17.81 | 82.4% | +3.4 (+1.3 to +6.0) | -0.15 |
| Sharper AND ranker agrees above 0.1 | 83.4% | 79.8% | 43.9% | 96.8% | 17.74 | 82.7% | +3.6 (+1.4 to +6.3) | -0.21 |
| Sharper AND ranker agrees above 0.2 | 83.9% | 79.1% | 44.7% | 97.2% | 17.51 | 83.3% | +4.1 (+1.9 to +6.8) | -0.45 |
| Sharper AND ranker agrees above 0.3 | 83.3% | 80.2% | 45.9% | 96.1% | 17.34 | 82.7% | +3.6 (+0.3 to +6.7) | -0.61 |
| Sharper AND ranker agrees above 0.5 | 83.3% | 79.1% | 47.3% | 95.5% | 17.16 | 82.7% | +3.5 (+0.1 to +6.6) | -0.80 |

**Adding diagonal (two-knob) checks after the ring**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND ranker above 0.1 + best 1 two-knob diagonals | 84.0% | 81.0% | 43.9% | 97.6% | 19.43 | 83.3% | +4.2 (+1.9 to +7.0) | +1.47 |
| Sharper AND ranker above 0.1 + best 2 two-knob diagonals | 84.2% | 81.2% | 44.0% | 97.8% | 20.54 | 83.5% | +4.4 (+2.1 to +7.3) | +2.58 |
| Sharper AND ranker above 0.1 + best 4 two-knob diagonals | 84.5% | 82.0% | 45.2% | 97.9% | 22.86 | 83.7% | +4.8 (+2.3 to +7.7) | +4.90 |
| Sharper AND ranker above 0.2 + best 1 two-knob diagonals | 83.7% | 80.2% | 41.9% | 97.9% | 19.44 | 83.1% | +4.0 (+1.9 to +6.5) | +1.49 |
| Sharper AND ranker above 0.2 + best 2 two-knob diagonals | 83.9% | 80.5% | 42.0% | 98.1% | 20.52 | 83.2% | +4.1 (+2.0 to +6.7) | +2.56 |
| Sharper AND ranker above 0.2 + best 4 two-knob diagonals | 84.2% | 81.1% | 43.0% | 98.2% | 22.74 | 83.5% | +4.5 (+2.2 to +7.1) | +4.78 |
| Sharper AND ranker above 0.5 + best 1 two-knob diagonals | 83.5% | 79.5% | 44.1% | 96.8% | 19.38 | 82.8% | +3.7 (+0.5 to +6.7) | +1.43 |
| Sharper AND ranker above 0.5 + best 2 two-knob diagonals | 83.6% | 79.8% | 44.2% | 97.1% | 20.55 | 83.0% | +3.9 (+0.7 to +6.9) | +2.60 |
| Sharper AND ranker above 0.5 + best 4 two-knob diagonals | 83.9% | 80.4% | 45.2% | 97.1% | 22.77 | 83.2% | +4.2 (+0.9 to +7.2) | +4.81 |

**One-sided ring: one image per axis when the model is sure**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND ranker above 0.1 + one-sided ring 0.05 | 83.3% | 78.7% | 44.0% | 96.7% | 16.82 | 82.7% | +3.6 (+1.4 to +6.2) | -1.14 |
| Sharper AND ranker above 0.1 + one-sided ring 0.1 | 82.6% | 78.6% | 43.9% | 95.7% | 16.40 | 82.0% | +2.8 (+0.2 to +5.7) | -1.56 |
| Sharper AND ranker above 0.1 + one-sided ring 0.2 | 81.9% | 78.2% | 42.4% | 95.3% | 16.06 | 81.3% | +2.1 (-0.3 to +4.7) | -1.89 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 | 83.5% | 77.9% | 44.9% | 96.7% | 16.65 | 83.0% | +3.8 (+1.3 to +6.5) | -1.31 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 | 82.8% | 77.5% | 44.8% | 95.7% | 16.21 | 82.3% | +3.0 (+0.2 to +6.1) | -1.74 |
| Sharper AND ranker above 0.2 + one-sided ring 0.2 | 82.6% | 77.4% | 44.8% | 95.5% | 15.87 | 82.1% | +2.9 (+0.0 to +5.9) | -2.08 |

**Combinations**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 + best 1 two-knob diagonals | 83.6% | 79.3% | 42.0% | 97.8% | 18.48 | 83.0% | +3.9 (+1.8 to +6.3) | +0.52 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 + best 2 two-knob diagonals | 83.9% | 79.7% | 42.1% | 98.1% | 19.63 | 83.3% | +4.2 (+2.0 to +6.7) | +1.67 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 + best 1 two-knob diagonals | 83.1% | 79.3% | 41.9% | 97.1% | 18.10 | 82.5% | +3.4 (+1.0 to +6.0) | +0.15 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 + best 2 two-knob diagonals | 83.4% | 79.7% | 41.9% | 97.5% | 19.31 | 82.8% | +3.6 (+1.3 to +6.2) | +1.35 |

**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Sharper AND ranker above 0.2 + one-sided ring 0.2 | 82.6% | 77.4% | 44.8% | 95.5% | 15.87 | 82.1% | +2.9 (+0.0 to +5.9) | -2.08 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 | 82.8% | 77.5% | 44.8% | 95.7% | 16.21 | 82.3% | +3.0 (+0.2 to +6.1) | -1.74 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 | 83.5% | 77.9% | 44.9% | 96.7% | 16.65 | 83.0% | +3.8 (+1.3 to +6.5) | -1.31 |
| Sharper AND ranker agrees above 0.2 | 83.9% | 79.1% | 44.7% | 97.2% | 17.51 | 83.3% | +4.1 (+1.9 to +6.8) | -0.45 |
| Sharper AND ranker above 0.1 + best 1 two-knob diagonals | 84.0% | 81.0% | 43.9% | 97.6% | 19.43 | 83.3% | +4.2 (+1.9 to +7.0) | +1.47 |
| Sharper AND ranker above 0.1 + best 2 two-knob diagonals | 84.2% | 81.2% | 44.0% | 97.8% | 20.54 | 83.5% | +4.4 (+2.1 to +7.3) | +2.58 |
| Sharper AND ranker above 0.2 + best 4 two-knob diagonals | 84.2% | 81.1% | 43.0% | 98.2% | 22.74 | 83.5% | +4.5 (+2.2 to +7.1) | +4.78 |
| Sharper AND ranker above 0.1 + best 4 two-knob diagonals | 84.5% | 82.0% | 45.2% | 97.9% | 22.86 | 83.7% | +4.8 (+2.3 to +7.7) | +4.90 |

### Learned image comparison (clean ranker)

**Question.** The finisher decides between two neighbouring images with normalised variance (a sharpness score: image variance divided by squared mean). That score points the wrong way in a few volumes. Can a comparison *learned on other volumes* do better, using only clean image features?

**What was built.** A gradient-boosted classifier (the "ranker") looks at two images the controller has taken and answers: is the second one closer to the optimum than the first? Its inputs are the clean features of the first image (135 numbers: no mean brightness, no total power), the feature difference between the two images (134 numbers), and the move between them (3 integers, which the controller knows because it made the move). It does not see the magnification, the step size, the volume, or any absolute position. Training pairs: first image within 3 steps of the optimum on every axis; second image one step away on one axis, one step on two axes, or two steps on one axis (24 moves). "Closer" means a smaller sum of absolute offsets; ties are dropped. Pairs touching a synthetic margin frame are left out of training. Each fit of the full ranker had 159,768 to 199,164 training pairs available and used all of them, with 200 boosting rounds and no early stopping. Each volume is scored by a ranker that never saw it: once with the benchmark's 5 folds, once with the volume's whole acquisition day held out (7 days).

#### (a) Which of two adjacent images is closer?

The table shows, per volume, how often each method picks the closer image of an adjacent pair (one step on one axis), for first images within 1 step of the optimum (27 positions, 162 pairs per volume). For normalised variance, "picks" means the image with the higher score. Weak-8 volumes are in bold. 50% is a coin flip.

| Volume | Normalised variance picks the closer image | Ranker, 5 folds | Ranker, whole days held out |
|---|---|---|---|
| *All 40 volumes* | 83.1% | 94.9% | 94.6% |
| *Weak 8 volumes* | 67.2% | 85.4% | 85.6% |
| *The six where normalised variance fails (vol_14, 16, 17, 21, 22, 24)* | 64.2% | 82.5% | 83.8% |
| *Other 32 volumes* | 87.1% | 97.2% | 96.8% |
| vol_01 | 96.3% | 100.0% | 100.0% |
| vol_02 | 90.1% | 98.8% | 98.1% |
| vol_03 | 92.6% | 100.0% | 100.0% |
| vol_04 | 88.9% | 100.0% | 100.0% |
| vol_05 | 100.0% | 100.0% | 100.0% |
| vol_06 | 88.9% | 100.0% | 100.0% |
| vol_07 | 96.3% | 98.8% | 99.4% |
| vol_08 | 79.0% | 96.3% | 95.7% |
| vol_09 | 85.2% | 100.0% | 100.0% |
| vol_10 | 92.0% | 81.5% | 83.3% |
| vol_11 | 87.0% | 100.0% | 100.0% |
| vol_12 | 85.8% | 99.4% | 95.7% |
| vol_13 | 85.8% | 100.0% | 96.9% |
| **vol_14** | **74.7%** | **89.5%** | **91.4%** |
| vol_15 | 100.0% | 100.0% | 99.4% |
| **vol_16** | **54.3%** | **74.7%** | **78.4%** |
| **vol_17** | **50.0%** | **71.0%** | **73.5%** |
| vol_18 | 93.2% | 100.0% | 99.4% |
| vol_19 | 97.5% | 99.4% | 100.0% |
| vol_20 | 91.4% | 100.0% | 100.0% |
| **vol_21** | **71.0%** | **84.6%** | **84.0%** |
| **vol_22** | **66.0%** | **85.8%** | **85.8%** |
| vol_23 | 80.2% | 100.0% | 100.0% |
| **vol_24** | **69.1%** | **89.5%** | **90.1%** |
| vol_25 | 84.0% | 90.1% | 90.1% |
| vol_26 | 91.4% | 96.3% | 95.7% |
| vol_27 | 87.7% | 92.0% | 92.6% |
| vol_28 | 91.4% | 95.1% | 92.6% |
| vol_29 | 91.4% | 96.9% | 95.7% |
| vol_30 | 56.2% | 92.6% | 94.4% |
| vol_31 | 87.0% | 98.1% | 97.5% |
| vol_32 | 66.7% | 100.0% | 100.0% |
| vol_33 | 90.1% | 100.0% | 100.0% |
| vol_34 | 93.2% | 98.1% | 93.2% |
| vol_35 | 84.0% | 96.3% | 95.1% |
| **vol_36** | **73.5%** | **98.1%** | **94.4%** |
| vol_37 | 92.6% | 91.4% | 90.1% |
| **vol_38** | **79.0%** | **90.1%** | **87.7%** |
| vol_39 | 54.9% | 92.0% | 92.6% |
| vol_40 | 87.7% | 98.8% | 100.0% |

With whole days held out, the ranker differs from normalised variance by +11.4 points over all volumes it was run on and by +19.7 points on the six problem volumes. For the controller, a positive number here means fewer wrong accept/reject decisions next to the optimum; the day-held-out column is the one a new session would see.

#### (b) Is the optimum a fixed point?

The table counts volumes where the comparison keeps the controller on the optimum. "Stays" = from the optimum, none of the 6 neighbours is judged closer. "Returns" = from each of the 6 neighbours, the step back to the optimum is judged closer. For normalised variance both are the same condition (the optimum scores higher than all 6 neighbours).

| Comparison | Stays at optimum (volumes) | Returns from all 6 neighbours | Both | Both, weak 8 | Both, other 32 |
|---|---|---|---|---|---|
| Normalised variance | 38 of 40 | 38 of 40 | 38 of 40 | 6 of 8 | 32 of 32 |
| Ranker, 5 folds | 34 of 40 | 33 of 40 | 33 of 40 | 4 of 8 | 29 of 32 |
| Ranker, whole days held out | 34 of 40 | 33 of 40 | 33 of 40 | 5 of 8 | 28 of 32 |

Volumes where the optimum is not a fixed point: normalised variance: vol_16, vol_17; ranker with 5 folds: vol_10, vol_16, vol_17, vol_35, vol_36, vol_37, vol_38; ranker with whole days held out: vol_10, vol_17, vol_34, vol_35, vol_36, vol_37, vol_38. A finisher using a comparison cannot reliably stop on the optimum in a volume listed here, whatever its search order.

#### (c) End to end: ring finisher with the ranker

The table shows full episodes (all 40 volumes, every start, 50-image budget, episode-weighted). The jump is always the clean cross-probe jump from the 5-fold models; only the finisher's accept rule changes. The clean reference accepts a neighbour when it is sharper by normalised variance and the existing per-axis pair model gives more than 0.2. "Ranker alone" accepts when the ranker's probability exceeds the threshold. "AND ranker" also requires higher normalised variance. Differences are against the clean reference on identical episodes, with a 95% interval from resampling volumes. **The threshold sweep is exploratory**: thresholds were not chosen on training volumes, so the best row is biased upward.

| Accept rule | Ranker trained with | Exact success | Weak 8 volumes | Other 32 | Mean images | Change in exact success, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (normalised variance AND existing pair model above 0.2) | 5 folds | 79.7% | 37.7% | 94.0% | 17.96 | - | - | - |
| Normalised variance alone, no learned veto | - | 83.1% | 47.4% | 95.2% | 18.56 | +3.34 (-0.77 to +8.49) | +0.60 (+0.18 to +1.14) | 5 / 11 |
| Ranker alone, accept above 0.3 | 5 folds | 76.3% | 36.1% | 89.9% | 17.95 | -3.46 (-13.84 to +5.36) | -0.01 (-0.74 to +0.50) | 15 / 7 |
| Ranker alone, accept above 0.5 | 5 folds | 77.2% | 39.0% | 90.1% | 17.52 | -2.58 (-12.57 to +5.84) | -0.43 (-1.42 to +0.24) | 16 / 5 |
| Ranker alone, accept above 0.7 | 5 folds | 77.6% | 39.0% | 90.7% | 17.22 | -2.15 (-9.85 to +5.09) | -0.73 (-1.84 to +0.02) | 15 / 8 |
| Sharper by normalised variance AND ranker, accept above 0.2 | 5 folds | 83.9% | 44.7% | 97.2% | 17.51 | +4.14 (+1.92 to +6.79) | -0.45 (-1.12 to -0.03) | 15 / 0 |
| Sharper by normalised variance AND ranker, accept above 0.5 | 5 folds | 83.3% | 47.3% | 95.5% | 17.16 | +3.52 (+0.11 to +6.59) | -0.80 (-1.83 to -0.09) | 15 / 2 |
| Ranker alone, accept above 0.3 | whole days held out | 77.3% | 39.2% | 90.2% | 17.97 | -2.45 (-12.67 to +5.96) | +0.01 (-0.54 to +0.41) | 16 / 5 |
| Ranker alone, accept above 0.5 | whole days held out | 76.9% | 39.1% | 89.8% | 17.51 | -2.79 (-12.74 to +5.57) | -0.45 (-1.37 to +0.20) | 16 / 5 |
| Ranker alone, accept above 0.7 | whole days held out | 79.2% | 37.0% | 93.5% | 17.21 | -0.58 (-7.05 to +5.13) | -0.75 (-1.84 to -0.01) | 14 / 8 |
| Sharper by normalised variance AND ranker, accept above 0.2 | whole days held out | 82.2% | 42.6% | 95.7% | 17.65 | +2.46 (-0.47 to +5.16) | -0.31 (-0.73 to -0.04) | 15 / 1 |
| Sharper by normalised variance AND ranker, accept above 0.5 | whole days held out | 82.1% | 46.0% | 94.4% | 17.22 | +2.36 (-0.65 to +5.03) | -0.73 (-1.64 to -0.10) | 15 / 3 |

Best day-held-out row: Sharper by normalised variance AND ranker, accept above 0.2 gives 82.2% exact success at 17.65 images, +2.46 points against the clean reference (95% interval -0.47 to +5.16). If the interval includes zero, the ranker is not a demonstrated improvement to the finish. Rows trained with 5 folds that beat their day-held-out twin show session memorisation, not a better comparison.

The next table repeats two rows with the jump also taken from day-held-out models, so nothing in the controller has seen the test day.

| Accept rule | Ranker trained with | Exact success | Weak 8 volumes | Other 32 | Mean images | Change in exact success, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference, everything day-held-out | whole days held out | 74.3% | 26.9% | 90.4% | 19.09 | -5.44 (-9.21 to -2.22) | +1.13 (+0.72 to +1.55) | 3 / 20 |
| Ranker alone, accept above 0.5, jump also day-held-out (difference is against the day-held-out reference) | whole days held out | 76.3% | 38.0% | 89.4% | 18.94 | +2.04 (-7.70 to +10.04) | -0.15 (-0.95 to +0.43) | 18 / 6 |
| Sharper AND ranker, accept above 0.5, jump also day-held-out (difference is against the day-held-out reference) | whole days held out | 79.1% | 41.1% | 92.0% | 18.50 | +4.79 (+0.80 to +9.16) | -0.59 (-1.30 to -0.07) | 18 / 3 |

This is the strictest version of the comparison. The first row's difference (if present) is against the 5-fold clean reference.

The next table shows exact success per problem volume for the reference and for the ranker at threshold 0.5.

| Volume | Clean reference | Ranker alone, 5 folds | Ranker alone, days held out | Sharper AND ranker, 5 folds | Sharper AND ranker, days held out |
|---|---|---|---|---|---|
| vol_14 | 20.1% | 31.1% | 27.7% | 25.7% | 21.5% |
| vol_16 | 0.0% | 30.5% | 29.6% | 28.4% | 24.8% |
| vol_17 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| vol_21 | 49.8% | 56.9% | 69.1% | 62.3% | 61.5% |
| vol_22 | 75.4% | 99.9% | 95.6% | 85.7% | 85.7% |
| vol_24 | 70.4% | 100.0% | 100.0% | 89.4% | 89.4% |
| vol_36 | 72.7% | 0.0% | 0.0% | 76.8% | 76.8% |
| vol_38 | 28.1% | 0.0% | 0.0% | 28.1% | 28.1% |

A volume that improves only in a 5-fold column is being recognised from its same-day sibling, not judged better.

#### (d) Which features carry the comparison?

The table compares rankers trained the same way (5 folds only) on one feature group at a time. The single-group rankers see only the feature difference between the two images plus the move, not the first image's own features. Accuracy is the adjacent-pair accuracy of part (a); the last column is the fixed-point count of part (b).

| Inputs | Pair accuracy, all volumes | Weak 8 | The six problem volumes | Other 32 | Optimum is a fixed point (volumes) |
|---|---|---|---|---|---|
| Normalised variance sign (no learning) | 83.1% | 67.2% | 64.2% | 87.1% | 38 of 40 |
| All clean features (anchor image, difference, offset) | 94.9% | 85.4% | 82.5% | 97.2% | 33 of 40 |
| Spectrum shape only (20 radial band differences, mean removed) | 88.5% | 78.8% | 75.7% | 90.9% | 28 of 40 |
| Spectrum ellipse only (16 angular harmonic differences) | 61.7% | 61.9% | 65.1% | 61.7% | 4 of 40 |
| Two scalars only (cut-off frequency and normalised variance differences) | 84.1% | 69.1% | 65.8% | 87.8% | 30 of 40 |

The group whose row is closest to the all-features row carries the comparison. The spectrum-shape group cannot use overall gain or brightness by construction, so if it holds up on the six problem volumes it is the safest input for a finisher. This ablation was not repeated with whole days held out.

#### (e) vol_16 and vol_17: read with care

vol_16 and vol_17 were recorded on the same day and sit in different folds. Under the 5 folds, the ranker that scores vol_16 was trained on vol_17 and the other way round, so it can learn that day's peculiar behaviour (there, normalised variance rises away from the optimum) and look good without having learned a general comparison. Pair accuracy near the optimum: vol_16 normalised variance 54.3%, ranker 5 folds 74.7%, ranker with the day held out 78.4%; vol_17 normalised variance 50.0%, ranker 5 folds 71.0%, ranker with the day held out 73.5%. End to end (ranker alone, threshold 0.5): vol_16 30.5% with 5 folds against 29.6% with the day held out; vol_17 0.0% against 0.0%; the clean reference gets 0.0% and 0.0%. The day-held-out number is the one to trust. Holding the day out removes both siblings from training, so it is also the harshest test: no other session in the data is known to behave like this one.

**Not tested.** Using the ranker's diagonal and two-step comparisons in the finisher (the diagonal tables are saved but unused); choosing the threshold on training volumes; calibration of the probabilities; budgets other than 50 images. The ranker was trained only on first images within 3 steps of the optimum, so its answers further out are extrapolation.

### Tracking every image's relative score: comparison-graph finish (J09)

This finish answers the question "can we track every image's relative score instead of comparing only with the current best?". After the jump, each new image is compared with every finish image one step or one diagonal away, using the learned clean ranker; each comparison adds to one image's score and subtracts from the other's. The controller treats the highest-scoring position as its best, images that position's missing neighbours, and stops when all six are imaged. "Sharpness vote" adds a fixed bonus to whichever image of a pair has the higher normalised variance. The reference row is the simpler rule from the grid (move to a neighbour when it is sharper AND the ranker agrees). Exploratory sweep.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs the sharper-AND-ranker ring, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Ring: sharper AND ranker agrees above 0.2 (from the grid) | 83.9% | 79.1% | 44.7% | 97.2% | 17.51 | 83.3% | reference | +0.00 |
| Comparison graph, sharpness vote weight 0.0 | 68.3% | 58.4% | 31.6% | 80.8% | 16.68 | 68.2% | -15.5 (-25.8 to -6.5) | -0.83 |
| Comparison graph, sharpness vote weight 0.0, then best 1 diagonal(s) | 72.8% | 66.7% | 36.2% | 85.2% | 17.95 | 72.0% | -11.1 (-20.7 to -2.6) | +0.44 |
| Comparison graph, sharpness vote weight 0.0, then best 2 diagonal(s) | 74.8% | 70.1% | 38.8% | 87.0% | 19.08 | 73.6% | -9.1 (-18.8 to -0.5) | +1.57 |
| Comparison graph, sharpness vote weight 0.5 | 69.2% | 59.7% | 32.1% | 81.9% | 16.72 | 69.1% | -14.6 (-24.8 to -5.7) | -0.79 |
| Comparison graph, sharpness vote weight 0.5, then best 1 diagonal(s) | 73.5% | 67.7% | 36.5% | 86.1% | 17.97 | 72.7% | -10.4 (-19.8 to -2.1) | +0.46 |
| Comparison graph, sharpness vote weight 0.5, then best 2 diagonal(s) | 75.2% | 71.2% | 38.7% | 87.6% | 19.10 | 74.0% | -8.7 (-18.2 to -0.3) | +1.59 |
| Comparison graph, sharpness vote weight 1.0 | 70.9% | 60.8% | 32.8% | 83.8% | 16.77 | 70.7% | -13.0 (-23.0 to -4.5) | -0.74 |
| Comparison graph, sharpness vote weight 1.0, then best 1 diagonal(s) | 75.1% | 68.8% | 37.1% | 88.0% | 18.03 | 74.3% | -8.8 (-17.7 to -0.9) | +0.52 |
| Comparison graph, sharpness vote weight 1.0, then best 2 diagonal(s) | 76.8% | 72.2% | 39.1% | 89.6% | 19.16 | 75.5% | -7.1 (-15.9 to +0.7) | +1.65 |
| Comparison graph, sharpness vote weight 2.0 | 71.2% | 60.9% | 33.9% | 83.9% | 16.81 | 71.1% | -12.6 (-22.2 to -4.6) | -0.70 |
| Comparison graph, sharpness vote weight 2.0, then best 1 diagonal(s) | 75.1% | 68.4% | 37.5% | 87.9% | 18.09 | 74.4% | -8.7 (-17.4 to -1.1) | +0.58 |
| Comparison graph, sharpness vote weight 2.0, then best 2 diagonal(s) | 76.7% | 71.7% | 39.2% | 89.4% | 19.24 | 75.4% | -7.2 (-15.7 to +0.3) | +1.73 |
| Comparison graph, sharpness vote weight 4.0 | 73.3% | 60.9% | 35.6% | 86.1% | 16.78 | 73.2% | -10.6 (-18.0 to -4.9) | -0.73 |
| Comparison graph, sharpness vote weight 4.0, then best 1 diagonal(s) | 76.6% | 67.5% | 34.1% | 91.0% | 18.16 | 75.9% | -7.3 (-13.7 to -1.7) | +0.65 |
| Comparison graph, sharpness vote weight 4.0, then best 2 diagonal(s) | 77.2% | 70.9% | 36.6% | 91.0% | 19.40 | 75.9% | -6.7 (-13.6 to -0.4) | +1.89 |

If no graph row beats the ring row at similar images, pooling all pairwise comparisons adds nothing beyond comparing with the current best, and the simpler rule should be kept. Not tested: using the stage-1 probe images in the graph (they are two steps apart, outside the offsets the ranker was tabulated for).

### Finish rules, fourth round: diagonals that need the ranker's agreement (J15)

All rows use the difference-only jump. In the earlier grids a diagonal test moved whenever the diagonal neighbour was sharper, which undid the ranker's gain on vol_16. Here a diagonal move also needs the ranker's agreement. The ranker's threshold is swept as well, because the ranker blocks correct moves in vol_38 and vol_10. Exploratory sweep; the days-held-out column is the safer guide.

| Finish rule | Exact success / mean images (5 folds) | Exact success / mean images (days held out) | Weak 8 | Other 32 | Exact at 25 images | vol_16 | vol_38 | vol_10 | Change vs candidate C, points (95% interval) |
|---|---|---|---|---|---|---|---|---|---|
| Sharper AND ranker above 0.2 (candidate C) | 84.4% / 17.47 | 80.6% / 18.46 | 47.0% | 97.2% | 84.0% | 29% | 33% | 43% | reference |
| Sharper AND ranker above 0.02 | 83.3% / 17.98 | 80.8% / 18.92 | 43.2% | 97.0% | 82.7% | 0% | 33% | 88% | -1.1 (-3.7 to +1.3) |
| Sharper AND ranker above 0.05 | 83.5% / 17.77 | 81.6% / 18.77 | 43.7% | 97.0% | 82.9% | 0% | 33% | 64% | -0.9 (-3.3 to +1.0) |
| Sharper AND ranker above 0.1 | 83.7% / 17.71 | 82.1% / 18.68 | 44.8% | 96.9% | 83.2% | 0% | 33% | 48% | -0.8 (-3.0 to +1.0) |
| Sharper AND ranker above 0.35 | 83.6% / 17.25 | 80.9% / 18.27 | 49.0% | 95.4% | 83.1% | 36% | 33% | 17% | -0.8 (-3.6 to +0.9) |
| Sharper AND ranker above 0.5 | 83.3% / 17.11 | 80.4% / 18.00 | 48.9% | 95.0% | 82.8% | 30% | 33% | 20% | -1.1 (-4.0 to +0.7) |
| Sharper AND ranker above 0.05; best 1 diagonal test(s) that also need the ranker (above 0.05) | 84.2% / 18.84 | 82.4% / 19.95 | 43.8% | 97.9% | 83.5% | 0% | 33% | 64% | -0.3 (-2.8 to +2.0) |
| Sharper AND ranker above 0.05; best 2 diagonal test(s) that also need the ranker (above 0.05) | 84.4% / 20.02 | 82.6% / 21.06 | 43.8% | 98.1% | 83.7% | 0% | 33% | 64% | -0.1 (-2.6 to +2.1) |
| Sharper AND ranker above 0.05; best 4 diagonal test(s) that also need the ranker (above 0.05) | 84.9% / 22.13 | 83.6% / 23.25 | 45.7% | 98.2% | 84.1% | 0% | 33% | 64% | +0.5 (-2.1 to +2.7) |
| Sharper AND ranker above 0.1; best 1 diagonal test(s) that also need the ranker (above 0.1) | 84.3% / 18.81 | 82.7% / 19.77 | 44.9% | 97.7% | 83.7% | 0% | 33% | 48% | -0.2 (-2.6 to +1.8) |
| Sharper AND ranker above 0.1; best 2 diagonal test(s) that also need the ranker (above 0.1) | 84.4% / 20.00 | 82.8% / 20.92 | 44.9% | 97.9% | 84.0% | 0% | 33% | 48% | -0.0 (-2.4 to +2.1) |
| Sharper AND ranker above 0.1; best 4 diagonal test(s) that also need the ranker (above 0.1) | 84.8% / 22.09 | 83.5% / 23.01 | 46.1% | 98.0% | 84.3% | 0% | 33% | 48% | +0.4 (-2.0 to +2.4) |
| Sharper AND ranker above 0.2; best 1 diagonal test(s) that also need the ranker (above 0.2) | 85.0% / 18.66 | 81.1% / 19.52 | 47.1% | 97.8% | 84.5% | 29% | 33% | 43% | +0.5 (+0.0 to +1.4) |
| Sharper AND ranker above 0.2; best 2 diagonal test(s) that also need the ranker (above 0.2) | 85.4% / 19.79 | 81.3% / 20.70 | 48.3% | 98.1% | 84.9% | 40% | 33% | 43% | +1.0 (+0.2 to +2.1) |
| Sharper AND ranker above 0.2; best 4 diagonal test(s) that also need the ranker (above 0.2) | 85.7% / 22.01 | 81.9% / 22.81 | 49.2% | 98.2% | 85.2% | 40% | 33% | 43% | +1.3 (+0.4 to +2.5) |
| Sharper AND ranker above 0.2; best 1 diagonal(s) needing the ranker above 0.5 | 85.0% / 18.50 | 81.1% / 19.50 | 47.1% | 97.8% | 84.5% | 29% | 33% | 43% | +0.5 (+0.0 to +1.4) |
| Sharper AND ranker above 0.2; one-sided ring 0.05; best 1 diagonal(s) needing the ranker | 84.7% / 17.67 | 80.6% / 18.80 | 47.1% | 97.5% | 84.3% | 29% | 33% | 32% | +0.3 (-0.4 to +1.2) |
| Sharper AND ranker above 0.2; best 2 diagonal(s) needing the ranker above 0.5 | 85.1% / 19.57 | 81.6% / 20.59 | 47.1% | 98.1% | 84.6% | 29% | 33% | 43% | +0.7 (+0.0 to +1.6) |
| Sharper AND ranker above 0.2; one-sided ring 0.05; best 2 diagonal(s) needing the ranker | 85.2% / 18.76 | 80.7% / 19.94 | 48.4% | 97.8% | 84.8% | 40% | 33% | 35% | +0.8 (+0.0 to +1.9) |
| Sharper AND ranker above 0.05; one-sided ring 0.05 | 83.2% / 16.86 | 80.8% / 18.05 | 43.8% | 96.6% | 82.7% | 0% | 33% | 39% | -1.2 (-3.5 to +0.6) |
| Sharper AND ranker above 0.05; one-sided ring 0.1 | 82.6% / 16.37 | 80.7% / 17.81 | 43.7% | 95.9% | 82.1% | 0% | 33% | 36% | -1.8 (-4.2 to +0.2) |
| Sharper AND ranker above 0.05; one-sided ring 0.2 | 82.2% / 16.07 | 80.6% / 17.48 | 42.4% | 95.7% | 81.7% | 0% | 33% | 35% | -2.3 (-4.6 to -0.5) |
| Sharper AND ranker above 0.1; one-sided ring 0.05 | 83.5% / 16.77 | 81.3% / 17.97 | 44.9% | 96.6% | 83.0% | 0% | 33% | 31% | -1.0 (-3.2 to +0.8) |
| Sharper AND ranker above 0.1; one-sided ring 0.1 | 82.9% / 16.34 | 81.1% / 17.74 | 44.8% | 95.8% | 82.5% | 0% | 33% | 27% | -1.6 (-3.9 to +0.4) |
| Sharper AND ranker above 0.1; one-sided ring 0.2 | 82.4% / 16.01 | 81.0% / 17.42 | 43.3% | 95.7% | 82.0% | 0% | 33% | 27% | -2.1 (-4.4 to -0.3) |

### A second stencil: all six neighbours judged together (J16)

**Question.** The ring finish looks at the landing and one neighbour at a time. Can one model that sees the landing and all six neighbours together decide better, and so stop sooner? The model gets the six neighbour-minus-landing feature differences (nothing about a single image on its own) and predicts the remaining offset on each axis. It is trained only on positions whose six neighbours are recorded frames, never on synthetic margin frames. The first jump is the difference-only jump. Training rows per model: about 9182 (all positions) or 4000 (positions within 2 steps of the optimum).

**How often the position after the stencil's correction is the optimum** (5 folds):

| Stencil model trained on | Landing | Episodes | Exactly at the optimum after the correction | Within 1 step after |
|---|---|---|---|---|
| all positions with recorded neighbours | landed exactly | 7924 | 31.4% | 96.9% |
| all positions with recorded neighbours | landed 1 step off | 14031 | 20.2% | 90.3% |
| all positions with recorded neighbours | landed 2 or more steps off | 3391 | 16.3% | 64.8% |
| all positions with recorded neighbours | all landings | 25346 | 23.2% | 89.0% |
| positions within 2 steps of the optimum | landed exactly | 7924 | 68.0% | 100.0% |
| positions within 2 steps of the optimum | landed 1 step off | 14031 | 37.1% | 97.3% |
| positions within 2 steps of the optimum | landed 2 or more steps off | 3391 | 20.7% | 64.2% |
| positions within 2 steps of the optimum | all landings | 25346 | 44.6% | 93.7% |

**End to end.** The reference is tonight's ranker ring with the same jump (candidate C). A stencil episode costs 8 images to the landing, 6 for the neighbours, and 1 to move to the final position.

| Finish | Exact success / mean images (5 folds) | Exact success / mean images (days held out) | Weak 8 | Other 32 | Exact at 20 images | Exact at 15 images | Change vs reference, points (95% interval) | Images change |
|---|---|---|---|---|---|---|---|---|
| Reference: ranker ring (candidate C) | 84.4% / 17.47 | 80.6% / 18.46 | 47.0% | 97.2% | 82.1% | 75.8% | reference | +0.00 |
| Stencil, one corrective move, stop [model trained on all positions] | 23.2% / 14.88 | 15.2% / 14.88 | 8.1% | 28.3% | 23.2% | 30.8% | -61.3 (-71.5 to -50.5) | -2.59 |
| Stencil, move, repeat the stencil until it predicts no move (at most 3 rounds), stop [model trained on all positions] | 28.3% / 23.10 | 18.7% / 24.48 | 9.7% | 34.7% | 22.8% | 30.8% | -56.1 (-67.9 to -44.0) | +5.63 |
| Stencil; stop if it predicts no move, else move and run the ranker ring [model trained on all positions] | 79.2% / 20.69 | 77.7% / 22.14 | 33.5% | 94.7% | 67.3% | 31.4% | -5.3 (-11.0 to -0.6) | +3.22 |
| Stencil, move, then always run the ranker ring [model trained on all positions] | 79.9% / 20.85 | 78.7% / 22.29 | 32.0% | 96.1% | 67.9% | 31.5% | -4.6 (-9.7 to -0.4) | +3.38 |
| Stencil, one corrective move, stop [model trained near the optimum] | 44.6% / 14.89 | 38.0% / 14.87 | 23.2% | 51.8% | 44.6% | 32.1% | -39.9 (-50.4 to -30.2) | -2.59 |
| Stencil, move, repeat the stencil until it predicts no move (at most 3 rounds), stop [model trained near the optimum] | 55.6% / 20.95 | 47.8% / 22.34 | 30.7% | 64.0% | 44.9% | 32.1% | -28.9 (-42.2 to -17.4) | +3.48 |
| Stencil; stop if it predicts no move, else move and run the ranker ring [model trained near the optimum] | 86.1% / 19.28 | 81.0% / 20.56 | 55.2% | 96.6% | 82.4% | 32.5% | +1.7 (-1.6 to +5.1) | +1.81 |
| Stencil, move, then always run the ranker ring [model trained near the optimum] | 87.8% / 19.57 | 82.3% / 20.82 | 56.5% | 98.4% | 84.0% | 32.7% | +3.3 (+1.3 to +5.7) | +2.10 |

Per-volume exact success, weak volumes (5 folds): vol_14: ring 19%, stencil-stop 5%, stencil+ring 26%; vol_16: ring 29%, stencil-stop 9%, stencil+ring 17%; vol_17: ring 0%, stencil-stop 33%, stencil+ring 0%; vol_21: ring 62%, stencil-stop 3%, stencil+ring 47%; vol_22: ring 82%, stencil-stop 2%, stencil+ring 45%; vol_24: ring 89%, stencil-stop 3%, stencil+ring 100%; vol_36: ring 83%, stencil-stop 2%, stencil+ring 15%; vol_38: ring 33%, stencil-stop 10%, stencil+ring 10%.

Not tested: a stencil model that also sees the six jump probes; choosing between stencil and ring per episode; a stencil with diagonal neighbours.

### Second stencil, follow-up: classifier models and ring-first use (J16b)

Follow-up to the second stencil. Two changes: better stencil models, and a cheaper way to use them. In "ring first" the ranker ring runs as usual; where it wants to stop, all six neighbours are already imaged, so the stencil model gives a second opinion at no cost. Only if it predicts a move does the controller take it and let the ring continue from there. Jump: difference-only. Stencil inputs: neighbour-minus-centre differences only, trained on recorded frames only.

**Stencil decision on held-out volumes** (5 folds):

| Stencil model | Training rows | Says "stay" at the optimum (share of 40 volumes) | Points exactly to the optimum from a position 1 step away (26 positions per volume) |
|---|---|---|---|
| regression, trained within 2 steps | 3875 | 65.0% | 45.1% |
| regression, trained within 3 steps | 7799 | 30.0% | 25.2% |
| classifier, trained within 2 steps | 3875 | 65.0% | 76.1% |
| classifier, trained within 3 steps | 7799 | 57.5% | 74.6% |

**End to end:**

| Finish | Exact success / mean images (5 folds) | Exact success / mean images (days held out) | Weak 8 | Other 32 | Exact at 25 images | Exact at 20 images | Change vs reference, 5 folds: points (95% interval) / images | Change vs reference, days held out: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: ranker ring (candidate C) | 84.4% / 17.47 | 80.6% / 18.46 | 47.0% | 97.2% | 84.0% | 82.1% | reference | reference |
| Stencil at the landing, move, then ranker ring [regression, trained within 2 steps] | 87.8% / 19.57 | 82.3% / 20.82 | 56.5% | 98.4% | 87.4% | 84.0% | +3.3 (+1.3 to +5.7) / +2.10 | +1.7 (-0.9 to +4.3) / +2.36 |
| Stencil at the landing, move, then ranker ring [regression, trained within 3 steps] | 82.7% / 20.85 | 80.1% / 21.79 | 38.9% | 97.5% | 80.9% | 70.9% | -1.8 (-5.6 to +1.2) / +3.38 | -0.4 (-3.1 to +2.0) / +3.33 |
| Stencil at the landing, move, then ranker ring [classifier, trained within 2 steps] | 86.1% / 20.12 | 81.6% / 21.16 | 53.1% | 97.3% | 85.8% | 78.6% | +1.6 (-0.8 to +3.9) / +2.65 | +1.1 (-2.3 to +4.2) / +2.70 |
| Stencil at the landing, move, then ranker ring [classifier, trained within 3 steps] | 83.0% / 20.54 | 80.7% / 21.59 | 41.0% | 97.3% | 82.3% | 74.9% | -1.4 (-6.1 to +2.5) / +3.07 | +0.2 (-3.2 to +3.5) / +3.13 |
| Ranker ring first; stencil as a second opinion where the ring stops (at most 2 corrections) [regression, trained within 2 steps] | 88.3% / 18.25 | 84.8% / 19.89 | 57.1% | 98.9% | 87.1% | 83.6% | +3.9 (+1.5 to +7.4) / +0.78 | +4.3 (+1.2 to +7.7) / +1.43 |
| Ranker ring first; stencil as a second opinion where the ring stops (at most 2 corrections) [regression, trained within 3 steps] | 82.5% / 19.48 | 82.4% / 20.34 | 34.0% | 99.0% | 81.3% | 73.3% | -2.0 (-8.1 to +2.7) / +2.01 | +1.9 (-4.2 to +6.7) / +1.88 |
| Ranker ring first; stencil as a second opinion where the ring stops (at most 2 corrections) [classifier, trained within 2 steps] | 84.8% / 19.24 | 81.1% / 20.89 | 45.5% | 98.2% | 83.9% | 79.2% | +0.4 (-3.1 to +3.7) / +1.77 | +0.5 (-4.3 to +5.3) / +2.43 |
| Ranker ring first; stencil as a second opinion where the ring stops (at most 2 corrections) [classifier, trained within 3 steps] | 78.2% / 20.16 | 77.4% / 21.68 | 19.3% | 98.2% | 77.2% | 73.8% | -6.3 (-14.2 to +0.1) / +2.69 | -3.2 (-9.7 to +2.5) / +3.22 |
| Ranker ring first; stencil second opinion, corrections limited to 1 step per knob [regression, trained within 2 steps] | 88.3% / 18.26 | 84.6% / 19.88 | 57.1% | 98.9% | 87.1% | 83.6% | +3.9 (+1.5 to +7.4) / +0.79 | +4.1 (+1.1 to +7.5) / +1.42 |
| Ranker ring first; stencil second opinion, corrections limited to 1 step per knob [regression, trained within 3 steps] | 82.5% / 19.47 | 82.4% / 20.22 | 34.0% | 99.0% | 81.3% | 73.7% | -2.0 (-8.1 to +2.7) / +2.00 | +1.9 (-4.2 to +6.7) / +1.76 |
| Ranker ring first; stencil second opinion, corrections limited to 1 step per knob [classifier, trained within 2 steps] | 84.8% / 19.24 | 81.1% / 20.89 | 45.5% | 98.2% | 83.9% | 79.2% | +0.4 (-3.1 to +3.7) / +1.77 | +0.5 (-4.3 to +5.3) / +2.43 |
| Ranker ring first; stencil second opinion, corrections limited to 1 step per knob [classifier, trained within 3 steps] | 78.2% / 20.16 | 77.4% / 21.68 | 19.3% | 98.2% | 77.2% | 73.8% | -6.3 (-14.2 to +0.1) / +2.69 | -3.2 (-9.7 to +2.5) / +3.22 |

Per-volume exact success for the row with the best days-held-out result (ring_stencil, reg2; 5 folds), weak volumes and others it changes: vol_14: ring 19% → 19%; vol_16: ring 29% → 78%; vol_17: ring 0% → 0%; vol_21: ring 62% → 71%; vol_22: ring 82% → 100%; vol_24: ring 89% → 100%; vol_27: ring 86% → 100%; vol_30: ring 88% → 100%; vol_36: ring 83% → 83%; vol_38: ring 33% → 36%.

This is a sweep on the evaluation episodes; the days-held-out columns are the safer guide. Not tested: a stencil that also sees diagonal neighbours or the jump probes; the pixel network inside the stencil.

### Second stencil: acquisition-order controls (J16c)

**Why.** The second stencil gave the best feature-only result, and much of its gain was in vol_16, where the ranker's own gain turned out to depend on acquisition order. The stencil compares a centre frame with neighbours that are always in a different acquisition shell, so it cannot be trained order-blind. Three checks instead: where the gain is (raster-ordered volumes cannot benefit from order), what remains when everything is trained on the other protocol, and what the stencil adds on top of the order-blind ranker. All rankers here are difference-only; sharper AND ranker above 0.2; difference-only jump. Exact success / mean images.

| Finish | All 40 (5 folds) | Raster 13 (5 folds) | Shell 27 (5 folds) | All 40 (days held out) | Raster 13 (days held out) | Shell 27 (days held out) | All 40 (other protocol only) | Raster 13 (other protocol only) | Shell 27 (other protocol only) |
|---|---|---|---|---|---|---|---|---|---|
| Ring only (ranker) | 84.3% / 17.53 | 93.2% / 15.94 | 82.4% / 17.86 | 83.0% / 18.46 | 93.5% / 18.31 | 80.8% / 18.49 | 69.6% / 23.00 | 91.0% / 19.61 | 65.1% / 23.72 |
| Ring first, stencil second opinion (ranker) | 88.4% / 18.39 | 93.6% / 16.46 | 87.3% / 18.81 | 86.8% / 19.78 | 95.2% / 19.66 | 85.0% / 19.81 | 73.8% / 23.89 | 93.3% / 20.21 | 69.6% / 24.67 |
| Stencil at the landing, then ring (ranker) | 88.1% / 19.71 | 93.3% / 18.31 | 87.0% / 20.01 | 86.0% / 20.74 | 92.0% / 20.96 | 84.7% / 20.69 | 71.8% / 23.83 | 91.1% / 21.70 | 67.7% / 24.29 |
| Ring only (order-blind ranker) | 85.2% / 17.85 | 98.3% / 16.07 | 82.4% / 18.23 | 83.0% / 18.74 | 94.2% / 18.31 | 80.6% / 18.83 | - | - | - |
| Ring first, stencil second opinion (order-blind ranker) | 88.1% / 18.69 | 98.8% / 16.36 | 85.9% / 19.19 | 86.0% / 20.09 | 96.0% / 19.41 | 83.9% / 20.23 | - | - | - |
| Stencil at the landing, then ring (order-blind ranker) | 89.0% / 20.05 | 97.3% / 18.43 | 87.2% / 20.39 | 86.7% / 20.96 | 94.0% / 21.02 | 85.1% / 20.95 | - | - | - |

**Paired change from adding the stencil second opinion to the ring** (points, 95% interval over volumes / images):

| Ranker in the ring | Training split | All 40 | Raster-ordered 13 | Shell-ordered 27 |
|---|---|---|---|---|
| ranker | 5 folds | +4.2 (+1.6 to +8.1) / +0.87 | +0.4 (+0.0 to +1.1) / +0.52 | +5.0 (+1.9 to +9.1) / +0.94 |
| ranker | days held out | +3.8 (+0.8 to +7.6) / +1.32 | +1.7 (+0.2 to +3.8) / +1.36 | +4.2 (+0.4 to +8.3) / +1.32 |
| ranker | other protocol only | +4.2 (+1.7 to +7.0) / +0.89 | +2.3 (+0.4 to +4.6) / +0.60 | +4.6 (+1.7 to +8.1) / +0.95 |
| order-blind ranker | 5 folds | +2.9 (+1.4 to +4.7) / +0.84 | +0.5 (+0.0 to +1.3) / +0.29 | +3.4 (+1.7 to +5.4) / +0.96 |
| order-blind ranker | days held out | +3.0 (+1.6 to +4.6) / +1.34 | +1.8 (+0.2 to +4.3) / +1.10 | +3.3 (+1.7 to +5.0) / +1.40 |

**Per volume, exact success: ring → ring + stencil.** vol_14: 19% → 19% (5 folds), 18% → 18% (order-blind ranker, day held out), 15% → 15% (other protocol only); vol_16: 29% → 83% (5 folds), 0% → 0% (order-blind ranker, day held out), 0% → 0% (other protocol only); vol_17: 0% → 0% (5 folds), 0% → 0% (order-blind ranker, day held out), 0% → 0% (other protocol only); vol_21: 60% → 70% (5 folds), 42% → 54% (order-blind ranker, day held out), 14% → 26% (other protocol only); vol_22: 82% → 100% (5 folds), 73% → 83% (order-blind ranker, day held out), 21% → 21% (other protocol only); vol_24: 89% → 100% (5 folds), 78% → 87% (order-blind ranker, day held out), 39% → 39% (other protocol only); vol_27: 86% → 100% (5 folds), 88% → 100% (order-blind ranker, day held out), 59% → 60% (other protocol only); vol_30: 88% → 100% (5 folds), 79% → 84% (order-blind ranker, day held out), 25% → 25% (other protocol only); vol_36: 100% → 100% (5 folds), 100% → 100% (order-blind ranker, day held out), 97% → 100% (other protocol only); vol_38: 33% → 36% (5 folds), 96% → 100% (order-blind ranker, day held out), 74% → 99% (other protocol only); vol_10: 17% → 17% (5 folds), 48% → 48% (order-blind ranker, day held out), 14% → 14% (other protocol only).

If the stencil's gain survives in the cross-protocol column for the shell-ordered volumes, it does not come from acquisition order. If it appears only where shell-ordered volumes were in training, treat it as unproven.

## 5. End to end: success against images

### Official-simulator check of the new finishers (J10)

Every number in this report comes from a fast replay that looks up precomputed model outputs. This job checks that shortcut twice for two of the new clean finishers: against the repo's own evaluator with live models, and against the real simulator on real images.

| Controller | Comparison | Exact success (first) | Mean images (first) | Exact success (second) | Mean images (second) | Verdict |
|---|---|---|---|---|---|---|
| Sharper only, full ring | live models, table evaluator, all starts vs fast replay | 83.07% | 18.561 | 83.07% | 18.561 | identical |
| Sharper only, full ring | official simulator vs table evaluator, fold 0, 20 starts per volume (160 episodes) | 83.75% | 17.325 | 83.75% | 17.325 | identical |
| Sharper only, full ring | official simulator vs table evaluator, fold 3, 20 starts per volume (160 episodes) | 85.00% | 19.956 | 85.00% | 19.956 | identical |
| Sharper only + best 2 two-knob diagonals | live models, table evaluator, all starts vs fast replay | 84.47% | 20.746 | 84.47% | 20.746 | identical |
| Sharper only + best 2 two-knob diagonals | official simulator vs table evaluator, fold 0, 20 starts per volume (160 episodes) | 83.75% | 19.725 | 83.75% | 19.725 | identical |
| Sharper only + best 2 two-knob diagonals | official simulator vs table evaluator, fold 3, 20 starts per volume (160 episodes) | 85.62% | 22.062 | 85.62% | 22.062 | identical |

**All checks identical.** Not checked on the real simulator: the one-sided ring and the learned ranker (their models are stored as tables only).

### Success against images: probe pattern × finish × budget (J12)

Probe pattern × finish rule × image budget, all clean, all 40 volumes and every start. Each budget is a true rerun (the controller must return to its best position and stop within the budget).

**Exact success at a 50-image budget / mean images** (5 folds):

| Probe pattern (images to landing) | Sharpness only, full ring | Sharper AND ranker, full ring | Sharper AND ranker, one-sided ring (0.05) | Sharper AND ranker, one-sided ring (0.2) | Sharper AND ranker (0.1) + best diagonal |
|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) (8) | 83.1% / 18.6 | 83.9% / 17.5 | 83.5% / 16.7 | 82.6% / 15.9 | 84.0% / 19.4 |
| +2 focus, ±2 both stigmators (7) | 81.5% / 18.0 | 82.9% / 16.9 | 82.4% / 16.0 | 81.3% / 15.2 | 83.1% / 18.8 |
| ±2 focus, +2 on each stigmator (one-sided) (6) | 78.6% / 17.8 | 79.6% / 16.5 | 79.3% / 15.7 | 78.0% / 14.9 | 80.6% / 18.7 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) (6) | 77.7% / 17.9 | 78.9% / 16.6 | 78.3% / 15.7 | 76.9% / 15.0 | 80.0% / 18.8 |
| four probes moving all three knobs at once (tetrahedron) (6) | 76.8% / 18.0 | 78.7% / 16.6 | 78.2% / 15.8 | 76.5% / 14.9 | 79.4% / 18.9 |
| +2 on each of the three knobs (5) | 75.8% / 17.4 | 78.2% / 16.0 | 77.8% / 15.1 | 76.1% / 14.3 | 79.0% / 18.4 |
| ±2 focus only (4) | 72.5% / 17.7 | 74.0% / 15.9 | 73.8% / 15.0 | 72.2% / 14.3 | 75.7% / 18.8 |
| current cross plus two diagonal stigmator probes (10) | 83.2% / 20.4 | 84.0% / 19.4 | 83.5% / 18.6 | 82.7% / 17.8 | 84.0% / 21.3 |
| ±2 focus, four diagonal stigmator probes (8) | 82.2% / 18.7 | 82.7% / 17.6 | 82.3% / 16.8 | 81.2% / 16.0 | 82.9% / 19.6 |

**Same, with whole acquisition days held out** (main patterns only):

| Probe pattern (images to landing) | Sharpness only, full ring | Sharper AND ranker, full ring | Sharper AND ranker, one-sided ring (0.05) | Sharper AND ranker, one-sided ring (0.2) | Sharper AND ranker (0.1) + best diagonal |
|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) (8) | 77.7% / 20.1 | 79.1% / 19.0 | 77.9% / 18.2 | 77.4% / 17.7 | 81.0% / 21.1 |
| +2 focus, ±2 both stigmators (7) | 74.9% / 19.9 | 76.7% / 18.5 | 75.5% / 17.7 | 74.8% / 17.1 | 79.1% / 20.9 |
| ±2 focus, +2 on each stigmator (one-sided) (6) | 72.3% / 20.1 | 73.5% / 18.4 | 72.4% / 17.6 | 71.9% / 17.0 | 76.7% / 21.1 |
| four probes moving all three knobs at once (tetrahedron) (6) | 73.1% / 19.2 | 74.3% / 17.8 | 72.9% / 17.0 | 72.3% / 16.4 | 76.9% / 20.1 |

**Best exact success at each image budget** (5 folds; the best cell of a sweep is optimistic):

| Budget (images) | Best | Second | Third | Current cross + sharpness-only ring |
|---|---|---|---|---|
| 12 | 64.2%: +2 focus, ±2 both stigmators; Sharper AND ranker, one-sided ring (0.2) | 63.8%: +2 focus, ±2 both stigmators; Sharper AND ranker, one-sided ring (0.05) | 63.6%: +2 focus, ±2 both stigmators; Sharpness only, full ring | 62.6% |
| 15 | 75.2%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, one-sided ring (0.05) | 74.9%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, full ring | 74.9%: ±2 on focus, stig x, stig y (current); Sharpness only, full ring | 74.9% |
| 20 | 81.2%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, full ring | 81.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 81.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, one-sided ring (0.05) | 80.6% |
| 25 | 83.3%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 83.3%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, full ring | 83.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, one-sided ring (0.05) | 82.6% |
| 30 | 83.9%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 83.8%: current cross plus two diagonal stigmator probes; Sharper AND ranker, full ring | 83.8%: current cross plus two diagonal stigmator probes; Sharper AND ranker (0.1) + best diagonal | 82.9% |
| 50 | 84.0%: current cross plus two diagonal stigmator probes; Sharper AND ranker, full ring | 84.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 84.0%: current cross plus two diagonal stigmator probes; Sharper AND ranker (0.1) + best diagonal | 83.1% |

**Success against budget for the current cross and the cheapest useful patterns** (finish: sharper AND ranker, one-sided ring 0.05):

| Probe pattern | 12 images | 15 images | 20 images | 25 images | 30 images | 50 images |
|---|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) | 61.8% | 75.2% | 81.0% | 83.0% | 83.4% | 83.5% |
| +2 focus, ±2 both stigmators | 63.8% | 74.6% | 80.4% | 81.9% | 82.3% | 82.4% |
| ±2 focus, +2 on each stigmator (one-sided) | 61.3% | 71.6% | 77.2% | 78.8% | 79.2% | 79.3% |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 59.8% | 70.1% | 76.0% | 77.6% | 78.2% | 78.3% |
| four probes moving all three knobs at once (tetrahedron) | 59.8% | 69.9% | 76.1% | 77.7% | 78.0% | 78.2% |
| +2 on each of the three knobs | 61.3% | 70.3% | 75.6% | 77.3% | 77.6% | 77.8% |
| ±2 focus only | 56.2% | 66.7% | 71.8% | 73.2% | 73.6% | 73.8% |
| current cross plus two diagonal stigmator probes | 44.2% | 68.1% | 79.6% | 82.5% | 83.4% | 83.5% |
| ±2 focus, four diagonal stigmator probes | 60.4% | 73.4% | 79.7% | 81.7% | 82.2% | 82.3% |

**Weak 8 / other 32 at 50 images** for the current cross under each finish: Sharpness only, full ring: 47.4% / 95.2%; Sharper AND ranker, full ring: 44.7% / 97.2%; Sharper AND ranker, one-sided ring (0.05): 44.9% / 96.7%; Sharper AND ranker, one-sided ring (0.2): 44.8% / 95.5%; Sharper AND ranker (0.1) + best diagonal: 43.9% / 97.6%.

**Does a cheaper probe stage pay?** Paired against the current cross with the same finish (sharper AND ranker, one-sided ring 0.05), 50-image budget:

| Probe pattern | Probe images saved (−) or added (+) | Change in exact success, points (95% interval) | Net change in mean images (95% interval) |
|---|---|---|---|
| +2 focus, ±2 both stigmators | -1 | -1.1 (-1.9 to -0.5) | -0.64 (-0.89 to -0.35) |
| ±2 focus, +2 on each stigmator (one-sided) | -2 | -4.2 (-6.5 to -2.3) | -0.99 (-1.23 to -0.71) |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | -2 | -5.2 (-7.7 to -3.0) | -0.91 (-1.14 to -0.67) |
| four probes moving all three knobs at once (tetrahedron) | -2 | -5.3 (-8.3 to -2.9) | -0.90 (-1.15 to -0.61) |
| +2 on each of the three knobs | -3 | -5.8 (-8.4 to -3.5) | -1.53 (-1.80 to -1.20) |
| ±2 focus only | -4 | -9.8 (-14.2 to -5.8) | -1.60 (-2.03 to -1.16) |
| current cross plus two diagonal stigmator probes | 2 | -0.0 (-0.5 to +0.5) | +1.90 (+1.85 to +1.94) |
| ±2 focus, four diagonal stigmator probes | 0 | -1.3 (-2.1 to -0.5) | +0.14 (+0.07 to +0.21) |

If the net change in images is smaller than the probe images saved, the finish is paying back part of the saving.

### Candidate controllers that combine the findings (J14)

A fixed list of nine controllers that combine tonight's clean findings. Every part is clean (no brightness-level features, no context). "Days held out" means the jump model, the three-way classifier and the ranker were all trained without any volume from the test volume's acquisition day. For comparison: the existing `v2_stencil` (which uses brightness and context) scores 82.6% at 17.3 images under the 5 folds and 80.4% at 18.4 with days held out; the best baseline in the benchmark summary is 78.9%.

| Controller | Exact success / mean images (5 folds) | Exact success / mean images (days held out) | Weak 8 | Other 32 | Exact at 25 images | Exact at 20 images | Exact at 25 images, days held out | Change vs A, 5 folds (points, 95% interval) | Change vs A, days held out |
|---|---|---|---|---|---|---|---|---|---|
| A. Clean reference (full-image jump, sharper AND old pair check) | 79.7% / 17.96 | 74.3% / 19.09 | 37.7% | 94.0% | 79.0% | 77.1% | 73.6% | reference | reference |
| B. Difference-only jump + sharpness only | 83.6% / 18.45 | 81.0% / 19.53 | 49.0% | 95.4% | 83.2% | 81.5% | 80.5% | +3.9 (-0.1 to +9.1) | +6.7 (+1.2 to +13.7) |
| C. Difference-only jump + sharper AND ranker | 84.4% / 17.47 | 80.6% / 18.46 | 47.0% | 97.2% | 84.0% | 82.1% | 80.1% | +4.7 (+2.4 to +7.4) | +6.3 (+1.5 to +11.1) |
| D. C + one-sided ring (0.05) | 84.0% / 16.60 | 79.9% / 17.75 | 47.1% | 96.5% | 83.6% | 81.8% | 79.5% | +4.2 (+1.7 to +7.1) | +5.6 (+0.6 to +10.6) |
| E. C + one-sided ring (0.2) | 83.3% / 15.81 | 79.5% / 17.21 | 46.9% | 95.8% | 83.0% | 81.3% | 79.2% | +3.6 (+0.8 to +6.6) | +5.2 (+0.2 to +10.4) |
| F. C + best diagonal test | 84.1% / 19.38 | 81.2% / 20.13 | 43.7% | 97.9% | 83.6% | 81.7% | 80.7% | +4.4 (+2.3 to +6.8) | +6.9 (+2.0 to +11.9) |
| G. C + one-sided ring (0.05) + best diagonal test | 83.9% / 18.41 | 80.6% / 19.32 | 43.8% | 97.6% | 83.5% | 81.7% | 80.2% | +4.2 (+2.1 to +6.6) | +6.3 (+1.4 to +11.5) |
| H. C + best two diagonal tests | 84.3% / 20.46 | 81.4% / 21.26 | 43.7% | 98.1% | 83.8% | 81.8% | 80.9% | +4.6 (+2.4 to +7.0) | +7.1 (+2.0 to +12.2) |
| I. Difference-only jump + sharpness only + best two diagonal tests | 84.9% / 20.64 | 82.8% / 21.76 | 49.4% | 97.0% | 84.4% | 82.2% | 81.9% | +5.2 (+1.0 to +10.3) | +8.5 (+2.7 to +15.7) |

Per-volume exact success for the weak volumes (5 folds):

| Volume | A | B | C | D | E | F | G | H | I |
|---|---|---|---|---|---|---|---|---|---|
| vol_14 | 20% | 18% | 19% | 20% | 20% | 19% | 20% | 19% | 18% |
| vol_16 | 0% | 0% | 29% | 29% | 31% | 0% | 0% | 0% | 0% |
| vol_17 | 0% | 0% | 0% | 0% | 9% | 0% | 0% | 0% | 0% |
| vol_21 | 50% | 47% | 62% | 62% | 62% | 63% | 62% | 63% | 50% |
| vol_22 | 75% | 81% | 82% | 82% | 82% | 82% | 82% | 82% | 82% |
| vol_24 | 70% | 77% | 89% | 89% | 82% | 89% | 89% | 89% | 77% |
| vol_36 | 73% | 100% | 83% | 83% | 77% | 83% | 83% | 83% | 100% |
| vol_38 | 28% | 95% | 33% | 33% | 33% | 33% | 33% | 33% | 95% |
| vol_10 | 41% | 100% | 43% | 30% | 26% | 45% | 36% | 45% | 100% |
| vol_27 | 84% | 86% | 86% | 86% | 86% | 100% | 100% | 100% | 100% |
| vol_30 | 86% | 77% | 88% | 88% | 88% | 88% | 88% | 88% | 77% |
| vol_32 | 86% | 89% | 95% | 95% | 95% | 96% | 96% | 100% | 100% |

These candidates were chosen after looking at the sweeps on the same episodes, so the 5-fold column is optimistic; the days-held-out column is less so, because nothing was tuned on it.

### Final frontier of the quirk-controlled parts (J22)

Every part here passed tonight's controls: the jump sees only differences between images; the ranker is difference-only and trained order-blind (in shell-ordered volumes only on frame pairs inside one acquisition shell); the stencil's gain was confirmed with cross-protocol training. No brightness-level features, no context, no edge inference. The jump itself has no order-blind version (see the quirks section). For comparison: the existing `v2_stencil` scores 82.6% at 17.3 images (5 folds) with brightness and context features; the best baseline in the benchmark summary is 78.9%.

**Six probes (current cross), 8 images to landing. Exact success / mean images, 50-image budget:**

| Finish | All 40 (5 folds) | Raster-ordered 13 (5 folds) | Shell-ordered 27 (5 folds) | All 40 (days held out) | Raster-ordered 13 (days held out) | Shell-ordered 27 (days held out) | Weak 8 (5 folds) | Other 32 (5 folds) |
|---|---|---|---|---|---|---|---|---|
| Sharpness only | 83.6% / 18.45 | 98.6% / 16.13 | 80.4% / 18.95 | 81.0% / 19.53 | 94.1% / 18.64 | 78.3% / 19.71 | 49.0% | 95.4% |
| Sharper AND order-blind ranker | 85.2% / 17.85 | 98.3% / 16.07 | 82.4% / 18.23 | 83.0% / 18.74 | 94.2% / 18.31 | 80.6% / 18.83 | 50.2% | 97.1% |
| Sharper AND order-blind ranker, one-sided ring | 84.4% / 16.93 | 95.3% / 15.28 | 82.1% / 17.29 | 82.3% / 17.99 | 92.5% / 17.77 | 80.1% / 18.04 | 50.3% | 96.0% |
| Sharper AND order-blind ranker + stencil second opinion | 88.1% / 18.69 | 98.8% / 16.36 | 85.9% / 19.19 | 86.0% / 20.09 | 96.0% / 19.41 | 83.9% / 20.23 | 55.9% | 99.1% |
| Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.8% / 18.69 | 95.8% / 16.35 | 86.0% / 19.19 | 86.1% / 20.00 | 95.4% / 19.38 | 84.1% / 20.13 | 56.0% | 98.6% |
| Sharpness only + stencil second opinion | 86.5% / 19.50 | 99.2% / 16.76 | 83.7% / 20.09 | 83.2% / 21.44 | 99.1% / 20.81 | 79.8% / 21.58 | 52.9% | 97.9% |

**Five probes (one focus probe dropped), 7 images to landing. Exact success / mean images, 50-image budget:**

| Finish | All 40 (5 folds) | Raster-ordered 13 (5 folds) | Shell-ordered 27 (5 folds) | All 40 (days held out) | Raster-ordered 13 (days held out) | Shell-ordered 27 (days held out) | Weak 8 (5 folds) | Other 32 (5 folds) |
|---|---|---|---|---|---|---|---|---|
| Sharpness only | 82.4% / 17.80 | 97.4% / 15.59 | 79.2% / 18.28 | 78.4% / 19.01 | 92.4% / 17.91 | 75.4% / 19.25 | 46.9% | 94.5% |
| Sharper AND order-blind ranker | 84.2% / 17.12 | 98.1% / 15.43 | 81.2% / 17.48 | 80.8% / 18.11 | 93.3% / 17.47 | 78.1% / 18.24 | 47.9% | 96.5% |
| Sharper AND order-blind ranker, one-sided ring | 83.4% / 16.21 | 95.2% / 14.67 | 80.9% / 16.54 | 79.9% / 17.38 | 91.6% / 16.95 | 77.4% / 17.48 | 48.3% | 95.3% |
| Sharper AND order-blind ranker + stencil second opinion | 87.9% / 18.03 | 98.7% / 15.73 | 85.6% / 18.53 | 85.2% / 19.71 | 95.6% / 18.60 | 83.0% / 19.94 | 55.3% | 99.0% |
| Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.6% / 18.01 | 95.8% / 15.69 | 85.8% / 18.51 | 85.2% / 19.62 | 95.0% / 18.57 | 83.1% / 19.84 | 55.7% | 98.4% |
| Sharpness only + stencil second opinion | 86.1% / 18.93 | 98.8% / 16.28 | 83.4% / 19.50 | 82.3% / 21.11 | 98.9% / 20.17 | 78.8% / 21.31 | 52.5% | 97.5% |

**Exact success by image budget** (all 40 volumes):

| Probes | Finish | 50 images (5 folds) | 25 images (5 folds) | 20 images (5 folds) | 15 images (5 folds) | 50 images (days held out) | 25 images (days held out) |
|---|---|---|---|---|---|---|---|
| Six probes (current cross) | Sharpness only | 83.6% | 83.2% | 81.5% | 75.5% | 81.0% | 80.5% |
| Six probes (current cross) | Sharper AND order-blind ranker | 85.2% | 84.8% | 83.1% | 77.0% | 83.0% | 82.7% |
| Six probes (current cross) | Sharper AND order-blind ranker, one-sided ring | 84.4% | 84.1% | 82.4% | 76.9% | 82.3% | 82.0% |
| Six probes (current cross) | Sharper AND order-blind ranker + stencil second opinion | 88.1% | 87.4% | 84.3% | 76.5% | 86.0% | 83.2% |
| Six probes (current cross) | Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.8% | 87.4% | 84.0% | 76.3% | 86.1% | 83.2% |
| Six probes (current cross) | Sharpness only + stencil second opinion | 86.5% | 85.5% | 81.1% | 74.9% | 83.2% | 79.0% |
| Five probes (one focus probe dropped) | Sharpness only | 82.4% | 82.1% | 80.4% | 74.5% | 78.4% | 77.7% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker | 84.2% | 83.8% | 82.3% | 76.6% | 80.8% | 80.3% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker, one-sided ring | 83.4% | 83.1% | 81.7% | 76.4% | 79.9% | 79.5% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker + stencil second opinion | 87.9% | 87.2% | 84.3% | 68.4% | 85.2% | 82.0% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.6% | 87.2% | 84.3% | 68.2% | 85.2% | 82.1% |
| Five probes (one focus probe dropped) | Sharpness only + stencil second opinion | 86.1% | 85.0% | 80.9% | 65.7% | 82.3% | 77.8% |

**Paired differences, 50-image budget, 5 folds / days held out** (points with 95% interval over volumes, then images):

| Comparison | 5 folds | Days held out |
|---|---|---|
| Order-blind ranker vs sharpness only (six probes) | +1.6 (+0.4 to +2.7) / -0.60 | +2.0 (-0.3 to +3.9) / -0.78 |
| One-sided ring vs full ring (six probes, ranker) | -0.8 (-2.3 to +0.1) / -0.92 | -0.7 (-1.9 to +0.1) / -0.75 |
| Stencil second opinion vs none (six probes, ranker) | +2.9 (+1.4 to +4.7) / +0.84 | +3.0 (+1.6 to +4.6) / +1.34 |
| Stencil second opinion vs none (six probes, ranker, one-sided ring) | +3.3 (+1.8 to +5.1) / +1.76 | +3.8 (+2.2 to +5.5) / +2.01 |
| Five probes vs six (ranker) | -1.0 (-1.7 to -0.5) / -0.73 | -2.2 (-3.5 to -1.2) / -0.63 |
| Five probes vs six (ranker + stencil) | -0.2 (-0.7 to +0.1) / -0.66 | -0.8 (-1.6 to -0.2) / -0.38 |
| Five probes vs six (ranker, one-sided ring + stencil) | -0.2 (-0.7 to +0.2) / -0.68 | -0.9 (-1.7 to -0.2) / -0.38 |

**Ten lowest volumes for "ranker + stencil second opinion" (5 folds / day held out):** vol_16 0% / 0%; vol_17 0% / 0%; vol_14 19% / 18%; vol_21 67% / 54%; vol_10 84% / 48%; vol_30 89% / 84%; vol_24 92% / 87%; vol_34 98% / 97%; vol_22 99% / 83%; vol_15 99% / 99%.

The finishers and thresholds were chosen from earlier sweeps on these same episodes, so the 5-fold columns are somewhat optimistic. Not checked on the real simulator (the models exist only as tables).

## 6. Raw pixels (GPU track)

### Raw-pixel image comparison (GPU)

A small convolutional network (about 1 million weights) is shown the same 256x256 window of two frames, A and a nearby frame B, plus the move between them, and answers one question: is B closer to the optimum than A? Each window is rescaled to zero mean and unit variance on its own, so absolute brightness and gain cannot be used. Nothing else is an input: no magnification, no volume identity, no absolute position. Only recorded frames are used. Training pairs: A within 3 steps of the optimum on every axis, B one step away on an axis, one step on two axes, or two steps on an axis; pairs at equal distance are dropped. All numbers below are on volumes the network never saw, using the weights at the end of training (no selection on the held-out data).

**Status:** 14 of 14 splits finished (lso_08-27, cv5_f0, lso_08-24, cv5_f1, cv5_f2, cv5_f3, cv5_f4, xp_raster, ob_lso_08-24, ob_lso_08-27, ob_cv5_f0, lso_10-31, lso_10-08, lso_10-29). 

The first table shows how much training each split got (each split has a hard time cap).

| Split | Held-out volumes | Training pairs | Passes over the training pairs | Training minutes | Pairs per second | Stopped by | Training accuracy at the end |
|---|---|---|---|---|---|---|---|
| lso_08-27 | vol_16, vol_17 | 199164 | 7.5 | 30.0 | 831 | time cap | 98.2% |
| cv5_f0 | 8 volumes | 170100 | 8.7 | 30.0 | 825 | time cap | 98.9% |
| lso_08-24 | vol_14, vol_15 | 198576 | 7.4 | 30.0 | 818 | time cap | 97.8% |
| cv5_f1 | 8 volumes | 167748 | 8.8 | 30.0 | 819 | time cap | 98.7% |
| cv5_f2 | 8 volumes | 167748 | 8.8 | 30.0 | 823 | time cap | 98.6% |
| cv5_f3 | 8 volumes | 167454 | 9.1 | 30.0 | 844 | time cap | 98.8% |
| cv5_f4 | 8 volumes | 168630 | 8.1 | 26.6 | 857 | time cap | 97.6% |
| xp_raster | 27 volumes | 57876 | 12.0 | 13.4 | 862 | epoch limit | 98.8% |
| ob_lso_08-24 | vol_14, vol_15 | 127476 | 12.0 | 29.8 | 855 | epoch limit | 94.5% |
| ob_lso_08-27 | vol_16, vol_17 | 127476 | 12.0 | 29.5 | 862 | epoch limit | 98.0% |
| ob_cv5_f0 | 8 volumes | 104100 | 12.0 | 24.2 | 860 | epoch limit | 97.9% |
| lso_10-31 | 9 volumes | 159768 | 9.7 | 30.0 | 863 | time cap | 98.0% |
| lso_10-08 | 7 volumes | 171024 | 9.1 | 30.0 | 862 | time cap | 98.4% |
| lso_10-29 | 7 volumes | 171024 | 9.1 | 30.0 | 862 | time cap | 98.9% |

Measured training speed: about 846 image pairs per second on the RTX 4070 laptop GPU (mixed precision, frames held in main memory).

The next table compares the network with the plain sharpness score (log normalised variance: pick the sharper frame) on held-out volumes. "Near the optimum" means adjacent pairs along one axis where A is at most one step from the optimum on every axis (162 pairs per volume). "Same shell" means pairs whose two frames are equally far from the optimum on their worst axis but differ in total distance.

| Split | Held-out volumes | Near the optimum: network | Near the optimum: sharpness | All pairs: network | All pairs: sharpness | Same shell: network | Same shell: sharpness | Optimum beats all 6 neighbours: network | Optimum beats all 6 neighbours: sharpness |
|---|---|---|---|---|---|---|---|---|---|
| lso_08-27 | 2 | 75.9% | 52.2% | 85.0% | 49.6% | 75.0% | 69.1% | 1 of 2 | 0 of 2 |
| cv5_f0 | 8 | 93.4% | 82.9% | 93.9% | 70.9% | 90.8% | 74.4% | 8 of 8 | 7 of 8 |
| lso_08-24 | 2 | 95.7% | 87.3% | 92.0% | 74.4% | 85.0% | 72.2% | 2 of 2 | 2 of 2 |
| cv5_f1 | 8 | 93.5% | 86.7% | 91.6% | 77.4% | 86.9% | 67.9% | 7 of 8 | 8 of 8 |
| cv5_f2 | 8 | 94.2% | 84.4% | 94.5% | 74.1% | 94.8% | 73.4% | 7 of 8 | 8 of 8 |
| cv5_f3 | 8 | 93.4% | 84.1% | 95.3% | 67.7% | 92.7% | 71.1% | 7 of 8 | 7 of 8 |
| cv5_f4 | 8 | 96.3% | 77.6% | 92.6% | 65.9% | 87.9% | 67.2% | 6 of 8 | 8 of 8 |
| xp_raster | 27 | 90.7% | 79.9% | 87.7% | 67.1% | 84.0% | 68.8% | 26 of 27 | 25 of 27 |
| ob_lso_08-24 | 2 | 94.4% | 87.3% | 91.6% | 74.4% | 83.9% | 72.2% | 2 of 2 | 2 of 2 |
| ob_lso_08-27 | 2 | 73.8% | 52.2% | 85.1% | 49.6% | 76.0% | 69.1% | 1 of 2 | 0 of 2 |
| ob_cv5_f0 | 8 | 93.5% | 82.9% | 93.0% | 70.9% | 89.9% | 74.4% | 5 of 8 | 7 of 8 |
| lso_10-31 | 9 | 94.8% | 80.2% | 96.2% | 68.4% | 93.4% | 64.5% | 5 of 9 | 9 of 9 |
| lso_10-08 | 7 | 92.5% | 81.2% | 89.0% | 59.5% | 91.2% | 70.8% | 5 of 7 | 7 of 7 |
| lso_10-29 | 7 | 92.0% | 84.1% | 90.7% | 75.9% | 84.0% | 71.4% | 6 of 7 | 7 of 7 |

How to read it: 50% is a coin flip. If the network is well above the sharpness score on a split, raw pixels carry information that the sharpness score misses there. The last two columns are what a controller needs to stop correctly: at the optimum, none of the six neighbours may look closer.

The last table gives the same numbers per held-out volume. "Neighbours that point back" counts how many of the six neighbours of the optimum correctly say the optimum is closer.

| Split | Volume | Near the optimum: network | Near the optimum: sharpness | Same shell: network | Same shell: sharpness | Optimum beats all 6 neighbours: network | Optimum beats all 6 neighbours: sharpness | Neighbours that point back: network | Neighbours that point back: sharpness |
|---|---|---|---|---|---|---|---|---|---|
| lso_08-27 | vol_16 (weak) | 74.1% | 54.3% | 75.4% | 68.3% | yes | no | 6 of 6 | 4 of 6 |
| lso_08-27 | vol_17 (weak) | 77.8% | 50.0% | 74.6% | 69.8% | no (1 of 6 neighbours look closer) | no | 5 of 6 | 3 of 6 |
| cv5_f0 | vol_01 | 100.0% | 96.3% | 98.3% | 84.7% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_02 | 100.0% | 90.1% | 98.4% | 75.1% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_05 | 100.0% | 100.0% | 99.1% | 78.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_09 | 96.9% | 85.2% | 90.3% | 75.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_16 (weak) | 65.4% | 54.3% | 75.3% | 68.3% | yes | no | 6 of 6 | 4 of 6 |
| cv5_f0 | vol_20 | 100.0% | 91.4% | 93.6% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_28 | 91.4% | 91.4% | 85.1% | 79.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_39 | 93.8% | 54.9% | 86.4% | 60.5% | yes | yes | 6 of 6 | 6 of 6 |
| lso_08-24 | vol_14 (weak) | 93.8% | 74.7% | 78.2% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| lso_08-24 | vol_15 | 97.5% | 100.0% | 91.9% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_11 | 100.0% | 87.0% | 98.5% | 64.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_12 | 96.3% | 85.8% | 66.4% | 63.7% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_21 (weak) | 86.4% | 71.0% | 67.0% | 59.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_25 | 88.3% | 84.0% | 83.4% | 73.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_26 | 92.0% | 91.4% | 91.3% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_29 | 92.6% | 91.4% | 93.6% | 61.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_33 | 100.0% | 90.1% | 98.9% | 68.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_37 | 92.6% | 92.6% | 95.8% | 77.3% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| cv5_f2 | vol_04 | 100.0% | 88.9% | 98.0% | 72.2% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_06 | 96.9% | 88.9% | 97.6% | 76.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_18 | 95.7% | 93.2% | 94.4% | 76.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_19 | 98.1% | 97.5% | 97.7% | 77.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_22 (weak) | 88.3% | 66.0% | 95.3% | 59.2% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_24 (weak) | 87.7% | 69.1% | 94.0% | 73.5% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| cv5_f2 | vol_27 | 90.7% | 87.7% | 85.0% | 74.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_35 | 96.3% | 84.0% | 96.3% | 77.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_07 | 91.4% | 96.3% | 97.3% | 83.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_10 | 82.1% | 92.0% | 91.7% | 75.8% | no (4 of 6 neighbours look closer) | yes | 2 of 6 | 6 of 6 |
| cv5_f3 | vol_15 | 100.0% | 100.0% | 97.4% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_17 (weak) | 84.6% | 50.0% | 77.7% | 69.8% | yes | no | 6 of 6 | 3 of 6 |
| cv5_f3 | vol_31 | 97.5% | 87.0% | 91.9% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_32 | 100.0% | 66.7% | 91.1% | 46.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_34 | 93.8% | 93.2% | 96.6% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_40 | 97.5% | 87.7% | 97.6% | 69.7% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_03 | 100.0% | 92.6% | 97.7% | 77.2% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_08 | 95.1% | 79.0% | 80.7% | 72.6% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_13 | 99.4% | 85.8% | 61.0% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_14 (weak) | 92.6% | 74.7% | 77.3% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_23 | 100.0% | 80.2% | 99.0% | 75.6% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_30 | 95.1% | 56.2% | 94.0% | 63.6% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_36 (weak) | 94.4% | 73.5% | 97.7% | 45.5% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| cv5_f4 | vol_38 (weak) | 93.8% | 79.0% | 96.0% | 61.9% | no (4 of 6 neighbours look closer) | yes | 2 of 6 | 6 of 6 |
| xp_raster | vol_14 (weak) | 85.2% | 74.7% | 71.2% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_15 | 94.4% | 100.0% | 90.7% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_16 (weak) | 74.7% | 54.3% | 70.2% | 68.3% | yes | no | 6 of 6 | 4 of 6 |
| xp_raster | vol_17 (weak) | 86.4% | 50.0% | 72.7% | 69.8% | yes | no | 6 of 6 | 3 of 6 |
| xp_raster | vol_18 | 98.1% | 93.2% | 86.6% | 76.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_19 | 100.0% | 97.5% | 96.4% | 77.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_20 | 97.5% | 91.4% | 89.7% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_21 (weak) | 85.2% | 71.0% | 66.9% | 59.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_22 (weak) | 83.3% | 66.0% | 91.6% | 59.2% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_23 | 87.0% | 80.2% | 97.4% | 75.6% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_24 (weak) | 88.9% | 69.1% | 91.4% | 73.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_25 | 85.2% | 84.0% | 75.6% | 73.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_26 | 85.2% | 91.4% | 77.5% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_27 | 89.5% | 87.7% | 82.1% | 74.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_28 | 93.2% | 91.4% | 73.5% | 79.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_29 | 90.7% | 91.4% | 76.4% | 61.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_30 | 90.7% | 56.2% | 85.5% | 63.6% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_31 | 95.7% | 87.0% | 80.5% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_32 | 96.3% | 66.7% | 79.7% | 46.0% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_33 | 98.8% | 90.1% | 92.3% | 68.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_34 | 95.7% | 93.2% | 96.0% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_35 | 89.5% | 84.0% | 95.0% | 77.4% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_36 (weak) | 95.7% | 73.5% | 77.8% | 45.5% | no (1 of 6 neighbours look closer) | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_37 | 89.5% | 92.6% | 92.0% | 77.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_38 (weak) | 89.5% | 79.0% | 87.9% | 61.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_39 | 84.0% | 54.9% | 79.7% | 60.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_40 | 98.8% | 87.7% | 92.3% | 69.7% | yes | yes | 6 of 6 | 6 of 6 |
| ob_lso_08-24 | vol_14 (weak) | 90.1% | 74.7% | 74.3% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| ob_lso_08-24 | vol_15 | 98.8% | 100.0% | 93.6% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| ob_lso_08-27 | vol_16 (weak) | 64.8% | 54.3% | 74.5% | 68.3% | no (1 of 6 neighbours look closer) | no | 5 of 6 | 4 of 6 |
| ob_lso_08-27 | vol_17 (weak) | 82.7% | 50.0% | 77.4% | 69.8% | yes | no | 6 of 6 | 3 of 6 |
| ob_cv5_f0 | vol_01 | 100.0% | 96.3% | 98.4% | 84.7% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_02 | 97.5% | 90.1% | 97.7% | 75.1% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_05 | 100.0% | 100.0% | 99.4% | 78.5% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_09 | 92.6% | 85.2% | 85.5% | 75.4% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_16 (weak) | 72.2% | 54.3% | 75.9% | 68.3% | no (1 of 6 neighbours look closer) | no | 5 of 6 | 4 of 6 |
| ob_cv5_f0 | vol_20 | 100.0% | 91.4% | 93.9% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_28 | 96.9% | 91.4% | 85.8% | 79.5% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_39 | 88.9% | 54.9% | 82.3% | 60.5% | no (4 of 6 neighbours look closer) | yes | 2 of 6 | 6 of 6 |
| lso_10-31 | vol_32 | 100.0% | 66.7% | 91.6% | 46.0% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_33 | 100.0% | 90.1% | 93.4% | 68.5% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_34 | 96.3% | 93.2% | 95.1% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_35 | 90.7% | 84.0% | 90.4% | 77.4% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_36 (weak) | 93.2% | 73.5% | 96.3% | 45.5% | no (3 of 6 neighbours look closer) | yes | 4 of 6 | 6 of 6 |
| lso_10-31 | vol_37 | 90.1% | 92.6% | 95.9% | 77.3% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| lso_10-31 | vol_38 (weak) | 91.4% | 79.0% | 95.0% | 61.9% | no (6 of 6 neighbours look closer) | yes | 0 of 6 | 6 of 6 |
| lso_10-31 | vol_39 | 92.6% | 54.9% | 85.8% | 60.5% | no (3 of 6 neighbours look closer) | yes | 4 of 6 | 6 of 6 |
| lso_10-31 | vol_40 | 98.8% | 87.7% | 97.2% | 69.7% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_18 | 92.0% | 93.2% | 93.6% | 76.5% | no (1 of 6 neighbours look closer) | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_19 | 100.0% | 97.5% | 98.6% | 77.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_20 | 95.7% | 91.4% | 92.8% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_21 (weak) | 86.4% | 71.0% | 65.4% | 59.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_22 (weak) | 84.0% | 66.0% | 92.5% | 59.2% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_23 | 100.0% | 80.2% | 98.9% | 75.6% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_24 (weak) | 89.5% | 69.1% | 96.4% | 73.5% | no (1 of 6 neighbours look closer) | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_25 | 83.3% | 84.0% | 75.8% | 73.5% | yes | yes | 5 of 6 | 6 of 6 |
| lso_10-29 | vol_26 | 92.0% | 91.4% | 90.2% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_27 | 88.3% | 87.7% | 80.4% | 74.3% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_28 | 95.1% | 91.4% | 79.2% | 79.5% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| lso_10-29 | vol_29 | 90.1% | 91.4% | 84.5% | 61.5% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_30 | 98.8% | 56.2% | 92.0% | 63.6% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_31 | 96.3% | 87.0% | 86.2% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |

Splits named `lso_` hold out every volume recorded on one day (`lso_08-27` holds out vol_16 and vol_17 together, the two volumes where the sharpness score rises away from the optimum); splits named `cv5_` are the benchmark's own folds, where a same-day sibling of a held-out volume can be in training. Splits named `xp_` are the cross-protocol control: `xp_raster` trains only on vol_01 to vol_13 (recorded in raster order) and is tested on vol_14 to vol_40 (recorded from the optimum outward); `xp_shell` is the reverse. A network trained in `xp_raster` cannot have learned "recorded earlier means closer", because that is not true in its training volumes. Splits named `ob_` are order-blind: the same held-out volumes as the split named after the prefix, but in the shell-ordered training volumes only pairs inside one acquisition shell are used, where recording order says nothing about distance.

**Caveats.** (1) Standardising each window removes brightness and gain, but not everything that changes with acquisition time: the noise level or a slow contrast change could still differ between frames taken early and late, and in vol_14 to vol_40 the frames were taken from the optimum outward. The network could in principle read that instead of focus. The "same shell" columns are the only control here: those pairs compare frames from the same acquisition shell, so a high score there cannot come from shell order alone (order within a shell is not controlled). (2) Each split is trained once with one random seed and a hard time cap, so differences of a few points between splits are not meaningful. (3) Training windows are turned by 180 degrees at random, not mirrored: mirroring would reverse the direction of astigmatism streaks relative to the move d. (4) This section measures pair decisions only. Whether they raise end-to-end success is tested where the saved tables (`out/g01_pixrank/crit_<split>_<volume>.npz`, key `pp_cnn`) are replayed in a controller.

### The pixel network as the finish criterion, end to end (J13)

The pixel network from the GPU job replaces the comparison in the six-neighbour finish. "Alone" means a neighbour is accepted when the network says it is closer to the optimum, whether or not it is sharper. The jump is the difference-only jump. Each row is computed on the volumes that have every table the rule needs (the count is in the row); the change column compares with the reference on the same volumes. "ORDER-BLIND" models were trained, in the shell-ordered volumes, only on frame pairs inside one acquisition shell, so they cannot have learned that earlier frames are closer.

**5 folds:**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 40 | 84.4% | 87.3% | 47.0% | 97.2% | 17.47 | 84.0% | reference |
| Sharpness only | 40 | 83.6% | 87.4% | 49.0% | 95.4% | 18.45 | 83.2% | -0.8 (-5.0 to +4.2) / +0.98 |
| Feature ranker alone above 0.5 | 40 | 77.1% | 80.2% | 38.8% | 90.1% | 17.46 | 76.4% | -7.3 (-17.6 to +1.2) / -0.02 |
| Pixel network alone above 0.3 | 40 | 79.9% | 81.9% | 48.1% | 90.7% | 17.64 | 77.8% | -4.6 (-17.6 to +8.1) / +0.17 |
| Pixel network alone above 0.5 | 40 | 82.3% | 84.2% | 47.1% | 94.3% | 17.49 | 80.8% | -2.1 (-13.7 to +8.8) / +0.01 |
| Pixel network alone above 0.7 | 40 | 81.2% | 83.1% | 44.2% | 93.8% | 17.37 | 79.5% | -3.3 (-14.8 to +7.5) / -0.10 |
| Sharper AND pixel network above 0.5 | 40 | 85.0% | 87.0% | 53.8% | 95.5% | 17.03 | 83.9% | +0.5 (-4.1 to +4.8) / -0.44 |
| Pixel network AND feature ranker both above 0.5 | 40 | 81.1% | 83.3% | 43.4% | 93.9% | 17.28 | 80.0% | -3.4 (-12.6 to +4.7) / -0.20 |
| Mean of pixel network and feature ranker above 0.5 | 40 | 83.0% | 85.2% | 49.8% | 94.3% | 17.46 | 81.8% | -1.4 (-11.6 to +8.5) / -0.01 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 40 | 81.4% | 83.6% | 44.8% | 93.9% | 16.63 | 80.1% | -3.0 (-14.6 to +7.6) / -0.85 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 40 | 82.7% | 84.8% | 49.9% | 93.8% | 16.65 | 81.5% | -1.8 (-11.9 to +8.2) / -0.82 |
| ORDER-BLIND feature ranker alone above 0.5 | 40 | 79.8% | 82.5% | 50.2% | 89.9% | 17.49 | 79.1% | -4.6 (-14.3 to +2.6) / +0.02 |
| Sharper AND ORDER-BLIND feature ranker above 0.2 | 40 | 83.2% | 86.4% | 43.6% | 96.6% | 17.89 | 82.7% | -1.3 (-3.7 to +0.8) / +0.42 |
| ORDER-BLIND pixel network alone above 0.5 | 8 | 58.0% | 62.5% | 0.0% | 69.8% | 16.75 | 58.0% | -28.8 (-58.4 to -4.6) / -0.18 |
| Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5 | 8 | 66.0% | 75.0% | 0.0% | 79.5% | 16.81 | 66.0% | -20.8 (-49.0 to +0.9) / -0.12 |

**Whole acquisition days held out (jump, ranker and pixel network):**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 40 | 80.6% | 83.6% | 40.4% | 94.2% | 18.46 | 80.1% | reference |
| Sharpness only | 40 | 81.0% | 84.3% | 46.6% | 92.8% | 19.53 | 80.5% | +0.5 (-4.6 to +6.7) / +1.07 |
| Feature ranker alone above 0.5 | 40 | 76.6% | 79.8% | 38.3% | 89.6% | 18.33 | 75.8% | -4.0 (-13.1 to +3.7) / -0.13 |
| Pixel network alone above 0.3 | 27 | 67.1% | 65.7% | 41.6% | 78.4% | 18.79 | 63.9% | -10.8 (-26.3 to +4.1) / +0.30 |
| Pixel network alone above 0.5 | 27 | 67.1% | 65.7% | 41.6% | 78.5% | 18.52 | 64.1% | -10.7 (-27.1 to +4.1) / +0.02 |
| Pixel network alone above 0.7 | 27 | 70.5% | 69.3% | 47.5% | 80.8% | 18.18 | 67.6% | -7.3 (-22.1 to +7.0) / -0.31 |
| Sharper AND pixel network above 0.5 | 27 | 78.4% | 78.6% | 49.3% | 91.4% | 17.74 | 76.7% | +0.6 (-4.4 to +6.0) / -0.76 |
| Pixel network AND feature ranker both above 0.5 | 27 | 73.6% | 73.4% | 42.4% | 87.4% | 18.01 | 71.8% | -4.3 (-14.6 to +4.8) / -0.49 |
| Mean of pixel network and feature ranker above 0.5 | 27 | 75.5% | 75.3% | 43.1% | 89.9% | 18.27 | 73.5% | -2.3 (-14.2 to +7.6) / -0.23 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 27 | 65.0% | 64.1% | 36.9% | 77.4% | 17.73 | 62.7% | -12.9 (-27.9 to +0.1) / -0.76 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 27 | 74.1% | 74.2% | 40.5% | 89.0% | 17.55 | 72.5% | -3.8 (-15.3 to +5.3) / -0.94 |
| ORDER-BLIND feature ranker alone above 0.5 | 40 | 80.7% | 83.3% | 47.9% | 91.9% | 18.39 | 79.9% | +0.2 (-5.9 to +5.5) / -0.07 |
| Sharper AND ORDER-BLIND feature ranker above 0.2 | 40 | 81.1% | 84.2% | 39.9% | 95.1% | 18.61 | 80.6% | +0.5 (-2.0 to +3.6) / +0.16 |
| ORDER-BLIND pixel network alone above 0.5 | 4 | 61.3% | 57.1% | 42.9% | 100.0% | 23.15 | 52.3% | +23.2 (+0.2 to +62.4) / -1.76 |
| Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5 | 4 | 61.8% | 58.3% | 43.6% | 100.0% | 23.00 | 54.3% | +23.6 (+0.2 to +65.9) / -1.90 |

**Days held out, only the volumes that have an order-blind pixel network:**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 4 | 38.2% | 29.5% | 8.8% | 99.7% | 24.91 | 36.0% | reference |
| Sharpness only | 4 | 37.1% | 28.7% | 8.3% | 97.4% | 27.27 | 35.2% | -1.1 (-1.9 to +0.0) / +2.36 |
| Feature ranker alone above 0.5 | 4 | 47.2% | 40.4% | 22.0% | 100.0% | 22.67 | 43.0% | +9.0 (+0.2 to +24.6) / -2.24 |
| Pixel network alone above 0.3 | 4 | 64.6% | 54.1% | 47.7% | 100.0% | 23.43 | 49.1% | +26.4 (+0.2 to +52.7) / -1.48 |
| Pixel network alone above 0.5 | 4 | 63.9% | 52.9% | 46.7% | 100.0% | 22.84 | 49.5% | +25.8 (+0.2 to +52.9) / -2.07 |
| Pixel network alone above 0.7 | 4 | 64.3% | 53.4% | 47.3% | 100.0% | 22.58 | 50.1% | +26.1 (+0.2 to +53.2) / -2.33 |
| Sharper AND pixel network above 0.5 | 4 | 53.4% | 44.4% | 31.3% | 99.8% | 21.60 | 45.1% | +15.2 (+0.0 to +30.4) / -3.31 |
| Pixel network AND feature ranker both above 0.5 | 4 | 55.7% | 47.4% | 34.6% | 100.0% | 22.08 | 47.0% | +17.5 (+0.2 to +34.9) / -2.83 |
| Mean of pixel network and feature ranker above 0.5 | 4 | 55.9% | 46.5% | 34.9% | 100.0% | 22.66 | 46.6% | +17.8 (+0.2 to +35.3) / -2.25 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 4 | 56.7% | 47.4% | 36.0% | 100.0% | 22.01 | 46.0% | +18.5 (+0.2 to +36.8) / -2.90 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 4 | 51.9% | 43.4% | 28.9% | 100.0% | 22.04 | 44.2% | +13.7 (+0.2 to +27.2) / -2.87 |
| ORDER-BLIND feature ranker alone above 0.5 | 4 | 49.7% | 43.3% | 25.7% | 99.9% | 23.29 | 45.5% | +11.5 (+0.1 to +31.0) / -1.61 |
| Sharper AND ORDER-BLIND feature ranker above 0.2 | 4 | 38.1% | 29.5% | 8.8% | 99.5% | 25.54 | 36.0% | -0.0 (-0.1 to +0.0) / +0.63 |
| ORDER-BLIND pixel network alone above 0.5 | 4 | 61.3% | 57.1% | 42.9% | 100.0% | 23.15 | 52.3% | +23.2 (+0.2 to +62.4) / -1.76 |
| Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5 | 4 | 61.8% | 58.3% | 43.6% | 100.0% | 23.00 | 54.3% | +23.6 (+0.2 to +65.9) / -1.90 |

**CROSS-PROTOCOL CONTROL: everything trained only on the 13 raster-ordered volumes, tested on the shell-ordered volumes (nothing here can have learned that earlier frames are closer):**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 27 | 64.0% | 64.7% | 29.9% | 79.2% | 24.10 | 59.8% | reference |
| Sharpness only | 27 | 60.8% | 62.1% | 30.2% | 74.4% | 25.04 | 57.0% | -3.3 (-7.0 to -0.1) / +0.95 |
| Feature ranker alone above 0.5 | 27 | 63.2% | 63.2% | 30.4% | 77.8% | 24.22 | 57.0% | -0.8 (-12.0 to +7.9) / +0.12 |
| Pixel network alone above 0.3 | 27 | 78.4% | 79.1% | 53.3% | 89.5% | 23.59 | 69.3% | +14.3 (+3.6 to +23.9) / -0.51 |
| Pixel network alone above 0.5 | 27 | 77.9% | 78.8% | 53.2% | 88.9% | 23.33 | 69.8% | +13.9 (+3.0 to +23.6) / -0.77 |
| Pixel network alone above 0.7 | 27 | 79.3% | 80.3% | 60.0% | 87.9% | 22.97 | 72.0% | +15.3 (+8.1 to +23.2) / -1.12 |
| Sharper AND pixel network above 0.5 | 27 | 70.8% | 71.7% | 40.6% | 84.3% | 22.08 | 66.6% | +6.8 (+2.8 to +11.0) / -2.02 |
| Pixel network AND feature ranker both above 0.5 | 27 | 68.2% | 68.5% | 42.4% | 79.7% | 22.08 | 63.4% | +4.2 (-6.3 to +12.4) / -2.02 |
| Mean of pixel network and feature ranker above 0.5 | 27 | 81.4% | 82.5% | 54.4% | 93.4% | 23.25 | 74.0% | +17.4 (+10.6 to +24.6) / -0.85 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 27 | 69.5% | 70.0% | 41.4% | 81.9% | 21.72 | 63.8% | +5.4 (-4.3 to +14.2) / -2.37 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 27 | 73.1% | 73.8% | 44.5% | 85.8% | 21.72 | 68.0% | +9.0 (+3.5 to +15.0) / -2.38 |

**Cross-protocol, the reverse: trained on the 27 shell-ordered volumes, tested on the raster-ordered volumes:**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 13 | 92.3% | 92.3% | - | 92.3% | 19.64 | 92.0% | reference |
| Sharpness only | 13 | 92.0% | 92.0% | - | 92.0% | 20.06 | 90.4% | -0.3 (-9.0 to +12.2) / +0.43 |
| Feature ranker alone above 0.5 | 13 | 92.0% | 92.0% | - | 92.0% | 19.76 | 91.7% | -0.2 (-6.5 to +4.7) / +0.12 |

**Per-volume exact success** for the hard volumes (a dash means that model has not been trained for that volume):

| Volume | Day | ranker ring, 5 folds | sharpness only | pixel alone, 5 folds | pixel alone, day held out | pixel alone, trained on the other protocol | order-blind pixel alone, day held out | order-blind feature ranker alone, day held out |
|---|---|---|---|---|---|---|---|---|
| vol_10 | 04-03 | 43% | 100% | 0% | - | - | - | 0% |
| vol_14 | 08-24 | 19% | 18% | 57% | 81% | 28% | 43% | 30% |
| vol_15 | 08-24 | 100% | 94% | 100% | 100% | 100% | 100% | 100% |
| vol_16 | 08-27 | 29% | 0% | 35% | 31% | 13% | 0% | 43% |
| vol_17 | 08-27 | 0% | 0% | 97% | 0% | 57% | 85% | 0% |
| vol_21 | 10-08 | 62% | 47% | 80% | 76% | 64% | - | 52% |
| vol_22 | 10-08 | 82% | 81% | 100% | 69% | 80% | - | 98% |
| vol_24 | 10-08 | 89% | 77% | 0% | 43% | 93% | - | 74% |
| vol_30 | 10-29 | 88% | 77% | 100% | 100% | 61% | - | 100% |
| vol_36 | 10-31 | 83% | 100% | 0% | 0% | 22% | - | 100% |
| vol_38 | 10-31 | 33% | 95% | 0% | 0% | 90% | - | 0% |
| vol_39 | 10-31 | 95% | 81% | 100% | 0% | 45% | - | 86% |

Read the cross-protocol and order-blind columns before trusting the others: in vol_14 to vol_40 a network trained on shell-ordered volumes could gain from recording order (see the quirks section). Not tested: the pixel network on the real simulator, with diagonal checks, or inside the second stencil.

### Pixel network combined with the stencil second opinion (J25)

Does the pixel network still help once the stencil second opinion is in the finish? Jump: difference-only. "Stencil" = the second opinion after the ring, as in the final frontier (J22). The change columns compare with the reference rule in the same column on identical episodes.

**5 folds, all 40 volumes; feature ranker is the order-blind difference-only one, pixel network is the ordinary 5-fold one (NOT order-controlled):**

| Comparison rule in the ring | No stencil: exact success / images | Change vs reference: points (95% interval) / images | With stencil: exact success / images | Change vs reference (with stencil) | Weak 8 (with stencil) | Other volumes (with stencil) |
|---|---|---|---|---|---|---|
| Sharper AND feature ranker above 0.2 (reference) | 85.2% / 17.85 | reference | 88.1% / 18.69 | reference | 55.9% | 99.1% |
| Sharper AND pixel network above 0.5 | 85.0% / 17.03 | -0.3 (-6.4 to +5.4) / -0.82 | 89.0% / 18.17 | +0.8 (-7.1 to +9.6) / -0.52 | 65.2% | 97.1% |
| Sharper AND mean of pixel network and feature ranker above 0.5 | 84.8% / 17.09 | -0.4 (-5.7 to +3.9) / -0.76 | 88.9% / 18.11 | +0.7 (-6.0 to +8.5) / -0.58 | 64.7% | 97.1% |
| Sharper AND mean of pixel network and feature ranker above 0.2 | 84.9% / 17.55 | -0.4 (-3.4 to +2.3) / -0.30 | 88.8% / 18.52 | +0.7 (-3.4 to +5.9) / -0.17 | 63.7% | 97.4% |
| Mean of pixel network and feature ranker above 0.5, alone | 81.6% / 17.55 | -3.6 (-14.9 to +5.9) / -0.30 | 82.7% / 18.16 | -5.4 (-17.8 to +6.0) / -0.53 | 48.6% | 94.3% |
| Pixel network above 0.5, alone | 82.3% / 17.49 | -2.9 (-16.1 to +9.7) / -0.36 | 82.4% / 18.32 | -5.7 (-19.1 to +7.2) / -0.37 | 47.5% | 94.3% |

**Cross-protocol control: jump, feature ranker, pixel network and stencil all trained only on the 13 raster-ordered volumes; tested on the 27 shell-ordered volumes:**

| Comparison rule in the ring | No stencil: exact success / images | Change vs reference: points (95% interval) / images | With stencil: exact success / images | Change vs reference (with stencil) | Weak 8 (with stencil) | Other volumes (with stencil) |
|---|---|---|---|---|---|---|
| Sharper AND feature ranker above 0.2 (reference) | 65.1% / 23.72 | reference | 69.6% / 24.67 | reference | 35.5% | 84.8% |
| Sharper AND pixel network above 0.5 | 70.8% / 22.08 | +5.7 (+2.2 to +9.3) / -1.64 | 76.9% / 24.06 | +7.2 (+3.6 to +11.3) / -0.61 | 42.7% | 92.1% |
| Sharper AND mean of pixel network and feature ranker above 0.5 | 71.0% / 22.18 | +6.0 (+2.6 to +9.3) / -1.54 | 77.0% / 23.97 | +7.3 (+3.5 to +11.6) / -0.70 | 41.7% | 92.6% |
| Sharper AND mean of pixel network and feature ranker above 0.2 | 65.2% / 23.47 | +0.1 (-0.9 to +1.1) / -0.26 | 70.6% / 24.64 | +1.0 (-0.0 to +2.2) / -0.03 | 36.3% | 85.9% |
| Mean of pixel network and feature ranker above 0.5, alone | 82.5% / 23.24 | +17.5 (+9.7 to +25.6) / -0.48 | 84.7% / 23.66 | +15.0 (+7.5 to +23.2) / -1.02 | 54.6% | 98.0% |
| Pixel network above 0.5, alone | 77.9% / 23.33 | +12.9 (+2.5 to +22.1) / -0.40 | 79.8% / 23.88 | +10.2 (-1.9 to +20.3) / -0.79 | 50.9% | 92.7% |

**Hard volumes, with stencil:**

| Volume | Reference, 5 folds | Sharper AND mean 0.5, 5 folds | Reference, cross-protocol | Sharper AND mean 0.5, cross-protocol |
|---|---|---|---|---|
| vol_10 | 84% | 22% | - | - |
| vol_14 | 19% | 32% | 15% | 16% |
| vol_16 | 0% | 97% | 0% | 0% |
| vol_17 | 0% | 0% | 0% | 9% |
| vol_21 | 67% | 73% | 26% | 48% |
| vol_24 | 92% | 100% | 39% | 60% |
| vol_36 | 100% | 100% | 100% | 100% |
| vol_38 | 100% | 43% | 99% | 100% |

The 5-fold pixel network is not order-controlled, so only the cross-protocol block is free of the acquisition-order quirk. The cross-protocol models train on 13 volumes, so their absolute level is low; the comparison within the block is what matters. Replay only.

## Dataset quirks (reported, NOT exploited)

No controller or model in the survey is given any of these on purpose, and no rule uses them. The first entry is different in kind: a learned model can pick it up from the images, so it was measured and controlled for.

### Found during the run (summary; measurements are in the sections named)

No controller or model in this survey is given any of these on purpose. The first one can still be picked up by a learned model from the images themselves, which is why it has its own controls.

1. **Acquisition order is a distance cue in vol_14 to vol_40, and learned models pick it up.** In these 27 volumes the optimum was recorded first and the rest outward, shell by shell. Holding out days does not remove this. Measured (sections J18, J19, J20, J16c):
   - Inside one acquisition shell, where order says nothing about distance, the feature ranker is right 90.6% / 90.3% of the time (closer frame recorded earlier / later). It does not read order there.
   - Across shells it scores 97.7%. Trained order-blind (only on same-shell pairs in the shell-ordered volumes) it scores 90.1%. Sharpness scores 71.2%. So about 8 points of the cross-shell accuracy came from something that goes with recording order, and the rest is real.
   - End to end the order-blind ranker loses nothing (85.2% against 84.3 to 84.4%). The one visible effect is vol_16: 29% with the ordinary ranker, 0% order-blind. That fix was order-reading.
   - The second stencil's gain survives cross-protocol training (+4.6 points on the shell-ordered volumes) but its vol_16 fix (29% to 83%) does not.
   - The pixel network: mixed. On pairs it passes (98.9% of cross-shell pairs when trained order-blind, 99.6% normally). End to end, the order-blind network holds on vol_14 to vol_17 (61.3% against 63.9%) but falls from 89.0% to 58.0% on fold 0. Order-blind training also removes every pair that contains an optimum in the shell-ordered volumes, so the fall may be the control rather than the quirk. Not settled.
   - **The jump model could not be controlled this way.** Evidence that it mostly reads focus: trained only on shell-ordered volumes it still works on raster-ordered ones (within one step 76%, 92% end to end). Trained only on the 13 raster-ordered volumes it does badly on the shell-ordered ones (within one step 51%), but those 13 volumes are also a small and different training set, so this does not settle it.
   - **Consequence.** Any score on vol_14 to vol_40 from models trained on shell-ordered volumes, including every published baseline, may be optimistic for a real microscope. Scores on vol_01 to vol_13 are free of this.
2. **Sharpness is corrupted across shells in the shell-ordered volumes.** Normalised variance ranks adjacent pairs across shells correctly 71% of the time there, against 94% in the raster-ordered volumes. This is why the plain sharpness score fails in vol_14, vol_16 and vol_17.
3. **Whole-image features recognise the session.** Giving the jump model the start image's own features gains nothing under the 5 folds and costs 3.3 points with days held out. Same-day sibling volumes sit on both sides of every fold. (Section J11.)
4. **Brightness-level features are worth about 3 points to the existing controller, and same-day siblings about 5 more** (82.6% → 79.7% → 74.3%; section J01). Un-normalised power used as the finish score reaches 89.3%: not used anywhere.
5. **Synthetic margin frames are perfectly detectable** (AUC 1.000) and 84% of starts have a probe on one. Not used; the probe-pattern conclusions were re-checked on starts with none. (Sections J01, J03.)
6. **Step-3 probes would need the lattice edge.** They land far better where legal, and are illegal for 40 to 54% of starts. Using them safely means knowing the edge. Not used. (Section J02.)


### Known before the run (found during planning on 2026-12-15, each measured once)

| Quirk | What it is | How it could be exploited | What the survey does |
|---|---|---|---|
| Acquisition order | In vol_14 to vol_40 the optimum was photographed first, then shells outward. In vol_01 to vol_13 the order is a plain raster. | Anything that drifts with time (brightness, contrast, noise) encodes distance from the optimum. | Brightness-level features are excluded everywhere. Features that could still carry drift (noise-normalised spectra) are kept and flagged. |
| Brightness drift | Mean brightness drifts with acquisition time (rank correlation at least 0.88 in 26 of 40 volumes). In vol_16 and vol_17 brightness peaks exactly at the optimum. | "Brightest neighbour" or un-normalised power (feature 136) finds the optimum in 40 of 40 volumes among the six neighbours. | Not used. Its size is measured once in the audit below so the cost of not using it is known. |
| Normalised variance and drift | The usual sharpness score divides by brightness squared, so brightness drift moves it. This is why vol_16 and vol_17 fail: the score rises away from the optimum there. | (This one hurts rather than helps.) | Kept as the clean sharpness score; clean alternatives are tested in theme 4. |
| Synthetic margin frames | The two steps outside the recorded lattice are blurred copies of the nearest edge frame. Brightness is frozen and one spectral band drops sharply at the boundary. | A probe that lands in the margin reveals that the start is on an edge, and, because the optimum is the lattice centre, the sign and rough size of the offset. | No policy uses it. Landing accuracy is reported separately for starts whose probes touch the margin. |
| Optimum at the lattice centre | The optimum is always the centre of the recorded lattice; half-width is 3, 4 or 5. | Knowing the edge gives the offset; bigger probe steps could be gated on "not near an edge". | Not used: step-3 probes are evaluated blind, with the episodes they lose counted as failures. |
| Context identifies sessions | Only 20 distinct (magnification, DAC step) combinations exist over 40 volumes; DAC step size also reveals the lattice half-width. Same-day siblings sit on both sides of every fold (vol_16 in fold 0, vol_17 in fold 3). | A model can memorise per-session behaviour. | Context is not a model input in the clean protocol; headline results are repeated with whole days held out. |
| Deterministic frames | Re-imaging a position returns the identical image. | None useful: a repeat costs a step and adds nothing. | Noted only. |


### Measured in the audit job (J01)

**How much the existing controller leans on the suspect inputs.** Same recipe, retrained with inputs removed:

| Inputs removed | Exact success | Change against legacy (retrained) |
|---|---|---|
| Legacy features (brightness + context), retrained | 82.6% | reference |
| No brightness features | 80.7% | -1.8 points (95% interval -4.6 to +0.6; better in 4 volumes, worse in 10) |
| No context | 82.2% | -0.3 points (95% interval -1.6 to +1.2; better in 4 volumes, worse in 10) |
| Clean (neither) | 79.7% | -2.8 points (95% interval -6.1 to +0.0; better in 4 volumes, worse in 11) |

Holding out whole acquisition days changes the legacy controller by -2.2 points (95% interval -4.8 to +0.2; better in 3 volumes, worse in 16) and the clean one by -5.4 points (95% interval -9.2 to -2.2; better in 3 volumes, worse in 20). A large drop means the 5-fold number partly reflects same-day siblings in training.

**What the brightness quirk would be worth in the finish (measured, not used).** Clean jump, then the six-neighbour finish with a different comparison score:

| Finish score | Exact success | Weak 8 | Other 32 | vol_16 | vol_17 | vol_14 |
|---|---|---|---|---|---|---|
| Normalised variance (clean, in use) | 83.1% | 47.4% | 95.2% | 0% | 0% | 19% |
| Total power, feature 136 (QUIRK) | 89.3% | 74.8% | 94.3% | 59% | 77% | 74% |
| Total power + pair check (QUIRK) | 84.8% | 58.2% | 93.8% | 59% | 77% | 48% |
| Mean brightness alone, feature 134 (QUIRK) | 23.9% | 33.8% | 20.5% | 37% | 72% | 16% |

If "mean brightness alone" finds the optimum at all, that is the acquisition-order drift speaking, not image quality.

**Synthetic margin frames.** Landing accuracy split by whether any of the six probes fell on a synthetic frame (edge starts):

| Jump model | Starts | n | Lands exactly | Within 1 step |
|---|---|---|---|---|
| Clean, trained on all starts | no probe in the margin | 4162 | 31.2% | 88.2% |
| Clean, trained on all starts | at least one probe in the margin | 21184 | 28.9% | 85.8% |
| Clean, trained only on starts whose probes stay on recorded frames | no probe in the margin | 4162 | 38.0% | 87.7% |
| Clean, trained only on starts whose probes stay on recorded frames | at least one probe in the margin | 21184 | 2.4% | 29.0% |

End to end, the model that never saw a margin frame in training scores 61.5% against 79.7% (-18.2 points (95% interval -24.8 to -12.3; better in 0 volumes, worse in 26)). If edge starts land *better* than interior starts for the all-starts model, or the gap between the two models is large on edge starts, the model is reading the synthetic frames.

A classifier trained on other volumes can tell a synthetic margin frame from a recorded one, using clean single-image features, with area under the ROC curve 1.000 (per fold: 1.000, 1.000, 1.000, 1.000, 1.000). 0.5 would mean undetectable.


### Step-3 probes and the lattice edge (J02)

Step-3 probes are legal from only 46.0% of starts. On those starts they land within one step 94.4% of the time, against 86.2% for step 2 over all starts. A rule that takes step 3 only when the start is predicted to be away from the edge would capture this, but it works by inferring the lattice edge (the optimum is always the lattice centre), so it was not built. The end-to-end rows above run step 3 blind and count the lost episodes.


### How much the synthetic margin frames give away (J03)

A jump model that sees no image content at all, only which of the six probes landed on a synthetic frame, compared with the clean image-based jump:

| Jump model input | Lands exactly | Within 1 step | Within 2 steps | Mean error per axis (steps) |
|---|---|---|---|---|
| Only the six 'probe is synthetic' flags | 4.0% | 51.6% | 95.2% | 0.92 / 0.92 / 0.92 |
| Clean image features (in use) | 29.2% | 86.2% | 96.9% | 0.46 / 0.46 / 0.46 |
| No information (always predict the centre of mass) |  |  |  | 2.19 / 2.19 / 2.19 |

The flags are real information in this benchmark (the optimum is the lattice centre, so knowing an edge is near gives the direction). A model trained on all starts can pick this up from the frames themselves. It is not something a real microscope offers. The margin-free table in theme 2 shows what remains without it.


| Margin frames can score sharper than the edge | The synthetic frames outside the recorded lattice are blurred copies of the nearest edge frame, yet their normalised-variance sharpness score is higher than that edge frame's in part of the volumes (share of margin frames scoring higher, volumes above 25%: vol_30 87%, vol_16 70%, vol_31 60%, vol_25 53%, vol_21 51%, vol_27 41%, vol_38 39%, vol_17 37%, vol_26 26%; median over all 40 volumes 2%). | A climb on this score is pulled outward and leaves the area; conversely a controller could read 'sharper but blurrier-looking' as an edge marker. | Not used. Hill climbs that walk out are counted as failures (J08). |

**Acquisition order is confounded with distance in vol_14 to vol_40, and learned models may pick it up (J18, J19).** No controller in this report is given the recording order and no rule uses it. But in these 27 volumes the optimum was recorded first and the rest outward, so anything that drifts with time is also a distance cue, and a model trained on such volumes can learn it from the images. Holding out days does not prevent this. Measured on the shell-ordered volumes: within one shell (where order carries no distance information) the feature ranker is right 90.6% / 90.3% of the time (closer frame recorded earlier / later), so it is not reading order there; sharpness scores 68.0% / 72.6%. Across shells the same ranker scores 97.7%, but a ranker trained only on raster-ordered volumes scores 74.3% (same-shell: 82.8% / 84.0%). That gap across shells may be acquisition order learned from drift, a genuine correction for drift, or simply less and different training data; the data cannot separate these. **Consequence:** success on vol_14 to vol_40 with models trained on shell-ordered volumes (every 5-fold and days-held-out number in this report, and every published baseline) may be optimistic for a real microscope. Success on vol_01 to vol_13 is free of this, whatever the training set. The cross-protocol column in J18 is the pessimistic bound for vol_14 to vol_40.


## Synthesis

_Final version, written 06:55 after every CPU and GPU job finished (queue ran 23:14 to 06:48; all 32 jobs in the ledger ended "done", none was killed by the watchdog)._

All numbers: all 40 volumes, every start (25,346 episodes), 50-image budget unless stated. "Days held out" means nothing was trained on any volume from the test volume's acquisition day.

### 1. Bottom line

1. **A quirk-controlled controller now beats the existing one.** Difference-only jump, then a six-neighbour ring that moves only when the neighbour is sharper AND an order-blind learned ranker agrees, then a "stencil" second opinion before stopping: **88.1% exact success in 18.7 images** (86.0% in 20.1 with days held out; 87.4% at a 25-image budget). The existing `v2_stencil` is 82.6% in 17.3 images and uses brightness and context features. The same recipe as `v2_stencil` without those features is 79.7%.
2. **The cheapest good option** is the same without the stencil: 85.2% in 17.9 images (83.0% with days held out). Adding a one-sided ring trades 0.8 points for 0.9 images (84.4% in 16.9).
3. **Three volumes hold almost all the remaining failures.** vol_16 and vol_17 score 0% and vol_14 scores 19%; together that is 10 of the 12 missing points. The other 37 volumes together are at about 98%. In these three volumes the sharpness score peaks away from the labelled optimum.
4. **The most important quirk found tonight:** in vol_14 to vol_40 the frames were recorded from the optimum outward, so anything that drifts with time is a distance cue, and learned models pick it up from the images. It is in the quirks section with measurements. The recommended controller above uses only parts that passed a control for it; the jump model could not be controlled the same way.
5. **Raw pixels carry more than the 137 features.** A small network comparing two images transfers across acquisition protocols much better than the features (+7 to +15 points end to end when everything is trained on the other protocol). Under the 5 folds and with days held out it is not a gain: it breaks some volumes while fixing others, and its order controls are mixed. It is a lead for the failing volumes, not a result.
6. **Dropping probes is mostly not worth it**, with one exception: with the stencil second opinion in place, five probes instead of six costs 0.2 points (−0.7 to +0.1) and saves 0.7 images.

### 2. Recommended controllers (all parts passed the controls)

| Controller | Exact success / images (5 folds) | Days held out | 25-image budget | Raster-ordered volumes only (5 folds) |
|---|---|---|---|---|
| Existing `v2_stencil` (brightness and context features) | 82.6% / 17.3 | 80.4% / 18.4 | not run | not run |
| Same recipe without those features | 79.7% / 18.0 | 74.3% / 19.1 | 79.0% | 94.8% |
| Difference-only jump + sharpness-only ring | 83.6% / 18.5 | 81.0% / 19.5 | 83.2% | 98.6% |
| + order-blind ranker ("sharper AND ranker") | 85.2% / 17.9 | 83.0% / 18.7 | 84.8% | 98.3% |
| + one-sided ring | 84.4% / 16.9 | 82.3% / 18.0 | 84.1% | 95.3% |
| + stencil second opinion (full ring) | **88.1% / 18.7** | **86.0% / 20.1** | 87.4% | 98.8% |
| Same with five probes instead of six | 87.9% / 18.0 | 85.2% / 19.7 | 87.2% | 98.7% |

The "raster-ordered volumes only" column (vol_01 to vol_13) is the one score that the acquisition-order quirk cannot inflate. Best baseline in the benchmark summary: 78.9%.

### 3. Initial exploration (probes)

- **Fewer probes.** With the plain finish, every cut costs success: one focus probe dropped costs 1.0 to 1.6 points for 0.6 to 0.7 images; one-sided stigmator probes cost about 4 points; focus probes only cost about 10. Extra diagonal probes add nothing for 2 more images. One-sided probes lose the size of the offset, not its direction.
- **The exception.** Once the stencil second opinion is in the finish, the five-probe pattern (+2 focus, ±2 on both stigmators) is within 0.2 points of the cross and 0.7 images cheaper. At a 12-image budget it is the best pattern tested.
- **Bigger steps.** ±3 probes land within one step 94% of the time against 86%, but 40 to 54% of starts would leave the allowed area, and the controller cannot know which without reading the lattice edge. Not usable. ±1 probes are clearly worse (72% within one step).
- **Choosing the pattern from the start image.** No policy based on the start image's elongation helped: each lost 0.3 to 3.3 points for 0.1 to 0.6 images. Starts with low elongation are the hardest for every pattern.
- **Focus first, then stigmators in the corrected plane** lands exactly 36% of the time against 29%, for one extra image. End to end it is +1.0 points (−0.8 to +3.2) at the same image count; +1.9 (−0.0 to +3.9) with days held out. Promising but not distinguishable, and not yet combined with the new finish.
- **Synthetic edge frames.** 84% of starts have a probe on a synthetic margin frame. The ranking of patterns is the same on the starts that have none, so these conclusions do not depend on reading the edge.

### 4. The jump

- **A jump is the right move.** Without it the best controller reaches 47% in 24 images.
- **Accuracy.** The jump lands exactly 29 to 31% of the time, within one step 86 to 87%, within two steps 97%. Start distance 5 is the weak spot (57% end to end, 27 images).
- **What it should see.** Only differences between images. Removing the start image's own features changes nothing under the 5 folds and gains 3.3 points with days held out (81.0% against 77.7%): those features were recognising the session. Three times more boosting rounds changed nothing.
- **Refining the jump.** A second model that looks at the landing image made things worse with whole-image features (−7.6 points exact landing) and was neutral with difference-only features (−0.6 points, +0.4 images). The jump's own confidence cannot be used to skip the confirmation: stopping early on it is wrong 40 to 60% of the time.
- **Jumping twice** (a second cross of probes at the landing, then a second jump): +1.0 points (−0.1 to +2.5) for 4.5 more images when always done, and nothing when done only after long first jumps. It lifts vol_14 from 19% to 34%. Poor value: the stencil buys about 3 points for about 1 image.
- **Cost of confirming.** Episodes that land exactly still use 15.0 images, and 98% of them succeed. Half of all episodes finish in 15 images or fewer; 94% finish within 25.

### 5. Final search and stop

- **The search procedure is not the problem; the comparison is.** With a perfect comparison the plain ring reaches 100% in 17.7 images.
- **A learned ranker for adjacent images** is right 95% of the time near the optimum (sharpness: 83%). "Move only if sharper AND the ranker agrees" is the best simple rule: +1.6 points (+0.4 to +2.7) and 0.6 fewer images than sharpness alone, with the order-blind ranker.
- **Tracking all images' relative scores in a graph** is worse than the ring (68 to 77%). Pooling noisy pairwise scores lets one bad comparison pull the leader away.
- **Judging all six neighbours together (stencil)** works, but only as a second opinion: on its own it reaches 45%. Run after the ring, where all six neighbours are already imaged, it adds +2.9 points (+1.4 to +4.7) for 0.8 images. The gain holds with days held out (+3.0) and when everything is trained on the other acquisition protocol (+4.6 on the shell-ordered volumes).
- **Cost of the stencil to watch.** With the stencil, 0.8% of episodes leave the allowed area (0.0% without it), because the stencil's correction is a blind move near the edge. These are counted as failures in every number above.
- **One-sided ring** (skip the opposite neighbour when a three-way classifier is confident): 0.9 fewer images for 0.8 points. With the stencil in place it saves nothing, because the stencil images the skipped neighbours.
- **Diagonal tests** after the ring: +0.5 to +1.3 points for 1.2 to 4.5 images. Poor value next to the stencil.
- **Not completing the ring when early images show a direction** is what the ring already does (it moves on the first accepted neighbour). The remaining cost is confirming at the final position, and the one-sided ring is the only tested way to cut that.

### 6. What limits us now

| Volume | Exact success, best controller | What the controller does there (section J23) |
|---|---|---|
| vol_16 | 0% | 57% of episodes end on the diagonal neighbour (0, −1, −1), where the cut-off score peaks. Sharpness ranks the labelled optimum 184th of 729 frames and 4th of the 27 nearest. The order-blind ranker is right at the optimum itself (all six neighbours), but the controller does not arrive there. |
| vol_17 | 0% | 52% of episodes end at (0, −3, −1), where sharpness peaks. Sharpness ranks the labelled optimum 466th of 729, and the ranker would leave it toward 2 of its 6 neighbours. The images look best somewhere else. |
| vol_14 | 19% | A different problem. The optimum is a good stopping point (best of the 27 nearest frames; the ranker is right on all six neighbours). But the jump's focus estimate is scattered in this volume (exact on focus 7% of the time, more than 3 steps off 26% of the time; typically 55 to 65% exact), and a twin peak two focus steps away scores marginally higher than the optimum with a dip between them. 58% of episodes end on the twin peak and 11% leave the area. Focus changes the image far more per step here than in other volumes, so the jump is extrapolating. This is a jump problem, so it may be fixable. About 1,075 failed episodes, 4.2 points. |
| vol_21 | 67% | A far second peak at (−1, −4, +1) takes 33% of episodes. |
| vol_10 | 84% (48% with its day held out) | The ranker blocks correct moves here; sharpness alone gets 100%. |

In vol_16 and vol_17 the only fixes seen tonight (29 to 83% on vol_16) vanished under the order controls.

Start distance 5 (only vol_14 and vol_15 have it) is the other weak spot.

### 7. GPU

- **Speed.** The pixel network (about 1 million weights, 256×256 crops) trains at about 820 to 850 image pairs per second on the RTX 4070 laptop GPU with 2.0 GB of GPU memory: about 30 minutes per split for 7 to 9 passes. The frame dump (25,346 frames, 3.8 GB) took 9.5 minutes once.
- **Pixel network results (all splits finished).**
  - *Under the 5 folds the pixel network is not better than the feature ranker as the finish.* Alone: 82.3% in 17.5 images (reference 84.4%). It is erratic: 0% on vol_10, vol_24, vol_36 and vol_38, and 97% on vol_17. "Sharper AND pixel network": 85.0% in 17.0 images, the same as the feature ranker within noise.
  - *It transfers across acquisition protocols far better than the features do.* Trained only on the 13 raster-ordered volumes (so it cannot have learned that earlier frames are closer) and tested on the 27 shell-ordered volumes, it is right on 91.8% of cross-shell pairs, against 74 to 78% for the feature ranker and 71% for sharpness. End to end on those 27 volumes, with the jump also trained on raster volumes only: pixel network alone 78 to 79%, mean of pixel network and feature ranker 81.4%, feature-ranker reference 64.0% (+17.4 points, +10.6 to +24.6). This is order-free evidence that raw pixels carry focus information the 137 features miss.
  - *With days held out it is no better than the feature ranker.* On the 27 shell-ordered volumes: alone 67.1% (reference on the same volumes about 78%; −10.7, −27.1 to +4.1); "sharper AND pixel network" 78.4% (+0.6, −4.4 to +6.0).
  - *The order controls are mixed.* On pairs, order-blind training barely changes it: 98.9% of cross-shell pairs in vol_14 to vol_17 against 99.6% (the feature ranker fell from 97.7% to 90.1%). End to end on those four volumes it holds (61.3% against 63.9%). But on fold 0 (8 volumes) the order-blind network used alone falls from 89.0% to 58.0%. Part of that fall may be the control itself: in shell-ordered volumes the optimum is alone in its shell, so order-blind training never shows the network a pair that contains an optimum. So the pixel network's order-dependence is not settled; the cross-protocol result above is the only clean evidence, and it is positive.
  - *The three failing volumes: partly fixed, not reliably.* Pixel network alone, exact success:

    | Volume | Feature-ranker reference | 5 folds | Day held out | Order-blind, day held out | Trained on raster volumes only |
    |---|---|---|---|---|---|
    | vol_14 | 19% | 57% | 81% | 43% | 28% |
    | vol_16 | 0 to 29% | 35% | 31% | 0% | 13% |
    | vol_17 | 0% | 97% | 0% | 85% | 57% |

    The two order-free columns agree that vol_14 and vol_17 can be improved from pixels (43% and 28%; 85% and 57%), and that vol_16 cannot. The spread between columns shows how much the result depends on which volumes were in training.
  - *Combined with the stencil second opinion (J25).* Cross-protocol, on the 27 shell-ordered volumes: feature-ranker reference 69.6%, "sharper AND pixel network" 76.9% (+7.2, +3.6 to +11.3), mean of pixel network and feature ranker used alone 84.7% (+15.0, +7.5 to +23.2). Under the 5 folds: "sharper AND pixel network" plus stencil 89.0% in 18.2 images against 88.1% in 18.7 (+0.8, −7.1 to +9.6). The 5-fold difference is noise made of large opposite swings: vol_16 0% to 97% (order-suspect: the raster-trained network gives 0%), vol_10 84% to 22%, vol_38 100% to 43%.

### 8. What was checked a second way, and what was not

- Checked: the fast replay reproduces the stored `v2_stencil` result exactly (82.5535%, 17.3139 images, every volume identical). Two new finishers match the repo's own evaluator and the official simulator exactly (320 real-simulator episodes). Headline rows were repeated with days held out. The ranker and the stencil were repeated under order-blind or cross-protocol training.
- Not checked: the recommended controller on the official simulator (its models exist only as lookup tables in `night/out/`). The 5-fold numbers of rows picked from sweeps are somewhat optimistic; the days-held-out column is the safer one. The jump model has no order control. Focus-first was not combined with the new finish. Nothing was committed or pushed.

### 9. Suggested order of work for tomorrow

1. Build the recommended controller as a real controller (difference-only jump, order-blind ranker, stencil second opinion) and confirm it on the official simulator. Models retrain in a few minutes from `night/` code (`j11_jumpfeat.py`, `j20_orderblind.py`, `j16b_stencil3.py`, `j22_final.py`).
2. Decide the image trade: six probes with full ring and stencil (88.1% / 18.7), five probes (87.9% / 18.0), or no stencil with one-sided ring (84.4% / 16.9).
3. Look at vol_14 first: it is 4.2 points, its optimum is a sound stopping point, and the failure is the jump landing two focus steps away on a twin peak. Then decide how to treat vol_16 and vol_17 (5.8 points): the best-looking frame is not the labelled optimum there, and every fix seen so far depended on acquisition order. Read the GPU control results first.
4. Consider the pixel network as a second voice in the comparison (mean of pixel network and feature ranker). It needs the GPU for training (30 minutes per fold) and a forward pass per image pair at run time. The cross-protocol gain is large and survives the stencil (+7 to +15 points); under the 5 folds it is a wash because it breaks vol_10 and vol_38 while fixing others. Finding out why it fails on those two volumes is the step that would turn it into a gain.
5. If time remains: focus-first probing combined with the new finish (the jump lands exactly 7 points more often), and an order control for the jump model.

