# P3: policies C and D handed to the reorder finish, end to end (all 40 volumes, 25,346 starts, 50-image budget)

**Answer: both fail the rule.** Under lso, C saves 1.62 images for 0.80 points and D saves 2.09 images for 2.79 points.
Under r2o they lose 7.9 and 9.3 points. They lose more than 5 points on 4 / 10 volumes (lso) and 10 / 13 volumes (r2o).

C: start, focus ±2, jump, two stigmator probes at the landing, then jumps (at most 8 images before the finish).
D: start, focus +2, jump, two stigmator probes, then jumps. Both are from P2 and were not changed.
Finish: J1's B (reorder, tau 0, a move needs "sharper" AND ranker > 0.2). Positions the policy already imaged are compared at no cost.
Images are counted by env.py's rules: every probe and every jump costs one image.
Reference: J1's B. My replay reproduces J1's B, and J4's walk-limit-3 rows, on every column of every episode under all three splits, at every budget (cv5 87.19% / 16.553, as P1).
"Points" and "images" are paired differences against reorder, with 95% intervals from resampling volumes. Budget columns are true reruns.

| split | controller | exact | images mean / p90 | > 25 | within 1 / 2 | @10 | @12 | @15 | @20 | @25 | points | images | vols < −5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cv5 | reorder | 87.19% | 16.55 / 19 | 2.7% | 90.4 / 93.7% | 46.0% | 75.6% | 85.9% | 87.1% | 87.2% | | | |
| cv5 | C | 85.77% | 14.84 / 18 | 1.7% | 88.6 / 92.7% | 67.9% | 81.4% | 85.1% | 85.7% | 85.8% | −1.42 (−3.11, +0.07) | −1.71 (−1.97, −1.49) | 3 |
| cv5 | D | 84.54% | 14.22 / 18 | 1.6% | 87.3 / 91.0% | 72.1% | 80.9% | 83.8% | 84.5% | 84.5% | −2.64 (−4.90, −0.74) | −2.33 (−2.53, −2.13) | 4 |
| lso | reorder | 84.87% | 16.98 / 20 | 2.3% | 88.8 / 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | | | |
| lso | reorder, walk limit 3 | 85.63% | 16.89 / 20 | 1.4% | 89.6 / 93.3% | 31.0% | 66.5% | 83.3% | 85.6% | 85.6% | +0.75 (−0.02, +2.25) | −0.09 | 0 |
| lso | C | 84.07% | 15.36 / 19 | 1.8% | 87.5 / 91.8% | 58.3% | 76.8% | 83.1% | 84.0% | 84.1% | −0.80 (−2.53, +0.96) | −1.62 (−1.83, −1.42) | 4 |
| lso | C, walk limit 3 | 84.27% | 15.18 / 18 | 0.7% | 88.0 / 91.8% | 58.3% | 76.8% | 83.1% | 84.2% | 84.3% | −0.60 (−2.42, +1.11) | −1.80 (−2.06, −1.56) | 5 |
| lso | D | 82.09% | 14.90 / 19 | 2.0% | 85.4 / 89.3% | 62.3% | 75.7% | 80.9% | 82.0% | 82.1% | −2.79 (−5.03, −0.60) | −2.09 (−2.38, −1.75) | 10 |
| lso | D, walk limit 3 | 81.97% | 14.72 / 18 | 1.1% | 85.5 / 89.3% | 62.3% | 75.7% | 80.9% | 81.9% | 82.0% | −2.90 (−5.14, −0.70) | −2.26 (−2.59, −1.92) | 10 |
| r2o | reorder | 75.78% | 19.08 / 24 | 6.8% | 81.2 / 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | | | |
| r2o | C | 67.94% | 17.38 / 23 | 6.6% | 71.2 / 75.9% | 29.9% | 47.4% | 62.7% | 67.6% | 67.9% | −7.85 (−11.82, −4.07) | −1.69 (−2.12, −1.29) | 10 |
| r2o | D | 66.52% | 16.77 / 23 | 6.5% | 69.8 / 73.8% | 37.0% | 52.3% | 62.9% | 66.2% | 66.5% | −9.26 (−13.74, −5.08) | −2.31 (−2.78, −1.81) | 13 |

The cv5 walk-limit rows (C 85.80% / 14.71, D 84.36% / 14.10) and the r2o ones (C 67.64% / 16.92, D 66.33% / 16.28) are in `report.md`. Every walk-limit row is compared with plain reorder.
Against reorder with the same walk limit, C with the limit is −1.36 points under lso: the limit helps reorder (vol_14) more than it helps C.

**Groups (exact / images).** lso raster: reorder 94.0% / 16.76, C 93.3% / 15.04, D 93.3% / 14.40. lso outward: 82.9% / 17.03, 82.1% / 15.43, 79.7% / 15.00. lso choosing days: 88.3% / 16.61, 87.3% / 15.01, 84.4% / 14.48. r2o outward: 71.0% / 19.81, 61.6% / 18.12, 60.0% / 17.49.

**Volumes losing more than 5 points (lso; scoring-day volumes not counted here).** C: vol_21 −17.3, vol_34 −13.0, vol_22 −9.2. D: vol_21 −22.4, vol_22 −20.2, vol_34 −16.0, vol_24 −11.1, vol_38 −9.9, vol_23 −6.6, vol_14 −6.5, vol_20 −5.6. Gains: vol_39 +15.5 (C) / +12.6 (D), vol_02 +6.7. r2o losses are large on outward volumes: vol_34 −42 / −48, vol_23 −38 / −43, vol_24 −34 / −42, vol_15 −25 / −19.

**By start distance (lso, exact):** C within about 1.5 points of reorder at distances 1-3, D 2-3 points below; distance 4: C 82.4%, D 80.4%, reorder 84.3%; distance 5: 55.1%, 52.2%, 56.6%. The saving is 1.5-2.5 images at every distance.

**Margin-free starts** (no image before the finish was a synthetic margin frame), each against reorder on the same starts:
- lso: C 86.86% / 14.89 against 87.03% / 16.58 (48.5% of starts); D 85.84% / 14.35 against 87.95% / 16.68 (66.9%).
- cv5: C 87.64% against 88.90% (51.1%); D 87.74% against 90.01% (70.4%).
- r2o: C 71.86% against 77.24%; D 72.41% against 80.12%.
- So most of C's lso loss is on starts that touched a margin frame. D loses on clean starts too.

## What it shows
- **The image saving is real and steady.** C and D start the finish after 7.0-7.2 and 6.3-6.4 images, against 8.0. Mean images fall by 1.6-1.7 (C) and 2.1-2.3 (D) under every split, with tight intervals.
  Success at 10 and 12 images rises a lot (lso @10: 31% → 58% C, 62% D). By @15 the curves meet, and after that reorder is ahead.
- **Exact success falls.** The intervals cross zero only for C (cv5 and lso). It falls hard when the stage models never saw an outward volume (r2o).
  The stage models chain 4-5 regressors that each see only differences to the current image. Errors from an unseen recording type compound across stages, while the cross's single jump plus the finish recovers.
- The higher exact landing rate of C and D in P2 (36% / 33% against 31%) did not carry over to the finish: within 1 and 2 after the finish are lower. The far tail (landings 2 or more off), which P2 showed was worse, costs more than the exact landings gain.
- **The walk limit** (J4's rule) cuts the long tail for C and D too (lso > 25 images: 1.8% → 0.7%), but changes exact success by under 0.3 points.

## Limits
- lso took 2 h 8 min of training from the start of this follow-up, more than the 90-minute condition for r2o. I ran r2o anyway because its stage models were trained in the same run, so it cost 11 minutes of replay.
- r2o raster rows repeat cv5 (J1's convention). Replay only: the official simulator was not run. C's and D's probe rules and stage models are P2's as they were, with no tuning.
- The lso stage models' inner split is by volume, not by day.

Files: `night2/p3_e2e.py` (replay; `j3_stop.simulate` with an init and the walk limit), `night2/p3_report.py`, `night2/p2_stages.py` (now also lso, r2o).
Outputs: `night2/out/p3/report.md`, `p3_{cv5,lso,r2o}.log`, `{cv5,lso,r2o}.npz`.
Arrays use J1's layout, keys `<ctrl>|<budget>|<vol>` with ctrl in ref, ref_R3, C, C_R3, D, D_R3. `<ctrl>|mf|<vol>` is the margin-free flag. In budget 50, columns 5-7 are the landing handed over and column 8 is the images used before the finish.
`night2/out/p2/p2_{lso,r2o}_{C,D}.npz`; `night2/out/p3/j1/` holds copies of J1's lso/r2o dumps and direction models.
