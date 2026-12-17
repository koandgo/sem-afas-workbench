# J8: adaptive E (C, but complete the cross when C's first estimate says "far")

**Conclusion (cv5):** the chosen trigger T2_2 (estimated stigmator move of 2 or more) passes the rule on cv5, but
it saves only 0.29 images (16.26 against 16.55) and loses 0.33 points (86.86% against 87.19%). The reason: the
trigger fires on 82% of starts, because most starts really are 3 to 4 steps off, so E is mostly reorder. No trigger
on the menu keeps a large share of C's 1.71-image saving without C's losses: T1_4 saves 1.21 images but loses 1.21
points and has 3 volumes below -5. lso: not run (see limits).

| controller (cv5, 25,346 starts) | exact | images mean / p90 | @10 | @12 | @15 | @20 | @25 | fired | exact vs reorder (95%) | images vs reorder (95%) | vols < -5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reorder (J1 B) | 87.19% | 16.55 / 19 | 46.0% | 75.6% | 85.9% | 87.1% | 87.2% | 100% | | | 0 |
| C + reorder | 85.77% | 14.84 / 18 | 67.9% | 81.4% | 85.1% | 85.7% | 85.8% | 0% | -1.42 (-3.11 to +0.07) | -1.71 (-1.97 to -1.49) | 3 |
| E T1_2 | 87.05% | 16.47 / 19 | 46.6% | 75.7% | 85.8% | 87.0% | 87.0% | 94.2% | -0.14 (-0.32 to -0.01) | -0.09 (-0.14 to -0.05) | 0 |
| E T1_3 | 86.40% | 16.16 / 19 | 50.1% | 76.4% | 85.3% | 86.3% | 86.4% | 73.5% | -0.79 (-1.86 to -0.08) | -0.39 (-0.53 to -0.28) | 1 |
| E T1_4 | 85.98% | 15.34 / 18 | 61.0% | 79.4% | 85.2% | 85.9% | 86.0% | 26.0% | -1.21 (-2.69 to -0.07) | -1.21 (-1.41 to -1.03) | 3 |
| **E T2_2 (chosen)** | **86.86%** | **16.26 / 19** | 48.8% | 76.6% | 85.7% | 86.8% | 86.8% | 81.8% | -0.33 (-0.78 to +0.00) | -0.29 (-0.40 to -0.20) | 0 |
| E T2_3 | 86.26% | 15.77 / 19 | 55.2% | 78.4% | 85.3% | 86.2% | 86.3% | 52.2% | -0.93 (-2.05 to -0.08) | -0.78 (-1.00 to -0.60) | 1 |
| reorder, walk limit 3 | 87.53% | 16.50 / 19 | 46.0% | 75.6% | 86.0% | 87.5% | 87.5% | 100% | +0.35 (-0.02 to +1.05) | -0.05 (-0.13 to +0.03) | 0 |
| E T2_2, walk limit 3 | 87.04% | 16.19 / 19 | 48.8% | 76.6% | 85.8% | 87.0% | 87.0% | 81.8% | -0.15 (-0.35 to +0.03) | -0.37 (-0.50 to -0.26) | 0 |

All differences against reorder without walk limit, paired, 95% interval from resampling volumes. Budgets: true
reruns (P3's). Within 1 / within 2 for E T2_2: 89.8% / 93.5% (reorder 90.4% / 93.7%). Full tables:
`report_cv5.md`.

Trigger choice on choosing days only (reorder there 90.72% / 16.15): T1_2 90.52% / 16.10, T2_2 90.24% / 15.96
(both within 0.5 points); T1_3, T1_4, T2_3 lose 1.1 to 1.6 points. Fewest images among the eligible: T2_2.

Groups, E T2_2 (exact / images): raster 98.3% / 15.44 (reorder 98.4% / 15.66); outward 84.4% / 16.44 (84.8% /
16.74); choosing days 90.2% / 15.96. Volumes changing by more than 2 points: 14 -3.8, 24 -2.1 (with walk limit 3:
24 -2.1 only).

## What it shows
- Reproduction: reorder 87.19% / 16.553 and C + reorder 85.77% / 14.838, as in P3's report.
- The stage-1 estimate from start + focus ±2 cannot tell "far" from "typical" well enough: the starts are mostly
  3-4 steps off (19,142 of 25,346), and the trigger fires on 84-87% of those. Where it does not fire, C's savings
  come with its losses.
- The loss is in the stigmators: the stigmator-only trigger T2 is better than T1 at the same firing rate.
  E T2_3 (fires 52%) already brings vol_14 back to -9.7 and vol_21 to -4.7.
- Start distance 5: E T2_2 61.7% against reorder 63.4% and C 53.2% (fires on 67% of them).
- Walk limit 3 adds to E as it does to reorder: E T2_2 with walk limit 3 is -0.15 points, -0.37 images.

## Limits
- cv5 only. lso: P2's lso stage models were still training on this PC (P3 agent's run) and no P3 lso finish
  existed when this was written, so lso was not run. r2o not run.
- E is put together from P3's saved ref and C episodes: each episode's finish depends only on that episode's own
  state, so this is exact. Checked by re-simulating vol_15 with E's mixed start: identical success and images.
- The trigger uses the rounded estimated move (the move C would make), fixed before the run. Thresholds were
  chosen on choosing days, but the whole menu was looked at on all 40 volumes in the same run.
- No compute on Jess was needed (the assembly takes 2 s; the check 15 s on one thread here).

Files: `night2/j8_adaptive.py`, `night2/out/j8/j8_cv5.log`, `report_cv5.md`, `cv5_E.npz` (J1 layout, keys
`ET2_2|<budget>|<vol>` and `ET2_2_R3|...`, plus `|mf|` and `|fired|`).
