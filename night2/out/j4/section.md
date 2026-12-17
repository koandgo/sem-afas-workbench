# J4: limit on how far the finish may walk from the landing (R = 2, 3)

All 40 volumes, 25,346 episodes, budget 50, replay on identical episodes (J1's dumps and models; engine `night2/j3_stop.py`).
Rule: the finish never checks or accepts a neighbour more than R steps (largest offset on any knob) from the landing; such
neighbours count as unavailable, so no image is spent on them. Bases: `ref` (reorder, no stop), J3's named default `fp_rel20`,
and `fp_abs05` (J3's closest pick, added for J6). Points/images vs the same finish without the limit, 95% interval over volumes.
`*` = scoring-day volume (number withheld).

| split | setting | exact | images mean / p90 | over 25 images | within 1 | within 2 | points | images | volumes losing > 5 | rule |
|---|---|---|---|---|---|---|---|---|---|---|
| lso | ref | 84.87% | 16.98 / 20 | 2.30% | 88.8% | 93.2% | | | | |
| lso | ref, R 2 | 84.89% | 16.56 / 19 | 0.64% | 89.8% | 94.6% | +0.02 (-0.87, +1.32) | -0.42 (-0.70, -0.17) | none | pass |
| lso | ref, R 3 | 85.63% | 16.89 / 20 | 1.45% | 89.6% | 93.3% | +0.75 (-0.02, +2.25) | -0.09 (-0.18, -0.02) | none | pass |
| lso | fp_rel20 | 84.83% | 16.70 / 20 | 1.41% | 88.8% | 93.7% | | | | |
| lso | fp_rel20, R 2 | 84.85% | 16.33 / 19 | 0.35% | 89.9% | 94.9% | +0.02 (-0.87, +1.32) | -0.37 (-0.62, -0.17) | none | pass |
| lso | fp_rel20, R 3 | 85.58% | 16.61 / 19 | 0.88% | 89.6% | 93.8% | +0.74 (-0.02, +2.22) | -0.09 (-0.18, -0.01) | none | pass |
| r2o | ref | 75.78% | 19.08 / 24 | 6.83% | 81.2% | 87.6% | | | | |
| r2o | ref, R 2 | 74.16% | 17.81 / 21 | 1.59% | 81.7% | 88.2% | -1.62 (-4.14, -0.10) | -1.26 (-1.86, -0.75) | 15 -24.6 | **fail** |
| r2o | ref, R 3 | 76.24% | 18.72 / 23 | 5.06% | 81.7% | 87.8% | +0.46 (-0.02, +1.36) | -0.36 (-0.69, -0.13) | none | pass |
| r2o | fp_rel20 | 75.74% | 18.64 / 23 | 5.71% | 81.2% | 88.6% | | | | |
| r2o | fp_rel20, R 2 | 73.88% | 17.41 / 20 | 0.79% | 81.7% | 89.2% | -1.86 (-4.36, -0.29) | -1.23 (-1.76, -0.76) | 15 -24.1 | **fail** |
| r2o | fp_rel20, R 3 | 76.17% | 18.30 / 23 | 3.85% | 81.7% | 88.7% | +0.43 (-0.02, +1.28) | -0.34 (-0.64, -0.13) | none | pass |
| cv5 | ref | 87.19% | 16.55 / 19 | 2.70% | 90.4% | 93.7% | | | | |
| cv5 | ref, R 2 | 86.83% | 16.17 / 18 | 0.42% | 91.0% | 95.1% | -0.36 (-0.97, +0.04) | -0.38 (-0.66, -0.14) | 15 -5.6 | |
| cv5 | ref, R 3 | 87.53% | 16.50 / 19 | 2.10% | 90.9% | 93.7% | +0.35 (-0.02, +1.05) | -0.05 (-0.13, +0.03) | none | |
| cv5 | fp_rel20, R 2 / R 3 | 86.80% / 87.50% | 15.92 / 16.14 | 0.49% / 1.33% | 91.0 / 90.9% | 95.4 / 94.0% | -0.35 / +0.35 | -0.28 / -0.06 | 15 -5.6 / none | |

fp_abs05 with the limit (vs fp_abs05): lso R 2 84.63% / 15.20 (+0.02, -0.25 images), R 3 85.37% / 15.41 (+0.75, -0.05); r2o R 2
73.33% / 16.64 (-1.78; vol_15 -24.1, vol_36 -5.3: fail), R 3 75.57% / 17.33 (+0.46, -0.20: pass). Against `ref` it still fails
on vol_10*, as in J3. Budget columns (true reruns) and raster / outward / choosing-day splits are in `tables.md`; lso ref R 3:
@10 31.0%, @12 66.5%, @15 83.3%, @20 85.6%, @25 85.6%; raster 94.0% / 16.76, outward 83.8% / 16.92, choosing days 89.5% / 16.55.

**Answer.** R = 3 passes the default rule (no loss over 0.5 points under lso and r2o, no volume losing more than 5) on every
base, and adds +0.75 points (lso) and +0.46 (r2o) at 0.1 to 0.4 fewer images. R = 2 fails: under r2o (and cv5) vol_15 loses
24 points (presumably landings more than 2 steps from its optimum; not checked). Recommend R = 3.

## What it shows
- R = 3's whole gain is one volume: vol_14 (+14.5 points lso, +8.7 r2o, +6.8 cv5); every other volume changes by under 1 point.
  It does not touch vol_16, vol_17 or vol_21: their misses are not far walks from the landing.
- R = 2 trims the long tail most (episodes over 25 images: 2.3% to 0.6% lso, 6.8% to 1.6% r2o) and raises within 2, but at
  R = 2 the limit cuts off real optima (vol_15), so it is a cost, not a guard, on an unseen recording type.

## Limits
- Replay only; R = 2, 3 only, as asked; not chosen on choosing days (there are only two settings and R = 3 wins under every split).
- The +0.75 rests on one choosing-day volume; the interval over volumes touches zero (-0.02).

Files: `night2/j4_walk.py`; `night2/out/j4/`: `tables.md`, `report.log`, `run.log`, `{cv5,lso,r2o}.npz` (keys `<setting>|<budget>|<vol>`,
settings `ref`, `fp_rel20`, `fp_abs05` and each with `_R2`, `_R3`; J1's layout).
