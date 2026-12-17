# G4: pixel ranker trained only on raster-recorded volumes, every volume under lso

**Entry rule: NO.** Under lso the pixel rule loses 2.7 points. Blocked by the raster days: vol_01 -85, vol_03 -79,
vol_02 -60 (choosing day 03-29), plus vol_10 and vol_11 (scoring day, numbers not shown). Each raster day's network
saw only the other raster day (6-7 volumes). The outward volumes pass (G2's network, 85.0% vs 82.9%).

All 40 volumes, every start (25,346 episodes), 50-image budget, reorder finish, table replay; jump, feature ranker,
direction models = J1's lso models. Networks: outward days = G2's raster-only network (vol_01-13, unchanged);
03-29 held out -> trained on vol_08-13; 04-03 held out -> trained on vol_01-07; G2 settings and seed. Rule fixed in advance.
Budgets are true reruns.

| move rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days | vs reference: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature > 0.2 (J1 reference) | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 | | |
| sharper AND pixel > 0.2 | 82.1% | 16.55 / 19 | 92.4% | 98.1% | 30.5% | 64.4% | 80.2% | 82.1% | 82.1% | 68.8% / 16.40 | 85.0% / 16.58 | 85.1% / 16.45 | -2.73 (-7.75 to +1.26) | -0.44 (-0.86 to -0.14) |
| sharper AND mean > 0.2 | 84.9% | 16.97 / 20 | 89.5% | 94.3% | 30.9% | 66.4% | 83.2% | 84.9% | 84.9% | 91.9% / 16.74 | 83.4% / 17.02 | 89.2% / 16.56 | +0.03 (-1.26 to +1.08) | -0.02 (-0.18 to +0.20) |

Choosing days only, minus reference: pixel -3.24 points (-9.56 to +1.29), -0.16 images; mean +0.88 (+0.17 to +1.92), -0.05 images.
Volumes losing more than 5 points. Pixel: vol_01 -84.8, vol_03 -78.7, vol_02 -59.8, vol_11, vol_10 (scoring day).
Mean: vol_10 only (scoring day). r2o (G2): pixel +4.30 (+2.17 to +6.64), no volume below -1.5.

**Seed check (G2's network, second seed, scored exactly as G2 on r2o, vol_14-40):** pixel +4.10 points (+1.99 to
+6.75), -1.23 images (-2.21 to -0.45), worst volume -2.5 (seed 0: +4.30, -1.15, worst -1.5). The r2o gain is not seed
noise. The two raster-day networks were not re-seeded (no time); their collapses (60-85 points) are far beyond seed noise.

## What it shows

- Same signature as G1: on the broken raster volumes pairs away from the optimum are still 91-98% right, but the
  optimum is rated worse than its neighbours and 4-6 of the 6 moves onto it are refused (vol_01, 02, 03, 10, 11).
- So the failure is not only from outward volumes: a raster-only network trained on one day (6-7 volumes, train
  loss down to 0.002) breaks the other raster day the same way. 03-29 and 04-03 differ in magnification and
  stigmator step (03-29: all 25k mag, DAC 20/60/60; 04-03: 3.5k-25k, DAC 40-80/60-180).
- The mean rule is harmless (+0.03 overall, +0.88 on choosing days) and saves nothing.

## Why networks break at the optimum (best explanation, two lines)

The network partly judges each frame on its own (the head sees both embeddings, and an auxiliary head regresses
distance from one frame), calibrated to how sharp an optimum looks in its training volumes; on a volume whose optimum
looks unlike those (other magnification or stig step) it calls the optimum "past" the best. Recording order (beam
dose: contamination, charging, drift accumulating outward) could add to this, but G4 shows the break without it.
**Dataset quirk?** Training only on raster volumes avoids the recording-order quirk rather than using it, but it
picks training volumes by how they were recorded, so it must be labelled; here it does not fix the failure anyway.

## Tables and arrays

`night2/out/g4/tab/<vol>.npz` (key `Ppix`, dump `P` layout, NaN where a synthetic frame is involved), all 40 volumes.
Episodes: `night2/out/g4/lso_<day>.npz` (outward days copied from `g3/hybrid`, same tables and models).

## Limits

- One seed for the two raster-day networks. A purely comparative network (no auxiliary distance head, head on
  the difference only) is the obvious next test of the explanation; not run.
