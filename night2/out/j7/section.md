# J7: a different clean sharpness gate in the finish (reorder controller B)

**Conclusion: no gate passes the entry rule. Replacing S fails badly: every clean single measure loses 4 to 54 points
under lso. The only near-miss is "S OR kc" (move if either S or the spectral cutoff kc says sharper). It gains under
both splits at the same image count (lso +1.16 points, r2o +2.58), but under lso it fails the per-volume rule: two
scoring-day volumes lose more than 5 points.** S stays the gate. "S OR kc" is a candidate only if the per-volume rule is relaxed.

All 25,346 starts, 50-image budget, table replay, J1's dumps and direction models (nothing retrained). Budget columns
are true reruns. Differences are against S, paired on identical episodes, 95% interval from resampling volumes (2000 draws).
Volumes losing more than 5 points: scoring-day volumes are shown as `NN*` with no value.

| split | gate | exact | images mean / p90 | within 1 / 2 | @10 | @12 | @15 | @20 | @25 | vs S: points | vs S: images | vols losing > 5 | entry |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lso | S (ref) | 84.87% | 16.98 / 20 | 88.8 / 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | - | - | - | - |
| lso | none65 | 80.85% | 16.63 / 19 | 93.0 / 96.8% | 29.5% | 62.8% | 79.1% | 80.8% | 80.8% | -4.02 (-13.52 to +3.19) | -0.35 (-0.81 to -0.01) | 37 -100, 38 -98.1, 24 -10.2, 07 -6.7, 10*, 25* | fail |
| lso | c132 (kc) | 62.79% | 16.13 / 18 | 91.2 / 97.5% | 28.6% | 53.0% | 62.0% | 62.8% | 62.8% | -22.09 (-30.64 to -14.03) | -0.85 (-1.29 to -0.49) | 30 volumes | fail |
| lso | S AND kc | 62.87% | 16.06 / 18 | 89.8 / 97.4% | 28.6% | 53.0% | 62.0% | 62.9% | 62.9% | -22.00 (-30.33 to -14.03) | -0.93 (-1.38 to -0.56) | 30 volumes | fail |
| lso | **S OR kc** | **86.03%** | 17.03 / 20 | 90.6 / 94.2% | 31.0% | 66.4% | 84.0% | 86.0% | 86.0% | **+1.16 (+0.09 to +2.42)** | +0.05 (-0.03 to +0.12) | 10*, 25* | **fail** |
| lso | lap | 30.56% | 16.36 / 19 | 79.7 / 90.9% | 22.9% | 29.6% | 30.5% | 30.6% | 30.6% | -54.32 (-63.56 to -44.97) | -0.63 (-1.00 to -0.22) | 37 volumes | fail |
| r2o | S (ref) | 75.78% | 19.08 / 24 | 81.2 / 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | - | - | - | - |
| r2o | none65 | 72.69% | 18.58 / 23 | 83.9 / 89.3% | 14.1% | 33.5% | 61.6% | 72.4% | 72.7% | -3.10 (-12.67 to +4.69) | -0.49 (-1.08 to -0.04) | 37 -100, 38 -87.4, 35 -25.0, 24 -8.9, 34 -5.9, 10*, 28* | fail |
| r2o | c132 (kc) | 40.85% | 16.63 / 20 | 78.8 / 96.4% | 13.8% | 25.8% | 37.7% | 40.8% | 40.9% | -34.93 (-44.75 to -24.84) | -2.44 (-3.20 to -1.78) | 26 volumes | fail |
| r2o | S AND kc | 40.53% | 16.53 / 20 | 76.1 / 95.9% | 13.8% | 25.8% | 37.5% | 40.5% | 40.5% | -35.25 (-44.77 to -25.66) | -2.55 (-3.34 to -1.86) | 26 volumes | fail |
| r2o | **S OR kc** | **78.36%** | 19.02 / 23 | 84.4 / 90.6% | 14.5% | 34.3% | 64.4% | 77.2% | 78.2% | **+2.58 (+1.05 to +4.52)** | -0.05 (-0.25 to +0.10) | none | gain, ok |
| r2o | lap | 14.68% | 16.17 / 19 | 55.9 / 88.0% | 10.5% | 13.2% | 14.6% | 14.7% | 14.7% | -61.10 (-70.61 to -50.61) | -2.90 (-3.48 to -2.32) | 37 volumes | fail |

Raster / outward / choosing days, lso (exact / images): S 94.0/16.76, 82.9/17.03, 88.3/16.61; S OR kc 92.9/16.86,
84.6/17.07, 89.7/16.66. r2o: S 98.4/15.66, 71.0/19.81, 78.6/18.71; S OR kc 98.5/15.70, 74.1/19.73, 80.3/18.66. Full rows for every gate are in `tables.md`.

**Choosing step (lso, choosing days only, budget 50, exact / images):** S 88.34/16.61; none20 75.73/17.29, none35 78.90/16.89,
none50 79.00/16.79, **none65 81.75/16.61**; **c132 76.34/16.11**, c010 75.82/16.57, c013 75.97/16.39, c016 74.96/16.10;
S AND c132 75.90/16.08; **S OR c132 89.65/16.66**; lap 37.07/15.68. Rule (declared before the run): highest exact, then fewer images.

Gates (picked from feat.py by definition, before any run; all ignore the frame mean and gain): c132 = kc, the first
frequency where ring power falls below 2x the corner noise power; c010/c013/c016 = log(ring power / noise) at
0.063-0.078, 0.117-0.144 and 0.218-0.268 cycles/px; lap = log(var(Laplacian of frame) / var(frame)), from the rendered
frames (6.9 min for all 40 volumes, under the 20-minute limit).

## What it shows
- S carries information the clean measures lack. Each single clean column, used alone, stops about 1 step short:
  within 2 rises (97%) but exact falls to 63% (lso). My guess, not measured: kc and the ring SNRs flatten near focus.
  lap fails almost everywhere; probably it mostly measures pixel noise (not checked).
- Ranker alone (none65) loses 4 points, and loses all of vol_37 and vol_38: S is a needed second check on the ranker.
- S OR kc: in 581 lso episodes the result changes, 437 won and 144 lost (r2o: 697 won, 43 lost). The gains are on
  outward volumes 21-24 and 39 (+3 to +8 points under lso). Images are unchanged (+0.05).
  The two lso losers (10, 25) are on scoring days. vol_16/17 are also scoring days, so their numbers are not shown here.
- Brightness suspicion (diagnosis only, correlation of S with mean brightness over each lattice's recorded frames):
  median r -0.11 (raster -0.17, outward +0.01), range -0.94 to +0.91, r < -0.5 in 12 of 40 volumes. Worst four:
  vol_16 -0.38, vol_17 -0.41, vol_14 -0.53, vol_21 -0.43. These are moderately negative (darker frames score higher), but
  they are not unusual among the 40 volumes. Brightness is a partial factor, not the whole story.

## Limits
- Kept to the fixed menu (only one c column went into d). No ranker threshold other than 0.2 was tried with the new gates.
- Walk limit 3 was not combined: no gate passed. Nothing retrained; cv5 not run (r2o raster rows are cv5 by J1's rule).
- Saved: `lso.npz`, `r2o.npz` (keys `<gate>|<budget>|<vol>`, J1 layout) for S and S OR kc (`orS_c132`); lap scores in `lap/`.
  The reference reproduces J1's B exactly on every episode and budget (lso 84.87% / 16.98, r2o 75.78% / 19.08).
