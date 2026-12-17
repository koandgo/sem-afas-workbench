# G3: pixel ranker with days held out (lso), all 40 volumes

All 40 volumes, every start (25,346 episodes), 50-image budget, reorder finish (no early stop), table replay. Jump,
feature ranker and direction models: J1's lso models (each day held out). Budget columns are true reruns.
**A. as planned:** one network per held-out day, trained on the other six days, order-blind in vol_14-40 (only pairs
inside one recording shell), same recipe as G2. **B. post hoc (labelled):** outward volumes use G2's raster-only
network (trained on vol_01-13, never on an outward day, so legal under lso); raster volumes keep A's networks.

| networks | move rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days | vs reference: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | sharper AND feature > 0.2 (reference) | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 | | |
| A | sharper AND mean > 0.2 | 84.1% | 16.94 / 20 | 89.6% | 94.2% | 30.7% | 65.9% | 82.5% | 84.1% | 84.1% | 93.4% / 16.76 | 82.1% / 16.97 | 87.6% / 16.56 | -0.76 (-3.46 to +1.02) | -0.05 (-0.22 to +0.16) |
| A | sharper AND pixel > 0.2 | 80.2% | 16.48 / 19 | 92.9% | 98.1% | 29.6% | 61.4% | 78.1% | 80.1% | 80.2% | 93.3% / 16.76 | 77.4% / 16.42 | 78.8% / 16.37 | -4.66 (-12.05 to +1.92) | -0.50 (-0.93 to -0.17) |
| B | sharper AND mean > 0.2 | 85.2% | 16.97 / 20 | 89.5% | 94.3% | 31.0% | 66.7% | 83.5% | 85.2% | 85.2% | 93.4% / 16.76 | 83.4% / 17.02 | 89.2% / 16.56 | +0.30 (-0.44 to +1.12) | -0.01 (-0.18 to +0.20) |
| B | sharper AND pixel > 0.2 | 86.5% | 16.61 / 19 | 92.5% | 98.1% | 31.1% | 67.4% | 84.6% | 86.5% | 86.5% | 93.3% / 16.76 | 85.0% / 16.58 | 89.8% / 16.51 | +1.59 (-0.15 to +3.80) | -0.38 (-0.79 to -0.07) |

Choosing days only, minus reference: A pixel -9.52 points (-20.22 to -1.08); B pixel +1.46 (+0.13 to +3.08), -0.10 images.

| (all 40, lso) | pairs within 2 right | same shell | cross shell | B 0-1 steps | optima rated worse than a neighbour | moves onto optimum refused |
|---|---|---|---|---|---|---|
| A pixel | 93.2% | 91.1% | 97.0% | 92.4% | 6 of 40 | 20 of 240 |
| B pixel | 91.1% | 87.9% | 96.8% | 94.2% | 2 of 40 | 4 of 240 |
| feature ranker | 90.5% | 90.4% | 90.5% | 93.2% | 6 of 40 | 4 of 240 |
| sharpness | 74.7% | 72.4% | 78.6% | 89.1% | - | - |

Volumes losing more than 10 points (pixel rule): A: 6 (choosing days: vol_38 -76, vol_36 -58, vol_39 -51, vol_37 -39,
vol_24 -26; plus vol_10). B: 1 (vol_10, scoring day, number not shown). B, choosing-day changes of 2+ points:
22 -4; 23 +2; 24 +4; 02 +6; 21 +11; 39 +14.

## What it shows

- As planned (A), the pixel rule fails under lso: -4.7 points overall, five choosing-day volumes collapse. It is the
  G1 failure again: on day 10-31 (vol_36-39) and vol_24 the network refuses the move onto the optimum from its stig
  neighbours (16 of the 20 refusals). Order-blind pairs and near-weighting did not prevent it.
- What separates good from bad is whether outward volumes are in the network's training at all: every network that saw
  outward volumes (last night's cv5/lso, tonight's A) breaks some optima; the raster-only network (G2, B) breaks almost
  none (2 of 40 optima, 4 refusals, same as the feature ranker). vol_10, the remaining loss in B, is scored by a
  network trained with outward volumes (its day is raster, so B could not swap it).
- B (post hoc): +1.6 points (-0.15 to +3.80) and -0.38 images (-0.79 to -0.07) on all 40; within 2 steps 93% -> 98%.
  On choosing days +1.5 (+0.13 to +3.08) points. The image saving is real but small next to G2's (-1.15), because
  the lso feature ranker is much better than the r2o one.
- The mean rule is a wash in both A and B.

## Rating tables (for a later job to swap in)

`night2/out/g3/tab/<vol>.npz` (A) and `night2/out/g3/hybrid/tab/<vol>.npz` (B), key `Ppix`, shape (table rows, 6), the
layout of `P` in `finish/dump/<vol>.npz` (d = 2*axis + (0 for +1, 1 for -1); P(neighbour d closer)). NaN where a
synthetic margin frame is involved (0.9% of lookups; the feature ranker's value was used there). G2's raster-only
tables: `night2/out/g2/tab/`. Episode arrays: `night2/out/g3/lso_<day>.npz`, `hybrid/lso_<day>.npz`.

## Limits

- B was chosen after seeing A's lso results (all 40, totals only) and G1; its interval on all 40 includes zero.
- One seed per network. Raster volumes in B still use networks trained with outward volumes (vol_10 loses);
  a raster-only network for raster days (train on the other raster day only) was not tried.
- Replay only; synthetic margin frames get no pixel rating (the live controller would rate them).
