# G2: pixel ranker retrained for the finish, raster-trained, outward-tested (r2o)

vol_14-40 (27 volumes, every start: 18,487 episodes), 50-image budget, table replay of the reorder finish
(`fc02_skip.simulate`, order = direction model, no early stop). All models trained on vol_01-13 only: jump, feature
ranker, direction models (J1's r2o dumps and cache) and the pixel network. Budget columns are true reruns.

| move rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | choosing days (08-24, 10-08, 10-31) | vs reference: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature ranker > 0.2 (reference) | 71.0% | 19.81 / 24 | 77.3% | 85.0% | 4.7% | 23.0% | 56.2% | 70.0% | 70.9% | 75.2% / 19.31 | | |
| sharper AND mean(pixel, feature) > 0.2 | 71.4% | 19.54 / 24 | 78.0% | 85.4% | 4.7% | 23.2% | 56.6% | 70.5% | 71.4% | 75.7% / 19.28 | +0.47 (+0.07 to +0.92) | -0.27 (-0.78 to +0.10) |
| **sharper AND pixel ranker > 0.2** | **75.3%** | **18.66** / 22 | 84.1% | **98.0%** | 4.8% | 24.2% | 59.2% | 74.3% | 75.3% | 80.1% / 18.68 | **+4.30 (+2.17 to +6.64)** | **-1.15 (-2.07 to -0.39)** |

Pair decisions near the optimum on the 27 outward volumes (B within 2 steps on every knob, single-knob neighbour,
both recorded; % right with a 0.5 cut; same shell = both frames equally far on their worst knob):

| rating | all pairs | same shell | cross shell | B 0-1 steps from optimum | optima rated worse than a neighbour | moves onto the optimum refused (<= 0.2) |
|---|---|---|---|---|---|---|
| pixel (new) | 89.9% | 86.2% | 96.4% | 93.6% | 1 of 27 (vol_16) | 1 of 162 |
| feature ranker (r2o) | 82.0% | 84.5% | 77.5% | 88.4% | 5 of 27 | 4 of 162 |
| mean of the two | 90.2% | 87.3% | 95.5% | 93.7% | 2 of 27 | 1 of 162 |
| sharpness | 70.7% | 70.4% | 71.2% | 86.9% | - | - |

Per volume, exact success feature / pixel (volumes changing by 2+ points): 15: 95/99; 17: 0/10; 20: 97/99; 21: 27/46;
23: 59/71; 24: 53/64; 30: 28/38; 31: 74/81; 34: 85/98; 38: 87/93; 39: 21/41. Largest loss: vol_26 -1.5. No volume
loses more than 2 points; none collapses. vol_10/38-type failure: vol_38 93% (was 0% alone under cv5 last night).

**G3 gate: passed** (pixel rule: lower bound +2.17 > 0, worst volume -1.5 > -10; the mean rule also passes narrowly).

## What it shows

- Trained on raster volumes only (cannot learn recording order), the network rates near-optimum pairs better than the
  r2o feature ranker, most clearly across shells (96% vs 78%), and also within a shell (86% vs 85%).
- In the finish, "sharper AND pixel > 0.2" gains 4.3 points and saves 1.15 images per episode; within 2 steps rises
  from 85% to 98%. The image saving comes from volumes where the feature ranker sent the walk the wrong way (vol_30:
  25.6 -> 16.9 images, vol_39: 21.1 -> 17.6, vol_17: 29.6 -> 20.4, vol_16, vol_22, vol_24).
- The mean rule barely helps (+0.5): a high feature rating alone still clears 0.2 after averaging, so the feature
  ranker's wrong moves pass.
- Recipe (`night2/g2_pixrank.py`): one-step single-knob pairs only (22,932 from 13 volumes); anchors within 3 steps,
  sampled with weight 1/(1+L1)^2 (sum of steps, as fc13; 7.8% of samples have the optimum as anchor); recorded frames
  only; each 256x256 crop standardised by its own mean and std (no brightness level); antisymmetric comparison
  (P(A->B) = 1 - P(B->A)); 1M pair samples (20 min, final weights); logits averaged over 5 fixed windows at test.
- Pixel value missing (synthetic margin frame) in 145 of 71,776 lookups; the feature ranker's value was used there.

## Limits

- One seed, one split (r2o); outward volumes only. Pairs are judged on recorded frames; the live controller would
  run the net on synthetic margin frames, which never happens in this replay (0.2% of lookups fall back).
- Several changes at once (pairs, weighting, antisymmetry, 5 windows); which one matters is not separated.
- Checked: the reference row equals J1's r2o reorder result episode by episode on all 27 volumes.
