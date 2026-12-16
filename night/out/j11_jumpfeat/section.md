<!-- theme: 3 -->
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

