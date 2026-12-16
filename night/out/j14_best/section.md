<!-- theme: 5 -->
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

