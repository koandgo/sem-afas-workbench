<!-- theme: 4 -->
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

