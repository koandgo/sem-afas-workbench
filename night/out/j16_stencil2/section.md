<!-- theme: 4 -->
### A second stencil: all six neighbours judged together (J16)

**Question.** The ring finish looks at the landing and one neighbour at a time. Can one model that sees the landing and all six neighbours together decide better, and so stop sooner? The model gets the six neighbour-minus-landing feature differences (nothing about a single image on its own) and predicts the remaining offset on each axis. It is trained only on positions whose six neighbours are recorded frames, never on synthetic margin frames. The first jump is the difference-only jump. Training rows per model: about 9182 (all positions) or 4000 (positions within 2 steps of the optimum).

**How often the position after the stencil's correction is the optimum** (5 folds):

| Stencil model trained on | Landing | Episodes | Exactly at the optimum after the correction | Within 1 step after |
|---|---|---|---|---|
| all positions with recorded neighbours | landed exactly | 7924 | 31.4% | 96.9% |
| all positions with recorded neighbours | landed 1 step off | 14031 | 20.2% | 90.3% |
| all positions with recorded neighbours | landed 2 or more steps off | 3391 | 16.3% | 64.8% |
| all positions with recorded neighbours | all landings | 25346 | 23.2% | 89.0% |
| positions within 2 steps of the optimum | landed exactly | 7924 | 68.0% | 100.0% |
| positions within 2 steps of the optimum | landed 1 step off | 14031 | 37.1% | 97.3% |
| positions within 2 steps of the optimum | landed 2 or more steps off | 3391 | 20.7% | 64.2% |
| positions within 2 steps of the optimum | all landings | 25346 | 44.6% | 93.7% |

**End to end.** The reference is tonight's ranker ring with the same jump (candidate C). A stencil episode costs 8 images to the landing, 6 for the neighbours, and 1 to move to the final position.

| Finish | Exact success / mean images (5 folds) | Exact success / mean images (days held out) | Weak 8 | Other 32 | Exact at 20 images | Exact at 15 images | Change vs reference, points (95% interval) | Images change |
|---|---|---|---|---|---|---|---|---|
| Reference: ranker ring (candidate C) | 84.4% / 17.47 | 80.6% / 18.46 | 47.0% | 97.2% | 82.1% | 75.8% | reference | +0.00 |
| Stencil, one corrective move, stop [model trained on all positions] | 23.2% / 14.88 | 15.2% / 14.88 | 8.1% | 28.3% | 23.2% | 30.8% | -61.3 (-71.5 to -50.5) | -2.59 |
| Stencil, move, repeat the stencil until it predicts no move (at most 3 rounds), stop [model trained on all positions] | 28.3% / 23.10 | 18.7% / 24.48 | 9.7% | 34.7% | 22.8% | 30.8% | -56.1 (-67.9 to -44.0) | +5.63 |
| Stencil; stop if it predicts no move, else move and run the ranker ring [model trained on all positions] | 79.2% / 20.69 | 77.7% / 22.14 | 33.5% | 94.7% | 67.3% | 31.4% | -5.3 (-11.0 to -0.6) | +3.22 |
| Stencil, move, then always run the ranker ring [model trained on all positions] | 79.9% / 20.85 | 78.7% / 22.29 | 32.0% | 96.1% | 67.9% | 31.5% | -4.6 (-9.7 to -0.4) | +3.38 |
| Stencil, one corrective move, stop [model trained near the optimum] | 44.6% / 14.89 | 38.0% / 14.87 | 23.2% | 51.8% | 44.6% | 32.1% | -39.9 (-50.4 to -30.2) | -2.59 |
| Stencil, move, repeat the stencil until it predicts no move (at most 3 rounds), stop [model trained near the optimum] | 55.6% / 20.95 | 47.8% / 22.34 | 30.7% | 64.0% | 44.9% | 32.1% | -28.9 (-42.2 to -17.4) | +3.48 |
| Stencil; stop if it predicts no move, else move and run the ranker ring [model trained near the optimum] | 86.1% / 19.28 | 81.0% / 20.56 | 55.2% | 96.6% | 82.4% | 32.5% | +1.7 (-1.6 to +5.1) | +1.81 |
| Stencil, move, then always run the ranker ring [model trained near the optimum] | 87.8% / 19.57 | 82.3% / 20.82 | 56.5% | 98.4% | 84.0% | 32.7% | +3.3 (+1.3 to +5.7) | +2.10 |

Per-volume exact success, weak volumes (5 folds): vol_14: ring 19%, stencil-stop 5%, stencil+ring 26%; vol_16: ring 29%, stencil-stop 9%, stencil+ring 17%; vol_17: ring 0%, stencil-stop 33%, stencil+ring 0%; vol_21: ring 62%, stencil-stop 3%, stencil+ring 47%; vol_22: ring 82%, stencil-stop 2%, stencil+ring 45%; vol_24: ring 89%, stencil-stop 3%, stencil+ring 100%; vol_36: ring 83%, stencil-stop 2%, stencil+ring 15%; vol_38: ring 33%, stencil-stop 10%, stencil+ring 10%.

Not tested: a stencil model that also sees the six jump probes; choosing between stencil and ring per episode; a stencil with diagonal neighbours.

