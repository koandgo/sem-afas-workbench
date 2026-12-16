<!-- theme: 1 -->
### The three failing volumes (J23)

vol_14, vol_16 and vol_17 are 10 of the 12 missing points. This section only describes them (vol_21 and the healthy vol_15 are shown for comparison). Positions are (focus, stigmator x, stigmator y) in lattice steps from the labelled optimum.

**Where the clean scores peak:**

| Volume | Score | Position of the highest score in the recorded lattice | Rank of the labelled optimum, all recorded frames | Rank among the 27 frames within one step | Neighbours (of six) that score higher than the optimum |
|---|---|---|---|---|---|
| vol_14 | Sharpness (normalised variance) | (+2, +0, +0) | 2 of 1331 | 1 of 27 | 0 of 6 |
| vol_14 | Spectrum cut-off frequency | (+2, +0, +0) | 2 of 1331 | 1 of 27 | 0 of 6 |
| vol_16 | Sharpness (normalised variance) | (+1, +4, -2) | 184 of 729 | 4 of 27 | 2 of 6 |
| vol_16 | Spectrum cut-off frequency | (+0, -1, -1) | 5 of 729 | 4 of 27 | 1 of 6 |
| vol_17 | Sharpness (normalised variance) | (+0, -3, -1) | 466 of 729 | 7 of 27 | 3 of 6 |
| vol_17 | Spectrum cut-off frequency | (+0, -1, +0) | 15 of 729 | 6 of 27 | 2 of 6 |
| vol_21 | Sharpness (normalised variance) | (-1, -4, +1) | 121 of 729 | 1 of 27 | 0 of 6 |
| vol_21 | Spectrum cut-off frequency | (-2, -3, +1) | 3 of 729 | 1 of 27 | 0 of 6 |
| vol_15 | Sharpness (normalised variance) | (+0, +0, +0) | 1 of 1331 | 1 of 27 | 0 of 6 |
| vol_15 | Spectrum cut-off frequency | (+0, +0, +0) | 1 of 1331 | 1 of 27 | 0 of 6 |

**The order-blind ranker at the optimum:**

| Volume | Neighbours the ranker would move to from the optimum (should be 0) | Neighbours from which it would move back to the optimum (should be 6) |
|---|---|---|
| vol_14 | 0 of 6 | 6 of 6 |
| vol_16 | 0 of 6 | 6 of 6 |
| vol_17 | 2 of 6 | 4 of 6 |
| vol_21 | 0 of 6 | 6 of 6 |
| vol_15 | 0 of 6 | 6 of 6 |

**Where the recommended controller ends up** (difference-only jump, sharper AND order-blind ranker, stencil second opinion; 5 folds):

| Volume | Episodes | Exact success | Most common final positions (share of episodes) | Jump lands exactly | Jump lands within 1 step | Episodes that imaged the optimum at some point |
|---|---|---|---|---|---|---|
| vol_14 | 1331 | 19.5% | (+2, +0, +0) 58%; (+0, +0, +0) 19%; (+8, +0, -2) 11%; (+5, -2, -2) 5% | 1.4% | 17.0% | 19.8% |
| vol_16 | 729 | 0.0% | (+0, -1, -1) 57%; (+1, +4, -2) 13%; (+0, -2, +3) 10%; (+1, -3, -1) 9% | 10.4% | 70.4% | 57.5% |
| vol_17 | 729 | 0.0% | (+0, -3, -1) 52%; (+0, -2, -4) 17%; (+0, -4, +0) 13%; (+0, +4, +1) 8% | 18.7% | 82.0% | 53.1% |
| vol_21 | 729 | 66.8% | (+0, +0, +0) 67%; (-1, -4, +1) 33%; (+0, -4, +1) 0% | 12.2% | 61.2% | 67.2% |
| vol_15 | 1331 | 98.9% | (+0, +0, +0) 99%; (+0, -1, +5) 1%; (+1, -4, +1) 0% | 3.6% | 52.7% | 98.9% |

**How to read it.** If nearly all episodes of a volume end on the same position next to the optimum, the controller is consistent and the images simply look best there: either the label is one step off the best-looking frame, or drift has changed the frames since the optimum was recorded (it was the first frame). Neither can be fixed by a better search. If the final positions are scattered, the problem is the jump or the comparison, and better models could help.

**Sharpness along the focus axis through the optimum** (stigmators at the optimum; value minus the value at the optimum, so the optimum is 0.000 and a positive number means that frame scores higher):

| Volume | focus -5 | focus -4 | focus -3 | focus -2 | focus -1 | focus +0 | focus +1 | focus +2 | focus +3 | focus +4 | focus +5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vol_14 | -2.059 | -1.703 | -1.486 | -1.060 | -0.640 | +0.000 | -0.094 | +0.119 | -0.148 | -1.234 | -1.146 |
| vol_16 |  | -0.228 | -0.194 | -0.414 | -0.261 | +0.000 | -0.132 | -0.138 | -0.233 | -0.041 |  |
| vol_17 |  | -0.062 | +0.011 | -0.161 | -0.002 | +0.000 | -0.126 | -0.069 | -0.130 | +0.001 |  |
| vol_21 |  | -0.322 | -0.367 | -0.510 | -0.302 | +0.000 | -0.234 | -0.364 | -0.505 | +0.096 |  |
| vol_15 | -0.828 | -0.920 | -0.773 | -0.654 | -0.320 | +0.000 | -0.269 | -0.624 | -0.845 | -0.475 | -0.606 |

**Where the difference-only jump lands on the focus axis** (landing focus minus the optimum, share of episodes; 5 folds):

| Volume | -3 | -2 | -1 | +0 | +1 | +2 | +3 | beyond ±3 | mean error (steps) |
|---|---|---|---|---|---|---|---|---|---|
| vol_14 | 4% | 18% | 15% | 7% | 10% | 14% | 4% | 26% | +1.08 |
| vol_16 | 0% | 2% | 12% | 55% | 29% | 2% | 0% | 0% | +0.16 |
| vol_17 | 0% | 1% | 24% | 62% | 14% | 0% | 0% | 0% | -0.11 |
| vol_21 | 2% | 11% | 25% | 48% | 12% | 2% | 0% | 0% | -0.36 |
| vol_15 | 1% | 8% | 29% | 27% | 27% | 8% | 0% | 0% | -0.05 |

A jump that lands on a second peak of the sharpness profile, rather than scattered around the optimum, is following what the images look like.

