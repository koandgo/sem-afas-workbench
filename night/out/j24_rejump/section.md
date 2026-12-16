<!-- theme: 3 -->
### Jumping twice: a second cross and a second jump (J24)

The jump model sees only differences between images, so it can be reused at the landing: six more probes around the landing, then a second jump (7 more images). This tests whether that is a better use of images than going straight to the finish, either always or only after a long first jump. The controller knows the length of its own jump, so the rule uses nothing it should not know. A second cross taken from a landing near the edge can leave the allowed area; those episodes count as failures. Jump: difference-only; ranker: order-blind.

| Finish | Rule | Episodes that jump twice | Exact success / images (5 folds) | Exact success / images (days held out) | Exact at 25 images | Raster-ordered 13 | Shell-ordered 27 | Starts 4 or 5 steps away | Left the area | vol_14 | Change vs one jump, 5 folds: points (95% interval) / images | Change vs one jump, days held out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sharper AND order-blind ranker | One jump (as in J22) | 0.0% | 85.2% / 17.85 | 83.0% / 18.74 | 84.8% | 98.3% / 16.07 | 82.4% / 18.23 | 81.1% | 0.00% | 19% | reference | reference |
| Sharper AND order-blind ranker | Always jump twice | 100.0% | 85.6% / 22.51 | 85.7% / 23.35 | 85.1% | 98.9% / 21.50 | 82.8% / 22.73 | 82.3% | 0.13% | 34% | +0.4 (-4.3 to +4.3) / +4.66 | +2.7 (-0.4 to +5.9) / +4.61 |
| Sharper AND order-blind ranker | Jump twice if the first jump is 3 steps or more on any knob | 80.0% | 85.5% / 21.55 | 85.3% / 22.47 | 85.0% | 98.9% / 20.18 | 82.6% / 21.84 | 82.1% | 0.13% | 31% | +0.3 (-3.8 to +3.5) / +3.70 | +2.3 (-0.4 to +5.1) / +3.73 |
| Sharper AND order-blind ranker | Jump twice if the first jump is 4 steps or more | 39.5% | 85.0% / 19.67 | 84.1% / 20.48 | 84.6% | 98.3% / 16.36 | 82.2% / 20.38 | 80.1% | 0.07% | 20% | -0.2 (-2.6 to +1.6) / +1.82 | +1.1 (-0.4 to +2.5) / +1.74 |
| Sharper AND order-blind ranker | Jump twice if the first jump is 5 steps or more | 0.2% | 85.3% / 17.86 | 83.0% / 18.75 | 84.8% | 98.3% / 16.07 | 82.5% / 18.24 | 81.1% | 0.00% | 19% | +0.0 (-0.0 to +0.1) / +0.01 | +0.0 (-0.0 to +0.0) / +0.01 |
| Sharper AND order-blind ranker + stencil second opinion | One jump (as in J22) | 0.0% | 88.1% / 18.69 | 86.0% / 20.09 | 87.4% | 98.8% / 16.36 | 85.9% / 19.19 | 84.4% | 0.81% | 19% | reference | reference |
| Sharper AND order-blind ranker + stencil second opinion | Always jump twice | 100.0% | 89.1% / 23.18 | 87.6% / 24.37 | 86.1% | 98.9% / 21.70 | 87.0% / 23.50 | 86.1% | 1.25% | 34% | +1.0 (-0.1 to +2.5) / +4.49 | +1.6 (-0.2 to +3.7) / +4.28 |
| Sharper AND order-blind ranker + stencil second opinion | Jump twice if the first jump is 3 steps or more on any knob | 80.0% | 88.9% / 22.24 | 87.4% / 23.54 | 86.3% | 99.0% / 20.39 | 86.7% / 22.63 | 86.0% | 1.18% | 31% | +0.7 (-0.1 to +2.0) / +3.55 | +1.3 (-0.1 to +3.1) / +3.45 |
| Sharper AND order-blind ranker + stencil second opinion | Jump twice if the first jump is 4 steps or more | 39.5% | 88.2% / 20.42 | 86.4% / 21.68 | 86.5% | 98.7% / 16.65 | 85.9% / 21.22 | 84.5% | 1.02% | 20% | +0.0 (-0.2 to +0.2) / +1.72 | +0.4 (-0.1 to +1.0) / +1.59 |
| Sharper AND order-blind ranker + stencil second opinion | Jump twice if the first jump is 5 steps or more | 0.2% | 88.1% / 18.69 | 86.0% / 20.09 | 87.4% | 98.8% / 16.36 | 85.9% / 19.19 | 84.4% | 0.81% | 19% | -0.0 (-0.0 to +0.0) / +0.00 | +0.0 (+0.0 to +0.0) / +0.01 |

A second jump pays only if its row gains more success than the same images would buy elsewhere (the stencil second opinion buys about 3 points for about 1 image).

