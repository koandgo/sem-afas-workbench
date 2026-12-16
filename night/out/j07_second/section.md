<!-- theme: 3 -->
### Second opinion after the jump

**Question.** After the jump the controller has 8 images: the start, six probes two steps away on each axis, and the landing. The current controller forgets the first seven once it has landed. A second model that sees all eight could (a) correct the landing with one extra move (a hop), and (b) recognise that the landing already is the optimum, so the six-image confirmation ring can be skipped.

**Method.** The second-opinion model gets the stage-1 inputs, the landing image's features, the landing-minus-start feature difference, the stage-1 prediction and its rounding residual, and the jump vector. It uses no brightness-level features, no acquisition context, and no absolute position. Three regressors predict the remaining offset per axis; one classifier predicts whether the landing is exactly the optimum. The training landings come from stage-1 models that had not seen the training volume in question (an inner grouped split), so they are as imperfect as real ones.

**Split: the benchmark's 5 folds.** 25346 episodes on 40 volumes. The landing is inside the imaged area, so a second opinion exists, in 100.00% of episodes; the tables on landing accuracy use those episodes. Each second-opinion model trained on about 20276 landings. Honesty check: the stage-1 jump lands exactly in 27.5% of training-volume episodes when predicted by inner models that did not train on that volume, against 29.2% on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.

This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).

| Episodes | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| All episodes | 25346 | 29.2% | 21.6% | 86.2% | 80.6% | 52.4% | 4.2% | 11.9% |
| Weak 8 volumes | 6434 | 17.4% | 9.9% | 69.6% | 66.8% | 59.5% | 2.3% | 9.8% |
| Other 32 volumes | 18912 | 33.3% | 25.6% | 91.9% | 85.2% | 49.9% | 4.9% | 12.6% |

The hop changes exactness by -7.6 points for one extra image in 52.4% of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.

The same, by how far the start was from the optimum (largest offset on any axis, in lattice steps).

| Start distance | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 35.0% | 32.5% | 92.5% | 92.5% | 50.0% | 5.0% | 7.5% |
| 1 | 1040 | 42.8% | 28.1% | 98.7% | 90.9% | 50.4% | 4.1% | 18.8% |
| 2 | 3920 | 30.1% | 22.7% | 93.4% | 85.9% | 53.1% | 5.4% | 12.9% |
| 3 | 8720 | 37.7% | 25.8% | 92.5% | 87.2% | 51.9% | 4.3% | 16.3% |
| 4 | 10422 | 23.8% | 19.5% | 85.6% | 79.6% | 49.4% | 4.2% | 8.5% |
| 5 | 1204 | 0.0% | 0.2% | 12.1% | 13.8% | 80.2% | 0.2% | 0.0% |

This shows whether the hop helps mainly for far starts, where the first jump is least accurate.

Per axis: share of episodes with zero error on that axis before and after the hop, and the mean absolute error of the predicted remaining offset.

| Axis | Exact on this axis before hop | Exact after hop | Mean landing error before (steps) | Mean error of the predicted remaining offset (steps) |
|---|---|---|---|---|
| focus | 65.3% | 56.5% | 0.455 | 0.662 |
| stigmator x | 60.9% | 59.3% | 0.459 | 0.544 |
| stigmator y | 60.4% | 56.3% | 0.461 | 0.578 |

An axis where the predicted remaining offset is no more accurate than the landing error itself gains nothing from the hop.

Skipping the confirmation ring: the share of all episodes that would stop at the landing with 8 images, and how many of those stops are wrong (the landing is not the optimum). First the second-opinion classifier at several probability thresholds, then the simple rule on the stage-1 rounding residual (the largest distance of the three predicted offsets from a whole number). This is a full sweep, so it is exploratory.

| Stop rule | Share of episodes that stop at 8 images | Wrong among those stops | Share stopping, weak 8 volumes | Wrong among stops, weak 8 volumes |
|---|---|---|---|---|
| Classifier, P(landing exact) > 0.5 | 15.2% | 41.28% | 6.4% | 100.00% |
| Classifier, P(landing exact) > 0.7 | 9.8% | 44.53% | 6.4% | 100.00% |
| Classifier, P(landing exact) > 0.8 | 8.8% | 42.02% | 6.4% | 100.00% |
| Classifier, P(landing exact) > 0.9 | 7.5% | 41.68% | 6.2% | 100.00% |
| Classifier, P(landing exact) > 0.95 | 7.2% | 40.36% | 6.1% | 100.00% |
| Classifier, P(landing exact) > 0.98 | 4.3% | 58.24% | 5.5% | 100.00% |
| Classifier, P(landing exact) > 0.99 | 4.0% | 56.29% | 4.9% | 100.00% |
| Simple rule, rounding residual < 0.05 | 0.1% | 54.84% | 0.1% | 100.00% |
| Simple rule, rounding residual < 0.1 | 0.9% | 53.42% | 0.7% | 75.00% |
| Simple rule, rounding residual < 0.15 | 3.0% | 52.44% | 2.6% | 73.37% |
| Simple rule, rounding residual < 0.2 | 6.9% | 56.04% | 6.3% | 75.62% |
| Simple rule, rounding residual < 0.3 | 22.8% | 59.99% | 21.5% | 76.41% |

At equal share of early stops, the rule with fewer wrong stops is better. Every wrong stop is a failed episode, so a rule is only useful where its wrong share is well below the reference controller's failure rate.

End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.

| Controller | Exact success | Weak 8 volumes | Other 32 volumes | Mean images | Episodes finished in 8 images | Change in exact success vs reference, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (jump, then ring) | 79.73% | 37.7% | 94.0% | 17.96 | 0.0% | - | - | - |
| Second opinion: corrective hop, then ring | 74.33% | 27.1% | 90.4% | 19.25 | 0.0% | -5.41 (-9.49 to -2.07) | +1.30 (+0.96 to +1.66) | 2 / 14 |
| Second opinion: stop at landing if P(exact) > 0.90, else hop, then ring | 72.96% | 27.1% | 88.5% | 18.68 | 7.5% | -6.77 (-10.84 to -3.26) | +0.72 (+0.13 to +1.30) | 1 / 18 |
| Second opinion: stop at landing if P(exact) > 0.95, else hop, then ring | 73.11% | 27.1% | 88.7% | 18.71 | 7.2% | -6.62 (-10.64 to -3.09) | +0.75 (+0.17 to +1.31) | 1 / 18 |
| Second opinion: stop at landing if P(exact) > 0.98, else hop, then ring | 73.34% | 27.1% | 89.1% | 18.92 | 4.3% | -6.40 (-10.56 to -2.85) | +0.96 (+0.47 to +1.46) | 1 / 16 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.1 | 79.41% | 37.7% | 93.6% | 17.87 | 0.9% | -0.32 (-0.45 to -0.21) | -0.09 (-0.11 to -0.07) | 0 / 13 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.15 | 78.69% | 37.4% | 92.8% | 17.67 | 3.0% | -1.04 (-1.31 to -0.79) | -0.29 (-0.33 to -0.24) | 1 / 32 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.2 | 77.16% | 36.7% | 90.9% | 17.29 | 6.9% | -2.57 (-3.17 to -2.02) | -0.66 (-0.77 to -0.57) | 2 / 37 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.3 | 70.29% | 34.0% | 82.6% | 15.74 | 22.8% | -9.45 (-11.27 to -7.61) | -2.22 (-2.52 to -1.94) | 2 / 37 |

A row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.

**Leave-session-out.** Not done (switched off with --no-lso).

**Not tested.** A second hop; a hop size other than the rounded prediction; stop thresholds chosen on training volumes; using the second opinion to order or shorten the ring rather than skip it entirely; budgets other than 50 images. In the replay the landing image is not reused after a hop, which can cost at most one image in rare episodes.

