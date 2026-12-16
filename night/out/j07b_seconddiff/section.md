<!-- theme: 3 -->
### Second opinion after the jump, difference-only inputs (J07b)

**This is the difference-only repeat of the second-opinion experiment.** The first version (above or below this section) gave the second model the start and landing images' own features and made the landing worse. Here the jump model and the second-opinion model see only differences between images (probe minus start, landing minus start) plus the jump's own prediction; nothing describes a single image on its own. The reference row uses the difference-only jump. Everything else is as described for the first version.

**Split: the benchmark's 5 folds.** 25346 episodes on 40 volumes. The landing is inside the imaged area, so a second opinion exists, in 100.00% of episodes; the tables on landing accuracy use those episodes. Each second-opinion model trained on about 20276 landings. Honesty check: the stage-1 jump lands exactly in 29.9% of training-volume episodes when predicted by inner models that did not train on that volume, against 31.3% on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.

This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).

| Episodes | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| All episodes | 25346 | 31.3% | 35.1% | 86.6% | 86.8% | 36.9% | 7.4% | 3.6% |
| Weak 8 volumes | 6434 | 19.8% | 20.0% | 70.5% | 71.3% | 42.6% | 4.2% | 3.9% |
| Other 32 volumes | 18912 | 35.2% | 40.2% | 92.1% | 92.1% | 34.9% | 8.5% | 3.5% |

The hop changes exactness by +3.8 points for one extra image in 36.9% of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.

The same, by how far the start was from the optimum (largest offset on any axis, in lattice steps).

| Start distance | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 35.0% | 50.0% | 95.0% | 100.0% | 55.0% | 20.0% | 5.0% |
| 1 | 1040 | 43.3% | 49.9% | 97.5% | 98.3% | 45.7% | 14.1% | 7.5% |
| 2 | 3920 | 33.4% | 41.0% | 93.1% | 93.1% | 41.3% | 11.7% | 4.0% |
| 3 | 8720 | 37.9% | 41.9% | 91.7% | 92.4% | 33.6% | 8.0% | 3.9% |
| 4 | 10422 | 27.3% | 29.6% | 86.4% | 85.9% | 34.0% | 5.5% | 3.2% |
| 5 | 1204 | 0.0% | 0.1% | 21.2% | 24.0% | 62.9% | 0.1% | 0.0% |

This shows whether the hop helps mainly for far starts, where the first jump is least accurate.

Per axis: share of episodes with zero error on that axis before and after the hop, and the mean absolute error of the predicted remaining offset.

| Axis | Exact on this axis before hop | Exact after hop | Mean landing error before (steps) | Mean error of the predicted remaining offset (steps) |
|---|---|---|---|---|
| focus | 67.2% | 68.8% | 0.434 | 0.495 |
| stigmator x | 62.0% | 64.5% | 0.444 | 0.486 |
| stigmator y | 61.7% | 64.9% | 0.446 | 0.480 |

An axis where the predicted remaining offset is no more accurate than the landing error itself gains nothing from the hop.

Skipping the confirmation ring: the share of all episodes that would stop at the landing with 8 images, and how many of those stops are wrong (the landing is not the optimum). First the second-opinion classifier at several probability thresholds, then the simple rule on the stage-1 rounding residual (the largest distance of the three predicted offsets from a whole number). This is a full sweep, so it is exploratory.

| Stop rule | Share of episodes that stop at 8 images | Wrong among those stops | Share stopping, weak 8 volumes | Wrong among stops, weak 8 volumes |
|---|---|---|---|---|
| Classifier, P(landing exact) > 0.5 | 21.5% | 23.40% | 20.4% | 47.98% |
| Classifier, P(landing exact) > 0.7 | 18.3% | 20.79% | 17.3% | 46.67% |
| Classifier, P(landing exact) > 0.8 | 16.4% | 19.24% | 15.7% | 45.38% |
| Classifier, P(landing exact) > 0.9 | 13.9% | 17.62% | 14.0% | 42.06% |
| Classifier, P(landing exact) > 0.95 | 11.5% | 16.19% | 12.6% | 38.96% |
| Classifier, P(landing exact) > 0.98 | 9.0% | 14.70% | 10.9% | 33.85% |
| Classifier, P(landing exact) > 0.99 | 7.1% | 13.76% | 9.6% | 30.97% |
| Simple rule, rounding residual < 0.05 | 0.1% | 58.06% | 0.1% | 71.43% |
| Simple rule, rounding residual < 0.1 | 0.9% | 52.21% | 0.7% | 73.33% |
| Simple rule, rounding residual < 0.15 | 3.3% | 51.31% | 3.1% | 71.07% |
| Simple rule, rounding residual < 0.2 | 7.5% | 53.49% | 6.8% | 73.86% |
| Simple rule, rounding residual < 0.3 | 23.9% | 56.92% | 22.8% | 74.15% |

At equal share of early stops, the rule with fewer wrong stops is better. Every wrong stop is a failed episode, so a rule is only useful where its wrong share is well below the reference controller's failure rate.

End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.

| Controller | Exact success | Weak 8 volumes | Other 32 volumes | Mean images | Episodes finished in 8 images | Change in exact success vs reference, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (jump, then ring) | 80.83% | 40.0% | 94.7% | 17.92 | 0.0% | - | - | - |
| Second opinion: corrective hop, then ring | 80.24% | 38.5% | 94.4% | 18.28 | 0.0% | -0.59 (-1.68 to +0.46) | +0.37 (+0.25 to +0.49) | 8 / 10 |
| Second opinion: stop at landing if P(exact) > 0.90, else hop, then ring | 79.57% | 38.9% | 93.4% | 17.26 | 13.9% | -1.26 (-2.63 to +0.00) | -0.66 (-1.15 to -0.21) | 7 / 14 |
| Second opinion: stop at landing if P(exact) > 0.95, else hop, then ring | 79.88% | 38.9% | 93.8% | 17.44 | 11.5% | -0.95 (-2.16 to +0.18) | -0.47 (-0.93 to -0.06) | 7 / 13 |
| Second opinion: stop at landing if P(exact) > 0.98, else hop, then ring | 80.13% | 39.2% | 94.1% | 17.63 | 9.0% | -0.71 (-1.76 to +0.31) | -0.28 (-0.69 to +0.08) | 7 / 13 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.1 | 80.50% | 39.9% | 94.3% | 17.83 | 0.9% | -0.34 (-0.47 to -0.21) | -0.09 (-0.10 to -0.07) | 0 / 13 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.15 | 79.64% | 39.4% | 93.3% | 17.61 | 3.3% | -1.20 (-1.50 to -0.89) | -0.31 (-0.36 to -0.26) | 2 / 30 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.2 | 77.99% | 38.5% | 91.4% | 17.21 | 7.4% | -2.84 (-3.42 to -2.24) | -0.70 (-0.79 to -0.62) | 2 / 37 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.3 | 71.23% | 35.5% | 83.4% | 15.63 | 23.9% | -9.61 (-11.43 to -7.71) | -2.29 (-2.59 to -2.03) | 2 / 37 |

A row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.

**Split: leave one acquisition day out (7 days).** 25346 episodes on 40 volumes. The landing is inside the imaged area, so a second opinion exists, in 100.00% of episodes; the tables on landing accuracy use those episodes. Each second-opinion model trained on about 21725 landings. Honesty check: the stage-1 jump lands exactly in 17.4% of training-volume episodes when predicted by inner models that did not train on that volume, against 19.3% on the held-out volumes. Similar values mean the second model trained on landings as bad as the ones it is tested on.

This table shows how often the position is exactly the optimum before and after one corrective hop (the hop moves by the rounded predicted remaining offset; no hop when that is zero).

| Episodes | n | Landing exact, before hop (8 images) | Exact after hop (9 images) | Within 1 step before | Within 1 step after | Share that hop | Hop reaches the optimum | Hop leaves the optimum |
|---|---|---|---|---|---|---|---|---|
| All episodes | 25346 | 19.3% | 19.4% | 82.7% | 82.8% | 51.6% | 6.4% | 6.3% |
| Weak 8 volumes | 6434 | 13.5% | 13.0% | 66.6% | 67.7% | 52.7% | 4.9% | 5.4% |
| Other 32 volumes | 18912 | 21.3% | 21.6% | 88.2% | 87.9% | 51.2% | 6.9% | 6.6% |

The hop changes exactness by +0.0 points for one extra image in 51.6% of episodes. 'Hop leaves the optimum' is the damage: episodes that had landed exactly and were moved away.

End to end, all starts, 50-image budget. The hop image is counted: one image is added to every episode that hopped, and those controllers were replayed with a 49-image budget so that the total never exceeds 50.

| Controller | Exact success | Weak 8 volumes | Other 32 volumes | Mean images | Episodes finished in 8 images | Change in exact success vs reference, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (jump, then ring) | 77.58% | 30.4% | 93.6% | 18.61 | 0.0% | - | - | - |
| Second opinion: corrective hop, then ring | 76.73% | 30.0% | 92.6% | 19.22 | 0.0% | -0.84 (-1.77 to -0.05) | +0.61 (+0.42 to +0.81) | 5 / 15 |
| Second opinion: stop at landing if P(exact) > 0.90, else hop, then ring | 76.67% | 30.8% | 92.3% | 18.68 | 6.9% | -0.90 (-1.88 to -0.04) | +0.07 (-0.28 to +0.41) | 8 / 16 |
| Second opinion: stop at landing if P(exact) > 0.95, else hop, then ring | 76.69% | 30.5% | 92.4% | 18.80 | 5.5% | -0.88 (-1.87 to -0.06) | +0.19 (-0.14 to +0.51) | 6 / 16 |
| Second opinion: stop at landing if P(exact) > 0.98, else hop, then ring | 76.73% | 30.3% | 92.5% | 18.94 | 3.8% | -0.85 (-1.79 to -0.06) | +0.32 (+0.02 to +0.63) | 6 / 15 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.1 | 77.12% | 30.3% | 93.0% | 18.52 | 0.8% | -0.46 (-0.59 to -0.34) | -0.09 (-0.11 to -0.07) | 0 / 20 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.15 | 76.04% | 30.0% | 91.7% | 18.32 | 2.8% | -1.54 (-1.87 to -1.22) | -0.30 (-0.34 to -0.26) | 0 / 35 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.2 | 73.97% | 29.6% | 89.1% | 17.91 | 6.7% | -3.61 (-4.38 to -2.88) | -0.71 (-0.80 to -0.61) | 2 / 36 |
| Simple rule: stop at landing if stage-1 rounding residual < 0.3 | 65.74% | 27.3% | 78.8% | 16.29 | 21.9% | -11.84 (-13.87 to -9.78) | -2.33 (-2.62 to -2.06) | 2 / 36 |

A row is a real improvement only if its interval for exact success excludes zero; fewer images at equal success is also a gain. The stop thresholds were not tuned on training volumes, so those rows are exploratory.

**Leave-session-out.** Done: the second block of tables above repeats the headline with whole acquisition days held out, including the inner split (by day).

**Not tested.** A second hop; a hop size other than the rounded prediction; stop thresholds chosen on training volumes; using the second opinion to order or shorten the ring rather than skip it entirely; budgets other than 50 images. In the replay the landing image is not reused after a hop, which can cost at most one image in rare episodes.

