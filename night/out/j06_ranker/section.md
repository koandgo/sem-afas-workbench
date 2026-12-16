<!-- theme: 4 -->
### Learned image comparison (clean ranker)

**Question.** The finisher decides between two neighbouring images with normalised variance (a sharpness score: image variance divided by squared mean). That score points the wrong way in a few volumes. Can a comparison *learned on other volumes* do better, using only clean image features?

**What was built.** A gradient-boosted classifier (the "ranker") looks at two images the controller has taken and answers: is the second one closer to the optimum than the first? Its inputs are the clean features of the first image (135 numbers: no mean brightness, no total power), the feature difference between the two images (134 numbers), and the move between them (3 integers, which the controller knows because it made the move). It does not see the magnification, the step size, the volume, or any absolute position. Training pairs: first image within 3 steps of the optimum on every axis; second image one step away on one axis, one step on two axes, or two steps on one axis (24 moves). "Closer" means a smaller sum of absolute offsets; ties are dropped. Pairs touching a synthetic margin frame are left out of training. Each fit of the full ranker had 159,768 to 199,164 training pairs available and used all of them, with 200 boosting rounds and no early stopping. Each volume is scored by a ranker that never saw it: once with the benchmark's 5 folds, once with the volume's whole acquisition day held out (7 days).

#### (a) Which of two adjacent images is closer?

The table shows, per volume, how often each method picks the closer image of an adjacent pair (one step on one axis), for first images within 1 step of the optimum (27 positions, 162 pairs per volume). For normalised variance, "picks" means the image with the higher score. Weak-8 volumes are in bold. 50% is a coin flip.

| Volume | Normalised variance picks the closer image | Ranker, 5 folds | Ranker, whole days held out |
|---|---|---|---|
| *All 40 volumes* | 83.1% | 94.9% | 94.6% |
| *Weak 8 volumes* | 67.2% | 85.4% | 85.6% |
| *The six where normalised variance fails (vol_14, 16, 17, 21, 22, 24)* | 64.2% | 82.5% | 83.8% |
| *Other 32 volumes* | 87.1% | 97.2% | 96.8% |
| vol_01 | 96.3% | 100.0% | 100.0% |
| vol_02 | 90.1% | 98.8% | 98.1% |
| vol_03 | 92.6% | 100.0% | 100.0% |
| vol_04 | 88.9% | 100.0% | 100.0% |
| vol_05 | 100.0% | 100.0% | 100.0% |
| vol_06 | 88.9% | 100.0% | 100.0% |
| vol_07 | 96.3% | 98.8% | 99.4% |
| vol_08 | 79.0% | 96.3% | 95.7% |
| vol_09 | 85.2% | 100.0% | 100.0% |
| vol_10 | 92.0% | 81.5% | 83.3% |
| vol_11 | 87.0% | 100.0% | 100.0% |
| vol_12 | 85.8% | 99.4% | 95.7% |
| vol_13 | 85.8% | 100.0% | 96.9% |
| **vol_14** | **74.7%** | **89.5%** | **91.4%** |
| vol_15 | 100.0% | 100.0% | 99.4% |
| **vol_16** | **54.3%** | **74.7%** | **78.4%** |
| **vol_17** | **50.0%** | **71.0%** | **73.5%** |
| vol_18 | 93.2% | 100.0% | 99.4% |
| vol_19 | 97.5% | 99.4% | 100.0% |
| vol_20 | 91.4% | 100.0% | 100.0% |
| **vol_21** | **71.0%** | **84.6%** | **84.0%** |
| **vol_22** | **66.0%** | **85.8%** | **85.8%** |
| vol_23 | 80.2% | 100.0% | 100.0% |
| **vol_24** | **69.1%** | **89.5%** | **90.1%** |
| vol_25 | 84.0% | 90.1% | 90.1% |
| vol_26 | 91.4% | 96.3% | 95.7% |
| vol_27 | 87.7% | 92.0% | 92.6% |
| vol_28 | 91.4% | 95.1% | 92.6% |
| vol_29 | 91.4% | 96.9% | 95.7% |
| vol_30 | 56.2% | 92.6% | 94.4% |
| vol_31 | 87.0% | 98.1% | 97.5% |
| vol_32 | 66.7% | 100.0% | 100.0% |
| vol_33 | 90.1% | 100.0% | 100.0% |
| vol_34 | 93.2% | 98.1% | 93.2% |
| vol_35 | 84.0% | 96.3% | 95.1% |
| **vol_36** | **73.5%** | **98.1%** | **94.4%** |
| vol_37 | 92.6% | 91.4% | 90.1% |
| **vol_38** | **79.0%** | **90.1%** | **87.7%** |
| vol_39 | 54.9% | 92.0% | 92.6% |
| vol_40 | 87.7% | 98.8% | 100.0% |

With whole days held out, the ranker differs from normalised variance by +11.4 points over all volumes it was run on and by +19.7 points on the six problem volumes. For the controller, a positive number here means fewer wrong accept/reject decisions next to the optimum; the day-held-out column is the one a new session would see.

#### (b) Is the optimum a fixed point?

The table counts volumes where the comparison keeps the controller on the optimum. "Stays" = from the optimum, none of the 6 neighbours is judged closer. "Returns" = from each of the 6 neighbours, the step back to the optimum is judged closer. For normalised variance both are the same condition (the optimum scores higher than all 6 neighbours).

| Comparison | Stays at optimum (volumes) | Returns from all 6 neighbours | Both | Both, weak 8 | Both, other 32 |
|---|---|---|---|---|---|
| Normalised variance | 38 of 40 | 38 of 40 | 38 of 40 | 6 of 8 | 32 of 32 |
| Ranker, 5 folds | 34 of 40 | 33 of 40 | 33 of 40 | 4 of 8 | 29 of 32 |
| Ranker, whole days held out | 34 of 40 | 33 of 40 | 33 of 40 | 5 of 8 | 28 of 32 |

Volumes where the optimum is not a fixed point: normalised variance: vol_16, vol_17; ranker with 5 folds: vol_10, vol_16, vol_17, vol_35, vol_36, vol_37, vol_38; ranker with whole days held out: vol_10, vol_17, vol_34, vol_35, vol_36, vol_37, vol_38. A finisher using a comparison cannot reliably stop on the optimum in a volume listed here, whatever its search order.

#### (c) End to end: ring finisher with the ranker

The table shows full episodes (all 40 volumes, every start, 50-image budget, episode-weighted). The jump is always the clean cross-probe jump from the 5-fold models; only the finisher's accept rule changes. The clean reference accepts a neighbour when it is sharper by normalised variance and the existing per-axis pair model gives more than 0.2. "Ranker alone" accepts when the ranker's probability exceeds the threshold. "AND ranker" also requires higher normalised variance. Differences are against the clean reference on identical episodes, with a 95% interval from resampling volumes. **The threshold sweep is exploratory**: thresholds were not chosen on training volumes, so the best row is biased upward.

| Accept rule | Ranker trained with | Exact success | Weak 8 volumes | Other 32 | Mean images | Change in exact success, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference (normalised variance AND existing pair model above 0.2) | 5 folds | 79.7% | 37.7% | 94.0% | 17.96 | - | - | - |
| Normalised variance alone, no learned veto | - | 83.1% | 47.4% | 95.2% | 18.56 | +3.34 (-0.77 to +8.49) | +0.60 (+0.18 to +1.14) | 5 / 11 |
| Ranker alone, accept above 0.3 | 5 folds | 76.3% | 36.1% | 89.9% | 17.95 | -3.46 (-13.84 to +5.36) | -0.01 (-0.74 to +0.50) | 15 / 7 |
| Ranker alone, accept above 0.5 | 5 folds | 77.2% | 39.0% | 90.1% | 17.52 | -2.58 (-12.57 to +5.84) | -0.43 (-1.42 to +0.24) | 16 / 5 |
| Ranker alone, accept above 0.7 | 5 folds | 77.6% | 39.0% | 90.7% | 17.22 | -2.15 (-9.85 to +5.09) | -0.73 (-1.84 to +0.02) | 15 / 8 |
| Sharper by normalised variance AND ranker, accept above 0.2 | 5 folds | 83.9% | 44.7% | 97.2% | 17.51 | +4.14 (+1.92 to +6.79) | -0.45 (-1.12 to -0.03) | 15 / 0 |
| Sharper by normalised variance AND ranker, accept above 0.5 | 5 folds | 83.3% | 47.3% | 95.5% | 17.16 | +3.52 (+0.11 to +6.59) | -0.80 (-1.83 to -0.09) | 15 / 2 |
| Ranker alone, accept above 0.3 | whole days held out | 77.3% | 39.2% | 90.2% | 17.97 | -2.45 (-12.67 to +5.96) | +0.01 (-0.54 to +0.41) | 16 / 5 |
| Ranker alone, accept above 0.5 | whole days held out | 76.9% | 39.1% | 89.8% | 17.51 | -2.79 (-12.74 to +5.57) | -0.45 (-1.37 to +0.20) | 16 / 5 |
| Ranker alone, accept above 0.7 | whole days held out | 79.2% | 37.0% | 93.5% | 17.21 | -0.58 (-7.05 to +5.13) | -0.75 (-1.84 to -0.01) | 14 / 8 |
| Sharper by normalised variance AND ranker, accept above 0.2 | whole days held out | 82.2% | 42.6% | 95.7% | 17.65 | +2.46 (-0.47 to +5.16) | -0.31 (-0.73 to -0.04) | 15 / 1 |
| Sharper by normalised variance AND ranker, accept above 0.5 | whole days held out | 82.1% | 46.0% | 94.4% | 17.22 | +2.36 (-0.65 to +5.03) | -0.73 (-1.64 to -0.10) | 15 / 3 |

Best day-held-out row: Sharper by normalised variance AND ranker, accept above 0.2 gives 82.2% exact success at 17.65 images, +2.46 points against the clean reference (95% interval -0.47 to +5.16). If the interval includes zero, the ranker is not a demonstrated improvement to the finish. Rows trained with 5 folds that beat their day-held-out twin show session memorisation, not a better comparison.

The next table repeats two rows with the jump also taken from day-held-out models, so nothing in the controller has seen the test day.

| Accept rule | Ranker trained with | Exact success | Weak 8 volumes | Other 32 | Mean images | Change in exact success, points (95% interval) | Change in mean images (95% interval) | Volumes better / worse |
|---|---|---|---|---|---|---|---|---|
| Clean reference, everything day-held-out | whole days held out | 74.3% | 26.9% | 90.4% | 19.09 | -5.44 (-9.21 to -2.22) | +1.13 (+0.72 to +1.55) | 3 / 20 |
| Ranker alone, accept above 0.5, jump also day-held-out (difference is against the day-held-out reference) | whole days held out | 76.3% | 38.0% | 89.4% | 18.94 | +2.04 (-7.70 to +10.04) | -0.15 (-0.95 to +0.43) | 18 / 6 |
| Sharper AND ranker, accept above 0.5, jump also day-held-out (difference is against the day-held-out reference) | whole days held out | 79.1% | 41.1% | 92.0% | 18.50 | +4.79 (+0.80 to +9.16) | -0.59 (-1.30 to -0.07) | 18 / 3 |

This is the strictest version of the comparison. The first row's difference (if present) is against the 5-fold clean reference.

The next table shows exact success per problem volume for the reference and for the ranker at threshold 0.5.

| Volume | Clean reference | Ranker alone, 5 folds | Ranker alone, days held out | Sharper AND ranker, 5 folds | Sharper AND ranker, days held out |
|---|---|---|---|---|---|
| vol_14 | 20.1% | 31.1% | 27.7% | 25.7% | 21.5% |
| vol_16 | 0.0% | 30.5% | 29.6% | 28.4% | 24.8% |
| vol_17 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| vol_21 | 49.8% | 56.9% | 69.1% | 62.3% | 61.5% |
| vol_22 | 75.4% | 99.9% | 95.6% | 85.7% | 85.7% |
| vol_24 | 70.4% | 100.0% | 100.0% | 89.4% | 89.4% |
| vol_36 | 72.7% | 0.0% | 0.0% | 76.8% | 76.8% |
| vol_38 | 28.1% | 0.0% | 0.0% | 28.1% | 28.1% |

A volume that improves only in a 5-fold column is being recognised from its same-day sibling, not judged better.

#### (d) Which features carry the comparison?

The table compares rankers trained the same way (5 folds only) on one feature group at a time. The single-group rankers see only the feature difference between the two images plus the move, not the first image's own features. Accuracy is the adjacent-pair accuracy of part (a); the last column is the fixed-point count of part (b).

| Inputs | Pair accuracy, all volumes | Weak 8 | The six problem volumes | Other 32 | Optimum is a fixed point (volumes) |
|---|---|---|---|---|---|
| Normalised variance sign (no learning) | 83.1% | 67.2% | 64.2% | 87.1% | 38 of 40 |
| All clean features (anchor image, difference, offset) | 94.9% | 85.4% | 82.5% | 97.2% | 33 of 40 |
| Spectrum shape only (20 radial band differences, mean removed) | 88.5% | 78.8% | 75.7% | 90.9% | 28 of 40 |
| Spectrum ellipse only (16 angular harmonic differences) | 61.7% | 61.9% | 65.1% | 61.7% | 4 of 40 |
| Two scalars only (cut-off frequency and normalised variance differences) | 84.1% | 69.1% | 65.8% | 87.8% | 30 of 40 |

The group whose row is closest to the all-features row carries the comparison. The spectrum-shape group cannot use overall gain or brightness by construction, so if it holds up on the six problem volumes it is the safest input for a finisher. This ablation was not repeated with whole days held out.

#### (e) vol_16 and vol_17: read with care

vol_16 and vol_17 were recorded on the same day and sit in different folds. Under the 5 folds, the ranker that scores vol_16 was trained on vol_17 and the other way round, so it can learn that day's peculiar behaviour (there, normalised variance rises away from the optimum) and look good without having learned a general comparison. Pair accuracy near the optimum: vol_16 normalised variance 54.3%, ranker 5 folds 74.7%, ranker with the day held out 78.4%; vol_17 normalised variance 50.0%, ranker 5 folds 71.0%, ranker with the day held out 73.5%. End to end (ranker alone, threshold 0.5): vol_16 30.5% with 5 folds against 29.6% with the day held out; vol_17 0.0% against 0.0%; the clean reference gets 0.0% and 0.0%. The day-held-out number is the one to trust. Holding the day out removes both siblings from training, so it is also the harshest test: no other session in the data is known to behave like this one.

**Not tested.** Using the ranker's diagonal and two-step comparisons in the finisher (the diagonal tables are saved but unused); choosing the threshold on training volumes; calibration of the probabilities; budgets other than 50 images. The ranker was trained only on first images within 3 steps of the optimum, so its answers further out are extrapolation.

