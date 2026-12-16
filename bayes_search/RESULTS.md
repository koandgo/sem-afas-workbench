# Results and how each was measured

Success % / mean images. Unless noted: published rules (simulated margin allowed, `lmin` not brightness-corrected), limit 25, per-sample average. The same numbers with scripts and caveats are in `results/claims.csv`.

## 1. Full benchmark: 40 samples, 25,346 starts

How: `source/local/full_bench.py` ran the frozen search from every start with a 48-image limit and an almost-never stop, recording its favourite and its certainty after each image. Earlier stops are read off those records (`reproduce.py score` and `rules`). RL numbers come from the benchmark's own held-out evaluation files, three seeds averaged. Probe-jump numbers come from `night/out/j22_final/R.npz` on `jmgerac/night-survey` (`source/local/vs_afas.py`).

| Method | Per sample, limit 25 | Per sample, limit 50 | Per start, limit 25 | Per start, limit 50 |
|---|---|---|---|---|
| RL agent | 65.7 / 19.5 | 78.6 / 22.8 | 62.9 | 76.7 |
| Our search, stop 80% | 86.0 / 14.5 | 87.3 / 16.4 | 81.9 | 82.6 |
| Our search, stop 90% | 87.7 / 15.9 | 88.7 / 18.9 | 83.6 | 84.0 |
| Probe-jump, no stencil | 88.4 / 16.9 | 88.6 / 17.3 | 84.8 | 85.2 |
| Probe-jump + stencil | 90.7 / 17.4 | 91.2 / 18.0 | 87.4 | 88.1 |
| Probe-jump + stencil, days held out | not run | 88.9 / 19.7 | not run | 86.0 |

Gain over RL at limit 25: +20.4 points (range +14 to +28) with stop 80%, better on 36 of 40 samples; +22.0 (+16 to +29) with stop 90%.

By group, per sample, limit 25:

| Method | Samples 1-13 | Samples 14-40 | Without 14, 16, 17 |
|---|---|---|---|
| RL agent | 73.1 | 62.1 | 68.2 |
| Our search, stop 80% | 93.2 | 82.6 | 87.5 |
| Our search, stop 90% | 93.9 | 84.7 | 89.4 |
| Probe-jump, no stencil | 98.3 | 83.6 | 95.0 |
| Probe-jump + stencil | 98.8 | 86.8 | 97.6 |

The two methods fail on different samples. At limit 50: samples 16 and 17 are 78% and 100% for our search and 0% for probe-jump; samples 15, 32 and 37 are 50%, 44% and 20% for ours and 98%, 95% and 100% for probe-jump. Our good score on 16 and 17 is suspect: there the best setting is 56-61% brighter than the far edge, and it ranks only 66th and 121st once brightness is divided out. All samples are in `results/per_sample.csv`.

## 2. Corrected scores (unfinished)

| Test | Result | Status |
|---|---|---|
| Our search with brightness divided out, simulated images allowed, 640 starts | 72.5 / 16.3 (uncorrected on the same starts: 88.0 / 15.0; RL 65.6 / 19.5) | provisional |
| ... samples 1-13 | 92.3 (uncorrected 92.8) | provisional |
| ... samples 14-40 | 63.0 (uncorrected 85.6) | provisional |
| RL agent, simulated images refused, all starts, 3 seeds | 50.3 / 20.6 (allowed: 65.7 / 19.5) | measured; the agent was trained with simulated images |
| Our search, recorded images only | none: first version faulty, numbers withdrawn | in progress |
| RL agent retrained without simulated images | training | in progress |

How: 640 starts = 16 per sample, spread from easy to hard for the RL agent (`source/local/tunelib.py`, `arms.py`). The refusal test replays all 15 trained agents (`source/local/real_use_rl.py`); a refused move still costs a step.

Use of simulated images under the published rules: 59% of our searches (6.6% of our images) and 38% of the RL agent's searches (3.6% of its images).

## 3. Is the prior overfitted? 480 starts, 12 per sample, limit 25, stop 80%

| Maps used | Success / images |
|---|---|
| All 32 training maps | 85.0 / 14.7 |
| None from the same recording day | 80.4 / 14.8 |
| None with the same step size | 82.7 / 14.7 |
| 16 random maps | 85.0 / 15.4 |
| 8 random maps | 79.6 / 15.2 |
| RL agent | 65.6 |

Script: `source/local/overfit.py`. Same-day samples are worth about 5 points, so quote day-held-out numbers for new sessions.

## 4. Rule for choosing the next image: 640 starts

| Rule | Stop 80% | Stop 90% |
|---|---|---|
| **Current mix** | **87.7 / 14.9** | **88.4 / 16.4** |
| Upper confidence bound, beta 2 | 87.7 / 16.3 | 89.1 / 18.3 |
| Most disagreement only | 88.3 / 20.1 | 89.5 / 20.6 |
| Most information | 88.0 / 20.2 | 88.9 / 20.8 |
| Expected improvement | 85.0 / 17.8 | 86.4 / 19.3 |
| Thompson sampling | 84.1 / 17.8 | 85.8 / 19.3 |
| Top-two | 83.3 / 18.3 | 84.7 / 19.8 |
| Upper confidence bound, beta 1 | 81.9 / 19.3 | 83.0 / 20.7 |
| Always the favourite | 76.2 / 19.4 | 76.6 / 20.6 |

Script: `source/local/acq.py`. Differences under about 2 points are noise.

## 5. Fixing wrong early stops: 360 starts on the 20 tuning samples

56 of 59 wrong early stops had never imaged the right setting. Last column: success on the four weakest tuning samples.

| Check before stopping | Success / images | Weakest four |
|---|---|---|
| None (current) | 86.4 / 14.6 | 54 |
| Stop at 90% instead | 88.3 / 16.0 | 60 |
| Next-likeliest 1 setting | 88.3 / 15.7 | 62 |
| Next-likeliest 2 | 88.9 / 16.8 | 64 |
| **One neighbour per knob (`sides="axis"`)** | **89.2 / 16.3** | 65 |
| Next-likeliest 3 | 89.7 / 18.0 | 67 |
| All 6 neighbours | 90.0 / 18.6 | 68 |

Scripts: `source/local/lab_stop.py`, `lab_near.py`. Measured on tuning samples only, so confirm on held-out ones before adopting.

## 6. Claude as part of the search: held-out starts

| Method | Starts | Success / images | RL on the same starts |
|---|---|---|---|
| Our search alone, stop 80% | 240 | 84.6 / 14.6 | 65.6 |
| Our search alone, stop 90% | 240 | 87.5 / 16.2 | 65.6 |
| Haiku 5.5 checks each stop | 240 | 86.7 / 15.7 | 65.6 |
| Sonnet 5.5 checks each stop | 120 | 89.2 / 15.8 | 66.1 |
| Opus 5.5 chooses every image from a score table | 60 | 85.0 / 17.3 | 66.1 |
| Sonnet 5.5 chooses every image | 60 | 78.3 / 22.0 | 66.1 |
| Haiku 5.5 chooses every image | 120 | 77.5 / 19.1 | 66.1 |

The rows cover different numbers of starts, so compare each with RL in its own row. Some "chooses every image" searches were cut short when the $25 budget ran out and were answered with their favourite so far. Having Claude check stops was no clear gain over waiting for 90%.

Claude comparing two images: 85% right on 68 pairs, against 75% for the score formula. On 160 hard pairs it was 59-65% right, and the formula 70%.

## 7. Before the map prior

| Method | Limit 25 | Limit 50 | Starts |
|---|---|---|---|
| First GP search, standard sharpness measures | 60.6 | 71.0 | all |
| GP search with `lmin`, no maps, own stop rule | 86.6 / 18.8 | not run | all |
| GP search + trained image network as grader and advisor | 75.2 (62.1 without) | not run | 480 |

**The sharpness score mattered most.** Switching to `lmin` took the GP search from about 60% to 87%. The maps then mainly saved images, about 4 per search. Since `lmin` is the measure that carries the brightness leak, part of that jump is the leak.
