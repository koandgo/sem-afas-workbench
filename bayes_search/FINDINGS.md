# What we learned, tried and considered

## Dataset quirks (none may be used by a controller)

1. **Recording order.** Samples 14-40 were recorded from the best setting outward; 1-13 row by row. Brightness drifts with time, so on 14-40 it follows distance from the answer. Uncorrected `lmin` ranks the best setting first on 39 of 40 samples. Divided by mean squared: 32 of 40. Divided by variance: 24 of 40.
2. **Simulated margin.** The two outer shells are blurred copies of edge images, not recordings. They make up 69% of an average training table. Probes of +-2 on every knob leave the recorded grid for 84% of starts.
3. **The answer is always in the middle** of the grid, so detecting an edge reveals it.
4. **Shared recording days.** Samples from one day sit in different folds. Days: 1-7, 8-13, 14-15, 16-17, 18-24, 25-31, 32-40.
5. **Repeats are identical**, so imaging a setting twice gives no noise estimate.

Your `night/QUIRKS.md` found several of these first; we confirmed 1 and 2 on our own method.

## What worked

- `lmin` as the score (subject to quirk 1).
- Real sharpness maps from other samples as the prior, instead of a smooth Gaussian process.
- Counting evidence half, and keeping unlikely guesses for longer. Dropping them early cost accuracy.
- One more check just before stopping.

## What did not work

| Idea | Outcome |
|---|---|
| Claude comparing two images | No better than the formula on hard pairs |
| Richer input for Claude: crops, spectra, score tables, describe-first, full history | None beat two plain images; full history made searches worse |
| Claude judging "is this exactly the best?" from one image | Weak: similar answers 0, 1 and 2 steps away |
| Classical searches given `lmin` (240 held-out starts, limit 25) | Hill climbing 11%, line search 11%, Nelder-Mead 9%. At limit 50 hill climbing reached 80% in 40 images |
| Combining `lmin` with a second score (total energy, Tenengrad, network) | Worse than `lmin` alone in early tests on 120 starts |
| "Best if no neighbour is better" as the only stop rule | 86.9% in 18.2 images. 23 of 40 samples have false peaks, mostly 3 or more steps away |
| Matching image features (SIFT) between settings | Matches vanish 2 or more steps from the best setting; the picture also shifts, median up to 14 px and at most 78 px |

## Limits of our evidence

- Scores are replays of recorded images. Nothing has run on a microscope.
- One microscope (Hitachi SU7000), 10 materials, 7 days.
- Starts from one sample are not independent. Trust the range over samples, not the number of starts.
- In sections 3 to 5 of RESULTS.md the maps and settings came from samples that also appear in the test, or from tuning samples only.

## In progress

| Work | State |
|---|---|
| Brightness-corrected score for the full benchmark | first number in (72.5% on 640 starts); score level still being fixed |
| Recorded-images-only mode | first version faulty, being debugged |
| RL agent retrained without simulated images, then with corrected inputs | training |
| Ranking the 46 sharpness measures | values computed, ranking not done |
| Automatic tuning | stopped after 60 random settings because it used the old rules; restarts under the corrected ones |
| DeepFocus baseline | paused; about 17 hours left |

## Considered, not started

- Probe-jump's estimate as the search's starting belief.
- One extra image per knob before stopping as the new default.
- Local focus: best setting per image tile, to separate depth from blur.
- Number of SIFT keypoints as a sharpness measure.
- Whole recording days held out for every headline number.
- Retraining probe-jump on recorded images only.

## Reading

- Pertuz et al. 2013, comparison of focus measures: doi 10.1016/j.patcog.2012.11.011
- Batten 2000, SEM autofocus and astigmatism thesis
- DeepFocus: Nature Communications 2024, s41467-024-45042-3
- piBO, beliefs as a prior in Bayesian optimization: Hvarfner et al. 2022
