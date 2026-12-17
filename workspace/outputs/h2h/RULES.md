# Head-to-head rules: our Bayesian search against their `v4`

Written on 17 December 2026, before any run. The same rules apply to both methods.

1. **Same starts and the same limit.** FASTGym uses the 1,794 non-edge starts (`outputs/fixed_starts_inner.csv`). MoS2 uses its 125 non-edge settings, with all 343 as a secondary check. The limit is 25 images, and the start image counts.
2. **Recorded images only.** Asking for a setting that was never recorded costs one image and returns nothing. The run goes on. Neither method is told the grid size or where its edges are. Neither is trained to read a refusal.
3. **Same counting.** The answer is the image the method chooses. Going back to it costs one image, unless it's the last recorded image.
4. **Training only on other recording days.** This is the Known setting. `v4` is retrained with each of the 7 FASTGym recording days held out in turn, on recorded images only, with their recipe otherwise unchanged. MoS2 uses the `v4` model trained on all 40 FASTGym samples, which were recorded on other days by another instrument. Our search is not trained (the New setting).
5. **Brightness.** Our search runs twice: brightness left in, and divided out. `v4`'s features don't change when an image is multiplied by a constant (largest change 7e-7, checked on MoS2), so one `v4` run counts for both versions.
6. **Settings fixed beforehand.**
   - Ours: stop below 5% with a half step, everywhere. These were chosen on the DeepFocus training fields before MoS2 arrived.
   - `v4`: as published (walk limit 3, ranker threshold 0.2).
   - Neither is tuned here.
7. **Scoring.**
   - FASTGym: mean ± SD between per-sample averages, with paired bootstrap ranges over samples (20,000 draws, seed 0). The headline uses the 30 samples none of our settings were chosen on; all 40 are also shown.
   - MoS2: one series, so the ranges come from resampling starts and are too narrow.
8. **DeepFocus is left out for `v4`.** Each field there has stigmator values at only 11 random points, so `v4`'s fixed ±2-step probes and one-step checks have no images to land on. Substituting the nearest image would test the substitution, not `v4`.

## What changes in `v4` to meet rule 2, and nothing else

- **Simulated frames:** their simulated off-grid frames are set to missing in every table, for training and for runs.
- **The jump:** it's trained only on starts whose six probes are all recorded. If a probe is refused during a run, the jump has no inputs, so it's skipped. The finish then starts from the sharpest image so far, judged by their own sharpness (feature 133). The same applies when the jump lands on an unrecorded setting.
- **Refused checks:** a refused neighbour in the finish is crossed off, as their code already does for a neighbour that isn't sharper.
- **Ranker and direction models:** these keep their recipe. With the simulated frames missing, they can't tell an edge from a neighbour that hasn't been imaged.
