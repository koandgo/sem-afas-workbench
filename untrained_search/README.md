# Untrained Bayesian search, with and without a blur formula jump: overnight results

Status: 17 December 2026. Work by Kohen G with Claude Code, on SEM-FASTGym V1.0 and on DeepFocus (Zenodo 8416524).

These searches use **no trained model**: a Gaussian-process (Bayesian) search on image sharpness, optionally helped by a textbook blur formula. We tested whether one jump to the formula's guess helps the Bayesian search on FASTGym and on all three DeepFocus sets. On DeepFocus we also cut every image into separate windows to get 380 fields instead of 47.

**Short answer:**
- **FASTGym:** the plain Bayesian search is best, and the jump adds nothing proven.
- **DeepFocus:** the jump helps on the training fields. On the test fields the evidence is only suggestive.
- **Against the RL agent** on 30 held-back FASTGym samples, the search leads by 17 points with brightness left in, using 4 fewer images. With brightness divided out, the lead isn't proven.
- **Added later on 17 Dec** ([section below](#added-later-on-17-december)): run as published, your `v4` beats our brightness-free search by about 14 points. Your score alone doesn't help our search. On the new MoS2 STEM series our search with the calibrated settings gets 93–97%.
- **Head-to-head under one set of rules** ([section 4](#4-head-to-head-under-one-set-of-rules)): recorded images only, training only on other recording days. On the 30 FASTGym test samples, our brightness-free search and `v4` are **tied on success** (+2.2 points, range −10.8 to +13.9). Ours uses **1.9 fewer images**, and that gap is proven. Most of `v4`'s published lead came from simulated off-grid frames. On MoS2, ours gets 93% and `v4` gets 38%.

Everything here is averaged **per sample** (FASTGym) or **per field of view** (DeepFocus), then shown as mean ± SD between samples. Your `night/` pages average per start, so convert before comparing (see `bayes_search/RESULTS.md`).

## Rules every run followed
- **Starts:** off every edge of the grid (`inputs/fixed_starts_inner.csv`, 1,794 starts).
- **Recorded images only:** asking for an unrecorded setting is refused and still costs an image.
- **Nothing given away:** the search is never told about grid size, edges, distance to the answer, sample names or dates.
- **Limit of 25 images,** where going back to the sharpest image counts as one.
- **Every score twice:** with brightness left in (log `lmin2`, the RL agent's signal) and with brightness divided out (log `lmin2` minus 2 log mean). On FASTGym samples 14 to 40, brightness drift gives part of the answer away (your `QUIRKS.md`), so the fair score is probably between the two columns.
- **Choices on design data only:** made on the 10 FASTGym design samples (2, 6, 10, 15, 19, 22, 26, 30, 34, 38) and the 40 DeepFocus training fields (`defocus_series`, `defocus_series_v2`). The 30 FASTGym test samples and the 7 DeepFocus test fields (`neural_tissue`, `tin_on_carbon`) were scored once per method.

## Main results

**FASTGym, 30 test samples** (success = ending exactly on the expert's setting)

| Method | Brightness left in | Brightness divided out |
|---|---|---|
| **Bayesian search only** | **88.8 ± 26.7% in 14.2 ± 1.7 images** | **74.7 ± 40.2% in 14.4 ± 2.1** |
| Bayesian, then jump to the formula's most likely setting | 89.0 ± 25.9% in 14.4 ± 1.7 | 76.0 ± 40.0% in 14.6 ± 2.0 |
| Information-seeking images 4 to 6, then jump | 88.4 ± 25.4% in 14.8 ± 1.8 | 76.4 ± 39.2% in 15.0 ± 2.2 |
| RL agent, recorded images only (same starts; it doesn't use our sharpness score) | 71.7 ± 25.5% in 18.2 ± 2.7 | same run |

Bayesian only minus RL: **+17.2 points (+9.3 to +25.6)** with brightness left in, and +3.1 (−7.2 to +12.9) divided out. Both use about 4 fewer images.

**DeepFocus** (success = ending on the expert's focused image, picking among the 111 to 121 recorded images per field)

| Method | 40 training fields, left in | Training, divided out | 7 test fields, left in | Test, divided out |
|---|---|---|---|---|
| Bayesian search only | 76.8 ± 29.6% in 12.2 | 63.2 ± 36.9% in 13.0 | 96.8 ± 6.6% in 12.8 | 89.6 ± 13.6% in 13.0 |
| Bayesian, then jump (middle of the formula's guesses) | 84.5 ± 20.0% in 12.0 | 74.2 ± 25.7% in 13.1 | 97.1 ± 5.7% in 12.3 | 90.4 ± 12.1% in 12.7 |
| Information-seeking images 4 to 6, then jump | 87.5 ± 20.7% in 11.4 | 78.8 ± 25.7% in 12.2 | 96.4 ± 6.7% in 12.3 | 94.6 ± 9.2% in 12.1 |

**Windows**, averaged within each original field first: on the 7 test fields with brightness divided out, the jump adds +7.5 to +11.8 points, with ranges clear of zero. With brightness left in it adds about 1 point. The full tables, the calibration runs and the stop-rule check are in [REPORT.md](REPORT.md).

## Added later on 17 December

### 1. Your `v4` under our rules

> These runs give `v4` simulated off-grid frames and same-day training. [Section 4](#4-head-to-head-under-one-set-of-rules) takes both away, so quote that section for any comparison.

We ran your `v4` code unmodified (branch head 5c5d824, walk limit 3) on our 1,794 non-edge starts. Each sample used the official-fold models that never saw it, and nothing was retrained. Rerun on all 25,346 starts, the same setup gives 87.53% in 16.50 images, exactly your headline. Results are scored like ours: 25 images, per sample, 30 test samples.

| 30 test samples, non-edge starts, 25 images | Success | Images |
|---|---|---|
| Your `v4` | 88.7 ± 27.4% | 16.1 ± 1.8 |
| Our Bayesian search, brightness left in | 88.8 ± 26.7% | 14.2 ± 1.7 |
| Our Bayesian search, brightness divided out | 74.7 ± 40.2% | 14.4 ± 2.1 |
| RL agent, recorded images only | 71.7 ± 25.5% | 18.2 ± 2.7 |

- `v4` minus ours with brightness divided out: **+13.9 points (+4.6 to +25.1)**, for 1.7 more images. Level with ours with brightness left in, which your ledger (row 14) rightly counts as a cheat.
- 68% of these non-edge runs still imaged a simulated off-grid frame, because the ±2 probes reach past the edge. On the 423 starts where `v4` never saw one, the lead is the same: +13.4 (+4.4 to +24.0).
- These runs use the official folds. Your day-held-out table, averaged over our 30 test samples, gives 87.3% (all starts, 50 images), so the lead is about +12 under day-held-out training.
- Files: `results/v4_vs_ours.txt` and `.json`; code `code/v4_inner.py` and `code/v4_inner_score.py`. Our review of your second overnight study is in [reviews/review_of_night2_2026-12-17.md](reviews/review_of_night2_2026-12-17.md).

### 2. Your sharpness score inside our search

We swapped your normalised variance (feature 133, a formula with no model) in for our score, on the 10 design samples. The rule, fixed beforehand, was to take it further only if it gained more than 1 point with brightness divided out. It is far worse: −39.7 points (−61.6 to −18.7) with brightness left in and −32.8 (−54.7 to −13.3) divided out. It rates the answer sharpest on 6 of 10 samples, against 9 of 10 for ours. So `v4`'s lead comes from its trained models, not from the score. File: `results/nv_search.txt`.

### 3. The MoS2 STEM series (new data)

These are the 343 HAADF images of the MoS2 focus × stigmator series your `stem/` test used. The images aren't in this repository; ask the collaborator who recorded them. These settings were fixed before any result:
- The signed settings are read from each image's metadata title. They match your `stem/index.csv` on all 343 files.
- One step is one grid point.
- Our score is computed on the full 512 × 512 frame, with no crop.
- The jump's spectrum features come from your `feat.py` on the centre 388-pixel crop.
- The headline uses the 125 non-edge settings as starts.
- No metadata (C10, C12 and so on) reaches any search.

Our score rates the labelled best as the sharpest of all 343 images, both with brightness left in and divided out.

| Our search, 25 images | 125 non-edge starts, left in | Non-edge, divided out | All 343 starts, left in | All 343, divided out |
|---|---|---|---|---|
| Planned settings (stop below 10%, unit step), Bayesian only | 74.4% in 14.2 | 73.6% in 14.0 | 72.3% in 16.9 | 77.0% in 16.9 |
| Planned settings, then jump to the middle of the formula's guesses | 80.8% in 15.0 | 81.6% in 14.9 | 74.3% in 17.6 | 81.9% in 17.6 |
| **Calibrated settings (stop below 5%, half step), Bayesian only** | **93.6% in 16.5** | **92.8% in 16.5** | **97.1% in 19.6** | **94.8% in 19.5** |
| Calibrated settings, then jump to the middle | 95.2% in 17.2 | 94.4% in 17.1 | 96.5% in 20.1 | 94.5% in 20.0 |

- The calibrated settings were chosen on the DeepFocus training fields before this data arrived. With the planned settings, every miss from a non-edge start stops one grid point off on all three knobs at once, at (1, 1, −1) or (−1, −1, 1). The calibrated settings fix that, for about 2.5 more images.
- With the planned settings, the jump adds +6.4 points with brightness left in (+1.6 to +12.0) and +8.0 divided out (+2.4 to +13.6), on non-edge starts. With the calibrated settings it adds little.
- Your finish alone, from all 343 starts with the bottom-left crop, got 72–88% in about 15 images.
- **One specimen and one session.** The ranges come from resampling starts within the one series, so they're too narrow, and there's no spread between samples.
- Files: `results/mos2/` (`search.txt`, `combined_planned.txt`, `combined_calibrated.txt`, the per-search JSONs, and per-image scores and spectra in `scores.npz` and `spectra.npz`). Code: `code/mos2_build.py`, `code/mos2_search.py`, `code/mos2_jump.py`.

**Which setting does the work on MoS2** (a diagnosis on the test data, not used to choose anything; `results/mos2/search_stop5.txt` and `search_half.txt`): stop below 5% with the unit step gives 97.6% (non-edge, left in) and 100% (divided out) in 17.5 images. The half step with the 10% stop gives 75.2% and 71.2% in 13.3, no better than planned. So the stop threshold does all the work. The planned search stops one grid point off because the diagonal neighbour's chance of being sharper falls just under 10%.

### 4. Head-to-head under one set of rules

The rules were written before any run, and the same rules apply to both methods ([results/h2h/RULES.md](results/h2h/RULES.md)):
- Recorded images only. A refused setting costs one image, returns nothing, and the run goes on.
- Neither method is told the grid size or its edges.
- Same 1,794 non-edge starts, 25 images, same counting.
- Our search: calibrated settings (stop below 5%, half step), untrained.

What changed in `v4`, and nothing else:
- It was retrained with each of the 7 recording days held out, on recorded images only.
- Its simulated off-grid frames were set to missing.
- If a probe is refused, the jump has no inputs, so it's skipped and your finish starts from the sharpest image so far.

`v4`'s features don't change when an image is multiplied by a constant (largest change 7e-7), so one `v4` run counts for both brightness versions.

| 30 FASTGym test samples, non-edge starts, 25 images | Success | Images |
|---|---|---|
| Your `v4`, retrained without simulated frames, days held out | 74.7 ± 33.8% | 17.1 ± 1.1 |
| **Ours, brightness divided out** | **76.9 ± 40.8%** | **15.1 ± 2.6** |
| Ours, brightness left in | 89.5 ± 26.5% | 15.0 ± 2.1 |
| For reference: `v4` as published (simulated frames, same-day training) | 88.7 ± 27.4% | 16.1 ± 1.8 |
| For reference: RL agent, recorded images only | 71.7 ± 25.5% | 18.2 ± 2.7 |

- **Ours (divided out) minus `v4`:** +2.2 points (−10.8 to +13.9), so success is tied. We use 1.94 fewer images (−2.53 to −1.25), and that difference is proven. Ours is better on 14 samples and worse on 4.
- **Ours (left in) minus `v4`:** +14.8 points (+1.8 to +27.9). Brightness drift probably flatters this column on samples 14 to 40.
- **Where `v4`'s published lead came from:** 68% of non-edge starts have a probe past the edge, so `v4` jumped in only 32% of runs. On the 30 test samples it is right 87% of the time when it can jump and 68% when it can't (per-sample means; pooled over all 40 samples, 86% and 63%).
- **On the 427 starts where all six probes were recorded,** the closest stand-in for a real microscope, `v4` leads ours (divided out) by 8.9 points (−20.0 to −0.0). That's borderline, and on these starts ours still uses 2.2 fewer images. This is where `v4` is strongest, and where your trained models clearly earn their keep.
- All 40 samples: ours (divided out) minus `v4` is +7.5 (−3.5 to +17.7).

**MoS2 STEM series.** This uses the `v4` model trained on all 40 FASTGym samples, recorded on another instrument. Ranges come from resampling starts within the one series, so they're too narrow.

| MoS2 | 125 non-edge starts | All 343 starts |
|---|---|---|
| Your `v4`, centre 388-pixel window | 38.4% in 17.8 | 28.9% in 18.6 |
| Your `v4`, mean of five fixed windows | 31.2% in 18.4 | 26.9% in 19.1 |
| Your `v4`, bottom-left window (the one your STEM test picked after seeing the answer) | 80.0% in 16.2 | 74.9% in 18.4 |
| **Ours, brightness divided out, full frame** | **92.8% in 16.5** | **94.8% in 19.5** |

- Your sharpness score (feature 133) ranks the labelled best 1st only in the bottom-left window. In the other four it ranks it 95th to 176th. Ours ranks it 1st to 7th in every window.
- `v4` could jump from the same 27 starts in every window. With the centre window it was right on 24 of those 27 (89%). Across all five windows its jumps were right 53% of the time, so the window choice affects the jump as well as the sharpness score.

**DeepFocus is left out for `v4`.** Each field there has stigmator values at only 11 random points, so `v4`'s fixed probes have nothing to land on.

**Comparison: our search with your simulated frames allowed.** This is the condition `v4` ran under as published.
- Same search, settings, starts and limit as above.
- A request up to 2 steps past the recorded grid gets the benchmark's simulated frame instead of a refusal. That's the 2-step margin built by `sem_fastgym/oob_synth.py`.
- Past the margin it's still refused, as in the official simulator.
- This isn't a fair-rules result: the simulated frames are blurred by a beam model centred on the expert's setting, so they point toward the answer.

| 30 FASTGym test samples, non-edge starts, 25 images | Brightness left in | Brightness divided out |
|---|---|---|
| **Ours, simulated frames allowed** | **89.8 ± 25.9% in 15.0** | **77.3 ± 40.7% in 15.0** |
| Ours, recorded only (table above) | 89.5 ± 26.5% in 15.0 | 76.9 ± 40.8% in 15.1 |
| Your `v4` as published (simulated frames, official folds) | 88.7 ± 27.4% in 16.1 | same |
| Your `v4` under the shared rules | 74.7 ± 33.8% in 17.1 | same |

- **The simulated frames add almost nothing to our search:** +0.3 points (−0.1 to +0.9) with brightness left in, +0.4 (+0.1 to +0.9) divided out, and no change in images. The same rules took `v4` from 74.7% to 88.7%, though `v4`'s published runs also had same-day training.
- **Our search still uses them:** it takes a simulated frame in about 35% of runs, 0.44 per run, mostly the opening focus probes that used to be refused. It picks one as its answer in under 0.5% of runs, and those are misses.
- **Against `v4` as published, both with simulated frames:**
  - Brightness left in: tied, +1.1 (−9.7 to +12.6), with 1.0 fewer images.
  - Brightness divided out: `v4` leads by 11.3 points (−22.7 to −2.2), close to its +8.9 on the all-probes-recorded starts.
- All 40 samples look the same: +0.4 and +0.2 from simulated frames.
- Files: `results/h2h/sim_results.txt` and `.json`, per-start runs in `ours_fastgym_{raw,corrected}_sim.json`. Code: `code/h2h_sim.py`, `code/h2h_sim_score.py`.

**Files:**
- Results: `results/h2h/results.txt` and `.json`. Our per-start runs are in `ours_fastgym_raw.json` and `ours_fastgym_corrected.json`. `v4`'s per-day and MoS2 runs are in `results/h2h/v4_runs/`.
- Code:
  - `code/v4_fair.py`: trains, then runs `v4` under these rules. It imports your code without editing it.
  - `code/h2h_ours.py`, `code/h2h_score.py`.
  - `code/mos2_v4_features.py`, `code/mos2_v4_crops.py`.
- Not included: the 7 retrained day-held-out models (141 MB). `python code/v4_fair.py train DAY` rebuilds each one.

**Paths in the new scripts:** `local/` is `code/` here and `outputs/` is `results/`. Head-to-head outputs go to `outputs/h2h/` and `outputs/v4_fair/`, which are `results/h2h/` and `results/h2h/v4_runs/` here. `local/v4_run/` is a `git archive` of your branch, plus the feature tables and the five official-fold model caches from your `v3_clean/cache` and `finish/cache`. `data_mos2/` is the unzipped MoS2 series.

## Read this before quoting any number
1. **The 30 FASTGym test samples aren't untouched.** We've scored them with many versions over two days. Nothing was chosen on them overnight, but treat them as lightly used.
2. **The DeepFocus test set is 7 fields.** The +7.5 to +11.8 window gain is the best of 12 test comparisons and needs fresh data to confirm. On the original test fields, Bayesian only already scores 90 to 97%.
3. **DeepFocus "right" is easier than FASTGym "right".** Recorded images there are sparse, so ending near focus usually means ending on the focused image. Compare methods within a data set, not across data sets.
4. **The DeepFocus step size (2.5 µm focus, 0.625 stigmator units) was set by hand.** An earlier step-size check included the test fields, though the setting wasn't changed after it. Calibrating the step on the training fields mattered.
5. **Claude Opus 5.5 read the code once and the report twice for overclaiming.** Every table cell matched the score files. Its reviews are in [reviews/](reviews/), and the report includes its fixes.

## Where to look

| You want | Open |
|---|---|
| The full write-up with every table and caveat | [REPORT.md](REPORT.md) |
| The all-methods summary page as a PDF | [view/summary_2026-12-17.pdf](view/summary_2026-12-17.pdf) |
| Score tables as text | [results/](results/) (`info_scores.txt`, `info_scores_win.txt`, `win_by_series.txt`, `calibration.txt`, `calibration_train.txt`, `middle_jump.txt`, `fastgym_robust.txt`, `misses.txt`, `measure_free.txt`, `deepfocus_hmin3.txt`, `deepfocus_win_hmin3.txt`) |
| Every single search (start, images taken, result) | [results/per_search.zip](results/per_search.zip) |
| Your `v4` on our starts, your score in our search, the MoS2 series (added later on 17 Dec) | [results/v4_vs_ours.txt](results/v4_vs_ours.txt), [results/nv_search.txt](results/nv_search.txt), [results/mos2/](results/mos2/) |
| The head-to-head under one set of rules (FASTGym and MoS2) | [results/h2h/RULES.md](results/h2h/RULES.md), [results/h2h/results.txt](results/h2h/results.txt) |
| Our search with simulated off-grid frames allowed (comparison only) | [results/h2h/sim_results.txt](results/h2h/sim_results.txt) |
| Our review of your second overnight study | [reviews/review_of_night2_2026-12-17.md](reviews/review_of_night2_2026-12-17.md) |
| The code | [code/](code/) |
| What was planned, and the night's log | [notes/](notes/) |
| Claude's code review and report reviews | [reviews/](reviews/) |

## What the code does
- `probe_jump.py`: the blur formula search. A particle cloud over a defocus and astigmatism blur formula, with the specimen's spectrum integrated out. Also builds the small spectra file.
- `probe_jump_bayes.py`: the Bayesian step (`beat`). A Gaussian process on log sharpness with a trend and nine length scales averaged by evidence. It images the candidate most likely to be sharper than the best so far, and stops when that chance falls below 10%.
- `combined.py`: the live search on either data set.
  - Arms: Bayesian only, and Bayesian to 6 images then a jump to the formula's middle guess or its most likely setting.
  - The formula runs on a GPU if one is available.
  - Env settings: `DF_SPECTRA`, `DF_TAG`, `DF_ONLY`, `GP_SCALE`, `GP_GAP`, `WORKERS`.
- `combined_info.py`: images 4 to 6 chosen by the formula to learn the most, then the jump.
- Scoring:
  - `combined_score.py` and `combined_info_score.py`: the main tables, with paired bootstraps over samples or fields.
  - `score_extras.py`: everything else in `results/`. Each table was re-run from it and matched the saved file exactly.
- Extra checks:
  - `fastgym_robust.py`: stop rule and step size, picked on the design samples.
  - `measure_free.py`: other sharpness measures made brightness-free by their scaling laws, on the design samples.
  - `deepfocus_hmin.py` and `deepfocus_hmin_win.py`: the hmin3 check on DeepFocus.
- DeepFocus inputs: `deepfocus_spectra.py` (whole-view frames), `deepfocus_windows.py` (388 px windows), `deepfocus_lmin.py` (fast `lmin2`, checked equal to the bank).
- `claude_review.py`: the review calls. The key is read from the system keyring and never stored in a file.

## How to rerun
The scripts expect the SEM-FASTGym repository layout: scripts in `local/`, data in `outputs/`, run from the repository root.

1. **Set up the files:**
   - Copy `code/*.py` to `local/`.
   - Copy `inputs/fixed_starts_inner.csv` to `outputs/`.
   - Copy `inputs/fastgym_spectra.npz` to `outputs/probe_jump/spectra.npz`.
   - Copy `inputs/deepfocus_spectra.npz` to `outputs/deepfocus_jump/spectra.npz`.
2. **Build the sharpness bank** (`outputs/baselines/bank/vol_XX.npz`) with `bayes_search/source/baselines/sharpness_bank.py`. It needs the SEM-FASTGym images.
3. **DeepFocus windows:** `python local/deepfocus_windows.py`.
   - It needs the three Zenodo zips. Edit the `Z` paths at the top: one points to a Downloads folder.
   - It also needs `feat.py` from your `jmgerac/probe-jump` branch on the Python path.
4. **Main runs**, each for `raw` and `corrected`:
   - `python local/combined.py fastgym raw` and `python local/combined_info.py fastgym raw`, and the same with `deepfocus`.
   - For windows, add `DF_SPECTRA=outputs/deepfocus_windows/spectra.npz DF_TAG=_win`.
   - Then `python local/combined_score.py` and `python local/combined_info_score.py` (with `FILE_TAG=_win` for windows).
5. **Calibration runs:** `GP_SCALE=0.5 GP_GAP=0.05`, with `DF_ONLY=neural_tissue,tin_on_carbon DF_TAG=_cal` for the test fields, or `DF_ONLY=defocus_series,defocus_series_v2 DF_TAG=_caltrain` for the training fields.
6. **Then** `python local/score_extras.py <name>` for each extra table.

The searches are deterministic apart from the formula's particle cloud, which is seeded.
