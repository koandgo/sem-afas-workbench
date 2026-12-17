# Untrained Bayesian search, with and without a blur formula jump: overnight results

Status: 17 December 2026. Work by Kohen G with Claude Code, on SEM-FASTGym V1.0 and on DeepFocus (Zenodo 8416524).

These searches use **no trained model**: a Gaussian-process (Bayesian) search on image sharpness, optionally helped by a textbook blur formula. We tested whether one jump to the formula's guess helps the Bayesian search on FASTGym and on all three DeepFocus sets. On DeepFocus we also cut every image into separate windows to get 380 fields instead of 47.

**Short answer:**
- **FASTGym:** the plain Bayesian search is best, and the jump adds nothing proven.
- **DeepFocus:** the jump helps on the training fields. On the test fields the evidence is only suggestive.
- **Against the RL agent** on 30 held-back FASTGym samples, the search leads by 17 points with brightness left in, using 4 fewer images. With brightness divided out, the lead isn't proven.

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
