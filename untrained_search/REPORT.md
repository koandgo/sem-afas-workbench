# Overnight report, 17 Dec 2026

*Paths in this report are as run in the SEM-FASTGym checkout. In this package, `local/X.py` is `code/X.py`, `outputs/combined/X` is `results/X` (the per-search files are in `results/per_search.zip`), and the Claude reviews are in `reviews/`.*
*(Revised after two independent reads by Claude Opus 5.5. Both found every table cell correct but several summaries overstated. Its reviews are in `local/claude_review_report.md` and `local/claude_review_report2.md`.)*

## Bottom line
- **FASTGym: use the plain Bayesian search.** The blur formula jump made no proven difference on the 30 test samples. It costs a quarter to two thirds of an image more, depending on the version.
  - With brightness divided out, the most likely jump might add about 1 point: +1.3 (−0.1 to +3.5) on the 30 test samples, +1.2 (+0.0 to +3.0) on all 40.
- **DeepFocus: the jump helps on the development data** (the 40 training fields, where the jump was judged and the calibration chosen).
  - On the original training fields it adds +4.2 to +15.5 points, depending on the jump version.
  - On their windows it adds +6 to +8 points with brightness divided out, and +1 to +4 with it left in; the middle jump's +1.1 there isn't proven.
- **On the 7 DeepFocus test fields the results are suggestive, not proven.**
  - On the windows with brightness divided out, the jump scored +7.5 to +11.8 points. That's the best of 12 test comparisons, it rests on 7 fields, and it needs fresh data to confirm.
  - With brightness left in, the window gains are about 1 point.
  - On the original test fields Bayesian only already scores 90 to 97%, and the jump scores −0.4 to +5.0 points, unproven.
  - These test fields aren't untouched either: an earlier step-size check and the all-47-field runs included them.
- **Calibrating the step, for Bayesian only, helped on the test fields with brightness divided out:** +7.5 points (+2.1 to +13.9) on the original fields and +6.4 (+2.9 to +12.0) on their windows, for 0.65 to 1 more image.
  - For information-seeking then jump the gain was smaller and unproven: +1.1 (−3.2 to +6.4) on the original fields divided out.
  - With brightness left in the gains are small, or capped at 100%.
  - After calibration, the jump adds nothing on the original test fields, where Bayesian only is already at 97 to 100%. On their windows with brightness divided out it adds +4 to +9.
  - On the 40 training fields, with the same calibrated settings, the jump still helps: +2.8 to +17.0 points on the original fields and +4.0 to +5.9 on the windows with brightness divided out, with fewer images on average. With brightness left in on the windows it adds about nothing. This is development data too.
- **FASTGym, stopping later (below 5% instead of 10%), picked on the design samples, scored once on the 30 test samples:**
  - Brightness left in: +1.3 points (+0.3 to +2.6) for 0.86 more images.
  - Brightness divided out: +2.2 (−0.1 to +5.6), not proven, with a half-size step that beat the full step on the design samples by only 0.2 points.
  - So it's a trade, not a free gain.
- **Against RL on the 30 FASTGym test samples** (ranges from `info_scores.txt`):
  - Brightness left in: Bayesian only scores 17.2 points higher (+9.3 to +25.6) and uses 4.1 fewer images.
  - Brightness divided out: the lead is +3.1 (−7.2 to +12.9), not proven.
  - These samples have been scored with many versions over two days, so they aren't untouched.

## What ran
Everything ran on this laptop (processor plus its GTX 1650 GPU). Nothing was uploaded, committed or pushed.

Every search chose its own images, live, from recorded images only. Each was scored with brightness left in and divided out, and reported as mean ± SD between samples.

The versions compared:
- **Bayesian only:** the start image and two focus probes, then Bayesian steps until no candidate has more than a 10% chance of being sharper. Limit 25 images.
- **Bayesian, then jump:** images 4 to 6 by Bayesian steps, then one jump to the blur formula's guess, then Bayesian steps.
  - Two jump targets ran side by side: the middle of the formula's guesses, and its single most likely setting.
  - Neither was picked on test results. The most-likely target was added to match the earlier molab search.
- **Information-seeking, then jump:** images 4 to 6 chosen by the formula to learn the most, then a jump to the most likely setting, then Bayesian steps.

The data:
- **FASTGym:** 1,794 non-edge starts on 40 samples. Choices were made on the 10 design samples; the 30 test samples were scored once per method.
- **DeepFocus:** 47 fields of view and 530 starts. Choices were made on the 40 training fields (defocus_series and defocus_series_v2); the 7 test fields (neural_tissue, tin_on_carbon) were scored once per method.
- **DeepFocus windows:** every image cut into 4 or 12 separate 388-pixel windows, giving 380 fields and 4,520 starts.
  - Scores are averaged within each original field first, and likely ranges are bootstrapped over original fields.
  - Test ranges rest on just 7 fields.

## Results

**FASTGym, 30 test samples**

| Method | Brightness left in | Brightness divided out |
|---|---|---|
| Bayesian only | 88.8 ± 26.7% in 14.2 ± 1.7 images | 74.7 ± 40.2% in 14.4 ± 2.1 |
| Bayesian, then jump (middle) | 88.6 ± 26.5% in 14.6 ± 1.7 | 74.7 ± 39.8% in 14.8 ± 2.2 |
| Bayesian, then jump (most likely) | 89.0 ± 25.9% in 14.4 ± 1.7 | 76.0 ± 40.0% in 14.6 ± 2.0 |
| Information-seeking, then jump | 88.4 ± 25.4% in 14.8 ± 1.8 | 76.4 ± 39.2% in 15.0 ± 2.2 |
| RL agent, recorded images only | 71.7 ± 25.5% in 18.2 ± 2.7 | same run (it doesn't use our sharpness score) |

- **Design samples:** none of the jump versions clearly beat Bayesian only with brightness left in (the middle jump scored 97.8% against 97.6%). With it divided out, information-seeking then jump scored +3.4 points (−0.5 to +8.9) for 0.7 more images, which isn't proven.
- **The jump lands exactly on the answer only 4 to 11% of the time.** FASTGym starts are close to the answer on a dense grid, so Bayesian steps get there anyway.

**DeepFocus, 47 original fields of view**

| Method | Training, left in | Training, divided out | Test, left in | Test, divided out |
|---|---|---|---|---|
| Bayesian only | 76.8 ± 29.6% in 12.2 | 63.2 ± 36.9% in 13.0 | 96.8 ± 6.6% in 12.8 | 89.6 ± 13.6% in 13.0 |
| Bayesian, then jump (middle) | 84.5 ± 20.0% in 12.0 | 74.2 ± 25.7% in 13.1 | 97.1 ± 5.7% in 12.3 | 90.4 ± 12.1% in 12.7 |
| Bayesian, then jump (most likely) | 81.0 ± 23.7% in 11.9 | 69.0 ± 31.5% in 12.8 | 97.9 ± 4.7% in 12.3 | 90.4 ± 12.1% in 12.6 |
| Information-seeking, then jump | 87.5 ± 20.7% in 11.4 | 78.8 ± 25.7% in 12.2 | 96.4 ± 6.7% in 12.3 | 94.6 ± 9.2% in 12.1 |

- **Training fields, against Bayesian only:**
  - Information-seeking then jump: +10.8 (+5.2 to +16.5) left in and +15.5 (+8.2 to +23.0) divided out, with 0.8 fewer images.
  - Middle jump: +7.8 (+3.5 to +12.2) left in and +11.0 (+6.2 to +16.0) divided out.
- **Test fields:** none of the gains is proven. The best is information-seeking with brightness divided out, at +5.0 (+0.0 to +11.4).

**DeepFocus windows**

| Method | Training, left in | Training, divided out | Test, left in | Test, divided out |
|---|---|---|---|---|
| Bayesian only | 85.0 ± 19.6% in 12.7 | 61.1 ± 24.1% in 13.2 | 93.9 ± 7.1% in 13.4 | 67.4 ± 23.4% in 14.0 |
| Bayesian, then jump (middle) | 86.0 ± 17.6% in 12.6 | 67.2 ± 20.9% in 13.3 | 94.8 ± 7.0% in 13.0 | 74.9 ± 21.4% in 13.7 |
| Bayesian, then jump (most likely) | 87.1 ± 16.5% in 12.4 | 68.7 ± 22.6% in 13.2 | 95.3 ± 5.7% in 12.8 | 77.8 ± 18.3% in 13.4 |
| Information-seeking, then jump | 88.5 ± 13.2% in 12.1 | 68.1 ± 21.7% in 12.9 | 93.9 ± 8.0% in 12.7 | 79.2 ± 15.1% in 13.1 |

- **Test windows, brightness divided out, against Bayesian only:**
  - Middle jump: +7.5 (+5.2 to +9.9).
  - Most likely jump: +10.4 (+6.5 to +14.9).
  - Information-seeking then jump: +11.8 (+5.1 to +18.7).
- **Test windows, brightness left in:** all gains are about 1 point or less.
- **Which jump target looks better depends on the training set.** On the original fields the middle jump wins, by +3.5 and +5.2 points. On the windows the most likely one is slightly ahead, by 1.1 and 1.5 points.

**Calibration** (half step and stop below 5%, chosen on the training fields and applied once to the test fields; uncalibrated scores in brackets)

| Method | 7 test fields, left in | 7 test fields, divided out | Their windows, left in | Their windows, divided out |
|---|---|---|---|---|
| Bayesian only | 100.0% in 14.2 (96.8% in 12.8) | 97.1% in 14.0 (89.6% in 13.0) | 94.7% in 13.1 (93.9% in 13.4) | 73.8% in 14.6 (67.4% in 14.0) |
| Bayesian, then jump (most likely) | 100.0% in 14.1 | 97.5% in 13.1 | 95.0% in 13.0 | 82.6% in 14.0 |
| Information-seeking, then jump | 99.6% in 14.1 | 95.7% in 13.3 | 93.6% in 13.2 | 81.9% in 13.7 |

Calibration costs images on the original fields: +1.0 to +1.9 per search, except +0.5 for the most likely jump with brightness divided out.

**Does the jump still help after calibration?** The calibrated settings were run on the 40 training fields too, which gives more fields than the 7 test fields. Calibrated jump minus calibrated Bayesian only, bootstrap over the 40 fields:

| Method | Original fields, left in | Original fields, divided out | Windows, left in | Windows, divided out |
|---|---|---|---|---|
| Bayesian only (calibrated) | 87.0 ± 20.3% in 14.4 | 66.2 ± 36.6% in 14.5 | 93.7 ± 10.1% in 13.2 | 69.9 ± 24.9% in 14.4 |
| Jump (middle) | +5.2 (+2.0 to +8.8), −0.42 images | +10.5 (+5.8 to +15.8), −0.30 | +0.2 (−0.5 to +1.0), −0.12 | +4.6 (+2.8 to +6.6), −0.14 |
| Jump (most likely) | +2.8 (+0.5 to +5.2), −0.61 | +7.0 (+3.0 to +11.2), −0.32 | +0.4 (−0.5 to +1.5), −0.22 | +4.0 (+1.8 to +6.4), −0.40 |
| Information-seeking, then jump | +4.8 (+0.8 to +9.0), −1.05 | +17.0 (+10.2 to +24.2), −1.13 | +0.0 (−1.2 to +1.4), −0.25 | +5.9 (+2.9 to +9.1), −0.71 |

The gain from calibration itself on these fields (+3 to +10 points for Bayesian only) is in-sample, because the settings were chosen there, so it's optimistic. The jump's gain over Bayesian only is less exposed, because nothing about the jump was tuned on calibrated runs. But the jump was judged on these same fields before, so this is development data, not a clean test.

**FASTGym stop rule and step size** (9 settings tried on the 10 design samples; the rule for picking one was written into the code before any result came in; scored once on the 30 test samples)

| Brightness | Picked on design | 30 test samples, picked | 30 test samples, as planned (stop 10%, step 1) | Difference |
|---|---|---|---|---|
| Left in | stop 5%, step 1 | 90.1 ± 26.1% in 15.0 ± 1.9 | 88.8 ± 26.7% in 14.2 ± 1.7 | +1.3 points (+0.3 to +2.6), +0.86 images |
| Divided out | stop 5%, half step | 76.9 ± 40.8% in 15.1 ± 2.6 | 74.7 ± 40.2% in 14.4 ± 2.1 | +2.2 points (−0.1 to +5.6), +0.75 images |

Stopping later buys 1 to 2 points for about 0.8 more images: a trade, not a free gain. Against RL the picked settings score +18.5 (+10.7 to +26.8) with brightness left in and +5.3 (−6.0 to +15.7) divided out, so the divided-out lead is still not proven.

**Why the Bayesian search misses on FASTGym**
- **Brightness left in:** 177 misses out of 1,794 searches. 86% stopped before reaching the answer.
  - Samples under 60% right are 13, 14, 21 and 35.
  - Sample 35 is at 0%, probably because one recorded setting scores sharper than the answer.
- **Brightness divided out:** 434 misses. In 65% of them, the search ended on or chose an image the score rated sharper than the answer.
  - Samples 16 and 17 have the most such settings: 65 and 120 recorded settings score sharper than the expert's choice. Samples 16, 17, 24 and 37 are at 0% right.
  - Only 8 samples have any such setting.

So on those samples the sharpness score, rather than the search, seems to limit accuracy. That's an inference from how the misses split, not something tested.

## Caveats
- **The 30 FASTGym test samples have been scored with many versions over two days.** They aren't untouched, even though nothing was chosen on them tonight.
- **The DeepFocus test sets are small:** only 7 fields, so their likely ranges are rough. On the original fields Bayesian only already scores 90 to 100%, which leaves little room to show a gain.
- **DeepFocus "right" is easier than FASTGym "right".** About 110 recorded images are spread over a large space, so ending near focus usually means ending on the focused image. Comparisons between methods on the same data are fair, but don't compare DeepFocus percentages with FASTGym ones.
- **The DeepFocus step size was set by hand,** from the dataset's design, before anything was scored: the ±5 µm images serve as the 2-step probes.
  - An earlier step-size check (half and double step) ran on all 47 fields, test fields included, but the setting wasn't changed after it.
  - Tonight's calibration used training fields only.
- **RL ran on recorded images only,** the same rule as every other method here. Under the original benchmark rules, which also allow simulated images, it scores about 73%.
- **Brightness left in can flatter FASTGym samples 14 to 40** because of recording-order drift. The fair score is probably between the two columns.
- **8 of the 1,794 FASTGym starts sit on the answer itself.** Every method, including RL, used the same starts.
- **Image counting changed slightly.** The new code charges an image for going back after a refused last image; the earlier code didn't. The FASTGym scores above use the earlier counting: the "recounted" line printed above each block in the score files is that recount, which changes 69 to 138 of 7,176 to 8,970 searches (all methods together) by one image.

## Suggested next steps
1. Try the DeepFocus recipe on a fresh recording or a live microscope: calibrate the step on a few fields, then use the jump.
2. **A candidate sharpness score for brightness divided out, hmin3. A fresh-data check speaks against it (see the last points below).**
   - Other sharpness measures were made brightness-free by their own scaling law: worked out from each formula, not fitted to answers. They were ranked on the 10 design samples only (`local/measure_free.py`, `outputs/combined/measure_free.txt`).
   - **hmin3** (the weakest-direction second derivative after a blur of 3 pixels, divided by mean brightness squared) rated the answer sharpest on 10 of 10 design samples. The current score did so on 9.
   - In the Bayesian search on the design samples it scored 91.3 ± 21.9% in 13.8 images against 84.2 ± 28.6% in 14.1: +7.1 points (−0.1 to +18.0), not proven.
   - The gain comes from samples 22 and 38, and it's in-sample, because hmin3 was picked on these same samples.
   - **A fresh-data check on DeepFocus argues against it.** On the 47 whole-view frames, which are shrunk like FASTGym's, hmin3 was about +3 points better on the training fields, not proven (`deepfocus_hmin3.txt`).
   - On the full-detail windows it was clearly worse: −6.7 (−11.1 to −2.5) and −4.9 (−10.0 to +0.1) on the training fields, and −10.0 and −14.3 on the test fields (`deepfocus_win_hmin3.txt`).
   - Both scores still rate the focused image sharpest, so hmin3 loses on the way there. It depends on image scale, so it isn't a safe replacement, and I wouldn't spend the FASTGym test samples on it.
3. On FASTGym, keep plain Bayesian search as the headline method.

## Spend and files
- **Claude API:** $1.08 in total: $0.56 for the code review and $0.22 plus $0.30 for two reads of this report. All are logged in `local/overnight_log.md`.
- **Code:** `local/combined.py`, `local/combined_info.py`, `local/combined_score.py`, `local/combined_info_score.py`, `local/deepfocus_windows.py`, `local/deepfocus_robust.py`, `local/claude_review.py`.
- **Results (in `outputs/combined/`):** `scores.txt`, `info_scores.txt`, `info_scores_win.txt`, `win_by_series.txt`, `middle_jump.txt`, `calibration.txt`, `misses.txt`, `fastgym_robust.txt` (script `local/fastgym_robust.py`), `calibration_train.txt`.
