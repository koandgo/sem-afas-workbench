# Overnight plan, 16–17 Dec 2026

Goal: find out whether the combined search (Bayesian steps, one blur formula jump, more Bayesian steps) beats Bayesian steps alone, and test both on as many DeepFocus images as possible. Everything runs on this laptop (8 CPU threads, GTX 1650). Progress notes go in `local/overnight_log.md`.

## Rules for the night
- **Same fairness rules as before:** non-edge starts, recorded images only, nothing told about grids, edges or distances, every score with brightness left in and divided out, mean ± SD between samples.
- **No tuning on test data.** Choices are made on the FASTGym design samples (2, 6, 10, 15, 19, 22, 26, 30, 34, 38) and the DeepFocus training sets (defocus_series and defocus_series_v2) only. The 30 FASTGym test samples and the DeepFocus test sets (neural_tissue, tin_on_carbon) are each scored once per finished method, and never used to choose between versions.
- **Be gentle with the laptop.** Your other sessions are running (`xgb_vs_hgb`, `ms_final`, `ms_perturb`, `run_v3_on_starts`). At most 5 worker processes, and if free memory falls below about 3 GB, wait. Stop only my own processes.
- **No molab, no uploads.** The local GPU is enough for this. Nothing is committed or pushed.
- **Claude API: $50 cap, expected spend under $10.** Uses: an Opus 5.5 review of the new code for bugs before its results are trusted, and an independent read of the morning report for overclaiming. Claude doesn't take part in any search (no Sonnet re-runs). Spend is logged.

## Steps
1. **Finish the running combined test** (1,794 FASTGym starts and 530 DeepFocus starts, brightness both ways) and score it. Check that "Bayesian only" reproduces earlier results: FASTGym 91.0% / 77.1% on all 40 samples, DeepFocus 79.7% / 67.2%.
2. **Code review by Claude Opus 5.5** of `local/combined.py`, `local/combined_score.py` and the DeepFocus scripts. Fix real bugs and re-run anything affected.
3. **More DeepFocus images.** Cut each full-size image into separate full-detail windows, 388 px each: up to 12 per 1536×2048 image and 4 per 768×1024 image. Each window position becomes its own test field, about 400 fields instead of 47. Compute sharpness and spectra for every window, then run Bayesian only and the combined search on all of them, reported per set.
4. **Better images before the jump.** The formula guesses badly when images 4–6 sit next to each other. Test the original search's own information-seeking probes for images 4–6, then the jump, then Bayesian steps. Choose only on the design and training sets; if it wins there, score it once on the test sets.
5. **Robustness of the Bayesian search** on the DeepFocus training sets only: stop threshold (5, 10 or 20%) and step size. Report how much the score moves; don't pick a winner on test data.
6. **Morning:** update the summary page, notes and memory. Write a short report of what was tried and what held up, with every caveat. Claude reads it for overclaiming before it's final.

## Check-ins
Every hour (about :17 past): read this plan and the log, check running jobs and memory, score anything finished, decide the next step and start it, and add a few lines to the log.
