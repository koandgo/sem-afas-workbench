# Scoring plan

One way of scoring, used by everyone, so numbers from different people can be compared. Items marked **to decide** are open and need a team decision before work starts.

## The script

`score.py` implements this page. No number is reported that was computed another way.

    python score.py new                     # choosing days only: use while tuning (about 5 seconds)
    python score.py new --vs v2_stencil     # compare two controllers on identical episodes
    python score.py new --final             # adds the scoring days and all 40: once per candidate, at the end

- It reads saved episode arrays (layout in `RESULTS_GUIDE.md`), stored under the key `<name>|<scheme>|<budget>__<vol>` with scheme `lso` or `cv5` and budget 50 and 25. Use `--file` for a controller that is not one of the saved names (`v2_stencil`, `new`, `new_stencil`).
- Without `--final` it shows nothing from the scoring days.
- Every run is appended to `out/score_log.jsonl`, which is the list of variants tried. A second `--final` run of the same name is flagged.
- Checked against the overnight results: it reproduces `v2_stencil` (82.5535%, 17.3139 steps) and both new controllers exactly.

## The metric

- **Exact success:** the controller stops exactly on the labelled optimum. This is the first judging criterion.
- **Mean steps:** the second criterion. Report it next to success, always.
- **Budget:** 50 steps. The start image is step 1. Every move is one step, including the move back to the final position. Looking again at an image already taken costs nothing; moving there does.
- **Other outcomes are failures:** stopping elsewhere, leaving the allowed area (more than 2 steps outside the recorded lattice), running out of steps. Report the share that left the area separately; the target is 0%.
- **Scope:** all 40 volumes, every start (25,346 episodes), weighted by episode as the benchmark does. Also report the mean over volumes, because large volumes dominate the episode-weighted number.
- **Second budget:** also report success at 25 steps.

## Two ways of holding data out

| Name | What is held out | Use |
|---|---|---|
| **Days held out** | Every volume recorded on the same day as the test volume (7 days) | **Headline.** Volumes from one day look alike, so this is the honest estimate. |
| **5 folds** | The benchmark's official folds (`../configs/folds_cv5.json`) | Secondary, for comparison with the published baselines. Same-day volumes sit on both sides of every fold. |

Acquisition days: 03-29 (`vol_01` to `07`), 04-03 (`vol_08` to `13`), 08-24 (`vol_14`, `15`), 08-27 (`vol_16`, `17`), 10-08 (`vol_18` to `24`), 10-29 (`vol_25` to `31`), 10-31 (`vol_32` to `40`).

A model never scores a volume it trained on. There is one model per fold (or per held-out day), not one per volume. A single model trained on all 40 volumes is made only at the end, for the real controller.

## Choosing settings without fooling ourselves

All 40 volumes have already been used to choose thresholds and finishers, so no data is untouched. From now on:

- **Decided (16 December 2026):** the seven days are split into "choosing" days and "scoring" days. Settings are tuned only on the choosing days; the scoring days are run once per candidate at the end. Choose on 03-29, 08-24, 10-08, 10-31 (25 volumes, 16,727 episodes); score on 04-03, 08-27, 10-29 (15 volumes, 8,619 episodes). Each side has raster-ordered and shell-ordered volumes and at least one hard volume.
- `vol_16` and `vol_17` are on the scoring side. Studying why they fail (PLAN step 3b) is allowed. A fix designed after looking at them must be a general rule that also holds on the choosing days, and its score on those two volumes is then reported as already studied.
- A sweep's best row is biased upward. Report the sweep, then confirm the winner on the scoring days.
- Keep a list of every variant tried. A result picked from 50 variants is weaker than one picked from 3.

## Comparing two controllers

- Compare on identical episodes (same volumes, same starts).
- Failures cluster by volume, so uncertainty comes from resampling the 40 volumes, not from the episode count. Use `boot_diff` in `nlib.py`: it returns the difference in success with a 95% interval, and the difference in steps.
- With 40 volumes, differences under about 1.5 points are usually not distinguishable. Say so instead of ranking them.

## What a controller may use

Allowed: the images it has taken in this episode, the moves it has made, and models trained on other volumes.

Not allowed (see `QUIRKS.md` for why each matters):

- Brightness-level features (mean brightness, total un-normalised power; features 134 and 136 in the tables).
- Acquisition context (magnification, DAC step size).
- Any knowledge of where the recorded lattice ends, or that the optimum is at its centre.
- Recognising synthetic margin frames.
- Anything that depends on the order in which frames were recorded.

If a learned model might be picking one of these up indirectly, that is a leak to report and test, not a result.

Each of these is tracked with its measured value in [`CHEATS.md`](CHEATS.md). At the end we report two numbers: the trustworthy controller, which uses none of them, and an "everything allowed" controller that uses all of them, labelled as not trustworthy.

## Standard breakdowns to report

- All 40; raster-ordered (`vol_01` to `13`) and shell-ordered (`vol_14` to `40`) separately.
- Without `vol_14`, `vol_16`, `vol_17` (shown for information; never the headline).
- By start distance (largest offset on any knob, 0 to 5).
- Share of episodes that imaged the optimum and still failed.
- Share that left the allowed area.
- Per-volume table (as in `RESULTS_BY_VOLUME.md`).

## Replay versus real run

Scoring here replays episodes from precomputed feature tables. The replay reproduces the stored `v2_stencil` result exactly (82.5535%, 17.3139 steps) and matches the official simulator on the finishers that were checked. It does not capture noise when an image is retaken, drift during an episode, or compute time per step. Before a number is submitted, the controller must be built for real and run on the official simulator.
