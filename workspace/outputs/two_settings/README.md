# Two settings, recorded images only

Scored on `outputs/fixed_starts_100.csv`: 4,000 searches, 100 starts for each of the 40 samples. Code: `local/two_settings.py`.

| Setting | What the search knows beforehand |
|---|---|
| known | Score maps of other samples, but only samples in the training folds that were recorded on other days than the test sample. Every fitted number (score level, error size, fall past the recorded range) comes from those same samples. |
| new | Nothing from any sample. 1,024 general peak shapes drawn from broad ranges fixed beforehand (`SHAPES` in the code). |

Each setting is run on two signals:

- `raw`: the sharpness score `lmin`. It rises with brightness, and on samples 14-40 brightness follows the recording order, which started at the best setting.
- `corrected`: `lmin / mean brightness squared`. On samples 14-40, log(lmin) rises about 1.5 per unit of log(brightness), not 2, so this may correct too much.

## Rules

- The search never gets a sample name, date, grid size or grid edge. Names and dates only decide which samples are left out.
- At first, every setting within 10 steps of the start on each knob is equally likely.
- Asking for a setting that was not recorded costs one image and rules out only that setting.
- At most 24 requests, start included. One more image is charged when the answer is not the last setting imaged, so the total is at most 25.

## Not fully independent of these samples

- `TEMPER` (0.5) and `SWITCH` (0.5) are carried over from earlier work that used 20 of these samples.
- Preference for near settings (`NEARER`, value halved per extra step): fixed, not fitted, but added after looking at 30 searches of a first version that spent most images on settings that do not exist. It only orders requests.

## Scores

Success and images are averaged per sample, then over the 40 samples. They are written as mean ± SD, where SD is the spread between
the 40 per-sample averages (n - 1 in the denominator). `outputs/claude_agents/two_settings.json` has the per-sample averages, means and SDs.

## Comparison with the RL agent

- RL follows the official folds, so it trained on samples recorded on the same day as its test samples. "Known" did not. This gives RL a small advantage over "known".
- `rl recorded raw` and `rl recorded corrected` in `outputs/claude_agents/two_settings.json` are RL retrained on recorded images only, with moves past the recorded range refused, on the same 4,000 starts, averaged over 3 seeds. Scored with `local/score_rl_zip.py`.
- RL pays for returning to an earlier setting through its own moves, so both sides pay for it.

## Files

`known_raw.jsonl`, `known_corrected.jsonl`, `new_raw.jsonl`, `new_corrected.jsonl`, one search per line:

| Field | Meaning |
|---|---|
| sample, order, start | sample, row in the starts file, start setting (focus, stigmator x, stigmator y) |
| best | the recorded best setting; used for scoring only |
| asked | every setting asked for, in order |
| got | log score of each; `null` means it was not recorded |
| favourite, certainty, imaged | after each image: the likeliest setting, its probability, and whether it has been imaged |

Every search runs to the last request, so any stopping rule can be scored without rerunning. `stop_at` in the code does it and also
gives the final answer, images charged and the `returned` flag. `searches_stop80.csv.gz` and `searches_stop90.csv.gz` have those per search.

`models.jsonl` lists the samples and fitted numbers behind each group of searches. `first_version_jumps_far/` and `second_check_partial/` are
early checks and are not used.

## How much the nearby preference matters

`sensitivity.txt` compares `NEARER` = 0.5 (used here), 0.7 and 1 (no preference) on the raw signal and the first 10 starts of each sample (400 searches).
Those searches are in `known_raw_nearer*.jsonl` and `new_raw_nearer*.jsonl`. The choice of 0.5 was not changed afterwards.
