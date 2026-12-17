# Model and search comparison: results (16 December 2026)

Rules and frozen settings: `PLAN.md`. 1,794 starts off the grid edge, 40 samples, at most 25 images, recorded images only, whole days held out,
return to the answer and refused requests charged. Mean ± SD between the per-sample averages.

## All 40 samples

| Method | Brightness out | Brightness in |
|---|---|---|
| **Trained search for 4 images, then climb** | **83.0 ± 33.4% in 15.1 ± 1.7** | **86.3 ± 28.1% in 15.0 ± 1.6** |
| Climb only, no training | 78.9 ± 34.3% in 16.6 ± 1.5 | 83.5 ± 27.5% in 16.8 ± 1.6 |
| Current search, trained | 72.7 ± 38.1% in 21.5 ± 4.1 | 78.8 ± 29.7% in 19.3 ± 3.9 |
| Current search, untrained | 61.2 ± 36.4% in 23.8 ± 1.8 | 68.8 ± 31.2% in 23.7 ± 1.6 |
| RL as published | not available | 73.7 ± 26.4% in 18.0 ± 2.6 |
| RL retrained on recorded images | 51.4 ± 26.6% in 20.5 ± 2.2 | 65.4 ± 22.9% in 19.1 ± 2.0 |

## Gain of the winner (points, paired over samples, 95% range)

| Against | Brightness | All 40 | Scoring 15 only |
|---|---|---|---|
| Current search, trained | out | +10.3 (+4.4 to +17.7), 6.4 fewer images | +3.4 (-1.2 to +8.1), 8.0 fewer |
| Current search, trained | in | +7.5 (+0.8 to +14.3), 4.3 fewer | -2.2 (-14.1 to +8.3), 4.3 fewer |
| RL as published (always sees brightness) | out | +9.3 (-0.5 to +19.1), 2.9 fewer | +6.1 (-13.9 to +26.6), 2.6 fewer |
| RL as published | in | +12.6 (+4.7 to +21.0), 3.0 fewer | +6.9 (-8.9 to +25.2), 2.6 fewer |
| Climb only | out | +4.1 (+2.1 to +6.3), 1.5 fewer | +4.0 (+0.5 to +8.2), 0.1 fewer |

The all-40 figures include the 25 samples the settings were chosen on, so they lean optimistic. The scoring-15 column is the cleaner one.

## Effect of brightness on the winner (in minus out)

All 40: +3.3 (-3.5 to +10.9). Samples 1-13: -7.9 (-19.2 to 0.0). Samples 14-40: +8.7 (+1.0 to +18.5).
The help is only on the samples recorded from the best setting outward, which is what the recording-order shortcut would look like.

## Checks

| Check | Result |
|---|---|
| Official simulator, 5 starts per sample | Same outcome in 190 of 190 (out) and 190 of 192 (in); 10 and 8 starts left out because a request went past the simulator's border |
| Other random numbers (out) | 82.7% in 15.1 |
| Search trained on samples 1-13 only, tested on 14-40 | out 74.4% against 76.0%; in 83.2% against 84.7% |
| Climb on brightness alone | 2.1% (brighter), 3.3% (darker): brightness by itself does not find the answer |
| Random contrast (gain) per image | out: 83.3%, unchanged. Climb with brightness in: falls from 83.5% to 36.0% |
| Random contrast plus a random brightness offset (0 to 40 grey levels) per image | **Fails.** Winner, out: 29.1%. Dividing by mean brightness squared does not cancel an offset |

## Follow-up: can the brightness-offset weakness be fixed? (rounds 4 and 5, 17 December)

Only the climb's score breaks under offsets; the trained search hands over equally well (64.3% within one step normally, 63.8% with offsets).
Every score below was declared in `PLAN.md` before it was tested. Search 4 + climb, brightness out, all 40 samples:

| Climb score divided by | Unaltered | Contrast changed | Contrast and offset changed | Scoring 15, unaltered |
|---|---|---|---|---|
| mean brightness squared (winner) | **83.0 ± 33.4% in 15.1** | 83.3 ± 33.7% | 29.1 ± 39.4% | 78.1% |
| noise power (round 4 pick) | 70.0 ± 40.6% in 14.7 | 72.2 ± 39.1% | 70.5 ± 40.7% | 59.0% |
| (mean - own black level) squared (round 5) | 65.3 ± 42.4% in 14.4 | 60.7 ± 45.2% | 60.4 ± 44.3% | 43.4% |

Climb only, on choosing days, unaltered: low-ring power 63.8%, variance 59.0%, mid-ring power 36.3% (all worse).

- The noise version is truly offset-proof but loses 13.0 points (-25.1 to -1.1) and drops to 0% on samples 10, 28, 35, 36 and 38.
- The black level of each image can be measured from its own noise (it follows added offsets to within about 1 grey level), but the
  estimate jumps by 10 to 20 grey levels at the sharpest image, so it hurts exactly where it matters.
- Real black levels are large: about 50 grey levels out of a mean of 70 to 110 on many samples. Dividing by mean squared therefore
  corrects too much, which fits the earlier observation that the score rises 1.5 times per unit of log brightness, not 2.

**Decision:** keep the winner. It needs the brightness setting (black level) held fixed while it focuses; contrast changes are fine.

## Where it still fails (brightness out)

Samples 16, 17, 24 and 37 at 0%, 14 at 19%, 30 at 32%, 21 at 47%. With brightness in, 24 and 30 are solved and 16 and 17 reach 39% and 20%.

## Not fair game, kept out

`lmin2` divided by mean brightness once (not squared) scored 86.1% on the choosing days, but that removes only half the brightness effect.

## Files

`final_table.txt` full table, `final_scores.json` per sample, `variants.csv` every variant, `perturb_scores.txt`, `runs/` each search.
Code in `local/`: `ms_signals.py`, `ms_search.py`, `ms_finish.py`, `ms_round2.py` (scores and climb), `ms_final.py`, `ms_final_score.py`, `ms_official.py`, `ms_perturb_run.py`.
