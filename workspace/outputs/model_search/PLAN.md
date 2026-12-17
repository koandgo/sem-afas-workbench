# Model and search comparison: plan

Written 16 December 2026, before any candidate was run. Changes made later are listed at the bottom with the reason.

## Question

Which model plus search finds the expert setting most often, within 25 images, without using anything that would not exist on a real microscope?

## Rules (same for every candidate)

| Rule | Detail |
|---|---|
| Images | Recorded images only, in training and in testing. No simulated border images. |
| Starts | The 1,794 starts in `outputs/fixed_starts_inner.csv` (none on an edge of the grid). |
| Budget | 25 images. The start counts as one, a refused request counts as one, going back to the answer counts as one. |
| Refusals | A refused setting rules out that one setting and nothing else. |
| Training | Only samples recorded on other days than the test sample. |
| Never given to a method | Sample name, date, magnification, knob step size, grid size, grid edge, how far the start is from the best setting. Every setting within 10 steps of the start is equally likely at first. |
| Brightness | Every finalist runs twice: brightness out (the headline) and brightness left in. "Out" means measurements that do not change when an image is made brighter or given more contrast. |
| Reporting | Mean ± SD between samples, plus the paired difference with its 95% range (resampling samples). |

## Guarding against picking a lucky winner

- **Choosing days** (25 samples: 03-29, 08-24, 10-08, 10-31): all settings are chosen here.
- **Scoring days** (15 samples: 04-03, 08-27, 10-29): opened once, for the finalists only.
- Every variant tried goes into `variants.csv`, including the ones that lose.
- All 40 samples have been looked at in earlier work, so the scoring days are a limit on further tuning, not untouched data.

## To beat (1,794 starts, 25 images)

| Method | Brightness in | Brightness out |
|---|---|---|
| Search with learned maps, stop at 50% | 78.8 ± 29.7 in 19.3 | 72.7 ± 38.1 in 21.5 |
| RL as published, recorded images only | 73.3 ± 26.4 in 18.1 | not available |
| RL retrained on recorded images | 65.4 | 51.4 |

## Candidates

| # | Candidate | Idea | From the review |
|---|---|---|---|
| A | Learned maps, one sharpness number | The current search. Reference. | yes |
| B | Learned maps, learned sharpness formula | Replace the fixed formula with the mix of brightness-free measurements that responds most consistently to the knobs across training samples. | Score versus search |
| C | Learned maps, several signals | Same search, fed 2 to 8 such signals at once, including blur direction, which says which way to turn a knob. | Hybrid |
| D | Probe, jump, check neighbours | Six probes one step away, learned jump, then neighbour checks. The collaborator's design under these rules. | Reference and check order |
| E | C plus a learned position model | Add the jump model's opinion to the search's belief. | Hybrid |

## Decision

1. On the choosing days, rank by success. Within 1 point, fewer images wins.
2. The best candidate and the reference go to all 1,794 starts once.
3. It is called better only if the paired 95% range of the gain is above zero.

## Checks on the winner before it is believed

- Change brightness and contrast of each image at random: the score must not move.
- Train only on samples 1 to 13 (recorded in plain order, so "recorded earlier" does not mean "closer") and test on 14 to 40.
- Give it brightness alone: shows how much the recording-order shortcut would be worth.
- Different random numbers.
- Samples 1 to 13 and 14 to 40 reported separately.

## Changes after the start

1. **Added candidate F, an untrained climb** (look at neighbours, follow the slope of the score). It was a control for candidate D and beat it, so it became a candidate.
2. **Candidate D (learned jump) dropped.** On the same starts, no jump at all did almost as well, and the jump model may have learned how far starts usually are from the answer.
3. **Candidate E became "short trained search, then climb".** The trained search is good at the first few images and poor at finishing.
4. **Both brightness versions for every comparison**, not only finalists (user, 16 December).

## Frozen before the scoring days were opened

| Finalist | Settings |
|---|---|
| Climb | score `lmin1.5` + `hmin2` (log), slope order, all six neighbours of the answer tried, no training |
| Trained search + climb | 3 signals, ridge 0.3, temper 1, first 4 images (or until 50% sure), then the climb above |

Brightness out: signals from power ratios only, climb scores divided by mean brightness squared.
Brightness in: signals may also use mean brightness, total power and raw `lmin`; climb scores not divided.
Same settings for both versions, so the difference between them is brightness alone.

## Round 4: a climb score that a brightness offset cannot move (written before testing)

Finding: under a random brightness offset per image the trained search still hands over within one step 63.8% of the time (64.3% normally),
so only the climb's score breaks. Dividing by mean brightness squared does not cancel an offset.

Candidates, each applied to both terms of the climb score (`lmin1.5` and `hmin2`), all unchanged by contrast and by an offset:

| Name | Divide each term by | Also cancels a change in beam current? |
|---|---|---|
| noise | noise power at the highest frequencies | no |
| low | power in the 5 lowest spectrum rings (structures 70 to 125 pixels across) | yes |
| mid | power in rings 6 to 10 (structures 35 to 70 pixels) | yes |
| var | image variance | yes, but blur lowers variance too (control) |

Rule: pick the best success on the choosing days with unaltered images; within 1 point, prefer the one that cancels more ("low" or "mid").
The pick is then checked on altered images (contrast only; contrast plus offset) on all 40 samples. The search part is unchanged.
The scoring days were opened in round 3, so any new result on them is a second look, not an untouched test.

### Round 4 result

"noise" (the pick by the rule) is unmoved by offsets (70.5% with, 70.0% without) but loses 13.0 points (-25.1 to -1.1) on normal images,
and falls to 0% on samples 10, 28, 35, 36 and 38. Not adopted: it trails RL as published on the scoring days.

## Round 5: estimate each image's black level (written before testing)

In an SEM image the pixel noise variance rises in a straight line with brightness: variance = gain x (brightness - black level).
Fitting that line over small patches of one image gives its black level. Score: each term divided by (mean brightness - black level) squared.
This should cancel contrast, offset and beam current together. Steps:
1. Check on the altered images that the estimate follows the offsets that were added (known per image). Go on only if it does.
2. Same climb, same rule: compare with mean2 on the choosing days, unaltered images; then altered images on all 40.
No other new score is tried in this round.

### Round 5 result

Step 1 passed: on altered images the estimate follows the added offset to within about 1 grey level, and contrast exactly.
Step 2 failed: 65.3% against 83.0% (all 40), 43.4% against 78.1% (scoring 15). Reason found afterwards: the estimate jumps by 10 to 20 grey
levels at the sharpest image (texture leaks into the noise estimate), which is where the score matters most. Not adopted.

## Decision after rounds 4 and 5

The winner stays as frozen in round 3 (search 4 + climb, scores divided by mean brightness squared). Its requirement is now explicit:
the black level (brightness setting) must stay fixed while it focuses. A contrast change is harmless; a per-image offset is not.
