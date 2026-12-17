# Second overnight session: plan (16 December 2026, revised 10:55 pm)

**Goals, in order.**
1. Be ready to submit: a simple real controller, verified on the official simulator, with a days-held-out score.
2. **Main improvement goal: fewer images per episode**, without giving up exact success.
3. Exact success where it comes along with that (better landings cut images too).

**Status.** Plan only. Nothing here has been run.

## Starting point

All 40 volumes, every start (25,346 episodes), 50-image budget, 5 folds, exact success / mean images.

| Controller | Success / images | Status |
|---|---|---|
| `v3_clean` | 85.2% / 17.85 | Committed; 83.0% / 18.74 with days held out |
| Reorder finish | 87.2% / 16.55 | Replay only; becomes `v4` |
| Reorder, stop below 0.02 | 86.6% / 14.12 | `vol_10` loses 26 points; bar seen on all 40 |
| Reorder, stop below 0.05 | 85.9% / 13.16 | 7 volumes lose more than 2 points |
| Floor with perfect knowledge | 100% / 9.3 | |

## Where the 16.6 images go

| Part | Images | What could cut it |
|---|---|---|
| Start and six probes | 7 | Five probes cost 0.2 points with last night's best finish; untested with reorder |
| The jump | 1 | Nothing |
| Finish after an exact landing (31% of episodes) | about 7 | Stopping early when the first checks agree |
| Finish after landing 1 step off (35%) | about 9 | Better check order; stopping early after the move |
| Finish after landing 2 or more off (34%) | 14 to 17 | A second jump instead of walking; a limit on walking |

Finish numbers are from last night's reference and will be re-measured for reorder in J1.

## Target and guard rails

- **Target:** 13 to 14 images at no loss of exact success against `v4`. An estimate, not a promise.
- **A change that cuts images enters the entry only if**, with days held out and with raster-trained, outward-tested
  models, exact success does not fall by more than 0.5 points and no single volume loses more than 5 points.
- **Two settings are shipped:** the default (as above) and a "fast" setting further along the curve, clearly labelled
  with what it costs.
- **Every table reports the whole trade:** exact success, mean and 90th-percentile images, within 1 and within 2
  steps, and success at budgets of 10, 12, 15, 20 and 25 images.
- **Bars are chosen on the choosing days only** (03-29, 08-24, 10-08, 10-31). The scoring days are opened once, in J6.
- **Not allowed:** brightness features 134 to 136, acquisition context, recording order, explicit edge detection, the
  lattice centre. The jump still trains on margin frames (`night/CHEATS.md` row 9, labelled).

## Jess, CPU lane (about 7.5 hours, one job at a time)

| # | Job | Output | Estimate |
|---|---|---|---|
| J1 | Days-held-out and raster-to-outward scores for `v3_clean` and reorder, with the image breakdown above and the budget curve | The baseline every later job compares against | 40 min |
| J2 | `v4` (reorder only) as a real controller in `v4/ctrl.py`, with the stop rule and walk limit as settings that are off by default; official simulator on 200 episodes matched against the replay; final model trained on all 40 | A submittable entry, ready to commit | 2 h |
| J3 | Early stopping done properly: direction model weighted near the optimum (the fix that took `vol_10` from 87% to 100% in the ranker); a stop bar relative to the episode's own ratings against the absolute one; bars chosen on the choosing days; both controls | The main image saving: expected 2 to 3 images | 1.5 h |
| J4 | Limit on how far the finish may walk from the landing (2 steps) | Cuts the long tail (episodes of 25 to 50 images) and may add within-2 and exact success | 30 min |
| J5 | Second jump from the neighbour images already taken, when they say the landing is 2 or more off | Replaces 14 to 17 finish images with about 8 for a third of episodes, if it works | 1.5 h |
| J6 | Combine what passed into the default and fast settings; both controls; official simulator; scoring days once. Then the accuracy add-backs (near-weighted ranker, 0.95 override), each scored separately | The final table and entry | 1.5 h |

## This PC (8 cores, in parallel, about 5 hours)

| # | Job | Output | Estimate |
|---|---|---|---|
| P1 | Image audit of the replay and of `v3_clean`'s real code: images spent returning to the final position, re-imaging positions already seen, and neighbour checks that coincide with a probe or the start | Free savings, if any exist; also protects J2 from counting errors | 1 h |
| P2 | Use every image, place each one where it tells the most (see "Probing strategy" below). Stage 1: an estimate model that takes all images so far with their known offsets; policy "start, one or two focus probes, jump, re-estimate from everything, jump again". Measured as distance from the optimum after each image, against the cross (8 images, 86.6% within one step) | Whether the same landing accuracy is reachable in 5 or 6 images instead of 8 | 2 h |
| P3 | Stage 2, only if stage 1 reaches 86% within one step in 6 images or fewer: hand over to the reorder finish, counting neighbours already imaged on the way; end to end, then both controls | Up to 2 to 3 images from the probe stage, which no other job touches | 1.5 h |
| P4 | Frame study of `vol_16`, `vol_17`, `vol_14`, `vol_21`: the labelled optimum against where we stop | Whether those 5.8 points exist; `vol_14` and `vol_21` are also where the long episodes are | 1 h |

### Probing strategy (why P2 is not "drop a probe")

- **What one image holds.** In the simple beam model the stretched part of the blur is defocus times astigmatism,
  `2z·(a, b)`, and the round part is `z² + a² + b²` mixed with the specimen. So one image gives two clean numbers for
  three unknowns.
- **What a second image at a known offset adds.** After a focus step `dz` the stretch changes by `2·dz·(a, b)`: that
  is the astigmatism directly, and the first image's stretch then gives defocus. In the model, two images are enough.
  In the data one focus probe lands within one step 53% to 63% of the time, so the model is right in kind and noisy
  in practice.
- **What last night showed.** Dropping probes from the fixed cross loses the size of the offset, not its direction:
  each probe removed costs 5 to 10 points of landing accuracy. A fixed pattern around a far, blurry start has
  diminishing returns.
- **What has not been tried.** (1) Keeping every image: repeated focus pairs stalled at 2.6 moves from the optimum,
  but each round threw away the earlier images; the one model that kept them (focus first with history) landed
  exactly 36% against 26% without. (2) Taking the next image at the current estimate instead of around the start: it
  has a longer baseline, it is sharper, it is usually inside the lattice, and it is an image the finish needs anyway.
- **The strategy.** Every image is both a measurement and a move toward the optimum, and every estimate uses all
  images so far. The six-probe cross is the comparison, not the starting point.

## Jess, GPU lane (in parallel)

| # | Job | Output | Estimate |
|---|---|---|---|
| G1 | Why the pixel ranker fails on `vol_10` and `vol_38`, from saved tables | Whether it can be trusted as a second voice | 20 min |
| G2 | Pixel ranker retrained for the finish's decisions, raster-trained and outward-tested | A more reliable comparison would let the finish stop sooner | 40 min |
| G3 | The same with days held out, only if G2 gains without a collapse | A second voice for J6 | 3.5 h |

Not tonight: fixed patterns with a probe removed, focus first on its own (P2 covers it), the peak test (it adds images), more ranker thresholds, the perturbed-image test, the margin-free
two-round run, the everything-allowed controller.

## How it runs

- New scripts go in `night2/` and `v4/`; outputs in `night2/out/<job>/`. Files in `finish/` and `night/` are not edited.
- Every job has a time limit and prints time remaining at each step. `night2/REPORT.md` is rebuilt after each job.
- Every variant scored is logged; `night/out/score_log.jsonl` is never edited.
- Nothing is committed or pushed without being asked.
- If the night runs short: P3 is dropped first, then J5. J2 and J6 are never dropped.

## What a good night looks like

Not a promise: `v4` verified on the official simulator; a default setting at 13 to 14 images with exact success
within half a point of `v4` under both controls; a fast setting near 12 to 13; and the budget curve showing success at
15 images well above tonight's.
