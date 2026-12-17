# Cutting images in the final check (started 16 December 2026)

**Question.** `v3_clean` spends about 10 of its 17.85 images confirming the jump: it images all six neighbours of its
best position before stopping. Can a few checks tell us about the others, so fewer are needed?

**Status.** Exploration. The best result here is now a controller of its own, [`../v4_reorder`](../v4_reorder/ctrl.py)
(direction model orders the checks, near-weighted ranker, confident override: 88.0% / 16.46; see "Later work" below).
Nothing here is in `v3_clean`, and every threshold below was read off the scoring volumes. Summary with the full threshold sweep and the margin-frame finding: [`../UPDATE.md`](../UPDATE.md). All numbers are exact success / mean images over all 40 volumes and every start (25,346
episodes, 50-image budget, each volume scored by models that never saw it), from a table replay that reproduces
`v3_clean` episode by episode.

## Headline results

| Method | vol 01-13 (raster) | vol 14-40 (outward) | All 40 |
|---|---|---|---|
| `v3_clean` | 98.3% / 16.07 | 82.4% / 18.23 | 85.2% / 17.85 |
| Direction model, reorder only (threshold 0), trained on all | 98.4% / 15.66 | 84.8% / 16.74 | 87.2% / 16.55 |
| Same, trained on raster volumes only | 98.2% / 15.68 | 84.9% / 17.01 | 87.2% / 16.78 |
| Direction model, stop below 0.02, trained on all | 96.4% / 13.38 | 84.5% / 14.28 | 86.6% / 14.12 |
| Same, trained on raster volumes only | 94.9% / 13.41 | 84.2% / 15.10 | 86.1% / 14.80 |
| Direction model, stop below 0.05, trained on all | 95.5% / 12.67 | 83.9% / 13.27 | 85.9% / 13.16 |
| Same, trained on raster volumes only | 93.6% / 12.67 | 81.3% / 14.11 | 83.5% / 13.86 |
| Focus-pair rule alone, check predicted side | 94.6% / 14.47 | 79.2% / 15.45 | 81.9% / 15.28 |

| Option 4: small model, 22 physics inputs, reorder only | 97.9% / 16.15 | 80.3% / 17.46 | 83.4% / 17.23 |
| Option 4, stop below 0.02 | 95.6% / 14.51 | 80.2% / 15.90 | 82.9% / 15.66 |

**Best so far:** the direction model. Reorder only (87.2% / 16.55 to 16.78) is the safe version; stop below 0.02
(86.1% / 14.80 raster-trained, 86.6% / 14.12 trained on all) is the cheapest that does not lose overall success.

## What we learned

1. **Where the images go** (`fc01`). The jump lands exactly 31% of the time, one step off 35%, two off 19%, more 15%.
   An exact landing still costs 15.3 images (7 of confirmation). The floor with perfect knowledge is 9.3.
2. **Checks do transfer** (`fc01`). After imaging only the stig-x pair: if the landing is clearly sharper than both it
   is exact 95% of the time (clearest 10% of cases) or 75% (next 16%); if level with them, another knob is wrong 93%.
   Errors on different knobs are linked (one wrong makes another wrong 49% against 33%).
3. **The order of checks matters by itself** (`fc02`, threshold 0). The search moves at the first neighbour that
   passes and never returns to a position it left, so trying the right direction first avoids wrong turns and wasted
   images: +2.0 points and 1.3 fewer images with nothing skipped.
4. **That gain is not recording order.** A direction model trained only on raster-recorded volumes (`vol_01`-`13`),
   which cannot learn "outward = later", gives the same 87.2% and 84.9% on the outward volumes.
5. **Stopping early saves 3 to 4 images at about the same overall success**, but the raster volumes lose 2 to 3 points
   and `vol_10` loses 26 (at 0.02). Training on all volumes is worth a further 0.7 images at 0.02; that part could be
   recording order or simply three times more data, and is not separated.
6. **The focus pair carries a real optical signal** (`fc05`). A linear map from the 16 ellipse differences between
   focus+1 and focus-1 points to the correct side of an off stigmator 87% of the time (92% / 89% on raster volumes;
   the jump's rounding remainder manages 73%). It is not sharp enough as a stop rule on its own: its size differs
   between volumes (a one-step error reads about 1.4 on raster volumes, 0.6 on outward ones), so one cut-off fails.

## The direction model (`fc02`)

One gradient-boosted classifier per direction. Input: for each of the other five neighbours of the current best B, the
neighbour-minus-B feature differences (columns 0..133) if imaged, else missing (about 670 numbers). Target: the optimum
is on that side of B. Trained on positions within 2 steps of the optimum of the training volumes, with random subsets
of neighbours imaged, weighted to the measured landing distribution. Policy: first check as `v3_clean`; then image the
unchecked direction rated highest; stop when the highest is below the threshold. Moves use `v3_clean`'s rule (sharper
AND ranker > 0.2).

Concern: 670 inputs from 32 volumes is a lot of room to overfit, and the stop depends on a 2% probability being
calibrated on a new specimen. `vol_10` shows it sometimes is not.

## Option 4: small model on physics inputs (`fc06`): did not work as built

22 inputs: the sharpness change from B to each imaged neighbour (6) and the ellipse difference of the focus pair (16).
One small classifier per direction (100 trees of at most 8 leaves). The finish images the focus pair first, then
follows the model. Rows are `training-variant` (variant `landing`: pair forced until focus settles once; `always`: at
every new B).

| Variant | Threshold | vol 01-13 | vol 14-40 | All 40 |
|---|---|---|---|---|
| `v3_clean` | | 98.3% / 16.07 | 82.4% / 18.23 | 85.2% / 17.85 |
| all-landing | 0 | 97.9% / 16.15 | 80.3% / 17.46 | 83.4% / 17.23 |
| all-landing | 0.02 | 95.6% / 14.51 | 80.2% / 15.90 | 82.9% / 15.66 |
| all-landing | 0.05 | 95.0% / 13.54 | 79.4% / 14.89 | 82.1% / 14.66 |
| all-always | 0 | 97.9% / 16.27 | 80.8% / 17.94 | 83.8% / 17.64 |
| all-always | 0.02 | 95.0% / 14.39 | 80.7% / 16.06 | 83.2% / 15.77 |
| raster-landing | 0 | 97.4% / 16.09 | 79.9% / 17.83 | 83.0% / 17.52 |
| raster-landing | 0.02 | 93.8% / 14.21 | 79.2% / 15.78 | 81.8% / 15.50 |

- It is below `v3_clean` even with nothing skipped (83.4% against 85.2%), and saves fewer images than the direction
  model at every threshold. The loss at threshold 0 is in `vol_14` (-13), `vol_21` (-19 to -26), `vol_22`, `vol_24`
  (-10).
- Two changes were made at once and are not separated: forcing the focus pair first (instead of the jump's rounding
  remainder), and the smaller input set. Either could be the cause. Untested: the 22-input model with fc02's policy
  (no forced pair), and the direction model with the 16 pair numbers added.
- Reading: the information that lets the direction model order checks well is in the full spectrum differences, not
  only in sharpness and the focus-pair stretch.

## Later work (16 December, evening): where the misses are, and a better ranker

All with v3_clean's jump and the reorder finish (direction model orders the checks, nothing skipped) unless stated.

**One-step probes (`fc08`).** Probes at +/-1 instead of +/-2 are worse: 83.1% / 17.24 against 87.2% / 16.55. The jump
lands exactly half as often (16.5% against 31.3%). Trained without synthetic margin frames the one-step jump beats the
two-step one (74.3% against 70.0%), but both are far below the jump trained on every start.

**Where episodes end (`fc10`).**

| Finish | Exact | Within 1 | Within 2 | Held the optimum, then left | Imaged it, never took it | Never imaged it |
|---|---|---|---|---|---|---|
| `v3_clean` | 85.2% | 89.0% | 93.4% | 1.8% | 1.3% | 11.7% |
| Reorder | 87.2% | 90.4% | 93.7% | 1.8% | 1.1% | 9.9% |
| Reorder, stop below 0.02 | 86.6% | 90.6% | 94.9% | 1.8% | 1.0% | 10.6% |

- Every "held, then left" episode is in `vol_16` or `vol_17`. At their labelled optimum two (three) neighbours are
  sharper and the ranker rates them 0.27 and 0.28 (0.36 to 0.80), so the stop condition cannot be met there.
- The jump lands within 2 steps 96.7% of the time; the finish ends within 2 in 93.7%. It walks 4.5% of episodes out
  past 2 steps and brings 1.5% back. About 3.9 of the 4.5 points are `vol_16` and `vol_17`.
- Without `vol_16` and `vol_17`: reorder 92.5% exact, 94.1% within 1, 97.6% within 2.
- Correction to `UPDATE.md`: with early stopping at 0.02, `vol_10` falls from 86.6% to 60.9%, not "to 40%".

**Ranker threshold (`fc11`).** Move rule "sharper AND ranker > t". Exact success is flat from t = 0.1 to 0.35 (87.1% to
87.6%; 0.2 is 87.2%) and falls from 0.4 (85.8%; 82.7% at 0.8). Raising t helps `vol_16` (0% to 24% at 0.3) and breaks
`vol_10` (87% to 49%). No single threshold serves both; keep 0.2.

**Ranker against sharpness (`fc12`).** On the 30,000 pairs within 2 steps of an optimum, sharpness is right 74.7% of
the time, the ranker (above 0.5) 91.3%, the spectrum cut-off 58.1%. They agree on 78.5%, and when they differ the
ranker is right 88.8%. The ranker alone still scores lower end to end (83.4%) because its errors sit at the optimum of
a few volumes (`vol_10`, `vol_38`: 0%). Two thirds of ratings are below 0.05 or above 0.95 and are nearly always right;
the middle band is unreliable for both votes. Letting the ranker force a move by itself above 0.95 adds 0.5 points
(87.7%) at no image cost; at 0.9 `vol_10` falls to 0%.

**A better ranker (`fc13`).**

| Ranker | Move if | All 40 | vol 01-13 | vol 14-40 | Choosing days | Scoring days | vs current, points (95% over volumes) |
|---|---|---|---|---|---|---|---|
| v3_clean's | sharper AND P > 0.2 | 87.2% / 16.55 | 98.4% | 84.8% | 90.7% | 80.3% | reference |
| v3_clean's, both directions averaged | sharper AND P > 0.2 | 87.3% / 16.55 | 98.6% | 84.8% | 90.9% | 80.2% | +0.1 (-0.1 to +0.3) |
| Pairs weighted 1/(1+d)^2 | sharper AND P > 0.2 | 87.6% / 16.47 | 99.7% | 85.1% | 91.1% | 80.9% | +0.4 (+0.1 to +1.0) |
| **Pairs weighted 1/(1+d)^2** | **same, OR P > 0.97** | **88.0% / 16.46** | 100.0% | 85.5% | 91.5% | 81.2% | +0.8 (+0.4 to +1.4) |
| Pairs weighted 1/(1+d) | same, OR P > 0.95 | 87.9% / 16.57 | 99.3% | 85.5% | 91.5% | 80.8% | +0.7 (+0.3 to +1.1) |
| Pairs weighted 1/(1+d)^3 | same, OR P > 0.95 | 85.4% / 16.51 | 98.5% | 82.6% | 88.0% | 80.4% | -1.8 (-5.6 to +0.9) |
| One-step partners only | sharper AND P > 0.2 | 85.8% / 16.58 | 96.1% | 83.6% | 89.2% | 79.2% | -1.4 (-4.0 to +0.1) |
| Weighted by the landing distribution, one-step only | sharper AND P > 0.2 | 85.7% / 16.41 | 98.7% | 83.0% | 88.3% | 80.7% | -1.5 (-5.3 to +0.6) |
| v3_clean's recipe without `vol_16`, `vol_17` in training | sharper AND P > 0.2 | 86.9% / 16.67 | 96.8% | 84.7% | 90.9% | 79.1% | -0.3 (-1.1 to +0.1) |

d = the anchor's distance from the optimum in single-knob steps. The ranker is already consistent with itself (asking
both ways changes nothing). Weighting training towards the last step is a small gain in every column and adds to the
confident override. The diagonal and two-step training pairs are needed (they are more than half the data). None of
this moves `vol_14`, `vol_16`, `vol_17` or `vol_21`. `vol_10` swings between 36% and 100% across variants: its result
sits on a knife edge near 0.2. The power, the 0.2 and the 0.97 were all looked at on all 40 volumes.

## Files

| File | What it does | Time on Jess |
|---|---|---|
| `fc01_patterns.py` | Jump error patterns, transfer statistics; writes `dump/<vol>.npz` (jump prediction, ranker table) | 35 s |
| `fc02_skip.py` | Direction model, lockstep simulator, threshold sweep, `all` and `raster` training | 13 min training once, then 2 min |
| `fc03_verify.py` | Simulator with `v3_clean`'s order against the verified replay: 0 of 25,346 episodes differ | 1 min |
| `fc04_split.py` | Table split by recording order | seconds |
| `fc05_focuspair.py` | Focus-pair signal and the simple finish built on it | 1 min |
| `fc06_small.py` | Option 4: small model on 22 physics inputs | see below |
| `fc07_marginfree.py` | Jump trained without synthetic margin frames, replayed with each finish; output in `fc07.log` | 3-5 min |
| `fc08_onestep.py` | Probes one step out, with and without margin-free training; output in `fc08.log` | 4 min |
| `fc10_outcome.py` | Final distance, and misses split by whether the optimum was held or imaged; `fc10.log`, `fc10_report.log` | 1 min |
| `fc11_pthr.py` | Ranker threshold sweep (`--pthr` adds single values); `fc11*.log` | 5 min |
| `fc12_agree.py` | Ranker against sharpness, calibration bands, confident-override rule; `fc12.log` | 5 min |
| `fc13_ranker.py` | Two-way rating (`--part sym`), retrained rankers (`--part train`), best combination (`--part combo`); `fc13_*.log` | 3, 12 and 6 min |
| `chart_threshold.py` | Draws `threshold_sweep.png` from the fc02 sweep | seconds |
| `logs/` | Output of each run, copied from Jess | |

Run order on a fresh machine: `fc01`, `fc02`, `fc04`, `fc05`, `fc06` (from the repo root, e.g.
`python finish/fc01_patterns.py`). `dump/`, `out/` and `cache/` are regenerated; on Jess they are in
`C:\dev\afas\probe-jump\finish\`. Training the direction models takes about 2 min per model (12 per fold).

## Not done

- Thresholds chosen on training volumes or held-out days instead of the scoring volumes.
- Days-held-out scoring and the official simulator for any of these.
- Why `vol_10` collapses under early stopping.
- Separating "more data" from "recording order" in the gap between `all` and `raster` training.
