# Cheat ledger

Every way we know of to gain success on this dataset that would not work on a real microscope. [`QUIRKS.md`](QUIRKS.md) explains why each quirk exists and how we test for it; this file tracks what each is worth and whether it has been built.

**Decision (16 December 2026).** We report two numbers at the end:

1. **Trustworthy:** the controller that uses none of the entries below. This is the number we stand behind.
2. **Everything allowed:** a controller that uses all of them, to show how much the dataset rewards them. Reported next to the first and labelled as not trustworthy.

Until then, nothing in this file goes into the trustworthy controller. **Known exception:** `v3_clean`'s jump trains on synthetic margin frames (row 9), so its 85.2% includes some edge use. When you find a new shortcut, add a row here with its measured value instead of using it or quietly dropping it.

## The ledger

Scores are exact success at 50 steps, all 40 volumes, 5 folds, unless stated. "Built" means an episode-level result exists.

| # | Cheat | How it would be used | Measured value | Built? |
|---|---|---|---|---|
| 1 | Un-normalised power as the sharpness score (feature 136) | Replace normalised variance in the finishing search. Brightness drifts with recording time, so power tracks distance | 89.3% as the finish score in the old recipe, against 83.1% for normalised variance alone in the same recipe. Rates the optimum above its six neighbours in 40 of 40 volumes (J01) | Yes, in the old recipe only |
| 2 | Brightness-level features as model inputs (features 134, 136) | Give them to the jump and the pair model | +2.5 points without context (79.7% to 82.2%), +1.9 with it (80.7% to 82.6%). Brightness and context together: +2.9 (J01) | Yes: this is `v2_stencil` |
| 3 | Acquisition context as a model input (magnification, DAC step) | 20 distinct combinations over 40 volumes: identifies the session. DAC step also reveals the lattice size | +1.0 point without brightness (79.7% to 80.7%), +0.4 with it (82.2% to 82.6%) (J01) | Yes: this is `v2_stencil` |
| 4 | Same-day sibling volumes in training | Score with the official 5 folds instead of holding out whole days | Old recipe: 79.7% against 74.3% (5.4 points). New controller: 85.2% against 83.0%; with stencil 88.1% against 86.0% | Yes: every "5 folds" number |
| 5 | Recording order learned by the ranker | Train the ranker normally instead of order-blind on shell-ordered volumes | About 8 points of pair accuracy across shells (97.7% against 90.1%). End to end no gain overall; `vol_16` goes from 0% to 29% (J19, J20) | Yes |
| 6 | Recording order learned by the stencil | Train the stencil on shell-ordered volumes | About 2 of its 3.3 points over the ring are not controlled; its `vol_16` fix (29% to 83%) is order-reading (J16c, J26) | Yes: this is `new_stencil` |
| 7 | Recording order learned by the pixel network | Train normally instead of order-blind | Fold 0: 89.0% normal against 58.0% order-blind. May overstate the cheat, because the control also removes every pair containing an optimum (J13) | Yes, on some splits |
| 8 | Recording order learned by the jump | Nothing to do: the jump may already use it | Unknown. No order control exists for the jump | Not separable yet |
| 9 | Synthetic margin frames | Detect that a probe landed on a synthetic frame (perfectly detectable, AUC 1.000); the optimum is then the other way. In use now: the stage-1 jump in `v3_clean` (`jump_data`) keeps every start whose probes stay inside the open world, margin included, so it trains on margin frames. The ranker does not: it drops pairs that touch the margin | 83.6% of starts (21,184 of 25,346) have at least one ±2 probe on a margin frame; none go past it. Old recipe, end to end: 61.5% for a jump trained without margin frames against 79.7% trained on all starts (-18.2 points, interval -24.8 to -12.3; worse in 26 volumes, better in none). On starts that touch the margin it lands exactly 2.4% of the time against 28.9%. This gap is an upper bound: some of it is less training data near the edges. A jump given only which probes are synthetic lands within one step 51.6% of the time (J01, J03) | Yes, implicitly: `v3_clean`'s jump. No explicit version |
| 10 | The optimum is the lattice centre | Find the edge, deduce the optimum. Allows three-step probes, gated on "not near an edge" | Three-step probes land within one step 94% of the time against 86%, but are illegal for 40% to 54% of starts without edge knowledge (J02) | No |
| 11 | Lattice size from the DAC step | Combine with row 10: knowing the half-width makes one edge sighting enough | Not measured | No |
| 12 | Tuning on the scoring days | Choose thresholds and finishers on all 40 volumes | Not measured. All numbers before 16 December were chosen this way | Yes, unintentionally, before the split |
| 13 | Deterministic frames | Re-imaging returns the identical image, so one look is as good as an average of many | No gain in the replay; hides the cost of noise on a real instrument | Not applicable |
| 14 | Bayesian finish on uncorrected gradient energy (`lmin`, the same measure as `steer_lmin_s2`) | After our jump, replace the ring with koandgo's map-prior Bayesian search (`koandgo/bayes-search`), scoring images with raw `lmin`. Brightness drift lets it find the optimum where sharpness cannot | 640 starts (16 per volume), 5 folds, 50 images: 92.0% / 19.9 stopping at 90% sure (92.5% / 22.1 at 95%), against 89.5% / 17.1 for the new controller and 91.4% / 17.8 with stencil on the same starts. `vol_17` 0% to 100%, `vol_16` 0% to 50%; `vol_37` falls from 100% to 6%. Without `vol_14`, `16`, `17` it is behind: 95.3% against 96.3% and 98.3%. With brightness divided out (`lmin` / mean squared) the same search gets 80.5% / 22.9. Subset replay only; days held out not run (J31) | Yes, on the 640-start subset only |

## Borderline: needs a decision

| Item | Why it is borderline | Evidence |
|---|---|---|
| RL baseline's gradient energy (`steer_lmin_s2`) as the sharpness score | It is not normalised for brightness, so in principle it grows with it. In practice it does not follow brightness or recording order wherever that can be tested | Picks the brighter frame 39% to 44% of the time; equally right whether the closer frame was recorded earlier or later (96.3% / 98.6% raster, 91.3% / 90.3% inside one shell). Across shells, 98.0% against 95.1% after dividing by mean brightness squared: up to 3 points there may be drift (J28, J29). End to end on the choosing days: 87.6% against 86.1% without the stencil, not distinguishable |
| RL baseline's Fourier band (`polar_total`) | Same reason | Same tests pass, but it is a weaker score: 85.7% against 86.1% (J28, J29) |

**Decided (16 December 2026): not swapped in.** The trustworthy controller keeps normalised variance. The gain was not distinguishable from zero and `vol_35` fell from 100% to 0%.

Tried on 16 December (J30): making gradient energy immune to brightness drift by normalising it. None of the simple versions holds up on the choosing days (days held out, no stencil; current controller 86.1%, raw gradient energy 87.6%):

| Divide gradient energy by | Cancels | Exact success | What breaks |
|---|---|---|---|
| Mean brightness squared | gain | 86.1% | `vol_37` 100% to 0%, `vol_24` 78% to 57% |
| Image variance | gain and offset | 64.9% | Variance itself falls with blur. `vol_35` to `38` at 0% |
| Power in the coarsest spectrum rings | gain and offset | 77.9% to 78.7% | `vol_37`, `vol_38` at 0%; `vol_21`, `22`, `24` worse |


## The "everything allowed" controller (to build at the end)

Not built yet. Planned contents, in the order of how much each is expected to add:

- Un-normalised power, or brightness directly, in the finishing search (row 1).
- Brightness and context features as inputs to every model (rows 2, 3).
- Ranker, stencil and pixel network trained normally, not order-blind (rows 5 to 7).
- Scored on the official 5 folds (row 4).
- Explicit use of synthetic frames and the lattice edge, with three-step probes where the edge allows (rows 9 to 11). These need new code.

Report format: one table with both controllers on the same episodes, 5 folds and days held out, with the difference and its interval from `score.py`.
