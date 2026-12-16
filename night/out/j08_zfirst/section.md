<!-- theme: 2 -->
### Focus first, then stigmators; and not jumping at all

**What was asked.** (A) The reference controller photographs a cross of six probes around the start (two steps along focus and along each stigmator), then a model predicts the whole offset and the stage jumps: the jump is image 8. Here the probing is done in two rounds instead. First the start and two focus probes (3 images) feed a focus model. The controller moves to the corrected focus plane (image 4), takes four stigmator probes there (images 5 to 8), and a second "plane" model predicts the remaining offset on all three axes; the jump is image 9 (image 8 when the corrected plane is one already photographed). Two plane models were tried: one that sees only the five images taken in the corrected plane, and one that also sees the three earlier focus frames, as differences to the new centre, together with how far along focus each of them is from the new centre. The second one is trained on centres produced by a focus model that never saw the training volume in question (an inner 4-way split by volume), so it learns from realistic focus errors. (B) Controllers that never jump: they only walk to sharper neighbours.

After the jump, every jumping controller uses the same clean reference finisher: it photographs neighbours one step away, moves to one that has a higher sharpness score (the logarithm of the normalised image variance) unless a learned image-pair check says the step went away from the optimum, and stops when no neighbour is accepted. No model here sees brightness-level features, magnification or step size, the volume, the absolute position, or the size of the recorded lattice.

**The no-jump controllers.** "Hill climb with step 1" photographs the six neighbours of the best position one at a time, moves as soon as one has a higher sharpness score (trying the last successful direction first), and stops when all six are rejected. "Step 2, then step 1" does the same with two-step moves until none improves, then with one-step moves. "Reference neighbour finisher run from the start" is the reference's own finisher (sharpness plus the learned pair check) with no probes and no jump. "Step-2 hill climb, then reference neighbour finisher" combines the two. A move that leaves the imaging area ends the episode as a failure; no controller looks for the edge.

**Short answer.**

- (the five official folds) At 50 images: the clean reference reaches 79.7% in 18.0 images. The better focus-first variant (Focus first, plane model with the three focus frames, jump, neighbour finish) reaches 80.8% in 18.0 images, a difference of +1.0 points (-0.8 to +3.2). The best controller without a jump (No jump: reference neighbour finisher run from the start) reaches 47.0% in 24.2 images, a difference of -32.7 points (-43.2 to -22.9).
- (the five official folds) At 25 images: the clean reference reaches 79.0% in 17.2 images. The better focus-first variant (Focus first, plane model with the three focus frames, jump, neighbour finish) reaches 80.1% in 17.3 images, a difference of +1.1 points (-0.8 to +3.2). The best controller without a jump (No jump: hill climb with step 1) reaches 38.1% in 18.7 images, a difference of -40.9 points (-50.7 to -30.9).
- (leave one acquisition day out (7 days)) At 50 images: the clean reference reaches 74.3% in 19.1 images. The better focus-first variant (Focus first, plane model with the three focus frames, jump, neighbour finish) reaches 76.2% in 19.1 images, a difference of +1.9 points (-0.0 to +3.9). The best controller without a jump (No jump: hill climb with step 2, then step 1) reaches 45.1% in 20.1 images, a difference of -29.2 points (-40.7 to -18.4).
- Focus first versus the cross (budget 50, the five official folds): without history it is not distinguishable from the reference, with history it is not distinguishable from the reference, judged by the 95% interval of the paired difference.
- Jump versus no jump (budget 50): the best no-jump controller is worse than the reference (-32.7 points (-43.2 to -22.9) in exact success, +6.24 (+4.09 to +8.36) images). The equal-budget table below gives the same comparison at every image count.

#### Results with the five official folds

This table shows where the jump lands, before any finishing, for the three probing schemes on the same 25346 episodes (models scored on volumes they never trained on; scheme: the five official folds). "Lands exactly" means the jump lands on the optimum on all three axes. Distances are the largest error on any axis, in lattice steps. A focus-first episode whose corrected focus plane falls outside the imaging area counts as a miss.

| Probing scheme | Lands exactly | Lands within 1 step | Lands within 2 steps | Focus axis exact | Stigmator x exact | Stigmator y exact | Lands exactly, weak 8 volumes | Lands exactly, other 32 |
|---|---|---|---|---|---|---|---|---|
| Clean 8-image cross (jump is image 8) | 29.2% | 86.2% | 96.9% | 65.3% | 60.9% | 60.4% | 17.4% | 33.3% |
| Focus first, plane model without history (jump is image 9) | 26.3% | 85.4% | 96.6% | 55.7% | 64.1% | 62.9% | 15.7% | 29.9% |
| Focus first, plane model with the three focus frames (jump is image 9) | 36.1% | 87.3% | 96.6% | 66.8% | 68.1% | 66.1% | 19.0% | 41.9% |

After only the start and the two focus probes (3 images), the focus model puts the new centre on the correct focus plane in 61.4% of episodes and within one step in 91.9%. The corrected plane falls outside the imaging area in 0.00% of episodes; those episodes fail.

This table splits the focus-first episodes by how far the corrected centre still is from the true focus plane, and shows how often both stigmators are then predicted exactly. The last column is the 8-image cross on the same episodes, for comparison.

| Focus error of the new centre | Share of episodes | Both stigmators exact, without history | Whole landing exact, without history | Both stigmators exact, with history | Whole landing exact, with history | Both stigmators exact, 8-image cross on the same episodes |
|---|---|---|---|---|---|---|
| 0 (correct focus plane) | 61.4% | 46.1% | 31.1% | 54.6% | 46.5% | 43.8% |
| 1 step | 30.4% | 41.1% | 22.6% | 45.4% | 24.7% | 37.6% |
| 2 or more steps | 8.1% | 20.2% | 3.7% | 16.1% | 0.3% | 15.6% |

If probing the stigmators in focus helps, the first row should beat the cross in the last column, and the rows below should be worse.

This table shows the landing by how far the start is from the optimum (largest offset on any axis, in steps).

| Start distance | Episodes | Exact: 8-image cross | Exact: focus first, no history | Exact: focus first, with history | Within 1: 8-image cross | Within 1: focus first, no history | Within 1: focus first, with history |
|---|---|---|---|---|---|---|---|
| 0 | 40 | 35.0% | 27.5% | 42.5% | 92.5% | 92.5% | 97.5% |
| 1 | 1040 | 42.8% | 31.6% | 46.2% | 98.7% | 95.9% | 98.1% |
| 2 | 3920 | 30.1% | 23.3% | 37.6% | 93.4% | 88.7% | 93.4% |
| 3 | 8720 | 37.7% | 29.9% | 41.1% | 92.5% | 90.8% | 92.3% |
| 4 | 10422 | 23.8% | 26.7% | 34.4% | 85.6% | 85.0% | 88.2% |
| 5 | 1204 | 0.0% | 1.6% | 0.7% | 12.1% | 28.3% | 12.7% |

Far starts are where a cross taken out of focus has the least stigmator information, so this is where focus-first should gain if it gains at all.

This table shows complete episodes with a budget of 50 images (25346 episodes, 40 volumes, the five official folds). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area | Ran out of images | Exact success minus reference | Mean images minus reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 79.7% | 83.2% | 37.7% | 94.0% | 17.96 | 89.6% | 0.00% | 0.0% | reference | reference |
| Focus first, plane model without history, jump, neighbour finish | 79.2% | 82.4% | 35.7% | 93.9% | 18.52 | 88.4% | 0.17% | 0.0% | -0.6 points (-2.2 to +1.1) | +0.56 (+0.03 to +1.06) |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 80.8% | 83.9% | 39.2% | 94.9% | 18.01 | 89.4% | 0.01% | 0.0% | +1.0 points (-0.8 to +3.2) | +0.05 (-0.22 to +0.34) |
| No jump: hill climb with step 1 | 42.7% | 50.9% | 7.8% | 54.6% | 19.78 | 45.1% | 0.84% | 0.0% | -37.0 points (-48.1 to -26.0) | +1.82 (-0.13 to +3.67) |
| No jump: hill climb with step 2, then step 1 | 45.1% | 53.2% | 8.1% | 57.7% | 20.12 | 47.6% | 20.80% | 0.0% | -34.6 points (-46.0 to -23.7) | +2.17 (-0.20 to +4.55) |
| No jump: reference neighbour finisher run from the start | 47.0% | 55.4% | 5.5% | 61.2% | 24.20 | 53.4% | 0.00% | 0.0% | -32.7 points (-43.2 to -22.9) | +6.24 (+4.09 to +8.36) |
| No jump: step-2 hill climb, then reference neighbour finisher | 42.9% | 50.6% | 3.8% | 56.2% | 20.36 | 48.0% | 20.80% | 0.0% | -36.8 points (-48.0 to -26.6) | +2.40 (-0.01 to +4.85) |

A row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.

This table shows complete episodes with a budget of 25 images (25346 episodes, 40 volumes, the five official folds). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area | Ran out of images | Exact success minus reference | Mean images minus reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 79.0% | 82.8% | 37.2% | 93.3% | 17.24 | 89.5% | 0.00% | 0.0% | reference | reference |
| Focus first, plane model without history, jump, neighbour finish | 78.8% | 82.0% | 35.3% | 93.5% | 17.81 | 88.4% | 0.17% | 0.0% | -0.3 points (-2.1 to +1.6) | +0.57 (+0.28 to +0.88) |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 80.1% | 83.6% | 38.7% | 94.2% | 17.34 | 89.3% | 0.01% | 0.0% | +1.1 points (-0.8 to +3.2) | +0.10 (-0.11 to +0.33) |
| No jump: hill climb with step 1 | 38.1% | 46.2% | 7.5% | 48.5% | 18.71 | 43.8% | 0.61% | 0.0% | -40.9 points (-50.7 to -30.9) | +1.47 (+0.29 to +2.61) |
| No jump: hill climb with step 2, then step 1 | 37.9% | 44.7% | 7.3% | 48.4% | 18.71 | 47.1% | 20.79% | 0.0% | -41.1 points (-50.9 to -31.6) | +1.47 (-0.33 to +3.27) |
| No jump: reference neighbour finisher run from the start | 29.2% | 36.3% | 4.4% | 37.6% | 20.10 | 43.3% | 0.00% | 0.0% | -49.9 points (-57.4 to -42.0) | +2.87 (+1.70 to +4.05) |
| No jump: step-2 hill climb, then reference neighbour finisher | 34.1% | 40.3% | 3.7% | 44.4% | 18.68 | 47.1% | 20.79% | 0.0% | -45.0 points (-53.9 to -36.1) | +1.45 (-0.41 to +3.26) |

A row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.

This table shows exact success when every controller gets the same hard image budget (true reruns at each budget, not truncated logs).

| Controller | 10 images | 12 images | 15 images | 20 images | 25 images | 30 images | 50 images |
|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 42.6% | 59.9% | 71.7% | 77.1% | 79.0% | 79.5% | 79.7% |
| Focus first, plane model without history, jump, neighbour finish | 30.6% | 51.9% | 67.1% | 76.7% | 78.8% | 79.0% | 79.2% |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 41.0% | 61.1% | 72.3% | 78.5% | 80.1% | 80.5% | 80.8% |
| No jump: hill climb with step 1 | 6.9% | 11.4% | 19.3% | 31.3% | 38.1% | 41.4% | 42.7% |
| No jump: hill climb with step 2, then step 1 | 3.2% | 5.3% | 10.4% | 24.9% | 37.9% | 43.1% | 45.1% |
| No jump: reference neighbour finisher run from the start | 4.2% | 6.5% | 11.1% | 20.1% | 29.2% | 36.5% | 47.0% |
| No jump: step-2 hill climb, then reference neighbour finisher | 3.1% | 4.9% | 9.0% | 21.1% | 34.1% | 40.0% | 42.9% |

Reading down a column compares jumping and not jumping at equal image counts.

#### Results with leave one acquisition day out (7 days)

This table shows where the jump lands, before any finishing, for the three probing schemes on the same 25346 episodes (models scored on volumes they never trained on; scheme: leave one acquisition day out (7 days)). "Lands exactly" means the jump lands on the optimum on all three axes. Distances are the largest error on any axis, in lattice steps. A focus-first episode whose corrected focus plane falls outside the imaging area counts as a miss.

| Probing scheme | Lands exactly | Lands within 1 step | Lands within 2 steps | Focus axis exact | Stigmator x exact | Stigmator y exact | Lands exactly, weak 8 volumes | Lands exactly, other 32 |
|---|---|---|---|---|---|---|---|---|
| Clean 8-image cross (jump is image 8) | 14.2% | 80.1% | 96.4% | 50.4% | 47.5% | 46.5% | 10.2% | 15.6% |
| Focus first, plane model without history (jump is image 9) | 16.3% | 76.9% | 91.8% | 51.5% | 51.3% | 51.4% | 10.8% | 18.1% |
| Focus first, plane model with the three focus frames (jump is image 9) | 20.4% | 79.6% | 95.4% | 59.6% | 53.8% | 50.6% | 13.2% | 22.9% |

After only the start and the two focus probes (3 images), the focus model puts the new centre on the correct focus plane in 46.7% of episodes and within one step in 90.1%. The corrected plane falls outside the imaging area in 0.00% of episodes; those episodes fail.

This table shows complete episodes with a budget of 50 images (25346 episodes, 40 volumes, leave one acquisition day out (7 days)). Every image is counted, including the start image. The last two columns compare each controller with the clean reference on identical episodes; the range in brackets is a 95% interval from resampling volumes.

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area | Ran out of images | Exact success minus reference | Mean images minus reference |
|---|---|---|---|---|---|---|---|---|---|---|
| Clean reference: 8-image cross, jump, neighbour finish | 74.3% | 78.0% | 26.9% | 90.4% | 19.09 | 87.1% | 0.00% | 0.0% | reference | reference |
| Focus first, plane model without history, jump, neighbour finish | 73.2% | 76.4% | 23.6% | 90.1% | 19.45 | 84.4% | 0.24% | 0.0% | -1.1 points (-3.9 to +1.4) | +0.36 (-0.23 to +0.99) |
| Focus first, plane model with the three focus frames, jump, neighbour finish | 76.2% | 79.6% | 28.9% | 92.3% | 19.11 | 86.5% | 0.02% | 0.0% | +1.9 points (-0.0 to +3.9) | +0.02 (-0.42 to +0.53) |
| No jump: hill climb with step 1 | 42.7% | 50.9% | 7.8% | 54.6% | 19.78 | 45.1% | 0.84% | 0.0% | -31.6 points (-42.6 to -20.6) | +0.69 (-1.07 to +2.27) |
| No jump: hill climb with step 2, then step 1 | 45.1% | 53.2% | 8.1% | 57.7% | 20.12 | 47.6% | 20.80% | 0.0% | -29.2 points (-40.7 to -18.4) | +1.03 (-1.29 to +3.19) |
| No jump: reference neighbour finisher run from the start | 44.9% | 53.3% | 1.8% | 59.6% | 24.16 | 52.2% | 0.00% | 0.0% | -29.4 points (-38.8 to -20.4) | +5.07 (+3.19 to +6.97) |
| No jump: step-2 hill climb, then reference neighbour finisher | 42.2% | 50.1% | 1.7% | 55.9% | 20.33 | 47.9% | 20.80% | 0.0% | -32.1 points (-42.8 to -22.0) | +1.24 (-1.10 to +3.50) |

A row is better than the reference only if its success interval lies above zero; a no-jump row that matches the reference would mean the learned jump is not needed.

**What this means for the controller.** The better focus-first variant changes exact success by +1.0 points (-0.8 to +3.2) and mean images by +0.05 (-0.22 to +0.34) against the clean reference at a 50-image budget. Adopt it only if that success interval is above zero in both split schemes; otherwise the extra image is not paid back. The best no-jump controller changes exact success by -32.7 points (-43.2 to -22.9) and mean images by +6.24 (+4.09 to +8.36); if that is clearly negative, the learned jump is worth keeping at equal image counts.

**Not tested.** Probe steps other than 2. Re-probing focus after the stigmator correction (a third round). Using the plane model's confidence to skip the finisher. A plane model trained separately for each size of focus error. The no-jump controllers use only the normalised-variance sharpness score and the reference pair check; other clean sharpness scores are covered elsewhere in the survey. The inner split used for the history model groups by volume, not by acquisition day, so under the leave-one-day-out scheme its training centres are slightly more accurate than the ones it meets at test time.

**Side observation (not used by any controller).** Where the no-jump climbs leave the area, the sharpness score rises outward at the edge of the lattice: the synthetic margin frames score higher than the recorded edge frame they were copied from in 9 of 40 volumes for more than a quarter of their margin frames. This is the known brightness-drift weakness of the normalised-variance score, not a property a real microscope would necessarily share.

