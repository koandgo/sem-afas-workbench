### Found during the run (summary; measurements are in the sections named)

No controller or model in this survey is given any of these on purpose. The first one can still be picked up by a learned model from the images themselves, which is why it has its own controls.

1. **Acquisition order is a distance cue in vol_14 to vol_40, and learned models pick it up.** In these 27 volumes the optimum was recorded first and the rest outward, shell by shell. Holding out days does not remove this. Measured (sections J18, J19, J20, J16c):
   - Inside one acquisition shell, where order says nothing about distance, the feature ranker is right 90.6% / 90.3% of the time (closer frame recorded earlier / later). It does not read order there.
   - Across shells it scores 97.7%. Trained order-blind (only on same-shell pairs in the shell-ordered volumes) it scores 90.1%. Sharpness scores 71.2%. So about 8 points of the cross-shell accuracy came from something that goes with recording order, and the rest is real.
   - End to end the order-blind ranker loses nothing (85.2% against 84.3 to 84.4%). The one visible effect is vol_16: 29% with the ordinary ranker, 0% order-blind. That fix was order-reading.
   - The second stencil's gain survives cross-protocol training (+4.6 points on the shell-ordered volumes) but its vol_16 fix (29% to 83%) does not.
   - The pixel network: mixed. On pairs it passes (98.9% of cross-shell pairs when trained order-blind, 99.6% normally). End to end, the order-blind network holds on vol_14 to vol_17 (61.3% against 63.9%) but falls from 89.0% to 58.0% on fold 0. Order-blind training also removes every pair that contains an optimum in the shell-ordered volumes, so the fall may be the control rather than the quirk. Not settled.
   - **The jump model could not be controlled this way.** Evidence that it mostly reads focus: trained only on shell-ordered volumes it still works on raster-ordered ones (within one step 76%, 92% end to end). Trained only on the 13 raster-ordered volumes it does badly on the shell-ordered ones (within one step 51%), but those 13 volumes are also a small and different training set, so this does not settle it.
   - **Consequence.** Any score on vol_14 to vol_40 from models trained on shell-ordered volumes, including every published baseline, may be optimistic for a real microscope. Scores on vol_01 to vol_13 are free of this.
2. **Sharpness is corrupted across shells in the shell-ordered volumes.** Normalised variance ranks adjacent pairs across shells correctly 71% of the time there, against 94% in the raster-ordered volumes. This is why the plain sharpness score fails in vol_14, vol_16 and vol_17.
3. **Whole-image features recognise the session.** Giving the jump model the start image's own features gains nothing under the 5 folds and costs 3.3 points with days held out. Same-day sibling volumes sit on both sides of every fold. (Section J11.)
4. **Brightness-level features are worth about 3 points to the existing controller, and same-day siblings about 5 more** (82.6% → 79.7% → 74.3%; section J01). Un-normalised power used as the finish score reaches 89.3%: not used anywhere.
5. **Synthetic margin frames are perfectly detectable** (AUC 1.000) and 84% of starts have a probe on one. Not used; the probe-pattern conclusions were re-checked on starts with none. (Sections J01, J03.)
6. **Step-3 probes would need the lattice edge.** They land far better where legal, and are illegal for 40 to 54% of starts. Using them safely means knowing the edge. Not used. (Section J02.)

