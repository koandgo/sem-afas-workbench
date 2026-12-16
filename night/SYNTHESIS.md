_Final version, written 06:55 after every CPU and GPU job finished (queue ran 23:14 to 06:48; all 32 jobs in the ledger ended "done", none was killed by the watchdog)._

All numbers: all 40 volumes, every start (25,346 episodes), 50-image budget unless stated. "Days held out" means nothing was trained on any volume from the test volume's acquisition day.

### 1. Bottom line

1. **A quirk-controlled controller now beats the existing one.** Difference-only jump, then a six-neighbour ring that moves only when the neighbour is sharper AND an order-blind learned ranker agrees, then a "stencil" second opinion before stopping: **88.1% exact success in 18.7 images** (86.0% in 20.1 with days held out; 87.4% at a 25-image budget). The existing `v2_stencil` is 82.6% in 17.3 images and uses brightness and context features. The same recipe as `v2_stencil` without those features is 79.7%.
2. **The cheapest good option** is the same without the stencil: 85.2% in 17.9 images (83.0% with days held out). Adding a one-sided ring trades 0.8 points for 0.9 images (84.4% in 16.9).
3. **Three volumes hold almost all the remaining failures.** vol_16 and vol_17 score 0% and vol_14 scores 19%; together that is 10 of the 12 missing points. The other 37 volumes together are at about 98%. In these three volumes the sharpness score peaks away from the labelled optimum.
4. **The most important quirk found tonight:** in vol_14 to vol_40 the frames were recorded from the optimum outward, so anything that drifts with time is a distance cue, and learned models pick it up from the images. It is in the quirks section with measurements. The recommended controller above uses only parts that passed a control for it; the jump model could not be controlled the same way.
5. **Raw pixels carry more than the 137 features.** A small network comparing two images transfers across acquisition protocols much better than the features (+7 to +15 points end to end when everything is trained on the other protocol). Under the 5 folds and with days held out it is not a gain: it breaks some volumes while fixing others, and its order controls are mixed. It is a lead for the failing volumes, not a result.
6. **Dropping probes is mostly not worth it**, with one exception: with the stencil second opinion in place, five probes instead of six costs 0.2 points (−0.7 to +0.1) and saves 0.7 images.

### 2. Recommended controllers (all parts passed the controls)

| Controller | Exact success / images (5 folds) | Days held out | 25-image budget | Raster-ordered volumes only (5 folds) |
|---|---|---|---|---|
| Existing `v2_stencil` (brightness and context features) | 82.6% / 17.3 | 80.4% / 18.4 | not run | not run |
| Same recipe without those features | 79.7% / 18.0 | 74.3% / 19.1 | 79.0% | 94.8% |
| Difference-only jump + sharpness-only ring | 83.6% / 18.5 | 81.0% / 19.5 | 83.2% | 98.6% |
| + order-blind ranker ("sharper AND ranker") | 85.2% / 17.9 | 83.0% / 18.7 | 84.8% | 98.3% |
| + one-sided ring | 84.4% / 16.9 | 82.3% / 18.0 | 84.1% | 95.3% |
| + stencil second opinion (full ring) | **88.1% / 18.7** | **86.0% / 20.1** | 87.4% | 98.8% |
| Same with five probes instead of six | 87.9% / 18.0 | 85.2% / 19.7 | 87.2% | 98.7% |

The "raster-ordered volumes only" column (vol_01 to vol_13) is the one score that the acquisition-order quirk cannot inflate. Best baseline in the benchmark summary: 78.9%.

### 3. Initial exploration (probes)

- **Fewer probes.** With the plain finish, every cut costs success: one focus probe dropped costs 1.0 to 1.6 points for 0.6 to 0.7 images; one-sided stigmator probes cost about 4 points; focus probes only cost about 10. Extra diagonal probes add nothing for 2 more images. One-sided probes lose the size of the offset, not its direction.
- **The exception.** Once the stencil second opinion is in the finish, the five-probe pattern (+2 focus, ±2 on both stigmators) is within 0.2 points of the cross and 0.7 images cheaper. At a 12-image budget it is the best pattern tested.
- **Bigger steps.** ±3 probes land within one step 94% of the time against 86%, but 40 to 54% of starts would leave the allowed area, and the controller cannot know which without reading the lattice edge. Not usable. ±1 probes are clearly worse (72% within one step).
- **Choosing the pattern from the start image.** No policy based on the start image's elongation helped: each lost 0.3 to 3.3 points for 0.1 to 0.6 images. Starts with low elongation are the hardest for every pattern.
- **Focus first, then stigmators in the corrected plane** lands exactly 36% of the time against 29%, for one extra image. End to end it is +1.0 points (−0.8 to +3.2) at the same image count; +1.9 (−0.0 to +3.9) with days held out. Promising but not distinguishable, and not yet combined with the new finish.
- **Synthetic edge frames.** 84% of starts have a probe on a synthetic margin frame. The ranking of patterns is the same on the starts that have none, so these conclusions do not depend on reading the edge.

### 4. The jump

- **A jump is the right move.** Without it the best controller reaches 47% in 24 images.
- **Accuracy.** The jump lands exactly 29 to 31% of the time, within one step 86 to 87%, within two steps 97%. Start distance 5 is the weak spot (57% end to end, 27 images).
- **What it should see.** Only differences between images. Removing the start image's own features changes nothing under the 5 folds and gains 3.3 points with days held out (81.0% against 77.7%): those features were recognising the session. Three times more boosting rounds changed nothing.
- **Refining the jump.** A second model that looks at the landing image made things worse with whole-image features (−7.6 points exact landing) and was neutral with difference-only features (−0.6 points, +0.4 images). The jump's own confidence cannot be used to skip the confirmation: stopping early on it is wrong 40 to 60% of the time.
- **Jumping twice** (a second cross of probes at the landing, then a second jump): +1.0 points (−0.1 to +2.5) for 4.5 more images when always done, and nothing when done only after long first jumps. It lifts vol_14 from 19% to 34%. Poor value: the stencil buys about 3 points for about 1 image.
- **Cost of confirming.** Episodes that land exactly still use 15.0 images, and 98% of them succeed. Half of all episodes finish in 15 images or fewer; 94% finish within 25.

### 5. Final search and stop

- **The search procedure is not the problem; the comparison is.** With a perfect comparison the plain ring reaches 100% in 17.7 images.
- **A learned ranker for adjacent images** is right 95% of the time near the optimum (sharpness: 83%). "Move only if sharper AND the ranker agrees" is the best simple rule: +1.6 points (+0.4 to +2.7) and 0.6 fewer images than sharpness alone, with the order-blind ranker.
- **Tracking all images' relative scores in a graph** is worse than the ring (68 to 77%). Pooling noisy pairwise scores lets one bad comparison pull the leader away.
- **Judging all six neighbours together (stencil)** works, but only as a second opinion: on its own it reaches 45%. Run after the ring, where all six neighbours are already imaged, it adds +2.9 points (+1.4 to +4.7) for 0.8 images. The gain holds with days held out (+3.0) and when everything is trained on the other acquisition protocol (+4.6 on the shell-ordered volumes).
- **Cost of the stencil to watch.** With the stencil, 0.8% of episodes leave the allowed area (0.0% without it), because the stencil's correction is a blind move near the edge. These are counted as failures in every number above.
- **One-sided ring** (skip the opposite neighbour when a three-way classifier is confident): 0.9 fewer images for 0.8 points. With the stencil in place it saves nothing, because the stencil images the skipped neighbours.
- **Diagonal tests** after the ring: +0.5 to +1.3 points for 1.2 to 4.5 images. Poor value next to the stencil.
- **Not completing the ring when early images show a direction** is what the ring already does (it moves on the first accepted neighbour). The remaining cost is confirming at the final position, and the one-sided ring is the only tested way to cut that.

### 6. What limits us now

| Volume | Exact success, best controller | What the controller does there (section J23) |
|---|---|---|
| vol_16 | 0% | 57% of episodes end on the diagonal neighbour (0, −1, −1), where the cut-off score peaks. Sharpness ranks the labelled optimum 184th of 729 frames and 4th of the 27 nearest. The order-blind ranker is right at the optimum itself (all six neighbours), but the controller does not arrive there. |
| vol_17 | 0% | 52% of episodes end at (0, −3, −1), where sharpness peaks. Sharpness ranks the labelled optimum 466th of 729, and the ranker would leave it toward 2 of its 6 neighbours. The images look best somewhere else. |
| vol_14 | 19% | A different problem. The optimum is a good stopping point (best of the 27 nearest frames; the ranker is right on all six neighbours). But the jump's focus estimate is scattered in this volume (exact on focus 7% of the time, more than 3 steps off 26% of the time; typically 55 to 65% exact), and a twin peak two focus steps away scores marginally higher than the optimum with a dip between them. 58% of episodes end on the twin peak and 11% leave the area. Focus changes the image far more per step here than in other volumes, so the jump is extrapolating. This is a jump problem, so it may be fixable. About 1,075 failed episodes, 4.2 points. |
| vol_21 | 67% | A far second peak at (−1, −4, +1) takes 33% of episodes. |
| vol_10 | 84% (48% with its day held out) | The ranker blocks correct moves here; sharpness alone gets 100%. |

In vol_16 and vol_17 the only fixes seen tonight (29 to 83% on vol_16) vanished under the order controls.

Start distance 5 (only vol_14 and vol_15 have it) is the other weak spot.

### 7. GPU

- **Speed.** The pixel network (about 1 million weights, 256×256 crops) trains at about 820 to 850 image pairs per second on the RTX 4070 laptop GPU with 2.0 GB of GPU memory: about 30 minutes per split for 7 to 9 passes. The frame dump (25,346 frames, 3.8 GB) took 9.5 minutes once.
- **Pixel network results (all splits finished).**
  - *Under the 5 folds the pixel network is not better than the feature ranker as the finish.* Alone: 82.3% in 17.5 images (reference 84.4%). It is erratic: 0% on vol_10, vol_24, vol_36 and vol_38, and 97% on vol_17. "Sharper AND pixel network": 85.0% in 17.0 images, the same as the feature ranker within noise.
  - *It transfers across acquisition protocols far better than the features do.* Trained only on the 13 raster-ordered volumes (so it cannot have learned that earlier frames are closer) and tested on the 27 shell-ordered volumes, it is right on 91.8% of cross-shell pairs, against 74 to 78% for the feature ranker and 71% for sharpness. End to end on those 27 volumes, with the jump also trained on raster volumes only: pixel network alone 78 to 79%, mean of pixel network and feature ranker 81.4%, feature-ranker reference 64.0% (+17.4 points, +10.6 to +24.6). This is order-free evidence that raw pixels carry focus information the 137 features miss.
  - *With days held out it is no better than the feature ranker.* On the 27 shell-ordered volumes: alone 67.1% (reference on the same volumes about 78%; −10.7, −27.1 to +4.1); "sharper AND pixel network" 78.4% (+0.6, −4.4 to +6.0).
  - *The order controls are mixed.* On pairs, order-blind training barely changes it: 98.9% of cross-shell pairs in vol_14 to vol_17 against 99.6% (the feature ranker fell from 97.7% to 90.1%). End to end on those four volumes it holds (61.3% against 63.9%). But on fold 0 (8 volumes) the order-blind network used alone falls from 89.0% to 58.0%. Part of that fall may be the control itself: in shell-ordered volumes the optimum is alone in its shell, so order-blind training never shows the network a pair that contains an optimum. So the pixel network's order-dependence is not settled; the cross-protocol result above is the only clean evidence, and it is positive.
  - *The three failing volumes: partly fixed, not reliably.* Pixel network alone, exact success:

    | Volume | Feature-ranker reference | 5 folds | Day held out | Order-blind, day held out | Trained on raster volumes only |
    |---|---|---|---|---|---|
    | vol_14 | 19% | 57% | 81% | 43% | 28% |
    | vol_16 | 0 to 29% | 35% | 31% | 0% | 13% |
    | vol_17 | 0% | 97% | 0% | 85% | 57% |

    The two order-free columns agree that vol_14 and vol_17 can be improved from pixels (43% and 28%; 85% and 57%), and that vol_16 cannot. The spread between columns shows how much the result depends on which volumes were in training.
  - *Combined with the stencil second opinion (J25).* Cross-protocol, on the 27 shell-ordered volumes: feature-ranker reference 69.6%, "sharper AND pixel network" 76.9% (+7.2, +3.6 to +11.3), mean of pixel network and feature ranker used alone 84.7% (+15.0, +7.5 to +23.2). Under the 5 folds: "sharper AND pixel network" plus stencil 89.0% in 18.2 images against 88.1% in 18.7 (+0.8, −7.1 to +9.6). The 5-fold difference is noise made of large opposite swings: vol_16 0% to 97% (order-suspect: the raster-trained network gives 0%), vol_10 84% to 22%, vol_38 100% to 43%.

### 8. What was checked a second way, and what was not

- Checked: the fast replay reproduces the stored `v2_stencil` result exactly (82.5535%, 17.3139 images, every volume identical). Two new finishers match the repo's own evaluator and the official simulator exactly (320 real-simulator episodes). Headline rows were repeated with days held out. The ranker and the stencil were repeated under order-blind or cross-protocol training.
- Not checked: the recommended controller on the official simulator (its models exist only as lookup tables in `night/out/`). The 5-fold numbers of rows picked from sweeps are somewhat optimistic; the days-held-out column is the safer one. The jump model has no order control. Focus-first was not combined with the new finish. Nothing was committed or pushed.

### 9. Suggested order of work for tomorrow

1. Build the recommended controller as a real controller (difference-only jump, order-blind ranker, stencil second opinion) and confirm it on the official simulator. Models retrain in a few minutes from `night/` code (`j11_jumpfeat.py`, `j20_orderblind.py`, `j16b_stencil3.py`, `j22_final.py`).
2. Decide the image trade: six probes with full ring and stencil (88.1% / 18.7), five probes (87.9% / 18.0), or no stencil with one-sided ring (84.4% / 16.9).
3. Look at vol_14 first: it is 4.2 points, its optimum is a sound stopping point, and the failure is the jump landing two focus steps away on a twin peak. Then decide how to treat vol_16 and vol_17 (5.8 points): the best-looking frame is not the labelled optimum there, and every fix seen so far depended on acquisition order. Read the GPU control results first.
4. Consider the pixel network as a second voice in the comparison (mean of pixel network and feature ranker). It needs the GPU for training (30 minutes per fold) and a forward pass per image pair at run time. The cross-protocol gain is large and survives the stencil (+7 to +15 points); under the 5 folds it is a wash because it breaks vol_10 and vol_38 while fixing others. Finding out why it fails on those two volumes is the step that would turn it into a gain.
5. If time remains: focus-first probing combined with the new finish (the jump lands exactly 7 points more often), and an order control for the jump model.
