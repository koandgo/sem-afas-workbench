# Finding Focus in Fewer Than 20 Images: Fast, Fair Autofocus and Autostigmation for SEM

[Kohen G.], [jclmb7 full name], [Kyle full name] ([affiliations]) · Challenge 3.25, Machine Learning for Microscopy Hackathon 3

## Introduction

**Motivation.** Every SEM measurement assumes a focused beam with astigmatism cancelled; defocus blurs all edges, astigmatism blurs along one axis and distorts sizes and shapes. Tuning is hard: the three knobs (focus, stigmator X, stigmator Y) are coupled, and sharpness is flat far from focus and can have a second peak. Each test image costs **electron dose** (charging, contamination, damage) and **time**, during which the stage **drifts**, so the number of images is the real cost. Earlier methods infer focus and astigmatism from two defocused images (MAPFoSt [1]), learn corrections from image pairs (DeepFocus [2]) or use Bayesian optimisation (BEACON [3]), yet commercial autofocus is a **closed black box** whose image counts and failure modes cannot be compared. Automating it openly is a prerequisite for unattended and autonomous microscopy.

**Problem and goal.** Tune the three parameters to reach the sharpest image (the expert's setting) in the **fewest images**. SEM-FASTGym [4] provides **40 recorded volumes** (25,346 images, 388×388 px, Hitachi SU7000, 7 recording days), each a cube of settings around the expert optimum: **7³** (13 volumes), **9³** (25) or **11³** (2). Its simulator pads each cube with **two steps of simulated images** made by blurring the nearest edge frame. Success means stopping exactly at the expert setting; every image counts, including the start and the return to the chosen setting.

## Our approaches

**Bayesian search (no training).** Take the start image and two focus probes (±2 steps). Score each image by its weakest-direction gradient energy, a sharpness measure that also exposes astigmatism. A Bayesian belief over the 3-D landscape gives each setting's probability of being the sharpest; the next image is the most promising setting near the best so far, and the search **stops when no setting has more than a 5% chance of being sharper**. Nothing is trained; only a stop threshold, a step size and a preference for nearby settings are set by hand.

**Probe-jump with gradient boosting (v4).** Take the start and six probes (±2 steps on each knob). A **gradient-boosted tree model**, trained on spectral features of the probe images (an ensemble of small decision trees, each correcting the previous ones' errors), predicts where the optimum is and the controller **jumps** there. A ring of six neighbours is then imaged, and the controller moves only if a neighbour is sharper and a learned ranker agrees.

*[Figure 1, TBD: one recorded grid for each model, showing the images taken in order, the probability map (Bayesian) or the jump (v4), and the expert optimum.]*

## Results

**Benchmark controllers** (released simulator rules, 25-image limit, 50 starts per volume, mean ± SD over the 40 volumes):

| Controller | Success (%) | Images |
|---|---|---|
| RL agent (PPO, as released, 3 seeds) | 75.0 ± 26.5 | 17.7 ± 2.4 |
| Imitation learning (DAgger + augmentation) | 56.3 ± 22.4 | 10.7 ± 3.0 |
| Coordinate sweep | 49.2 ± 28.1 | 18.0 |
| Hill climbing | 37.2 ± 18.7 | 22.9 ± 1.5 |
| BEACON [3] | 28.3 ± 23.2 | 21.7 ± 1.1 |
| Random sampling | 8.3 ± 6.7 | 11.0 |
| MAPFoSt [1] | 6.8 ± 16.8 | 8.0 ± 1.9 |

**Our top models** (fair rules: recorded images only, no start on a grid edge, 30 held-out volumes, 1,794 starts):

| Model | Success (%) | Images |
|---|---|---|
| Bayesian search, brightness left in | **89.5 ± 26.5** | **15.0 ± 2.1** |
| Bayesian search, brightness divided out | 76.9 ± 40.8 | 15.1 ± 2.6 |
| Probe-jump v4, retrained on recorded images | 74.7 ± 33.8 | 17.1 ± 1.1 |
| RL agent, retrained on recorded images | 71.7 ± 25.5 | 18.2 ± 2.7 |
| Random pick of 15 settings | ≤ 2.8 | 15 |

Our Bayesian search **beats the RL agent** while using about **three fewer images**: by 17 points with brightness left in (proven by paired bootstrap), and by 3 points with brightness divided out (within the noise). Against v4 it leads by 15 points with brightness left in and ties with brightness divided out, using **two fewer images** in both cases (proven). Both models are **far above random**. The classical controllers spend nearly all 25 images and still stop on the right setting less than half the time.

**Other data, with minor adjustments.** On **DeepFocus** [2] (47 fields, a different SEM), the search reached focus in **79.7%** of starts in 12 images against about 20% for random; with step and stop set on its 40 training fields, **97 to 100%** on the 7 test fields. We also acquired a new **STEM** test set: 343 HAADF images of **MoS₂** on a 7³ focus–stigmator grid. With settings fixed before the data arrived, the search scored **93.6%** in 16.5 images; v4 trained on FASTGym scored 38%.

## Discussion: dataset issues

**Simulated padding.** The blurred copies around each cube are easy to recognise (a trained model detects them perfectly) and tell a model where the edge is and which way the optimum lies. Retraining the jump model without them cost it **18 points**; v4 scores about 88% with them and **74.7%** on recorded images only. We therefore used recorded images only and removed starts on the grid edge.

**Recording order.** Volumes 1–13 were recorded in **raster order**, line by line through the cube. Volumes 14–40 were recorded **radially**: starting at the in-focus setting and moving outward. Because brightness drifts during recording, the radial volumes carry a brightness imprint that points to the centre. We removed it by **dividing the sharpness score by the mean brightness squared**. This lowered our success from 89.5% to **76.9%**, mostly on volumes 14–40 (82.8% → 63.1% in an earlier run), while raster volumes improved (72.6% → 89.6%). This shows part of the benchmark's accuracy came from the imprint. We recommend future datasets record the grid in **random order** with a repeated reference image.

## Future efforts
Run the controller on a **live SEM** to measure noise, drift, seconds and dose per success. Extend it from one-shot autofocus to **continuous tracking** during long acquisitions, warm-starting from the last answer. Test a training-free **depth-from-defocus** estimator that is immune to brightness drift, and re-score all methods on a randomised-order recording.

## Conclusion
An untrained Bayesian search finds the expert focus and stigmation in about **15 images**, beats the RL agent and random search, and matches a trained gradient-boosting model with fewer images. Our best model was applied to **three datasets** (SEM-FASTGym, DeepFocus, a new MoS₂ STEM series) without retraining; removing the benchmark's hidden shortcuts was essential to measure this fairly.

*Code: [GitHub link at fixed commit]. Built during the hackathon with collaborator code (v4, depth from defocus); Claude assisted with coding. We thank [Kevin full name] for acquiring the STEM images and [Matt full name] for sample preparation.*

**References.** [1] Binding, Mikula & Denk, *Microsc. Microanal.* (2013), MAPFoSt, doi:10.1017/S1431927612013852. [2] Schubert, Saxena & Kornfeld, *Nat. Commun.* (2024), DeepFocus, doi:10.1038/s41467-024-45042-3. [3] Pattison et al., *npj Comput. Mater.* 11, 274 (2025), BEACON, doi:10.1038/s41524-025-01766-4. [4] Zhang, Howe & Hattrick-Simpers, SEM-FASTGym Dataset v1.0 (2026), doi:10.5281/zenodo.25042491.
