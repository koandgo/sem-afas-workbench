# Hackathon paper: distilled outline (v0.2, 17 Dec 2026)

**Working title:** *Finding focus in fewer than 20 images: an untrained Bayesian autofocus for SEM*

**Pitch:** Under rules that remove the shortcuts in the benchmark recordings, a search that needs no training reaches the expert focus and stigmation setting in about **15 images**, against about 18 for the RL baseline. It transfers to two other datasets and beats random search many times over.

---

## 1. Background and motivation

### 1.1 Why an aligned image matters
- Every SEM measurement assumes the beam is focused and astigmatism is cancelled.
- Defocus blurs all edges; astigmatism blurs along one axis and turns round features into ellipses, corrupting size, shape and spacing measurements and any model trained on sharp images.

### 1.2 Why the problem is not trivial
- Three knobs (focus, stigmator X, stigmator Y) interact: a stigmator error moves the best focus, so they cannot be tuned one at a time.
- The sharpness landscape is not a clean bowl: image content matters more than blur, some samples have a second peak, and far from focus the score is flat, so gradient methods stall.
- Classical methods fail when images are scarce: most lose the majority of their success when held to 25 images (§5.3).

### 1.3 Dose and the cost of looking
- Every autofocus image is a dose on the region being studied: charging, contamination and damage on sensitive samples, plus time for drift.
- So we treat **images acquired** as the main cost and report it next to every accuracy figure.

### 1.4 Closed vendor autofocus
- Commercial autofocus is a black box: algorithms, image counts, stopping rules and failure modes are undocumented and cannot be compared on shared data [VERIFY with vendor manuals].
- Open benchmarks are the first fair way to compare methods, which is why their hidden shortcuts matter.

### 1.5 Why automate
- Manual focusing is slow, depends on the operator and blocks unattended work (tiling, defect search, in-situ, autonomous labs).
- Challenge 3.25 asks for reliable focus and stigmation "in a small number of steps", including on unfamiliar specimens.

### 1.6 Contributions
- A leakage-aware protocol and audit of the benchmark data.
- An untrained search that finds the expert setting in about 15 images.
- A matched comparison against random, classical, RL, trained-jump and Claude-guided controllers.
- Transfer tests on two other datasets, and a list of what must be measured on a real instrument.

---

## 2. Problem and setup

### 2.1 Task
- Start at an unknown offset from the expert setting; request images at recorded settings; stop on the best one.
- Success means stopping **exactly** at the expert setting. Cost is images acquired, counting the start image and the return to the chosen setting.

### 2.2 Scoring
- Each run ends as success, wrong stop, exit (left the recorded area) or out of budget.
- Scores are averaged per sample (mean ± SD between samples), with paired bootstrap ranges for every comparison.

### 2.3 Fair rules
- Recorded images only; no starts on a grid edge and no method told where edges are; no metadata or start-distance assumption.
- Trained methods hold out whole recording days. Every run is scored with brightness left in and divided out.

---

## 3. Datasets and data leakage

### 3.1 Datasets
- **SEM-FASTGym:** 40 focus/stigmator grids, 25,346 images, one Hitachi SU7000, 7 recording days. Main benchmark: 10 samples to set our parameters, 30 for testing.
- **DeepFocus:** 47 fields from a different SEM, used as an outside check.
- **MoS2 STEM series:** 343 images, a different imaging mode (STEM), also an outside check.

### 3.2 Shortcuts found in the benchmark
- The answer is always the grid centre.
- Samples 14 to 40 were recorded outward from the answer, so brightness drift encodes distance to it.
- Simulated frames past the grid edge are easy to detect and point back toward the centre: removing them cost a trained model **18 points**.
- Same-day volumes look alike, so the official training folds let models recognise the session.
- Re-imaging returns an identical frame, so noise is hidden.

### 3.3 Our response
- Remove each shortcut (recorded images only, no edge starts, day-level holdout, brightness divided out).
- Write the rules before the head-to-head, and keep the negative results.

### 3.4 Recommended collection: randomise the grid
- Record grid points in **random order**, with a repeated reference frame to measure drift.
- Put the optimum off-centre, record repeats to expose noise, collect several expert labels, and flag or drop simulated frames.

---

## 4. API comparison

### 4.1 Environment interfaces
- Gym environment, step-based simulator, table replay, the team workbench's shared evaluator and a browser playground, all on the same recordings.
- Table replay matches the official simulator (396 of 400 identical outcomes), so large comparisons are cheap.

### 4.2 Claude as a helper (Haiku, Sonnet, Opus)
- **Judging which of two images is sharper:** Opus 85%, Sonnet 81%, Haiku 74%, against 75% for the sharpness formula. Richer inputs did not help.
- **Checking the stop:** no gain under fair rules (−1.0 and −0.4 points, more images), about $0.009 per search.
- Conclusion: language models belong in the development workflow, not in the microscope control loop.

---

## 5. Models and results

### 5.1 What was compared
- 16 benchmark controllers (classical, imitation, RL), the collaborator's trained probe-jump model (v4), our searches, depth from defocus (not yet scored) and Claude variants, on the same starts.

### 5.2 Fair head-to-head (30 test samples, 1,794 starts)
- **Ours:** 89.5% (brightness in) / 76.9% (divided out), in **15 images**.
- **v4 retrained on recorded images:** 74.7% in 17 images.
- **RL retrained on recorded images:** 71.7% in 18 images.
- Versus v4: a tie on success with brightness divided out, but a **proven saving of about 2 images**.

### 5.3 Speed: accuracy under 20 images
- Halving the budget from 50 to 25 steps collapses the classical methods (hill climbing 71 → 10%, quadratic line search 79 → 13%): most simply run out of images.
- RL needs 50 steps to approach its best (79%); ours stops at about 15 with no loss.

### 5.4 Versus random
- A random pick of 15 settings succeeds **at most 2.8%** (a calculated limit), and the benchmark's random sampling gets 8% with all 25 images.
- Ours is about **30× random** on FASTGym, about **19×** on MoS2 and **3 to 4×** on DeepFocus. A matched random replay is still to run.

---

## 6. How the top models work

### 6.1 Our probe-and-Bayes search (no training)
- Start image plus two focus probes; each image gets a sharpness score.
- A Bayesian belief gives the chance that each setting is the sharpest. Image the most promising nearby setting; stop when nothing has more than 5% chance of being sharper.

### 6.2 v4 (collaborator, trained)
- Six probes, then a trained tree model predicts the optimum and jumps there; a ring of neighbours and a trained ranker confirm.
- Strong when all probes are real images, but it was built using simulated edge frames.

### 6.3 RL agent (benchmark baseline)
- Small neural network trained with PPO on simulated environments, moving one step at a time.
- Accurate with a large budget, slow with a small one.

### 6.4 Depth from defocus (Kyle, no training)
- Fits the blur difference between frames from their spectra: gives the size **and sign** of the focus error and the astigmatism direction.
- Immune to brightness drift by construction; still to be scored under fair rules.

### 6.5 What the winners share
- They spend two or three images on information first, then commit. Greedy movers and two-image methods fail.

---

## 7. Training and tuning needed
- **Ours:** no training. Two settings (stop threshold, step size) were chosen on a different dataset; runs in minutes on a laptop.
- **v4:** trained tree models on 32 to 40 volumes; its predecessor's accuracy falls from 85% to 68% when trained on only 2 volumes.
- **RL:** PPO training over 5 folds × 3 seeds in a simulator.
- **Transfer:** ours carried over unchanged; v4 trained on FASTGym got 38% on MoS2.

---

## 8. Testing on other data
- **DeepFocus:** 79.7% in 12 images, against about 20% for random. Calibrated on its training fields: 97 to 100% on 7 test fields.
- **MoS2 STEM:** 93.6% in 16.5 images with settings fixed before the data arrived, against v4's 38%.
- An untrained, physics-based score transfers across instruments and imaging modes; a model trained on one instrument does not.

---

## 9. Limitations
- Replay, not a microscope: no fresh noise, drift or charging, and labels are one expert's choice. v4 loses 7 to 15 points to realistic noise; ours is untested.
- The headline depends on a hand-set preference for nearby settings, and dividing out brightness costs about 8 points.
- Few independent units: 40 samples over 7 days, 7 DeepFocus test fields, one MoS2 series. Test samples have now been scored many times.
- Not measured: electron dose, real-time speed, vendor autofocus, separate unseen-magnification tests.

---

## 10. Next steps
- **On a real microscope:** run the same controller through the microscope interface and measure noise, settling, drift, seconds and dose per success.
- **Continuous operation:** track focus during long acquisitions, warm-start from the last answer, and spend an image only when uncertainty grows. Depth from defocus may need just one or two frames per check.
- **Close the gaps:** matched random replay, depth from defocus under fair rules, noise tests, and a randomised-order recording.
- **One shared harness** so every method is scored the same way.

---

## 11. Conclusion
An untrained Bayesian search finds the expert setting in about 15 images, matches a trained model under fair rules while using fewer images, and far outperforms random. The benchmark's shortcuts, not the methods, inflated earlier scores. The next test is a live instrument with noise and continuous operation.
