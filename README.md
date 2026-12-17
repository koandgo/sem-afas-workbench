# Probe, jump, finish: SEM autofocus and auto-stigmation in about 17 images

Controllers for the [SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) benchmark. Each one takes a few images
around the starting position, uses a trained model to jump straight to the predicted optimum, then checks the
neighbours before stopping.

## Latest (17 December 2026)

Two things were done overnight and this morning. Each has its own write-up.

**1. Second overnight survey: the entry is now `v4` with a walk limit of 3 steps.**
Full results: [`night2/RESULTS.md`](night2/RESULTS.md). Guide to the jobs: [`night2/README.md`](night2/README.md).

| Controller (all 40 volumes, 25,346 starts, 50-image budget) | Official 5 folds | **Each recording day held out** | Scoring days only (opened once) |
|---|---|---|---|
| **`v4`, walk limit 3 (the entry, `v4/ctrl.py`)** | 87.53% / 16.50 images | **85.63% / 16.89 images** | 78.14% / 17.56 images |
| `v3_clean` (previous entry) | 85.22% / 17.85 | 83.02% / 18.74 | 77.07% / 19.48 |
| FAST (`v4/ctrl_fast.py`, labelled option) | 85.80% / 14.71 | 84.27% / 15.18 | 77.51% / 15.85 |

- Against `v3_clean` with days held out: +2.61 points (95% interval +0.97 to +4.84) and 1.85 fewer images. Best
  baseline we were given: RL agent, 78.9% (official folds).
- On the scoring days the image saving holds (1.9 images). The success gain shrinks to +1.07 points (interval +0.00
  to +2.37).
- `v4` as real code equals its replay on all 25,346 starts, and the official simulator on 200 of 200 episodes
  (92.0% / 16.02). The days-held-out numbers are replay only.
- The other ideas tried were left out (early stopping, a second jump, fewer probes, an image network as the
  second check, training on perturbed images). Each is listed with its numbers in `night2/RESULTS.md`, section 4.
- Still 0% on `vol_16` and `vol_17`, where the labelled optimum is not a sharpness peak.

**2. Transfer test on a STEM series (a different instrument, no retraining).**
Full write-up: [`stem/README.md`](stem/README.md). Summary [further down](#a-different-instrument-stem-series-17-december-2026).

- The finish alone, from all 343 positions, stops exactly on the optimum in 72% to 88% of starts (six SEM-trained
  models) and within one grid point in 95% to 97%, in about 15 images.
- The jump reads direction correctly but could not be scored fairly on this grid.
- One specimen and one session: "it worked on this series", not a transfer rate.

Also new: [`curve/`](curve/learning_curve.py), how `v3_clean` scores when trained on fewer volumes (68% with 2
volumes, 80% with 8, 85% with 32; table at the end of `curve/out/run.log`).

## Earlier status (16 December)

`v3_clean` gets **85.2% exact success** over all 40 volumes and every start, in 17.9 images on average, without using
brightness-level features, acquisition context or the lattice edge. With each acquisition day held out (no same-day
sibling volumes in training) it gets 83.0%.

`v4_reorder` gets 88.0% exact success in 16.5 images (90.5% at 16.1 images on 200 episodes through the official
simulator). It is `v3_clean` with a guided final check and uses the same inputs. Its three settings were looked at
on all 40 volumes. `v4` keeps only the first of them (the check order); the other two were re-tested with days held
out and left out (`night2/RESULTS.md`, J2).

**Status as of 16 December, best candidates and the threshold sweep: [`UPDATE.md`](UPDATE.md).**

`v3_clean` came out of the overnight survey in [`night/`](night/README.md), which has the full results, the scoring plan
([`night/SCORING.md`](night/SCORING.md)), the dataset quirks we must not exploit ([`night/QUIRKS.md`](night/QUIRKS.md))
and the list of shortcuts with what each is worth ([`night/CHEATS.md`](night/CHEATS.md)). The older `v2_*` controllers
predate it and use brightness and context features, so their numbers are not trustworthy.

## Results

Exact success means stopping exactly on the expert optimum; one step off is a failure. Budget is 50 images.

### All 40 volumes (`v3_clean`, the previous entry)

Every start of every volume, each volume scored by a model that never saw it (5-fold cross-validation, table
evaluator, 25,346 episodes, 50-image budget). Reproduce with `python run.py v3_clean --folds 0 1 2 3 4 --starts all`.

| Fold | Exact success | Mean images | Episodes |
|---|---|---|---|
| 0 | 80.6% | 17.5 | 4,288 |
| 1 | 92.2% | 16.8 | 5,060 |
| 2 | 91.8% | 16.1 | 5,060 |
| 3 | 84.5% | 19.7 | 5,662 |
| 4 | 76.8% | 18.7 | 5,276 |
| **All 40** | **85.2%** | **17.9** | **25,346** |

- Averaged per volume instead of per episode: 88.6%. Within one step of the optimum: 89.0%.
- Wrong stop 14.8%, left the area 0.0%, ran out of images 0.0%.
- 25 of the 40 volumes score 97% or higher. Weakest: `vol_16` 0%, `vol_17` 0%, `vol_14` 19%, `vol_21` 53%, `vol_24` 77%, `vol_22` 82%.
- Per-volume numbers are in `results/v3_clean_all40.json`.

- With each acquisition day held out instead of the official folds: 83.0% at 18.7 images (night/REPORT.md, J31).
  The official folds put same-day sibling volumes in training, which is worth about 2 points.
- Official simulator, 5 starts per volume (200 episodes): 87.0% at 17.2 images, with every episode matching the
  table evaluator (J31).
- The run reproduces the overnight live run (J31) volume by volume.

### All 40 volumes (`v4_reorder`, settings looked at on all 40 volumes)

Same protocol as above (25,346 episodes, 50-image budget, each volume scored by models that never saw it). Reproduce
with `python run.py v4_reorder --folds 0 1 2 3 4 --starts all`, or one process per fold as below.

| Fold | Exact success | Mean images | Within one step | Episodes |
|---|---|---|---|---|
| 0 | 82.0% | 16.6 | 92.4% | 4,288 |
| 1 | 93.9% | 16.0 | 95.2% | 5,060 |
| 2 | 94.8% | 15.6 | 97.8% | 5,060 |
| 3 | 86.6% | 17.5 | 86.6% | 5,662 |
| 4 | 82.2% | 16.6 | 83.3% | 5,276 |
| **All 40** | **88.0%** | **16.5** | **90.9%** | **25,346** |

- Against `v3_clean`: +2.8 points and 1.4 fewer images. Averaged per volume: 90.9%.
- Wrong stop 12.0%, left the area 0.0%, ran out of images 0.0%.
- All 13 raster-recorded volumes (`vol_01` to `vol_13`) score 100%. Weakest: `vol_16` 0%, `vol_17` 0%, `vol_14` 36%,
  `vol_21` 62%, `vol_24` 86%, `vol_22` 87%. Without `vol_16` and `vol_17`, where the labelled optimum is not the
  best-looking frame, it is 93.4%.
- The controller matches the table replay it was developed on (`finish/fc13_combo.log`) on every volume, in success
  and in images.
- Official simulator, 5 starts per volume (200 episodes): 90.5% at 16.1 images (`v3_clean` on the same protocol: 87.0%
  at 17.2). Not compared episode by episode with the table evaluator.
- Not done: days held out; a 25-image budget. The ranker weighting and the two move thresholds were looked at on all
  40 volumes (they agree between the choosing and the scoring days, see `finish/README.md`).
- Per-volume numbers are in `results/v4_reorder_all40.json`.

### All 40 volumes (`v2_stencil`, older, not trustworthy)

`v2_stencil` gives its jump and pair models the mean brightness and total power of the image (features 134 and 136)
and the acquisition context. Brightness drifts with recording time in this dataset, so these leak where the optimum
is (see [`night/CHEATS.md`](night/CHEATS.md), rows 1 to 3). Kept for comparison. Reproduce with
`python run.py v2_stencil --folds 0 1 2 3 4 --starts all` (16 minutes on 8 cores).

| Fold | Exact success | Mean images | Episodes |
|---|---|---|---|
| 0 | 80.4% | 17.1 | 4,288 |
| 1 | 92.1% | 16.7 | 5,060 |
| 2 | 87.9% | 16.2 | 5,060 |
| 3 | 84.0% | 18.3 | 5,662 |
| 4 | 68.4% | 18.1 | 5,276 |
| **All 40** | **82.6%** | **17.3** | **25,346** |

- Averaged per volume instead of per episode: 86.2%. Within one step of the optimum: 91.7%.
- No episode left the area or ran out of images; every failure is a stop at the wrong position.
- 25 of the 40 volumes score 97% or higher. The loss concentrates in `vol_16` and `vol_17` (0%), `vol_14` (20%),
  `vol_21` (48%) and `vol_22` (57%); five more volumes fall between 66% and 82%.
- Fold 4 is weak on the jump as well as the finish (within one step 79.2%).
- Per-volume numbers are in `results/v2_stencil_all40.log` and `results/v2_stencil_all40.json`.

For comparison, the baseline summary we were given reports, on the same criterion (all 40 volumes, every start,
50-image budget): RL agent (PPO) 78.9%, quadratic line search 78.7%, hill climbing 70.9%. At a 25-image budget its
best method scores 46.6%; ours has not been measured at 25.

### Fold 0 and fold 1 (all controllers)

| Controller | Fold 0, official simulator (160 episodes) | Mean images | Fold 1, table evaluator (480 episodes) | Mean images |
|---|---|---|---|---|
| `v2_climb` | 85.6% | 21.7 | 87.3% | 22.8 |
| `v2_stencil` | 84.4% | 16.7 | 91.5% | 16.6 |
| `v2_stage1` | 80.0% | 16.8 | 88.1% | 16.5 |
| `v2_local` (learned finish, abandoned) | 29.8% (table, 480 episodes) | 18.4 | not run | |

Things to know before trusting the numbers:

- **The table above was produced before the random seeds were fixed**, when retraining moved scores by about one
  point. Seeds are now fixed. A fresh `python run.py <controller>` from this repo (fold 0, 160 episodes) gives:
  `v2_climb` 86.2% at 21.8 images, `v2_stencil` 83.1% at 16.8, `v2_stage1` 80.0% at 16.8. The official simulator
  gives the same 83.1% for `v2_stencil`. These are saved in `results/*.json`.
- **Failures concentrate in a few volumes.** `vol_16` scores 0% in fold 0 and `vol_21` scores 13–38% in fold 1, for
  every controller. Without `vol_16`, `v2_stencil` is at 96.4% on fold 0. The likely cause is that on those volumes
  the sharpest image is not the position labelled as the optimum. That explanation has not been checked.
- **Two design choices were made looking at fold 0** (the probe pattern, and climb versus learned finish), so fold 0
  is slightly optimistic. Fold 1 was never looked at during development and scored higher.
- An independent audit of each controller found no training leakage and no use of forbidden inputs.

### A different instrument: STEM series (17 December 2026)

One focus and stigmator series from a STEM (MoS2, 7 x 7 x 7 positions, up to 250 nm from the optimum on each knob),
scored with SEM-trained models and no retraining. Details, caveats and how to run: [`stem/README.md`](stem/README.md).

- **The finish alone transfers.** Run from all 343 positions, the reorder finish (walk limit 3) stops exactly on the optimum in
  72% to 88% of starts (six models) and within one grid point in 95% to 97%, in about 15 images. Positions outside the
  grid were simulated with the benchmark's own method and offered; none was ever accepted.
- **The input mattered more than the models.** With a bright region drifting in and out of the frame, the same test
  scored 29% to 36%. Normalised variance is fragile when the field of view shifts over uneven specimen.
- **The jump reads direction (sign right in 86% to 97% of starts) but could not be scored fairly:** one SEM step is
  about 80 to 100 nm here, and the grid has only 8 starts with probes at that distance.
- One specimen and one session, so this is "it worked on this series", not a transfer rate.

## The logic: why probe first, then jump

### One image is not enough

In a simple model of the beam, defocus `z` and the two astigmatism components `(a, b)` blur the image by a
Gaussian whose covariance is

    (z² + a² + b²)·I  +  2z·[[a, b], [b, −a]]

Two consequences follow, and both showed up in the data:

- **The elongated part of the blur is the product `z·(a, b)`.** A single image cannot separate "a lot of defocus
  and a little astigmatism" from the reverse, and it cannot tell the sign of either. At perfect focus, astigmatism
  is close to invisible in the shape of the blur.
- **The round part of the blur is confounded with the specimen.** A blurry image of a detailed sample and a sharp
  image of a smooth sample have similar spectra, so absolute sharpness means little without a reference.

### Differences between images cancel the specimen

Blur multiplies the image spectrum. Taking the log of the spectrum turns that into a sum, so the difference of the
log spectra of two images of the same area removes the specimen and leaves only the change in blur. Every model here
is fed the start image's features plus probe-minus-start differences (`feat.py`: 20 radial bands, 12×8 polar
sectors, the second angular harmonic that measures elongation, and a few scalars including log normalised variance).

### Why a six-probe cross

Moving a known distance along one knob and seeing how the spectrum changes gives the slope along that knob. Moving
both ways gives the curvature as well, which says which side of the optimum you are on and roughly how far. So the
first stage takes two images per knob, at ±2 steps on focus, stigmator X and stigmator Y.

- **Probes at ±2 are always safe.** The simulator allows 2 steps outside the recorded lattice, so a probe within 2
  of the start can never end the episode.
- **The cross beat every other pattern tried.** `probe_sets.py` trains one jump model per pattern on the fold-0
  training volumes and measures where the jump lands on the 8 held-out volumes (all starts):

| Probes | Images incl. the jump | Lands exactly | Within 1 step | Within 2 steps |
|---|---|---|---|---|
| +z | 3 | 11.8% | 62.9% | 85.9% |
| ±z | 4 | 17.0% | 72.6% | 90.2% |
| ±z, +x, +y | 6 | 24.8% | 81.5% | 95.1% |
| **±z, ±x, ±y (cross)** | **8** | **35.3%** | **89.4%** | **99.0%** |
| ±z each with +x and +y | 8 | 23.6% | 81.4% | 95.6% |
| 8 cube corners | 10 | 32.6% | 88.4% | 98.7% |

### Why jump

Search methods walk. Starting 7–8 steps away they spend most of a 50-image budget getting near the optimum. The
probe images already contain enough to say where the optimum is to within a step or two, so a model trained on the
other volumes (gradient-boosted trees, one regressor per knob, predicting the start's offset from the optimum) lets
the controller cover the whole distance in one move. Image 8 is taken at the predicted optimum.

### Why the jump is not the final answer

The jump lands exactly only about a third of the time, and one step off scores zero. So every controller finishes
with a local check. What we learned building four finishers:

- **Learned models are good at getting close and poor at the last step.** `v2_local` tried to predict the remaining
  offset and a probability of being exactly right; it landed within one step 82% of the time and exactly 30%.
- **Comparing sharpness between neighbouring positions does pinpoint the optimum.** All three working controllers
  end with some form of "image the neighbours, move if one is sharper, stop when none is".
- **This is also the shared weakness.** Where the labelled optimum is not the sharpest position (`vol_16`,
  `vol_21`), every finisher stops in the same wrong place.

## The controllers

All share stage 1: start image, 6 probes, jump (8 images).

- **`v4`** (the entry): `v3_clean`'s probes and jump, then `v4_reorder`'s finish with only its first change (the
  direction model orders the neighbour checks) and a walk limit: the finish never checks or accepts a position more
  than 3 steps from the landing. The direction models are not trained order-blind; ones trained only on
  raster-recorded volumes give the same success (-0.03 points, interval -0.66 to +0.53) at 0.22 more images
  (`finish/fc14_dir_order.py`). Single file: `v4/ctrl.py`.
- **`v3_clean`** (previous entry): the jump sees only the six probe-minus-start feature differences, nothing about the
  start image on its own. The finish keeps a current best position and images its six one-step neighbours one at a
  time (most likely direction first). It moves only if the neighbour is sharper (log normalised variance) *and* a
  ranker gives the neighbour more than 0.2 probability of being closer to the optimum. The ranker sees only the
  neighbour-minus-current feature differences and the move, and is trained "order-blind": in volumes recorded from
  the optimum outward it only sees pairs from the same acquisition shell, so it cannot learn recording order. No
  features 134 to 136, no magnification or DAC step. Stops when all six neighbours of the best have been rejected.
  Single file: `ctrl.py`.
- **`v4_reorder`** (superseded by `v4`): `v3_clean` with three changes to the finish, none of which uses a new input.
  (1) After the first neighbour check, a direction model (one classifier per direction) rates how likely the optimum
  is on each untested side, from the neighbours already imaged, and the highest-rated side is imaged next. Nothing is
  skipped; the search moves at the first neighbour that passes and never goes back, so checking the right side first
  avoids wrong turns as well as wasted images. (2) The ranker is trained with each pair weighted 1/(1+d)², d being the
  anchor's distance from the optimum, so the last step counts most. (3) A move is also made, without the sharpness
  test, when the ranker alone gives more than 0.97. Single file: `ctrl.py` (it imports stage 1 from `v3_clean`).
  How each piece was found and what it is worth: [`finish/README.md`](finish/README.md).
- **`v2_stencil`** (uses brightness and context): keeps a current best position, images its six one-step neighbours one at a time (most likely
  direction first), and moves only if the neighbour is sharper *and* a small pair classifier agrees the step went
  toward the optimum. Stops when all six neighbours of the best have been rejected. Minimum 15 images.
  Core files: `common.py` (stage 1), `pair.py` (classifier), `ctrl.py`.
- **`v2_climb`**: at the landing, takes focus +1 and −1 and feeds the three images to a second regressor trained
  only on positions within 3 steps of the optimum. It moves if that model says so, stops if the model is confident
  and the centre is the sharpest image nearby, and otherwise checks the stigmator neighbours by sharpness. Falls
  back to a plain sharpness climb if the model cycles. Core files: `common.py`, `ctrl.py`.
- **`v2_stage1`**: a richer jump model (adds opposite-probe differences, curvature along each knob, and features
  relative to the sharpest of the seven images), followed by a plain sharpness climb with no second model.
  Core files: `s1lib.py`, `train_m1.py`, `finish.py` (`make_ctrl_climb`), `ctrl.py`.
- **`v2_local`**: the abandoned learned finisher, kept as a negative result.

The other scripts in each folder are the experiments that led to the final design (threshold tuning on training
volumes, alternative probe geometries, an MLP first stage). Their output is in `results/logs/`.

## Running it

### Setup

Python 3.10+ with `numpy`, `scipy`, `scikit-learn` and `joblib`. The SEM-FASTGym conda environment already has all
four. Nothing else is needed for the fast evaluator: the per-image features for all 40 volumes are in `tables/`.

    pip install -r requirements.txt

### Score a controller

    python run.py              (same as: python run.py v3_clean)

This trains on the 32 fold-0 training volumes, then runs 20 episodes on each of the 8 held-out volumes. Progress is
printed per training stage and per volume, with an estimate of the time left. Times on 8 idle cores:

| Command | Training (first run only) | Evaluation |
|---|---|---|
| Command | Training (first run only) | Evaluation |
|---|---|---|
| `python run.py` | about 3–4 min (estimate) | a few seconds |
| `python run.py --starts all` | cached | about 5 min |
| `python run.py --folds 0 1 2 3 4 --starts all` | about 15–20 min (estimate) | about 25 min |
| `python run.py --official` | cached | about 2 min |

Measured: the five folds run as five parallel processes with 2 threads each took 6.5 min to train and 5 to 6 min
to evaluate per fold, about 12 min in all. The other rows are estimates from that. The older controllers train
faster (about 1.5 min for fold 0). `v4_reorder` is slower: about 15 min to train and 10 min to evaluate per fold with
3 threads, 27 min for all five folds as five parallel processes on 16 cores.

Trained models are cached in `<controller>/cache/`, keyed by the list of training volumes. The key does not include
the code, so delete the cache after changing a model or its features.

### Run the entry (`v4`)

`run.py` does not know `v4` yet. The steps to reproduce its numbers are in
[`night2/out/j6/HOWTO.md`](night2/out/j6/HOWTO.md). To run one episode with the model trained on all 40 volumes
(the model file is in the repo, so nothing is trained):

    python night2/j2_final.py --episode vol_05

In code, load `v4/ctrl.py` and call `load_final()`, or `make_controller(train_vols)` for a model trained on your own
list of volumes (about 15 min on 8 cores if the fold models are not cached). The result runs on any `env.py` episode
object, the same as the other controllers.

### Use the official simulator

`--official` drives the real `sem_fastgym.evaluate_controller` on real images. It needs SEM-FASTGym installed and
its dataset extracted. Either clone it next to this repo (`../SEM-FASTGym`) or set `SEM_FASTGYM_DIR`. On identical
episodes the table evaluator and the official simulator gave identical results for all three controllers, so the
table evaluator is fine for development.

### Rebuild the feature tables

Only needed if `feat.py` changes: `python build_table.py` (needs the dataset; about a minute per volume per core).

## How to tell whether a change helped

- **Primary metric:** exact success rate with a 50-image budget on held-out volumes.
- **Secondary:** mean images per episode, and success with `--max-steps 25`.
- **Compare on the same episodes.** `run.py` uses a fixed seed for the starts and for training.
- **The default 160-episode run is a smoke test.** It can move 3–4 points by chance, and failures cluster by
  volume. Believe a change only if it holds with `--starts all`, and preferably on a second fold.
- "Within one step" and per-volume success are diagnostics, not the score.

## Rules the controllers follow

During an episode a controller may use only the image features, positions relative to its own start, the step
count, and the acquisition context (magnification and DAC step sizes). `v3_clean` uses less than this: no
acquisition context and no brightness-level features (134 to 136), because both identify the session or the
recording order in this dataset (see [`night/CHEATS.md`](night/CHEATS.md)). It may not use the volume id, the absolute
lattice position, the lattice size, or simulator internals. Models are trained only on the training volumes of the
fold being scored. `env.py` documents the episode interface and the step-counting rules (the start image is step
1, every move costs one image, the minimum episode is 3 images).

## Layout

    run.py              train and score one controller
    env.py              episode interface, fast table evaluator, wrapper for the official simulator
    feat.py             per-image spectrum features
    build_table.py      renders every lattice position through the official simulator into tables/
    probe_sets.py       the probe-pattern comparison above
    base_gbm.py         first attempt (one probe, two learned jumps): 5.9% exact; kept for the shared feature list
    configs/            the 5-fold volume split, copied from SEM-FASTGym
    tables/             features for all 40 volumes (derived from the SEM-FASTGym dataset)
    v4/                 the entry: reorder finish with a walk limit of 3 (ctrl.py), and the FAST option (ctrl_fast.py)
    night2/             second overnight survey: final results, plan, every job's script, write-up and logs
    stem/               transfer test on a STEM focus and stigmator series
    curve/              learning curve: v3_clean trained on 2 to 32 volumes
    v3_clean/           the previous entry (one file)
    v4_reorder/         v3_clean with a guided final check (one file, imports v3_clean's stage 1)
    finish/             experiments on the final check that led to v4_reorder
    v2_*/               older controllers (use brightness and context features)
    night/              overnight survey: experiments, report, quirks and cheat ledger
    results/            seeded results from this repo, and the development logs

## Open questions

1. The weak volumes (`vol_14`, `vol_16`, `vol_17`, `vol_21`): see night/REPORT.md for what is known so far.
2. The stencil second opinion from the overnight survey adds about 3 points (88.1%), but part of its gain reads
   recording order ([`night/CHEATS.md`](night/CHEATS.md), row 6). Not in `v3_clean` until that is controlled.
3. Cut images: `v4_reorder` still checks all six neighbours even when the jump was already exact. Stopping early
   when the direction model rates every untested side below 0.02 saves about 2.4 more images for about 0.6 points
   (`finish/README.md`), but breaks `vol_10`; the threshold has not been chosen fairly.
4. Done in the second overnight survey: the reorder finish with each acquisition day held out, settings chosen on
   the choosing days only (`night2/RESULTS.md`). Early stopping (question 3) was tested there too and not kept.

## Credits

Benchmark, simulator, dataset and fold split: SEM-FASTGym (MIT licence), Zhang et al.
