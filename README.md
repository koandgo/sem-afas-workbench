# Probe, jump, finish: SEM autofocus and auto-stigmation in about 17 images

Controllers for the [SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym) benchmark. Each one takes a few images
around the starting position, uses a trained model to jump straight to the predicted optimum, then checks the
neighbours before stopping.

**Status:** `v2_stencil` scores 82.6% exact success over all 40 volumes and every start, using 17.3 images per
episode on average. The other two working controllers score 80–86% on fold 0 and have not been run on all 40.

> **Latest work (16 December 2026):** an overnight survey of probes, jump and final search is in [`night/`](night/README.md). It has the results, the scoring plan for the team ([`night/SCORING.md`](night/SCORING.md)), the dataset quirks we must not exploit ([`night/QUIRKS.md`](night/QUIRKS.md)) and the plan for splitting the next steps ([`night/PLAN.md`](night/PLAN.md)). The numbers below predate it.

## Results

Exact success means stopping exactly on the expert optimum; one step off is a failure. Budget is 50 images.

### All 40 volumes (`v2_stencil`)

Every start of every volume, each volume scored by a model that never saw it (5-fold cross-validation, table
evaluator, 25,346 episodes, 50-image budget). Reproduce with `python run.py v2_stencil --folds 0 1 2 3 4 --starts all`
(16 minutes on 8 cores).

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

- **`v2_stencil`**: keeps a current best position, images its six one-step neighbours one at a time (most likely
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

    python run.py v2_stencil

This trains on the 32 fold-0 training volumes, then runs 20 episodes on each of the 8 held-out volumes. Progress is
printed per training stage and per volume, with an estimate of the time left. Times on 8 idle cores:

| Command | Training (first run only) | Evaluation |
|---|---|---|
| `python run.py v2_stencil` | about 1.5 min | a few seconds |
| `python run.py v2_stencil --starts all` | cached | about 1–2 min |
| `python run.py v2_stencil --folds 0 1 2 3 4 --starts all` | about 8 min | about 5–10 min (estimate) |
| `python run.py v2_stencil --official` | cached | about 1 min |

The other two controllers take about the same. The first three rows of timings were measured on this machine; the
all-folds row is an estimate.

Trained models are cached in `<controller>/cache/`, keyed by the list of training volumes. The key does not include
the code, so delete the cache after changing a model or its features.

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
count, and the acquisition context (magnification and DAC step sizes). It may not use the volume id, the absolute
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
    v2_*/               the controllers
    results/            seeded results from this repo, and the development logs

## Open questions

1. Check `vol_16`, `vol_17`, `vol_14` and `vol_21`: is the labelled optimum really not the sharpest position there? If so, a finish that
   does not rely on sharpness alone is the main route past about 90%.
2. Run `v2_climb` and `v2_stage1` on all five folds (done for `v2_stencil` only).
3. Cut images: `v2_stencil` checks all six neighbours even when the jump was already exact.
4. Success at a 25-image budget has not been measured.

## Credits

Benchmark, simulator, dataset and fold split: SEM-FASTGym (MIT licence), Zhang et al.
