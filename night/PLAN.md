# Next steps: priorities and how to split them

Times are compute time on a 16-thread machine, based on how long similar jobs took overnight. Writing each script adds roughly 10 to 20 minutes. Total: about 8 hours of compute.

## The seven priorities

### 1. Foundations
| Step | What | Done when | Compute |
|---|---|---|---|
| 1a (**done**: `score.py`) | Lock the scoring protocol in [`SCORING.md`](SCORING.md): days held out as headline, choosing days and scoring days, steps not images | One script gives the headline number; nobody tunes on the scoring days | 5 min |
| 1b | Margin-frame audit: retrain the jump without probes that land on synthetic frames; score starts with and without such probes separately | We know how many points the jump gets from synthetic frames | 25 min |
| 1c | Remove that benefit if it exists | The two groups of starts score in line | 25 min |

A single model trained on all 40 volumes is **not** made now. That happens in priority 7, after the folds are refined.

### 2. Stop abandoning an imaged optimum
| Step | What | Compute |
|---|---|---|
| 2a | `vol_10` study: in episodes that imaged the optimum and left, which rule moved, what sharpness and the ranker each said, which features drive the ranker's wrong answer. Check `vol_35`, `36`, `38` for the same pattern | 10 min |
| 2b | Hop policy: keep the best position seen and return to it; require a larger margin to leave a position that beat all six neighbours; let sharpness overrule the ranker when they strongly disagree | 20 min |
| 2c | Score against the current ring | 15 min |

### 3. Volumes that fail completely
| Step | What | Compute |
|---|---|---|
| 3a | `vol_14`: why the jump's focus estimate is scattered; whether a wider focus look after landing escapes the second peak | 20 min |
| 3b | `vol_16`, `vol_17`: look at the frames. Is the labelled optimum visibly the best image? | 20 min |
| 3c | Decide per volume: fixable by the controller, or a data problem to report | none |

### 4. Never leave the allowed area
Cap blind corrections after the jump at one step and require a real image before moving further. Target 0% of episodes leaving, without using the lattice edge. About 20 min.

### 5. Improve the jump
| Step | What | Compute |
|---|---|---|
| 5a | Size limit: can the model output a 5-step jump? Only `vol_14` and `vol_15` contain such starts | 10 min |
| 5b | Disagreement between several jump models as a warning that the jump is unreliable | 25 min |
| 5c | Diagonal stigmator probes again, with the improved jump | 30 min |
| 5d | Use the images taken during the ring for a fuller second estimate | 25 min |

### 6. Comparison and time leakage
| Step | What | Compute |
|---|---|---|
| 6a | Does drift speed change along the scan in the raster-ordered volumes? | 5 min |
| 6b | Do jump, ranker and stencil errors depend on scan position at fixed true distance? | 15 min |
| 6c (**done**: `j26_stencilorder.py`, `j26b_byknob.py`; result in `QUIRKS.md` item 1) | Stencil: direct order test at fixed distance; score a raster-only stencil end to end | 20 min |
| 6d | Remove time trends from the features, retrain, see what survives | 30 min |
| 6e | Replace or repair the sharpness requirement in the ring, using 2a and 6d | 20 min |

### 7. Later: the real controller

**Done 16 December (J31, J32):** the no-stencil controller as live code (`live.py`); every start on the official simulator, identical to the replay episode for episode (85.22% at 17.85 steps on 5 folds, 83.02% at 18.74 with days held out); the all-40 model (`out/j32_final_model/new_all40.joblib`); time per step (13.6 ms of our compute on Jess, one process). **Still to do:** the real-time simulation (noise on retaken images, drift), and the "everything allowed" controller.

Build the chosen controller with live models (one model trained on all 40 volumes), confirm on the official simulator, then add a real-time simulation with noise on retaken images, drift during an episode and compute time per step. About 2 hours.

Also build the "everything allowed" controller from [`CHEATS.md`](CHEATS.md) and report it next to the trustworthy one (decided 16 December 2026). Brightness and the other entries in that file stay out of the trustworthy controller. Time not estimated yet: the brightness, context and training parts reuse existing code; explicit use of synthetic frames and the lattice edge is new.

## Splitting the work

The method has a natural seam: the jump produces a landing position for each start, and the final search takes that landing as its input. Each side can work against a frozen copy of the other's output.

| Track | Owns | Steps | Needs from others |
|---|---|---|---|
| **A. Scoring and leakage** | The scoring script everyone uses; all leakage tests; `QUIRKS.md` | 1a, 6a, 6b, 6c, 6d | Nothing. 1a goes first. |
| **B. The jump** | Probe pattern and jump model | 1b, 1c, 3a, 5a, 5b, 5c | A's scoring script; a frozen finish |
| **C. Final search and stop** | Ring, ranker, stencil, stop rule | 2a, 2b, 2c, 4, 5d, 6e | A's scoring script; frozen jump landings; A's verdict on the stencil (6c) |
| **D. Data and real run** | The frames themselves; the real controller | 3b, then 7 | Nothing for 3b; the chosen jump and finish for 7 |

With three people, merge D into A. With two, one takes A and B, the other C and D.

## Working rules

- **One scoring script, owned by track A.** No number is reported that was computed another way.
- **Frozen interfaces.** Track B publishes jump landings as one table per volume. Track C publishes its finish as a function that takes a landing. New versions are swapped in at agreed points, not continuously.
- **Separate folders and branches,** one per track, so merges stay small.
- **Leaks go to track A.** Report a suspected leak; do not work around it.
- **Shared GPU.** Feature models train in minutes on a laptop CPU. Only the pixel network needs the GPU.

## First block (about 1.5 hours of compute)

1a, 1b, 2a, 6a, 6b, 6c. They are all measurements, and their answers decide which later steps matter.

## Open decisions

- Whether the stencil stays in, after 6c.
- How to treat `vol_16` and `vol_17` if 3b shows the labels disagree with the images.
