# Transfer test on a STEM series (17 December 2026)

Do the SEM-trained models work on a different instrument with no retraining? Tested on one focus and stigmator series
recorded by a collaborator on a STEM (HAADF, MoS2, 100 kV, 512 x 512 pixels, 1 nm per pixel).

**Result.** The finish (the neighbour checks of `v4/ctrl.py`, walk limit 3) run alone from every one of the 343
positions stops **exactly on the optimum in 72% to 88% of starts** and within one grid point in 95% to 97%, across six
SEM-trained models, in about 15 images. It never accepted a move to a position outside the grid. The jump points the
right way but could not be scored fairly: the grid has too few starts at the right probe distance.

This is one specimen, one session and one instrument. It shows the finish worked on this series, not a transfer rate.

## The data

- 343 images: focus, stigmator x and stigmator y each at -250, -150, -50, 0, 50, 150, 250 nm (7 x 7 x 7). The spacing is
  uneven: 50 nm next to zero, 100 nm elsewhere.
- Not in this repo. `index.csv` lists every file with its settings and recording time. The signed settings are in each
  file's metadata title; the file names have lost the signs.
- Recorded in 22 minutes as a plain raster, focus slowest.

## What had to be sorted out first

1. **The labelled optimum is right.** Two estimates from the images alone put it within about 10 nm of (0, 0, 0) on
   every knob: where round blur is smallest (+1, -5, -3 nm) and where elongation vanishes (-8, -6, +4 nm).
   `optimum_fit.py`.
2. **The images must be cropped.** A bright region sits in the top-right corner, and the image slides by up to 20
   pixels as the stigmators change. More or less of the bright region enters the frame, which corrupts normalised
   variance (feature 133, the finish's sharpness test). With the central crop, sharpness peaked at (0, 250, 250) nm;
   with the bottom-left 388-pixel crop it peaks at (0, 0, 0). `build_feat.py`.
3. **One SEM step is about 80 to 100 nm here**, judged by blur added (focus 103, stig x 94, stig y 80 nm; median of the
   40 SEM volumes). The SEM volumes themselves range from about 15 to 800 nm on this measure. `step_size.py`.

## Finish alone, all 343 starts

One "step" is one grid point, so the uneven spacing is ignored. No probes, no jump, zero hint (first check is +focus).
Six models: the one trained on all 40 SEM volumes and the five fold models. Exact = stops on (0, 0, 0).

| Setup | Exact (range over six models) | Within one grid point | Mean images |
|---|---|---|---|
| Central crop (first attempt, input not yet fixed) | 29% to 36% | 39% to 50% | 13.7 to 14.4 |
| Bottom-left crop, positions outside the grid not offered | 69% to 85% | 93% to 96% | 14.4 to 15.4 |
| **Bottom-left crop, outside positions simulated and offered** | **72% to 88%** | **95% to 97%** | **15.0 to 15.8** |

Last row by model: all-40 model 73.5%; fold models 87.5%, 80.8%, 72.0%, 86.0%, 74.3%.

- Almost every miss stops at (50, -50, 0) nm, one grid point off on focus and stig x together, where sharpness has a
  small false peak. The spread between models is how often each gets stuck there.
- No start ended further from the optimum than it began.

### Outside positions

Positions up to two steps outside the grid (+/-350 and +/-450 nm) were simulated with SEM-FASTGym's own open-world code
(`sem_fastgym/oob_synth.py`: Whittle fit of the Gaussian beam model, then the nearest edge image blurred by the extra
beam covariance with the white noise restored). `margin_sim.py`. Three differences were forced by the data: positions
are in nm instead of grid index, images are 8-bit copies of the clean crop, and one outside step is 100 nm.

- About 38% of starts imaged at least one outside position. None was accepted, in any model, so scoring "any accepted
  outside move is a failure" gives the same numbers as the benchmark rule.
- Fitted blur per 50 nm: 0.94 pixels on focus, 0.75 on the stigmators.
- Held-out check (the 218 real +/-250 nm images rebuilt from +/-150 nm with a fit that never saw them): the change has
  the right sign in 97% of cases, but the simulated images lose about twice as much sharpness as the real ones. So
  simulated outside positions are easier to reject than real ones would be.

## Jump

Models: the five cached `v3_clean` jump models (the stage 1 that `v4` also uses). `jump_test.py`.

- **Taking one step as 50 nm** (probes at +/-100 nm, 64 starts): predicted against true offset correlates 0.83 (focus),
  0.85 (stig x), 0.94 (stig y); the sign is right in 86%, 86% and 97%; the knobs are not mixed up. The predicted
  distance is 2 to 5 times too small, because the probes are about one step, not two.
- **Taking one step as 100 nm** (probes at +/-200 nm): only the 8 starts at +/-50 nm on every knob have both probes.
  The predicted distance averages 44 to 66 nm against a true 50 nm, with the sign right on 7 or 8 of 8. Single
  predictions scatter by 30 to 45 nm, so from 50 nm away the jump does not improve the position.
- Probing from the optimum itself, the jump reports a focus offset of about 0.7 steps where it should report 0.
- Not possible on this grid: the jump from far away at the right probe distance, and therefore the full protocol.

## What did not work

- Subtracting the detector black level without changing the crop: sharpness still peaked in the wrong place.
- Enlarging the images 2x to make 50 nm look like one step: it moved the blur out of the frequency range the features
  read. Discarded.

## Run it

`DATA` is the folder with the `.ndata1` files. Each `.ndata1` is a zip of `data.npy` and `metadata.json`.

    python stem/optimum_fit.py DATA stem/index.csv                                        # where the optimum is
    python stem/build_feat.py DATA stem/index.csv bl --floor auto --crop 124,0            # feat_bl.npy
    python stem/step_size.py feat_bl.npy                                                  # nm per SEM step
    python stem/jump_test.py DATA stem/index.csv feat_bl.npy                              # jump, 64 starts
    python stem/margin_sim.py DATA stem/index.csv                                         # feat_ext.npy, feat_u8.npy
    python stem/finish_margin.py feat_ext.npy                                             # finish, edges offered
    python stem/finish_test.py feat_u8.npy                                                # finish, edges withheld

Each takes under 4 minutes and prints progress with the time left. The finish tests need the model files
(`night2/out/j2/final_model/v4_all40.joblib`, and `v3_clean/cache` with `finish/cache` for the fold models); all six
are on Jess. `margin_sim.py` needs SEM-FASTGym importable. The feature files here are the ones the numbers above came
from; `feat_crop388.npy` is the first attempt's central crop. Logs of the finish runs are in `logs/`.
