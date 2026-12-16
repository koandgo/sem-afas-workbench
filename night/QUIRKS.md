# Dataset quirks

**Rule: none of these may be used to gain success.** They are properties of how this dataset was recorded, not of a microscope. A controller that leans on them would score well here and fail on a real instrument. If you find a new one, add it here and tell whoever owns scoring; do not work around it quietly.

Status words used below: **excluded** (cannot reach any model), **controlled** (a test showed the model does not depend on it), **open** (not yet tested or not settled).

## 1. Recording order reveals distance in `vol_14` to `vol_40` — partly controlled, partly open

**What it is.** In these 27 volumes the optimum was recorded first, then every position one step away on any knob (the surface of the 3×3×3 cube around it), then the surface of the 5×5×5 cube, and so on outward. We call each cube surface a "shell". So a frame recorded earlier is closer to the optimum. `vol_01` to `vol_13` were recorded in plain raster order.

**Why it matters.** Anything that drifts with time during a session (brightness, contrast, noise) becomes a measure of distance from the optimum. A learned model can pick this up from the images without being told. Holding out days does not prevent it.

**What we measured.**

| Part | Test | Result | Status |
|---|---|---|---|
| Sharpness (no training) | Accuracy on neighbouring pairs across shells | 71% in shell-ordered volumes, 94% in raster-ordered | Drift corrupts it; this is why it fails in `vol_14`, `16`, `17` |
| Feature ranker | Pairs inside one shell, closer frame recorded earlier / later | 90.6% / 90.3%: no order use inside a shell | controlled |
| Feature ranker | Pairs across shells, normal training vs order-blind training | 97.7% vs 90.1%: about 8 points came from order | **was leaking** |
| Feature ranker, order-blind | End to end | 85.2% (5 folds), 83.0% (days held out): no loss | controlled; this version is the one used |
| Stencil | Trained on raster-ordered volumes only, tested on shell-ordered | Still gains +4.6 points | partly controlled |
| Stencil | Its fix of `vol_16` (29% to 83%) | Vanishes under both controls | **was leaking** on that volume |
| Stencil | Only the stencil's training set swapped, days held out, shell-ordered choosing-day volumes (J26) | Gain over the ring: +3.3 points (+1.4 to +5.7) trained on everything, +1.2 (+0.2 to +2.7) trained on raster-ordered volumes only, +2.1 / +3.4 / +2.3 trained on 13 shell-ordered volumes | About 1.2 points **controlled**; the other 2 need shell-ordered training data and stay **open** |
| Stencil | Direct order test at fixed distance, stigmator knobs (J26b) | Right 74.8% / 72.5% (x) and 71.4% / 66.0% (y) when the closer neighbour was recorded earlier / later | Small gap, within noise (about 280 cases per cell) |
| Stencil | Direct order test at fixed distance, focus knob (J26b) | Not a usable test: inside a shell, order is tied to the sign of the focus offset, and a stencil trained only on raster-ordered volumes shows the same drop (88% to 53%) | **open**; the drop is in the images, not only in the training |
| Difference features (what the stencil and ranker see) | Predict which of two neighbouring frames was recorded first, trained where that cannot mean "closer", day held out (J27) | 49% trained on raster pairs; 54.5% (one shell) and 56.6% (two shells) trained on one-shell pairs. Brightness features alone, for reference: 67% to 80% | Weak cue at most; brightness was the main carrier and is excluded |
| RL baseline's sharpness measures as the ring's "sharper" score, no training (J28, J29; choosing days) | Neighbouring pairs, right when the closer frame was recorded earlier / later | Gradient energy (`steer_lmin_s2`): 96.3% / 98.6% in raster-ordered volumes, 91.3% / 90.3% inside one shell. Fourier band (`polar_total`): 84.2% / 82.2% and 76.5% / 76.5%. Normalised variance, for reference: 90.2% / 85.4% and 65.7% / 73.4%. Neither RL measure follows brightness (picks the brighter frame 39% to 46% of the time) | No order or brightness use found where it can be tested: **controlled** there |
| RL baseline's sharpness measures | Pairs in different shells, where the closer frame is always the earlier one | Gradient energy 98.0%, 95.1% after dividing by mean brightness squared; Fourier band 97.5%, 94.6% after dividing by the mean | Up to 3 points on these pairs may come from drift; cannot be separated in shell-ordered volumes: **open** |
| Jump model | Any order control | None possible so far; indirect evidence only | **open** |
| Pixel network | Order-blind training | Passes on pairs (98.9% vs 99.6%); end to end holds on four volumes, falls from 89.0% to 58.0% on fold 0 | **open** |

"Order-blind training" means: in the shell-ordered training volumes, train only on pairs of frames inside the same shell, where recording order says nothing about distance. It is a crude control, because it also removes every pair that contains an optimum.

**Consequence.** Any score on `vol_14` to `vol_40` from a model trained on shell-ordered volumes may be optimistic. This includes the published baselines and the existing `v2_stencil`.

## 2. Time may reveal position in the raster-ordered volumes too — open

In `vol_01` to `vol_13` the optimum sits in the middle of the scan, so recording time maps to position along the slowest-scanned knob.

- A model that sees an image's own drifting feature values could learn "mid-range level means near the optimum". Difference-only models do not see those values. Whole-image models do (the existing `v2_stencil` does).
- If drift is steady, the change between two neighbouring frames is the same on both sides of the optimum, so it cannot say which is closer. If the drift rate changes during the scan, the size of that change reveals where in the scan the pair is. Difference-only models are exposed to this. Whether the rate changes has not been measured.

So scores on the raster-ordered volumes are free of the "earlier means closer" cue, but not proven free of time leakage.

## 3. Brightness level — excluded

Mean brightness drifts with recording time (rank correlation at least 0.88 in 26 of 40 volumes). "Brightest neighbour" or un-normalised power (feature 136) finds the optimum among its six neighbours in 40 of 40 volumes, and reaches 89.3% as a finish score. Features 134 and 136 are not given to any new model. They are worth about 3 points to the existing `v2_stencil`.

## 4. Same-day volumes look alike — controlled by holding out days

Volumes recorded on one day share sample and settings, and the official folds put same-day volumes on both sides (for example `vol_16` in fold 0, `vol_17` in fold 3). A model can recognise the session. Measured cost: about 5 points for the existing recipe (79.7% under the 5 folds, 74.3% with days held out). Giving the jump an image's own feature values gains nothing under the 5 folds and costs 3.3 points with days held out.

## 5. Acquisition context identifies the session — excluded

There are only 20 distinct combinations of magnification and DAC step over 40 volumes, and the DAC step also reveals how large the recorded lattice is. Not given to any new model.

## 6. Synthetic margin frames — open

Positions up to two steps outside the recorded lattice return a blurred copy of the nearest edge frame. These frames are perfectly detectable (brightness is frozen and one spectral band drops sharply). 84% of starts put at least one probe on such a frame.

No rule uses this, but the jump model trains on those probes and could learn that a synthetic probe means "the optimum is the other way". What we know:

- The information is real. A jump model given no image content at all, only which of the six probes landed on a synthetic frame, lands within one step 51.6% of the time (the image-based jump: 86.2%).
- On the 4,162 starts with no synthetic probe, a jump trained without any synthetic frames lands exactly 38.0% of the time and scores 80.2% end to end. The jump trained on all starts lands exactly 31.2% and scores 77.4% on those same starts. So the all-starts model is worse where there are no synthetic frames, which fits a model that partly relies on them.
- How much the jump gains on the other 84% of starts has not been measured. That needs a jump that cannot see the synthetic-frame signature.

## 7. The optimum is always the lattice centre — excluded

The recorded lattice extends 3, 4 or 5 steps each side of the optimum. Anything that locates the edge locates the optimum. No controller infers the edge. This is also why probes of three steps are not usable: from a start near the edge they leave the allowed area (40 to 54% of starts), and avoiding that would require knowing where the edge is.

## 8. Frames are deterministic — noted

Imaging a position twice returns the identical image. A real microscope gives a new noisy image each time. No controller benefits from this, but the replay cannot measure robustness to noise.

## Three volumes where the label and the images disagree — open

In `vol_16` and `vol_17` the sharpest-looking frames are not at the labelled optimum (sharpness ranks it 184th and 466th of 729 frames). Either the labels are off, or the sample changed after the optimum was recorded as the first frame. `vol_14` has a second focus peak two steps from the optimum that scores slightly higher. These need a look at the frames themselves.
