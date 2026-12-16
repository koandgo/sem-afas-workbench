# How the search works

Code: `search.py`. It is an exact copy in behaviour of `source/baselines/landscape_bo.py`, which produced the benchmark results.

## Steps

1. **Maps from training samples.** For each of the 32 training samples we know the score at every setting. Centred on the best setting and in log units, this is a map of how sharpness falls off. Beyond the measured range the edge value is repeated.
2. **Guesses.** One guess = a position for the best setting (within 6 steps of the start on each knob) + one of 32 maps x 8 mirror images x 3 steepness values. That is 768 maps x 2,197 positions, about 1.7 million guesses.
3. **Learning from an image.** Each guess predicts a score. Guesses that predict badly lose weight. The expected error is 0.1 at the best setting and grows by 0.15 per unit of drop. The overall score level is treated as unknown. Evidence counts half, because no map is exactly right.
4. **Choosing the next image.** If the favourite is at least 50% likely and not yet imaged, image it. Otherwise look within one step of the 12 likeliest positions and take the setting where the guesses disagree most. Settings with more than 5% risk of being out of bounds are skipped.
5. **Stopping.** Stop when the favourite is at least 80% (or 90%) likely and has been imaged. Otherwise answer with the favourite after 24 images.

The search never uses the sample's grid size, edges, map, or the fact that the best setting is in the middle.

## What is borrowed

| Piece | From |
|---|---|
| `lmin` sharpness score, simulated margin, rules, folds | SEM-FASTGym and its RL agent |
| Image where information is highest, stop when sure | Bayesian optimization in general |
| Maps from other samples as the prior | our addition; it replaces the usual smooth Gaussian process |

## How it differs from probe-jump

| | Probe-jump (`night/`) | This search |
|---|---|---|
| First images | fixed: start + 6 probes | chosen one at a time |
| Estimate | one trained jump from image differences | a probability for every setting, updated with every image |
| Finish | compare with 6 neighbours | stop when sure enough |
| Image input | many image features, differences only | one number per image |
| Brightness control | differences only; ranker trained order-blind | none yet in the published scores |

## Optional last check before stopping

`rivals=2` images the two next-likeliest settings first; `sides="axis"` images one neighbour per knob. Both reduce wrong early stops. They are off by default, so the published numbers do not include them.
