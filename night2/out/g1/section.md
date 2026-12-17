# G1: why last night's pixel ranker fails on vol_10, vol_38 (and vol_24, vol_36)

From saved tables only (`night/out/g01_pixrank/crit_*.npz`; feature ranker = cv5 `finish/dump`). Script
`night2/g1_diagnose.py`, log `g1.log`, numbers `g1.json`. "Closer" = P(neighbour closer than the current frame).

| vol (split) | optimum: P(neighbour closer), z+ z- x+ x- y+ y- | from neighbour: P(optimum closer) | one step off, move onto optimum rated <= 0.2 | feature ranker, same |
|---|---|---|---|---|
| vol_10 (cv5) | 0.00 0.21 **0.95 0.92** 0.57 **0.97** | 0.98 0.54 0.02 0.09 0.34 0.02 | 3 of 6 | 1 of 6 |
| vol_38 (cv5) | 0.00 0.00 **1.00 1.00 1.00 1.00** | 1.00 1.00 0.00 0.00 0.00 0.00 | 4 of 6 | 0 of 6 |
| vol_38 (lso) | **1.00** on all six | 0.00 on all six | 6 of 6 | |
| vol_38 (raster-trained) | 0.00 on all six | 1.00 on all six | 0 of 6 | |
| vol_24 (cv5) | 0.00 0.00 **0.89** 0.00 0.00 0.00 | 1.00 1.00 0.28 1.00 1.00 1.00 | 0 of 6 | 0 of 6 |
| vol_36 (cv5) | 0.00 0.00 **1.00** 0.00 0.02 0.00 | 1.00 1.00 0.16 1.00 1.00 1.00 | 1 of 6 | 0 of 6 |
| vol_05, 19, 33 (cv5, healthy) | all <= 0.01 | all >= 0.98 | 0 of 6 | 0 of 6 |

Outward volumes (27) where the optimum is rated worse than a neighbour (P > 0.5), by how the net was trained:

| training | volumes | knobs (z/x/y) | one step off, move onto optimum refused (of 162) |
|---|---|---|---|
| cv5 (all pairs, mixed protocols) | 4: 24, 36, 37, 38 | 0 / 3 / 2 | 6 |
| lso (all pairs, mixed protocols) | 8: 17, 18, 24, 28, 36, 37, 38, 39 | 1 / 4 / 7 | 11 |
| raster only (vol_01-13) | 1: 36 | 0 / 1 / 0 | 0 |

## What it shows

- The errors sit exactly at the optimum and on the stigmator knobs (x, y), almost never focus. They are confident
  (0.95 to 1.00), not coin flips: the net is sure the optimum is worse than its stig neighbours.
- Away from the optimum the net is fine on these volumes (pairs within 2 steps: 91 to 98% right, as good as the
  feature ranker), so the overall pair score hides the failure; only the optimum's own comparisons are wrong.
- Mechanism of the 0%: sharpness still protects the optimum (zero "leave the optimum" decisions in all four volumes,
  because the optimum is sharper), but the AND rule refuses the last move onto the optimum from its stig neighbours.
  Episodes that land one stig step off can never finish.
- The failure follows the training set, not the volume: vol_38 is wrong under cv5 and lso and right when the net is
  trained on raster volumes only. Over the 27 outward volumes, raster-only training has 1 bad optimum and 0 refused
  moves; training that includes outward volumes' cross-shell pairs has 4 to 8 bad optima and 6 to 11 refusals.
- How the pairs were chosen (night/g01_pixrank.py): anchors within 3 steps on every knob (343 positions), partners at
  24 moves (6 single-knob +-1, 12 two-knob diagonals, 6 single-knob +-2), recorded frames only, label = strictly
  smaller L1 distance, ties dropped, every anchor weighted equally. Pairs containing the optimum were seen (except in
  `ob_` splits), but they are about 1% of pairs, and pairs with the anchor 0-1 steps from the optimum about 3%.
  Crops: same random 256x256 window for both frames in training, fixed centre window at test; each crop standardised
  by its own mean and std; random 180-degree turn; an auxiliary |offset| regression head (weight 0.2).
- vol_10 and vol_38 are the two lowest-magnification volumes of their protocols (3500 and 5000; vol_11 at 3500 and
  vol_39 at 5000 are healthy), and vol_10's stig steps change sharpness very little (0.05 per step against 0.1-0.3
  elsewhere). Image contrast, noise level and saturation are not outliers.

## Likely cause

Training on cross-shell pairs of outward-recorded volumes. There, distance from the optimum and acquisition time go
together, so the net can learn a time cue (dose, drift, charging) that wins over sharpness; on volumes where that cue
does not hold at the optimum it gives confident wrong answers on the stig knobs. Low magnification may make stig
changes small enough for that cue to dominate. Contributing: decisions at the optimum are about 1-3% of training pairs.
Consequence for G2/G3: train raster-to-outward (G2), and order-blind in outward volumes (G3); weight anchors near the optimum.

**Update after G3:** order-blind training (only same-shell pairs from outward volumes) did NOT remove the failure:
vol_36-39 and vol_24 broke again. Raster-only training did. So the cause is something learned from outward volumes
in general, not only from their cross-shell pairs; what exactly is not known.

## Limits

- Diagnosis from saved answers only; no retraining to confirm the cause. The time-cue explanation is the most
  consistent with the raster-only result, not proven. vol_10 (raster) has no raster-only held-out table to compare.
- Only one seed per split last night; a single bad optimum per volume can be seed noise.
