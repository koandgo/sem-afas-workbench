<!-- theme: 6 -->
### Raw-pixel image comparison (GPU)

A small convolutional network (about 1 million weights) is shown the same 256x256 window of two frames, A and a nearby frame B, plus the move between them, and answers one question: is B closer to the optimum than A? Each window is rescaled to zero mean and unit variance on its own, so absolute brightness and gain cannot be used. Nothing else is an input: no magnification, no volume identity, no absolute position. Only recorded frames are used. Training pairs: A within 3 steps of the optimum on every axis, B one step away on an axis, one step on two axes, or two steps on an axis; pairs at equal distance are dropped. All numbers below are on volumes the network never saw, using the weights at the end of training (no selection on the held-out data).

**Status:** 14 of 14 splits finished (lso_08-27, cv5_f0, lso_08-24, cv5_f1, cv5_f2, cv5_f3, cv5_f4, xp_raster, ob_lso_08-24, ob_lso_08-27, ob_cv5_f0, lso_10-31, lso_10-08, lso_10-29). 

The first table shows how much training each split got (each split has a hard time cap).

| Split | Held-out volumes | Training pairs | Passes over the training pairs | Training minutes | Pairs per second | Stopped by | Training accuracy at the end |
|---|---|---|---|---|---|---|---|
| lso_08-27 | vol_16, vol_17 | 199164 | 7.5 | 30.0 | 831 | time cap | 98.2% |
| cv5_f0 | 8 volumes | 170100 | 8.7 | 30.0 | 825 | time cap | 98.9% |
| lso_08-24 | vol_14, vol_15 | 198576 | 7.4 | 30.0 | 818 | time cap | 97.8% |
| cv5_f1 | 8 volumes | 167748 | 8.8 | 30.0 | 819 | time cap | 98.7% |
| cv5_f2 | 8 volumes | 167748 | 8.8 | 30.0 | 823 | time cap | 98.6% |
| cv5_f3 | 8 volumes | 167454 | 9.1 | 30.0 | 844 | time cap | 98.8% |
| cv5_f4 | 8 volumes | 168630 | 8.1 | 26.6 | 857 | time cap | 97.6% |
| xp_raster | 27 volumes | 57876 | 12.0 | 13.4 | 862 | epoch limit | 98.8% |
| ob_lso_08-24 | vol_14, vol_15 | 127476 | 12.0 | 29.8 | 855 | epoch limit | 94.5% |
| ob_lso_08-27 | vol_16, vol_17 | 127476 | 12.0 | 29.5 | 862 | epoch limit | 98.0% |
| ob_cv5_f0 | 8 volumes | 104100 | 12.0 | 24.2 | 860 | epoch limit | 97.9% |
| lso_10-31 | 9 volumes | 159768 | 9.7 | 30.0 | 863 | time cap | 98.0% |
| lso_10-08 | 7 volumes | 171024 | 9.1 | 30.0 | 862 | time cap | 98.4% |
| lso_10-29 | 7 volumes | 171024 | 9.1 | 30.0 | 862 | time cap | 98.9% |

Measured training speed: about 846 image pairs per second on the RTX 4070 laptop GPU (mixed precision, frames held in main memory).

The next table compares the network with the plain sharpness score (log normalised variance: pick the sharper frame) on held-out volumes. "Near the optimum" means adjacent pairs along one axis where A is at most one step from the optimum on every axis (162 pairs per volume). "Same shell" means pairs whose two frames are equally far from the optimum on their worst axis but differ in total distance.

| Split | Held-out volumes | Near the optimum: network | Near the optimum: sharpness | All pairs: network | All pairs: sharpness | Same shell: network | Same shell: sharpness | Optimum beats all 6 neighbours: network | Optimum beats all 6 neighbours: sharpness |
|---|---|---|---|---|---|---|---|---|---|
| lso_08-27 | 2 | 75.9% | 52.2% | 85.0% | 49.6% | 75.0% | 69.1% | 1 of 2 | 0 of 2 |
| cv5_f0 | 8 | 93.4% | 82.9% | 93.9% | 70.9% | 90.8% | 74.4% | 8 of 8 | 7 of 8 |
| lso_08-24 | 2 | 95.7% | 87.3% | 92.0% | 74.4% | 85.0% | 72.2% | 2 of 2 | 2 of 2 |
| cv5_f1 | 8 | 93.5% | 86.7% | 91.6% | 77.4% | 86.9% | 67.9% | 7 of 8 | 8 of 8 |
| cv5_f2 | 8 | 94.2% | 84.4% | 94.5% | 74.1% | 94.8% | 73.4% | 7 of 8 | 8 of 8 |
| cv5_f3 | 8 | 93.4% | 84.1% | 95.3% | 67.7% | 92.7% | 71.1% | 7 of 8 | 7 of 8 |
| cv5_f4 | 8 | 96.3% | 77.6% | 92.6% | 65.9% | 87.9% | 67.2% | 6 of 8 | 8 of 8 |
| xp_raster | 27 | 90.7% | 79.9% | 87.7% | 67.1% | 84.0% | 68.8% | 26 of 27 | 25 of 27 |
| ob_lso_08-24 | 2 | 94.4% | 87.3% | 91.6% | 74.4% | 83.9% | 72.2% | 2 of 2 | 2 of 2 |
| ob_lso_08-27 | 2 | 73.8% | 52.2% | 85.1% | 49.6% | 76.0% | 69.1% | 1 of 2 | 0 of 2 |
| ob_cv5_f0 | 8 | 93.5% | 82.9% | 93.0% | 70.9% | 89.9% | 74.4% | 5 of 8 | 7 of 8 |
| lso_10-31 | 9 | 94.8% | 80.2% | 96.2% | 68.4% | 93.4% | 64.5% | 5 of 9 | 9 of 9 |
| lso_10-08 | 7 | 92.5% | 81.2% | 89.0% | 59.5% | 91.2% | 70.8% | 5 of 7 | 7 of 7 |
| lso_10-29 | 7 | 92.0% | 84.1% | 90.7% | 75.9% | 84.0% | 71.4% | 6 of 7 | 7 of 7 |

How to read it: 50% is a coin flip. If the network is well above the sharpness score on a split, raw pixels carry information that the sharpness score misses there. The last two columns are what a controller needs to stop correctly: at the optimum, none of the six neighbours may look closer.

The last table gives the same numbers per held-out volume. "Neighbours that point back" counts how many of the six neighbours of the optimum correctly say the optimum is closer.

| Split | Volume | Near the optimum: network | Near the optimum: sharpness | Same shell: network | Same shell: sharpness | Optimum beats all 6 neighbours: network | Optimum beats all 6 neighbours: sharpness | Neighbours that point back: network | Neighbours that point back: sharpness |
|---|---|---|---|---|---|---|---|---|---|
| lso_08-27 | vol_16 (weak) | 74.1% | 54.3% | 75.4% | 68.3% | yes | no | 6 of 6 | 4 of 6 |
| lso_08-27 | vol_17 (weak) | 77.8% | 50.0% | 74.6% | 69.8% | no (1 of 6 neighbours look closer) | no | 5 of 6 | 3 of 6 |
| cv5_f0 | vol_01 | 100.0% | 96.3% | 98.3% | 84.7% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_02 | 100.0% | 90.1% | 98.4% | 75.1% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_05 | 100.0% | 100.0% | 99.1% | 78.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_09 | 96.9% | 85.2% | 90.3% | 75.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_16 (weak) | 65.4% | 54.3% | 75.3% | 68.3% | yes | no | 6 of 6 | 4 of 6 |
| cv5_f0 | vol_20 | 100.0% | 91.4% | 93.6% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_28 | 91.4% | 91.4% | 85.1% | 79.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f0 | vol_39 | 93.8% | 54.9% | 86.4% | 60.5% | yes | yes | 6 of 6 | 6 of 6 |
| lso_08-24 | vol_14 (weak) | 93.8% | 74.7% | 78.2% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| lso_08-24 | vol_15 | 97.5% | 100.0% | 91.9% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_11 | 100.0% | 87.0% | 98.5% | 64.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_12 | 96.3% | 85.8% | 66.4% | 63.7% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_21 (weak) | 86.4% | 71.0% | 67.0% | 59.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_25 | 88.3% | 84.0% | 83.4% | 73.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_26 | 92.0% | 91.4% | 91.3% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_29 | 92.6% | 91.4% | 93.6% | 61.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_33 | 100.0% | 90.1% | 98.9% | 68.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f1 | vol_37 | 92.6% | 92.6% | 95.8% | 77.3% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| cv5_f2 | vol_04 | 100.0% | 88.9% | 98.0% | 72.2% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_06 | 96.9% | 88.9% | 97.6% | 76.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_18 | 95.7% | 93.2% | 94.4% | 76.5% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_19 | 98.1% | 97.5% | 97.7% | 77.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_22 (weak) | 88.3% | 66.0% | 95.3% | 59.2% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_24 (weak) | 87.7% | 69.1% | 94.0% | 73.5% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| cv5_f2 | vol_27 | 90.7% | 87.7% | 85.0% | 74.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f2 | vol_35 | 96.3% | 84.0% | 96.3% | 77.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_07 | 91.4% | 96.3% | 97.3% | 83.4% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_10 | 82.1% | 92.0% | 91.7% | 75.8% | no (4 of 6 neighbours look closer) | yes | 2 of 6 | 6 of 6 |
| cv5_f3 | vol_15 | 100.0% | 100.0% | 97.4% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_17 (weak) | 84.6% | 50.0% | 77.7% | 69.8% | yes | no | 6 of 6 | 3 of 6 |
| cv5_f3 | vol_31 | 97.5% | 87.0% | 91.9% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_32 | 100.0% | 66.7% | 91.1% | 46.0% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_34 | 93.8% | 93.2% | 96.6% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f3 | vol_40 | 97.5% | 87.7% | 97.6% | 69.7% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_03 | 100.0% | 92.6% | 97.7% | 77.2% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_08 | 95.1% | 79.0% | 80.7% | 72.6% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_13 | 99.4% | 85.8% | 61.0% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_14 (weak) | 92.6% | 74.7% | 77.3% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_23 | 100.0% | 80.2% | 99.0% | 75.6% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_30 | 95.1% | 56.2% | 94.0% | 63.6% | yes | yes | 6 of 6 | 6 of 6 |
| cv5_f4 | vol_36 (weak) | 94.4% | 73.5% | 97.7% | 45.5% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| cv5_f4 | vol_38 (weak) | 93.8% | 79.0% | 96.0% | 61.9% | no (4 of 6 neighbours look closer) | yes | 2 of 6 | 6 of 6 |
| xp_raster | vol_14 (weak) | 85.2% | 74.7% | 71.2% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_15 | 94.4% | 100.0% | 90.7% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_16 (weak) | 74.7% | 54.3% | 70.2% | 68.3% | yes | no | 6 of 6 | 4 of 6 |
| xp_raster | vol_17 (weak) | 86.4% | 50.0% | 72.7% | 69.8% | yes | no | 6 of 6 | 3 of 6 |
| xp_raster | vol_18 | 98.1% | 93.2% | 86.6% | 76.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_19 | 100.0% | 97.5% | 96.4% | 77.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_20 | 97.5% | 91.4% | 89.7% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_21 (weak) | 85.2% | 71.0% | 66.9% | 59.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_22 (weak) | 83.3% | 66.0% | 91.6% | 59.2% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_23 | 87.0% | 80.2% | 97.4% | 75.6% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_24 (weak) | 88.9% | 69.1% | 91.4% | 73.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_25 | 85.2% | 84.0% | 75.6% | 73.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_26 | 85.2% | 91.4% | 77.5% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_27 | 89.5% | 87.7% | 82.1% | 74.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_28 | 93.2% | 91.4% | 73.5% | 79.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_29 | 90.7% | 91.4% | 76.4% | 61.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_30 | 90.7% | 56.2% | 85.5% | 63.6% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_31 | 95.7% | 87.0% | 80.5% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_32 | 96.3% | 66.7% | 79.7% | 46.0% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_33 | 98.8% | 90.1% | 92.3% | 68.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_34 | 95.7% | 93.2% | 96.0% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_35 | 89.5% | 84.0% | 95.0% | 77.4% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_36 (weak) | 95.7% | 73.5% | 77.8% | 45.5% | no (1 of 6 neighbours look closer) | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_37 | 89.5% | 92.6% | 92.0% | 77.3% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_38 (weak) | 89.5% | 79.0% | 87.9% | 61.9% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_39 | 84.0% | 54.9% | 79.7% | 60.5% | yes | yes | 6 of 6 | 6 of 6 |
| xp_raster | vol_40 | 98.8% | 87.7% | 92.3% | 69.7% | yes | yes | 6 of 6 | 6 of 6 |
| ob_lso_08-24 | vol_14 (weak) | 90.1% | 74.7% | 74.3% | 67.3% | yes | yes | 6 of 6 | 6 of 6 |
| ob_lso_08-24 | vol_15 | 98.8% | 100.0% | 93.6% | 77.0% | yes | yes | 6 of 6 | 6 of 6 |
| ob_lso_08-27 | vol_16 (weak) | 64.8% | 54.3% | 74.5% | 68.3% | no (1 of 6 neighbours look closer) | no | 5 of 6 | 4 of 6 |
| ob_lso_08-27 | vol_17 (weak) | 82.7% | 50.0% | 77.4% | 69.8% | yes | no | 6 of 6 | 3 of 6 |
| ob_cv5_f0 | vol_01 | 100.0% | 96.3% | 98.4% | 84.7% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_02 | 97.5% | 90.1% | 97.7% | 75.1% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_05 | 100.0% | 100.0% | 99.4% | 78.5% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_09 | 92.6% | 85.2% | 85.5% | 75.4% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_16 (weak) | 72.2% | 54.3% | 75.9% | 68.3% | no (1 of 6 neighbours look closer) | no | 5 of 6 | 4 of 6 |
| ob_cv5_f0 | vol_20 | 100.0% | 91.4% | 93.9% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_28 | 96.9% | 91.4% | 85.8% | 79.5% | yes | yes | 6 of 6 | 6 of 6 |
| ob_cv5_f0 | vol_39 | 88.9% | 54.9% | 82.3% | 60.5% | no (4 of 6 neighbours look closer) | yes | 2 of 6 | 6 of 6 |
| lso_10-31 | vol_32 | 100.0% | 66.7% | 91.6% | 46.0% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_33 | 100.0% | 90.1% | 93.4% | 68.5% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_34 | 96.3% | 93.2% | 95.1% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_35 | 90.7% | 84.0% | 90.4% | 77.4% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-31 | vol_36 (weak) | 93.2% | 73.5% | 96.3% | 45.5% | no (3 of 6 neighbours look closer) | yes | 4 of 6 | 6 of 6 |
| lso_10-31 | vol_37 | 90.1% | 92.6% | 95.9% | 77.3% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| lso_10-31 | vol_38 (weak) | 91.4% | 79.0% | 95.0% | 61.9% | no (6 of 6 neighbours look closer) | yes | 0 of 6 | 6 of 6 |
| lso_10-31 | vol_39 | 92.6% | 54.9% | 85.8% | 60.5% | no (3 of 6 neighbours look closer) | yes | 4 of 6 | 6 of 6 |
| lso_10-31 | vol_40 | 98.8% | 87.7% | 97.2% | 69.7% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_18 | 92.0% | 93.2% | 93.6% | 76.5% | no (1 of 6 neighbours look closer) | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_19 | 100.0% | 97.5% | 98.6% | 77.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_20 | 95.7% | 91.4% | 92.8% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_21 (weak) | 86.4% | 71.0% | 65.4% | 59.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_22 (weak) | 84.0% | 66.0% | 92.5% | 59.2% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_23 | 100.0% | 80.2% | 98.9% | 75.6% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-08 | vol_24 (weak) | 89.5% | 69.1% | 96.4% | 73.5% | no (1 of 6 neighbours look closer) | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_25 | 83.3% | 84.0% | 75.8% | 73.5% | yes | yes | 5 of 6 | 6 of 6 |
| lso_10-29 | vol_26 | 92.0% | 91.4% | 90.2% | 73.9% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_27 | 88.3% | 87.7% | 80.4% | 74.3% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_28 | 95.1% | 91.4% | 79.2% | 79.5% | no (1 of 6 neighbours look closer) | yes | 5 of 6 | 6 of 6 |
| lso_10-29 | vol_29 | 90.1% | 91.4% | 84.5% | 61.5% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_30 | 98.8% | 56.2% | 92.0% | 63.6% | yes | yes | 6 of 6 | 6 of 6 |
| lso_10-29 | vol_31 | 96.3% | 87.0% | 86.2% | 73.3% | yes | yes | 6 of 6 | 6 of 6 |

Splits named `lso_` hold out every volume recorded on one day (`lso_08-27` holds out vol_16 and vol_17 together, the two volumes where the sharpness score rises away from the optimum); splits named `cv5_` are the benchmark's own folds, where a same-day sibling of a held-out volume can be in training. Splits named `xp_` are the cross-protocol control: `xp_raster` trains only on vol_01 to vol_13 (recorded in raster order) and is tested on vol_14 to vol_40 (recorded from the optimum outward); `xp_shell` is the reverse. A network trained in `xp_raster` cannot have learned "recorded earlier means closer", because that is not true in its training volumes. Splits named `ob_` are order-blind: the same held-out volumes as the split named after the prefix, but in the shell-ordered training volumes only pairs inside one acquisition shell are used, where recording order says nothing about distance.

**Caveats.** (1) Standardising each window removes brightness and gain, but not everything that changes with acquisition time: the noise level or a slow contrast change could still differ between frames taken early and late, and in vol_14 to vol_40 the frames were taken from the optimum outward. The network could in principle read that instead of focus. The "same shell" columns are the only control here: those pairs compare frames from the same acquisition shell, so a high score there cannot come from shell order alone (order within a shell is not controlled). (2) Each split is trained once with one random seed and a hard time cap, so differences of a few points between splits are not meaningful. (3) Training windows are turned by 180 degrees at random, not mirrored: mirroring would reverse the direction of astigmatism streaks relative to the move d. (4) This section measures pair decisions only. Whether they raise end-to-end success is tested where the saved tables (`out/g01_pixrank/crit_<split>_<volume>.npz`, key `pp_cnn`) are replayed in a controller.

