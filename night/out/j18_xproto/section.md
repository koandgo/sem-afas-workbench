<!-- theme: 1 -->
### Cross-protocol control: does anything learn acquisition order? (J18)

**Why.** In vol_14 to vol_40 the optimum was recorded first and the rest outward, shell by shell; in vol_01 to vol_13 the frames were recorded in raster order. In the first group anything that drifts with time (brightness, noise, contamination) also tells how close a frame is to the optimum. Holding out days does not remove this: a model can learn it on one shell-ordered day and use it on another. So here each learned part is trained only on volumes of the *other* protocol. The "other protocol only" column for shell-ordered volumes is the one that cannot use acquisition order: its models were trained on 13 raster-ordered volumes. It also has far less and different training data (13 volumes from two days, all with the small lattice), so a drop there can have two causes; no drop is the clean result.

**The jump: lands exactly / within 1 step.**

| Jump model | Test volumes | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|---|
| Whole-image jump | Raster-ordered volumes (vol_01 to vol_13) | 38.9% / 98.7% | 9.6% / 84.8% | 4.8% / 74.8% |
| Whole-image jump | Shell-ordered volumes (vol_14 to vol_40) | 27.2% / 83.6% | 15.2% / 79.1% | 1.8% / 48.3% |
| Difference-only jump | Raster-ordered volumes (vol_01 to vol_13) | 42.7% / 98.0% | 12.7% / 88.0% | 5.6% / 75.9% |
| Difference-only jump | Shell-ordered volumes (vol_14 to vol_40) | 28.8% / 84.2% | 20.8% / 81.6% | 1.9% / 51.3% |

**Image comparison: share of adjacent pairs near the optimum ranked correctly** (mean over volumes).

| Comparison | Test volumes | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|---|
| Sharpness (no training) | Raster-ordered volumes (vol_01 to vol_13) | 89.8% | 89.8% | 89.8% |
| Ranker that sees the anchor image | Raster-ordered volumes (vol_01 to vol_13) | 98.1% | 97.6% | 97.3% |
| Difference-only ranker | Raster-ordered volumes (vol_01 to vol_13) | 98.1% | 97.2% | 97.0% |
| Sharpness (no training) | Shell-ordered volumes (vol_14 to vol_40) | 79.9% | 79.9% | 79.9% |
| Ranker that sees the anchor image | Shell-ordered volumes (vol_14 to vol_40) | 93.3% | 93.1% | 84.5% |
| Difference-only ranker | Shell-ordered volumes (vol_14 to vol_40) | 93.0% | 92.7% | 86.0% |

**End to end: exact success / mean images.**

| Controller | Test volumes | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|---|
| A. Clean reference (whole-image jump, old pair check) | Raster-ordered volumes (vol_01 to vol_13) | 94.8% / 15.92 | 92.3% / 18.92 | 91.7% / 19.90 |
| A. Clean reference (whole-image jump, old pair check) | Shell-ordered volumes (vol_14 to vol_40) | 76.5% / 18.39 | 70.5% / 19.13 | 62.6% / 24.18 |
| B. Difference-only jump + sharpness only | Raster-ordered volumes (vol_01 to vol_13) | 98.6% / 16.13 | 94.1% / 18.64 | 92.0% / 20.06 |
| B. Difference-only jump + sharpness only | Shell-ordered volumes (vol_14 to vol_40) | 80.4% / 18.95 | 78.3% / 19.71 | 60.8% / 25.04 |
| C. Difference-only jump + sharper AND ranker (ranker sees the anchor image) | Raster-ordered volumes (vol_01 to vol_13) | 95.1% / 15.98 | 93.2% / 18.30 | 92.3% / 19.64 |
| C. Difference-only jump + sharper AND ranker (ranker sees the anchor image) | Shell-ordered volumes (vol_14 to vol_40) | 82.2% / 17.79 | 77.8% / 18.49 | 64.0% / 24.10 |
| D. Difference-only jump + sharper AND difference-only ranker | Raster-ordered volumes (vol_01 to vol_13) | 93.2% / 15.94 | 93.5% / 18.31 | 91.0% / 19.61 |
| D. Difference-only jump + sharper AND difference-only ranker | Shell-ordered volumes (vol_14 to vol_40) | 82.4% / 17.86 | 80.8% / 18.49 | 65.1% / 23.72 |
| E. Difference-only jump + difference-only ranker alone (above 0.5) | Raster-ordered volumes (vol_01 to vol_13) | 91.9% / 16.23 | 91.0% / 18.62 | 89.6% / 19.81 |
| E. Difference-only jump + difference-only ranker alone (above 0.5) | Shell-ordered volumes (vol_14 to vol_40) | 79.6% / 17.71 | 72.3% / 18.37 | 61.0% / 23.84 |
| F. Difference-only jump + ranker (anchor image) alone (above 0.5) | Raster-ordered volumes (vol_01 to vol_13) | 92.3% / 15.95 | 92.1% / 18.40 | 92.0% / 19.76 |
| F. Difference-only jump + ranker (anchor image) alone (above 0.5) | Shell-ordered volumes (vol_14 to vol_40) | 73.9% / 17.78 | 73.3% / 18.31 | 63.2% / 24.22 |

**All 40 volumes** (for the 5 folds and days held out; the cross-protocol column mixes the two directions):

| Controller | Trained: 5 folds | Trained: days held out | Trained: other protocol only |
|---|---|---|---|
| A. Clean reference (whole-image jump, old pair check) | 79.7% / 17.96 | 74.3% / 19.09 | 67.7% / 23.42 |
| B. Difference-only jump + sharpness only | 83.6% / 18.45 | 81.0% / 19.53 | 66.3% / 24.17 |
| C. Difference-only jump + sharper AND ranker (ranker sees the anchor image) | 84.4% / 17.47 | 80.6% / 18.46 | 69.0% / 23.31 |
| D. Difference-only jump + sharper AND difference-only ranker | 84.3% / 17.53 | 83.0% / 18.46 | 69.6% / 23.00 |
| E. Difference-only jump + difference-only ranker alone (above 0.5) | 81.8% / 17.45 | 75.6% / 18.41 | 66.0% / 23.13 |
| F. Difference-only jump + ranker (anchor image) alone (above 0.5) | 77.1% / 17.46 | 76.6% / 18.33 | 68.3% / 23.44 |

**Hard shell-ordered volumes, controller D, exact success:** vol_14: 19% (5 folds), 18% (day held out), 15% (raster-trained); vol_16: 29% (5 folds), 26% (day held out), 0% (raster-trained); vol_17: 0% (5 folds), 0% (day held out), 0% (raster-trained); vol_21: 60% (5 folds), 51% (day held out), 14% (raster-trained); vol_22: 82% (5 folds), 76% (day held out), 21% (raster-trained); vol_24: 89% (5 folds), 90% (day held out), 39% (raster-trained); vol_36: 100% (5 folds), 100% (day held out), 97% (raster-trained); vol_38: 33% (5 folds), 22% (day held out), 74% (raster-trained).

