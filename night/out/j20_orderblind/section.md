<!-- theme: 1 -->
### Order-blind ranker: trained without the acquisition-order shortcut (J20)

**Why.** The acquisition-order control (J19) could not rule out that rankers trained on shell-ordered volumes use recording order for pairs in different shells. This job removes the possibility at training time: in the shell-ordered training volumes only pairs inside one acquisition shell are used, where order carries no distance information. If an order-blind ranker still ranks cross-shell pairs well in held-out shell-ordered volumes, the ranker's skill there is real. If it drops to the level of sharpness, the earlier cross-shell accuracy came from recording order (or from drift that goes with it).

**Pair accuracy near the optimum** (adjacent pairs, first frame within 2 steps):

| Test volumes | Comparison | Training split | Same shell: correct when the closer frame was recorded earlier | Same shell: correct when recorded later | Different shells: correct |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to vol_13) | Sharpness, no training | - | 77.5% | 76.0% | 93.9% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image) | 5 folds | 94.8% | 94.9% | 99.2% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image) | days held out | 92.2% | 92.7% | 98.2% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image), order-blind training | 5 folds | 94.8% | 95.5% | 99.1% |
| Raster-ordered (vol_01 to vol_13) | Ranker (sees the anchor image), order-blind training | days held out | 93.8% | 93.0% | 97.5% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker | 5 folds | 94.2% | 94.7% | 98.7% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker | days held out | 91.7% | 91.6% | 97.2% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker, order-blind training | 5 folds | 94.7% | 95.1% | 99.0% |
| Raster-ordered (vol_01 to vol_13) | Difference-only ranker, order-blind training | days held out | 93.0% | 92.9% | 97.6% |
| Shell-ordered (vol_14 to vol_40) | Sharpness, no training | - | 68.0% | 72.6% | 71.2% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image) | 5 folds | 90.6% | 90.3% | 97.7% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image) | days held out | 89.4% | 89.8% | 97.0% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image), order-blind training | 5 folds | 90.3% | 90.9% | 90.1% |
| Shell-ordered (vol_14 to vol_40) | Ranker (sees the anchor image), order-blind training | days held out | 88.7% | 89.0% | 89.7% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker | 5 folds | 90.1% | 90.5% | 96.8% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker | days held out | 89.4% | 90.2% | 95.5% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker, order-blind training | 5 folds | 90.0% | 90.5% | 86.5% |
| Shell-ordered (vol_14 to vol_40) | Difference-only ranker, order-blind training | days held out | 88.6% | 89.8% | 87.1% |

**End to end** (difference-only jump, six-neighbour ring; exact success / mean images). The jump model is unchanged here and has no order-blind version.

| Finish rule | All 40 (5 folds) | Raster-ordered 13 (5 folds) | Shell-ordered 27 (5 folds) | All 40 (days held out) | Raster-ordered 13 (days held out) | Shell-ordered 27 (days held out) |
|---|---|---|---|---|---|---|
| Sharpness only | 83.6% / 18.45 | 98.6% / 16.13 | 80.4% / 18.95 | 81.0% / 19.53 | 94.1% / 18.64 | 78.3% / 19.71 |
| Sharper AND ranker (sees the anchor image) above 0.2 | 84.4% / 17.47 | 95.1% / 15.98 | 82.2% / 17.79 | 80.6% / 18.46 | 93.2% / 18.30 | 77.8% / 18.49 |
| Sharper AND ranker (sees the anchor image), order-blind training above 0.2 | 83.2% / 17.89 | 96.3% / 16.03 | 80.4% / 18.29 | 81.1% / 18.61 | 93.8% / 18.32 | 78.4% / 18.68 |
| Sharper AND difference-only ranker above 0.2 | 84.3% / 17.53 | 93.2% / 15.94 | 82.4% / 17.86 | 83.0% / 18.46 | 93.5% / 18.31 | 80.8% / 18.49 |
| Sharper AND difference-only ranker, order-blind training above 0.2 | 85.2% / 17.85 | 98.3% / 16.07 | 82.4% / 18.23 | 83.0% / 18.74 | 94.2% / 18.31 | 80.6% / 18.83 |
| Ranker (sees the anchor image), order-blind training alone above 0.5 | 79.8% / 17.49 | 92.3% / 16.17 | 77.2% / 17.78 | 80.7% / 18.39 | 92.2% / 18.41 | 78.3% / 18.38 |
| Difference-only ranker, order-blind training alone above 0.5 | 82.1% / 17.69 | 91.8% / 16.30 | 80.0% / 17.99 | 78.7% / 18.75 | 92.2% / 18.40 | 75.8% / 18.82 |

**Hard shell-ordered volumes, exact success (5 folds):** vol_14: ranker 19%, order-blind ranker 20%, sharpness only 18%; vol_16: ranker 29%, order-blind ranker 0%, sharpness only 0%; vol_17: ranker 0%, order-blind ranker 0%, sharpness only 0%; vol_21: ranker 62%, order-blind ranker 53%, sharpness only 47%; vol_22: ranker 82%, order-blind ranker 86%, sharpness only 81%; vol_24: ranker 89%, order-blind ranker 77%, sharpness only 77%; vol_36: ranker 83%, order-blind ranker 100%, sharpness only 100%; vol_38: ranker 33%, order-blind ranker 33%, sharpness only 95%.

