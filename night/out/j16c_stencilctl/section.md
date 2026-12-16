<!-- theme: 4 -->
### Second stencil: acquisition-order controls (J16c)

**Why.** The second stencil gave the best feature-only result, and much of its gain was in vol_16, where the ranker's own gain turned out to depend on acquisition order. The stencil compares a centre frame with neighbours that are always in a different acquisition shell, so it cannot be trained order-blind. Three checks instead: where the gain is (raster-ordered volumes cannot benefit from order), what remains when everything is trained on the other protocol, and what the stencil adds on top of the order-blind ranker. All rankers here are difference-only; sharper AND ranker above 0.2; difference-only jump. Exact success / mean images.

| Finish | All 40 (5 folds) | Raster 13 (5 folds) | Shell 27 (5 folds) | All 40 (days held out) | Raster 13 (days held out) | Shell 27 (days held out) | All 40 (other protocol only) | Raster 13 (other protocol only) | Shell 27 (other protocol only) |
|---|---|---|---|---|---|---|---|---|---|
| Ring only (ranker) | 84.3% / 17.53 | 93.2% / 15.94 | 82.4% / 17.86 | 83.0% / 18.46 | 93.5% / 18.31 | 80.8% / 18.49 | 69.6% / 23.00 | 91.0% / 19.61 | 65.1% / 23.72 |
| Ring first, stencil second opinion (ranker) | 88.4% / 18.39 | 93.6% / 16.46 | 87.3% / 18.81 | 86.8% / 19.78 | 95.2% / 19.66 | 85.0% / 19.81 | 73.8% / 23.89 | 93.3% / 20.21 | 69.6% / 24.67 |
| Stencil at the landing, then ring (ranker) | 88.1% / 19.71 | 93.3% / 18.31 | 87.0% / 20.01 | 86.0% / 20.74 | 92.0% / 20.96 | 84.7% / 20.69 | 71.8% / 23.83 | 91.1% / 21.70 | 67.7% / 24.29 |
| Ring only (order-blind ranker) | 85.2% / 17.85 | 98.3% / 16.07 | 82.4% / 18.23 | 83.0% / 18.74 | 94.2% / 18.31 | 80.6% / 18.83 | - | - | - |
| Ring first, stencil second opinion (order-blind ranker) | 88.1% / 18.69 | 98.8% / 16.36 | 85.9% / 19.19 | 86.0% / 20.09 | 96.0% / 19.41 | 83.9% / 20.23 | - | - | - |
| Stencil at the landing, then ring (order-blind ranker) | 89.0% / 20.05 | 97.3% / 18.43 | 87.2% / 20.39 | 86.7% / 20.96 | 94.0% / 21.02 | 85.1% / 20.95 | - | - | - |

**Paired change from adding the stencil second opinion to the ring** (points, 95% interval over volumes / images):

| Ranker in the ring | Training split | All 40 | Raster-ordered 13 | Shell-ordered 27 |
|---|---|---|---|---|
| ranker | 5 folds | +4.2 (+1.6 to +8.1) / +0.87 | +0.4 (+0.0 to +1.1) / +0.52 | +5.0 (+1.9 to +9.1) / +0.94 |
| ranker | days held out | +3.8 (+0.8 to +7.6) / +1.32 | +1.7 (+0.2 to +3.8) / +1.36 | +4.2 (+0.4 to +8.3) / +1.32 |
| ranker | other protocol only | +4.2 (+1.7 to +7.0) / +0.89 | +2.3 (+0.4 to +4.6) / +0.60 | +4.6 (+1.7 to +8.1) / +0.95 |
| order-blind ranker | 5 folds | +2.9 (+1.4 to +4.7) / +0.84 | +0.5 (+0.0 to +1.3) / +0.29 | +3.4 (+1.7 to +5.4) / +0.96 |
| order-blind ranker | days held out | +3.0 (+1.6 to +4.6) / +1.34 | +1.8 (+0.2 to +4.3) / +1.10 | +3.3 (+1.7 to +5.0) / +1.40 |

**Per volume, exact success: ring → ring + stencil.** vol_14: 19% → 19% (5 folds), 18% → 18% (order-blind ranker, day held out), 15% → 15% (other protocol only); vol_16: 29% → 83% (5 folds), 0% → 0% (order-blind ranker, day held out), 0% → 0% (other protocol only); vol_17: 0% → 0% (5 folds), 0% → 0% (order-blind ranker, day held out), 0% → 0% (other protocol only); vol_21: 60% → 70% (5 folds), 42% → 54% (order-blind ranker, day held out), 14% → 26% (other protocol only); vol_22: 82% → 100% (5 folds), 73% → 83% (order-blind ranker, day held out), 21% → 21% (other protocol only); vol_24: 89% → 100% (5 folds), 78% → 87% (order-blind ranker, day held out), 39% → 39% (other protocol only); vol_27: 86% → 100% (5 folds), 88% → 100% (order-blind ranker, day held out), 59% → 60% (other protocol only); vol_30: 88% → 100% (5 folds), 79% → 84% (order-blind ranker, day held out), 25% → 25% (other protocol only); vol_36: 100% → 100% (5 folds), 100% → 100% (order-blind ranker, day held out), 97% → 100% (other protocol only); vol_38: 33% → 36% (5 folds), 96% → 100% (order-blind ranker, day held out), 74% → 99% (other protocol only); vol_10: 17% → 17% (5 folds), 48% → 48% (order-blind ranker, day held out), 14% → 14% (other protocol only).

If the stencil's gain survives in the cross-protocol column for the shell-ordered volumes, it does not come from acquisition order. If it appears only where shell-ordered volumes were in training, treat it as unproven.

