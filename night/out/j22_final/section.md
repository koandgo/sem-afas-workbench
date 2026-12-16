<!-- theme: 5 -->
### Final frontier of the quirk-controlled parts (J22)

Every part here passed tonight's controls: the jump sees only differences between images; the ranker is difference-only and trained order-blind (in shell-ordered volumes only on frame pairs inside one acquisition shell); the stencil's gain was confirmed with cross-protocol training. No brightness-level features, no context, no edge inference. The jump itself has no order-blind version (see the quirks section). For comparison: the existing `v2_stencil` scores 82.6% at 17.3 images (5 folds) with brightness and context features; the best baseline in the benchmark summary is 78.9%.

**Six probes (current cross), 8 images to landing. Exact success / mean images, 50-image budget:**

| Finish | All 40 (5 folds) | Raster-ordered 13 (5 folds) | Shell-ordered 27 (5 folds) | All 40 (days held out) | Raster-ordered 13 (days held out) | Shell-ordered 27 (days held out) | Weak 8 (5 folds) | Other 32 (5 folds) |
|---|---|---|---|---|---|---|---|---|
| Sharpness only | 83.6% / 18.45 | 98.6% / 16.13 | 80.4% / 18.95 | 81.0% / 19.53 | 94.1% / 18.64 | 78.3% / 19.71 | 49.0% | 95.4% |
| Sharper AND order-blind ranker | 85.2% / 17.85 | 98.3% / 16.07 | 82.4% / 18.23 | 83.0% / 18.74 | 94.2% / 18.31 | 80.6% / 18.83 | 50.2% | 97.1% |
| Sharper AND order-blind ranker, one-sided ring | 84.4% / 16.93 | 95.3% / 15.28 | 82.1% / 17.29 | 82.3% / 17.99 | 92.5% / 17.77 | 80.1% / 18.04 | 50.3% | 96.0% |
| Sharper AND order-blind ranker + stencil second opinion | 88.1% / 18.69 | 98.8% / 16.36 | 85.9% / 19.19 | 86.0% / 20.09 | 96.0% / 19.41 | 83.9% / 20.23 | 55.9% | 99.1% |
| Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.8% / 18.69 | 95.8% / 16.35 | 86.0% / 19.19 | 86.1% / 20.00 | 95.4% / 19.38 | 84.1% / 20.13 | 56.0% | 98.6% |
| Sharpness only + stencil second opinion | 86.5% / 19.50 | 99.2% / 16.76 | 83.7% / 20.09 | 83.2% / 21.44 | 99.1% / 20.81 | 79.8% / 21.58 | 52.9% | 97.9% |

**Five probes (one focus probe dropped), 7 images to landing. Exact success / mean images, 50-image budget:**

| Finish | All 40 (5 folds) | Raster-ordered 13 (5 folds) | Shell-ordered 27 (5 folds) | All 40 (days held out) | Raster-ordered 13 (days held out) | Shell-ordered 27 (days held out) | Weak 8 (5 folds) | Other 32 (5 folds) |
|---|---|---|---|---|---|---|---|---|
| Sharpness only | 82.4% / 17.80 | 97.4% / 15.59 | 79.2% / 18.28 | 78.4% / 19.01 | 92.4% / 17.91 | 75.4% / 19.25 | 46.9% | 94.5% |
| Sharper AND order-blind ranker | 84.2% / 17.12 | 98.1% / 15.43 | 81.2% / 17.48 | 80.8% / 18.11 | 93.3% / 17.47 | 78.1% / 18.24 | 47.9% | 96.5% |
| Sharper AND order-blind ranker, one-sided ring | 83.4% / 16.21 | 95.2% / 14.67 | 80.9% / 16.54 | 79.9% / 17.38 | 91.6% / 16.95 | 77.4% / 17.48 | 48.3% | 95.3% |
| Sharper AND order-blind ranker + stencil second opinion | 87.9% / 18.03 | 98.7% / 15.73 | 85.6% / 18.53 | 85.2% / 19.71 | 95.6% / 18.60 | 83.0% / 19.94 | 55.3% | 99.0% |
| Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.6% / 18.01 | 95.8% / 15.69 | 85.8% / 18.51 | 85.2% / 19.62 | 95.0% / 18.57 | 83.1% / 19.84 | 55.7% | 98.4% |
| Sharpness only + stencil second opinion | 86.1% / 18.93 | 98.8% / 16.28 | 83.4% / 19.50 | 82.3% / 21.11 | 98.9% / 20.17 | 78.8% / 21.31 | 52.5% | 97.5% |

**Exact success by image budget** (all 40 volumes):

| Probes | Finish | 50 images (5 folds) | 25 images (5 folds) | 20 images (5 folds) | 15 images (5 folds) | 50 images (days held out) | 25 images (days held out) |
|---|---|---|---|---|---|---|---|
| Six probes (current cross) | Sharpness only | 83.6% | 83.2% | 81.5% | 75.5% | 81.0% | 80.5% |
| Six probes (current cross) | Sharper AND order-blind ranker | 85.2% | 84.8% | 83.1% | 77.0% | 83.0% | 82.7% |
| Six probes (current cross) | Sharper AND order-blind ranker, one-sided ring | 84.4% | 84.1% | 82.4% | 76.9% | 82.3% | 82.0% |
| Six probes (current cross) | Sharper AND order-blind ranker + stencil second opinion | 88.1% | 87.4% | 84.3% | 76.5% | 86.0% | 83.2% |
| Six probes (current cross) | Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.8% | 87.4% | 84.0% | 76.3% | 86.1% | 83.2% |
| Six probes (current cross) | Sharpness only + stencil second opinion | 86.5% | 85.5% | 81.1% | 74.9% | 83.2% | 79.0% |
| Five probes (one focus probe dropped) | Sharpness only | 82.4% | 82.1% | 80.4% | 74.5% | 78.4% | 77.7% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker | 84.2% | 83.8% | 82.3% | 76.6% | 80.8% | 80.3% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker, one-sided ring | 83.4% | 83.1% | 81.7% | 76.4% | 79.9% | 79.5% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker + stencil second opinion | 87.9% | 87.2% | 84.3% | 68.4% | 85.2% | 82.0% |
| Five probes (one focus probe dropped) | Sharper AND order-blind ranker, one-sided ring + stencil second opinion | 87.6% | 87.2% | 84.3% | 68.2% | 85.2% | 82.1% |
| Five probes (one focus probe dropped) | Sharpness only + stencil second opinion | 86.1% | 85.0% | 80.9% | 65.7% | 82.3% | 77.8% |

**Paired differences, 50-image budget, 5 folds / days held out** (points with 95% interval over volumes, then images):

| Comparison | 5 folds | Days held out |
|---|---|---|
| Order-blind ranker vs sharpness only (six probes) | +1.6 (+0.4 to +2.7) / -0.60 | +2.0 (-0.3 to +3.9) / -0.78 |
| One-sided ring vs full ring (six probes, ranker) | -0.8 (-2.3 to +0.1) / -0.92 | -0.7 (-1.9 to +0.1) / -0.75 |
| Stencil second opinion vs none (six probes, ranker) | +2.9 (+1.4 to +4.7) / +0.84 | +3.0 (+1.6 to +4.6) / +1.34 |
| Stencil second opinion vs none (six probes, ranker, one-sided ring) | +3.3 (+1.8 to +5.1) / +1.76 | +3.8 (+2.2 to +5.5) / +2.01 |
| Five probes vs six (ranker) | -1.0 (-1.7 to -0.5) / -0.73 | -2.2 (-3.5 to -1.2) / -0.63 |
| Five probes vs six (ranker + stencil) | -0.2 (-0.7 to +0.1) / -0.66 | -0.8 (-1.6 to -0.2) / -0.38 |
| Five probes vs six (ranker, one-sided ring + stencil) | -0.2 (-0.7 to +0.2) / -0.68 | -0.9 (-1.7 to -0.2) / -0.38 |

**Ten lowest volumes for "ranker + stencil second opinion" (5 folds / day held out):** vol_16 0% / 0%; vol_17 0% / 0%; vol_14 19% / 18%; vol_21 67% / 54%; vol_10 84% / 48%; vol_30 89% / 84%; vol_24 92% / 87%; vol_34 98% / 97%; vol_22 99% / 83%; vol_15 99% / 99%.

The finishers and thresholds were chosen from earlier sweeps on these same episodes, so the 5-fold columns are somewhat optimistic. Not checked on the real simulator (the models exist only as tables).

