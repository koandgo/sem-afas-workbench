<!-- theme: 6 -->
### The pixel network as the finish criterion, end to end (J13)

The pixel network from the GPU job replaces the comparison in the six-neighbour finish. "Alone" means a neighbour is accepted when the network says it is closer to the optimum, whether or not it is sharper. The jump is the difference-only jump. Each row is computed on the volumes that have every table the rule needs (the count is in the row); the change column compares with the reference on the same volumes. "ORDER-BLIND" models were trained, in the shell-ordered volumes, only on frame pairs inside one acquisition shell, so they cannot have learned that earlier frames are closer.

**5 folds:**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 40 | 84.4% | 87.3% | 47.0% | 97.2% | 17.47 | 84.0% | reference |
| Sharpness only | 40 | 83.6% | 87.4% | 49.0% | 95.4% | 18.45 | 83.2% | -0.8 (-5.0 to +4.2) / +0.98 |
| Feature ranker alone above 0.5 | 40 | 77.1% | 80.2% | 38.8% | 90.1% | 17.46 | 76.4% | -7.3 (-17.6 to +1.2) / -0.02 |
| Pixel network alone above 0.3 | 40 | 79.9% | 81.9% | 48.1% | 90.7% | 17.64 | 77.8% | -4.6 (-17.6 to +8.1) / +0.17 |
| Pixel network alone above 0.5 | 40 | 82.3% | 84.2% | 47.1% | 94.3% | 17.49 | 80.8% | -2.1 (-13.7 to +8.8) / +0.01 |
| Pixel network alone above 0.7 | 40 | 81.2% | 83.1% | 44.2% | 93.8% | 17.37 | 79.5% | -3.3 (-14.8 to +7.5) / -0.10 |
| Sharper AND pixel network above 0.5 | 40 | 85.0% | 87.0% | 53.8% | 95.5% | 17.03 | 83.9% | +0.5 (-4.1 to +4.8) / -0.44 |
| Pixel network AND feature ranker both above 0.5 | 40 | 81.1% | 83.3% | 43.4% | 93.9% | 17.28 | 80.0% | -3.4 (-12.6 to +4.7) / -0.20 |
| Mean of pixel network and feature ranker above 0.5 | 40 | 83.0% | 85.2% | 49.8% | 94.3% | 17.46 | 81.8% | -1.4 (-11.6 to +8.5) / -0.01 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 40 | 81.4% | 83.6% | 44.8% | 93.9% | 16.63 | 80.1% | -3.0 (-14.6 to +7.6) / -0.85 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 40 | 82.7% | 84.8% | 49.9% | 93.8% | 16.65 | 81.5% | -1.8 (-11.9 to +8.2) / -0.82 |
| ORDER-BLIND feature ranker alone above 0.5 | 40 | 79.8% | 82.5% | 50.2% | 89.9% | 17.49 | 79.1% | -4.6 (-14.3 to +2.6) / +0.02 |
| Sharper AND ORDER-BLIND feature ranker above 0.2 | 40 | 83.2% | 86.4% | 43.6% | 96.6% | 17.89 | 82.7% | -1.3 (-3.7 to +0.8) / +0.42 |
| ORDER-BLIND pixel network alone above 0.5 | 8 | 58.0% | 62.5% | 0.0% | 69.8% | 16.75 | 58.0% | -28.8 (-58.4 to -4.6) / -0.18 |
| Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5 | 8 | 66.0% | 75.0% | 0.0% | 79.5% | 16.81 | 66.0% | -20.8 (-49.0 to +0.9) / -0.12 |

**Whole acquisition days held out (jump, ranker and pixel network):**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 40 | 80.6% | 83.6% | 40.4% | 94.2% | 18.46 | 80.1% | reference |
| Sharpness only | 40 | 81.0% | 84.3% | 46.6% | 92.8% | 19.53 | 80.5% | +0.5 (-4.6 to +6.7) / +1.07 |
| Feature ranker alone above 0.5 | 40 | 76.6% | 79.8% | 38.3% | 89.6% | 18.33 | 75.8% | -4.0 (-13.1 to +3.7) / -0.13 |
| Pixel network alone above 0.3 | 27 | 67.1% | 65.7% | 41.6% | 78.4% | 18.79 | 63.9% | -10.8 (-26.3 to +4.1) / +0.30 |
| Pixel network alone above 0.5 | 27 | 67.1% | 65.7% | 41.6% | 78.5% | 18.52 | 64.1% | -10.7 (-27.1 to +4.1) / +0.02 |
| Pixel network alone above 0.7 | 27 | 70.5% | 69.3% | 47.5% | 80.8% | 18.18 | 67.6% | -7.3 (-22.1 to +7.0) / -0.31 |
| Sharper AND pixel network above 0.5 | 27 | 78.4% | 78.6% | 49.3% | 91.4% | 17.74 | 76.7% | +0.6 (-4.4 to +6.0) / -0.76 |
| Pixel network AND feature ranker both above 0.5 | 27 | 73.6% | 73.4% | 42.4% | 87.4% | 18.01 | 71.8% | -4.3 (-14.6 to +4.8) / -0.49 |
| Mean of pixel network and feature ranker above 0.5 | 27 | 75.5% | 75.3% | 43.1% | 89.9% | 18.27 | 73.5% | -2.3 (-14.2 to +7.6) / -0.23 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 27 | 65.0% | 64.1% | 36.9% | 77.4% | 17.73 | 62.7% | -12.9 (-27.9 to +0.1) / -0.76 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 27 | 74.1% | 74.2% | 40.5% | 89.0% | 17.55 | 72.5% | -3.8 (-15.3 to +5.3) / -0.94 |
| ORDER-BLIND feature ranker alone above 0.5 | 40 | 80.7% | 83.3% | 47.9% | 91.9% | 18.39 | 79.9% | +0.2 (-5.9 to +5.5) / -0.07 |
| Sharper AND ORDER-BLIND feature ranker above 0.2 | 40 | 81.1% | 84.2% | 39.9% | 95.1% | 18.61 | 80.6% | +0.5 (-2.0 to +3.6) / +0.16 |
| ORDER-BLIND pixel network alone above 0.5 | 4 | 61.3% | 57.1% | 42.9% | 100.0% | 23.15 | 52.3% | +23.2 (+0.2 to +62.4) / -1.76 |
| Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5 | 4 | 61.8% | 58.3% | 43.6% | 100.0% | 23.00 | 54.3% | +23.6 (+0.2 to +65.9) / -1.90 |

**Days held out, only the volumes that have an order-blind pixel network:**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 4 | 38.2% | 29.5% | 8.8% | 99.7% | 24.91 | 36.0% | reference |
| Sharpness only | 4 | 37.1% | 28.7% | 8.3% | 97.4% | 27.27 | 35.2% | -1.1 (-1.9 to +0.0) / +2.36 |
| Feature ranker alone above 0.5 | 4 | 47.2% | 40.4% | 22.0% | 100.0% | 22.67 | 43.0% | +9.0 (+0.2 to +24.6) / -2.24 |
| Pixel network alone above 0.3 | 4 | 64.6% | 54.1% | 47.7% | 100.0% | 23.43 | 49.1% | +26.4 (+0.2 to +52.7) / -1.48 |
| Pixel network alone above 0.5 | 4 | 63.9% | 52.9% | 46.7% | 100.0% | 22.84 | 49.5% | +25.8 (+0.2 to +52.9) / -2.07 |
| Pixel network alone above 0.7 | 4 | 64.3% | 53.4% | 47.3% | 100.0% | 22.58 | 50.1% | +26.1 (+0.2 to +53.2) / -2.33 |
| Sharper AND pixel network above 0.5 | 4 | 53.4% | 44.4% | 31.3% | 99.8% | 21.60 | 45.1% | +15.2 (+0.0 to +30.4) / -3.31 |
| Pixel network AND feature ranker both above 0.5 | 4 | 55.7% | 47.4% | 34.6% | 100.0% | 22.08 | 47.0% | +17.5 (+0.2 to +34.9) / -2.83 |
| Mean of pixel network and feature ranker above 0.5 | 4 | 55.9% | 46.5% | 34.9% | 100.0% | 22.66 | 46.6% | +17.8 (+0.2 to +35.3) / -2.25 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 4 | 56.7% | 47.4% | 36.0% | 100.0% | 22.01 | 46.0% | +18.5 (+0.2 to +36.8) / -2.90 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 4 | 51.9% | 43.4% | 28.9% | 100.0% | 22.04 | 44.2% | +13.7 (+0.2 to +27.2) / -2.87 |
| ORDER-BLIND feature ranker alone above 0.5 | 4 | 49.7% | 43.3% | 25.7% | 99.9% | 23.29 | 45.5% | +11.5 (+0.1 to +31.0) / -1.61 |
| Sharper AND ORDER-BLIND feature ranker above 0.2 | 4 | 38.1% | 29.5% | 8.8% | 99.5% | 25.54 | 36.0% | -0.0 (-0.1 to +0.0) / +0.63 |
| ORDER-BLIND pixel network alone above 0.5 | 4 | 61.3% | 57.1% | 42.9% | 100.0% | 23.15 | 52.3% | +23.2 (+0.2 to +62.4) / -1.76 |
| Mean of ORDER-BLIND pixel network and ORDER-BLIND feature ranker above 0.5 | 4 | 61.8% | 58.3% | 43.6% | 100.0% | 23.00 | 54.3% | +23.6 (+0.2 to +65.9) / -1.90 |

**CROSS-PROTOCOL CONTROL: everything trained only on the 13 raster-ordered volumes, tested on the shell-ordered volumes (nothing here can have learned that earlier frames are closer):**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 27 | 64.0% | 64.7% | 29.9% | 79.2% | 24.10 | 59.8% | reference |
| Sharpness only | 27 | 60.8% | 62.1% | 30.2% | 74.4% | 25.04 | 57.0% | -3.3 (-7.0 to -0.1) / +0.95 |
| Feature ranker alone above 0.5 | 27 | 63.2% | 63.2% | 30.4% | 77.8% | 24.22 | 57.0% | -0.8 (-12.0 to +7.9) / +0.12 |
| Pixel network alone above 0.3 | 27 | 78.4% | 79.1% | 53.3% | 89.5% | 23.59 | 69.3% | +14.3 (+3.6 to +23.9) / -0.51 |
| Pixel network alone above 0.5 | 27 | 77.9% | 78.8% | 53.2% | 88.9% | 23.33 | 69.8% | +13.9 (+3.0 to +23.6) / -0.77 |
| Pixel network alone above 0.7 | 27 | 79.3% | 80.3% | 60.0% | 87.9% | 22.97 | 72.0% | +15.3 (+8.1 to +23.2) / -1.12 |
| Sharper AND pixel network above 0.5 | 27 | 70.8% | 71.7% | 40.6% | 84.3% | 22.08 | 66.6% | +6.8 (+2.8 to +11.0) / -2.02 |
| Pixel network AND feature ranker both above 0.5 | 27 | 68.2% | 68.5% | 42.4% | 79.7% | 22.08 | 63.4% | +4.2 (-6.3 to +12.4) / -2.02 |
| Mean of pixel network and feature ranker above 0.5 | 27 | 81.4% | 82.5% | 54.4% | 93.4% | 23.25 | 74.0% | +17.4 (+10.6 to +24.6) / -0.85 |
| Pixel network alone above 0.5, one-sided ring 0.05 | 27 | 69.5% | 70.0% | 41.4% | 81.9% | 21.72 | 63.8% | +5.4 (-4.3 to +14.2) / -2.37 |
| Mean of pixel network and feature ranker above 0.5, one-sided ring 0.05 | 27 | 73.1% | 73.8% | 44.5% | 85.8% | 21.72 | 68.0% | +9.0 (+3.5 to +15.0) / -2.38 |

**Cross-protocol, the reverse: trained on the 27 shell-ordered volumes, tested on the raster-ordered volumes:**

| Finish rule | Volumes | Exact success | Mean over volumes | Weak 8 | Other 32 | Mean images | Exact at 25 images | Change vs reference on the same volumes: points (95% interval) / images |
|---|---|---|---|---|---|---|---|---|
| Reference: sharper AND feature ranker above 0.2 (candidate C) | 13 | 92.3% | 92.3% | - | 92.3% | 19.64 | 92.0% | reference |
| Sharpness only | 13 | 92.0% | 92.0% | - | 92.0% | 20.06 | 90.4% | -0.3 (-9.0 to +12.2) / +0.43 |
| Feature ranker alone above 0.5 | 13 | 92.0% | 92.0% | - | 92.0% | 19.76 | 91.7% | -0.2 (-6.5 to +4.7) / +0.12 |

**Per-volume exact success** for the hard volumes (a dash means that model has not been trained for that volume):

| Volume | Day | ranker ring, 5 folds | sharpness only | pixel alone, 5 folds | pixel alone, day held out | pixel alone, trained on the other protocol | order-blind pixel alone, day held out | order-blind feature ranker alone, day held out |
|---|---|---|---|---|---|---|---|---|
| vol_10 | 04-03 | 43% | 100% | 0% | - | - | - | 0% |
| vol_14 | 08-24 | 19% | 18% | 57% | 81% | 28% | 43% | 30% |
| vol_15 | 08-24 | 100% | 94% | 100% | 100% | 100% | 100% | 100% |
| vol_16 | 08-27 | 29% | 0% | 35% | 31% | 13% | 0% | 43% |
| vol_17 | 08-27 | 0% | 0% | 97% | 0% | 57% | 85% | 0% |
| vol_21 | 10-08 | 62% | 47% | 80% | 76% | 64% | - | 52% |
| vol_22 | 10-08 | 82% | 81% | 100% | 69% | 80% | - | 98% |
| vol_24 | 10-08 | 89% | 77% | 0% | 43% | 93% | - | 74% |
| vol_30 | 10-29 | 88% | 77% | 100% | 100% | 61% | - | 100% |
| vol_36 | 10-31 | 83% | 100% | 0% | 0% | 22% | - | 100% |
| vol_38 | 10-31 | 33% | 95% | 0% | 0% | 90% | - | 0% |
| vol_39 | 10-31 | 95% | 81% | 100% | 0% | 45% | - | 86% |

Read the cross-protocol and order-blind columns before trusting the others: in vol_14 to vol_40 a network trained on shell-ordered volumes could gain from recording order (see the quirks section). Not tested: the pixel network on the real simulator, with diagonal checks, or inside the second stencil.

