<!-- theme: 6 -->
### Pixel network combined with the stencil second opinion (J25)

Does the pixel network still help once the stencil second opinion is in the finish? Jump: difference-only. "Stencil" = the second opinion after the ring, as in the final frontier (J22). The change columns compare with the reference rule in the same column on identical episodes.

**5 folds, all 40 volumes; feature ranker is the order-blind difference-only one, pixel network is the ordinary 5-fold one (NOT order-controlled):**

| Comparison rule in the ring | No stencil: exact success / images | Change vs reference: points (95% interval) / images | With stencil: exact success / images | Change vs reference (with stencil) | Weak 8 (with stencil) | Other volumes (with stencil) |
|---|---|---|---|---|---|---|
| Sharper AND feature ranker above 0.2 (reference) | 85.2% / 17.85 | reference | 88.1% / 18.69 | reference | 55.9% | 99.1% |
| Sharper AND pixel network above 0.5 | 85.0% / 17.03 | -0.3 (-6.4 to +5.4) / -0.82 | 89.0% / 18.17 | +0.8 (-7.1 to +9.6) / -0.52 | 65.2% | 97.1% |
| Sharper AND mean of pixel network and feature ranker above 0.5 | 84.8% / 17.09 | -0.4 (-5.7 to +3.9) / -0.76 | 88.9% / 18.11 | +0.7 (-6.0 to +8.5) / -0.58 | 64.7% | 97.1% |
| Sharper AND mean of pixel network and feature ranker above 0.2 | 84.9% / 17.55 | -0.4 (-3.4 to +2.3) / -0.30 | 88.8% / 18.52 | +0.7 (-3.4 to +5.9) / -0.17 | 63.7% | 97.4% |
| Mean of pixel network and feature ranker above 0.5, alone | 81.6% / 17.55 | -3.6 (-14.9 to +5.9) / -0.30 | 82.7% / 18.16 | -5.4 (-17.8 to +6.0) / -0.53 | 48.6% | 94.3% |
| Pixel network above 0.5, alone | 82.3% / 17.49 | -2.9 (-16.1 to +9.7) / -0.36 | 82.4% / 18.32 | -5.7 (-19.1 to +7.2) / -0.37 | 47.5% | 94.3% |

**Cross-protocol control: jump, feature ranker, pixel network and stencil all trained only on the 13 raster-ordered volumes; tested on the 27 shell-ordered volumes:**

| Comparison rule in the ring | No stencil: exact success / images | Change vs reference: points (95% interval) / images | With stencil: exact success / images | Change vs reference (with stencil) | Weak 8 (with stencil) | Other volumes (with stencil) |
|---|---|---|---|---|---|---|
| Sharper AND feature ranker above 0.2 (reference) | 65.1% / 23.72 | reference | 69.6% / 24.67 | reference | 35.5% | 84.8% |
| Sharper AND pixel network above 0.5 | 70.8% / 22.08 | +5.7 (+2.2 to +9.3) / -1.64 | 76.9% / 24.06 | +7.2 (+3.6 to +11.3) / -0.61 | 42.7% | 92.1% |
| Sharper AND mean of pixel network and feature ranker above 0.5 | 71.0% / 22.18 | +6.0 (+2.6 to +9.3) / -1.54 | 77.0% / 23.97 | +7.3 (+3.5 to +11.6) / -0.70 | 41.7% | 92.6% |
| Sharper AND mean of pixel network and feature ranker above 0.2 | 65.2% / 23.47 | +0.1 (-0.9 to +1.1) / -0.26 | 70.6% / 24.64 | +1.0 (-0.0 to +2.2) / -0.03 | 36.3% | 85.9% |
| Mean of pixel network and feature ranker above 0.5, alone | 82.5% / 23.24 | +17.5 (+9.7 to +25.6) / -0.48 | 84.7% / 23.66 | +15.0 (+7.5 to +23.2) / -1.02 | 54.6% | 98.0% |
| Pixel network above 0.5, alone | 77.9% / 23.33 | +12.9 (+2.5 to +22.1) / -0.40 | 79.8% / 23.88 | +10.2 (-1.9 to +20.3) / -0.79 | 50.9% | 92.7% |

**Hard volumes, with stencil:**

| Volume | Reference, 5 folds | Sharper AND mean 0.5, 5 folds | Reference, cross-protocol | Sharper AND mean 0.5, cross-protocol |
|---|---|---|---|---|
| vol_10 | 84% | 22% | - | - |
| vol_14 | 19% | 32% | 15% | 16% |
| vol_16 | 0% | 97% | 0% | 0% |
| vol_17 | 0% | 0% | 0% | 9% |
| vol_21 | 67% | 73% | 26% | 48% |
| vol_24 | 92% | 100% | 39% | 60% |
| vol_36 | 100% | 100% | 100% | 100% |
| vol_38 | 100% | 43% | 99% | 100% |

The 5-fold pixel network is not order-controlled, so only the cross-protocol block is free of the acquisition-order quirk. The cross-protocol models train on 13 volumes, so their absolute level is low; the comparison within the block is what matters. Replay only.

