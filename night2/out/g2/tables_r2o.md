| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | choosing days (exact / images) | vs reference: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature ranker > 0.2 (reference) | 71.0% | 19.81 / 24 | 77.3% | 85.0% | 4.7% | 23.0% | 56.2% | 70.0% | 70.9% | 75.2% / 19.31 | reference | |
| sharper AND mean(pixel, feature) > 0.2 | 71.4% | 19.54 / 24 | 78.0% | 85.4% | 4.7% | 23.2% | 56.6% | 70.5% | 71.4% | 75.7% / 19.28 | +0.47 (+0.07 to +0.92) | -0.27 (-0.78 to +0.10) |
| sharper AND pixel ranker > 0.2 | 75.3% | 18.66 / 22 | 84.1% | 98.0% | 4.8% | 24.2% | 59.2% | 74.3% | 75.3% | 80.1% / 18.68 | +4.30 (+2.17 to +6.64) | -1.15 (-2.07 to -0.39) |

Pairs within 2 steps of the optimum (single-knob neighbour, both recorded), % right; at the optimum: volumes whose optimum is rated worse than a neighbour, refused moves onto the optimum (of 6 per volume):

| rating | all pairs | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |
|---|---|---|---|---|---|---|
| pix | 89.9% | 86.2% | 96.4% | 93.6% | 1 of 27 | 1 of 162 |
| feat | 82.0% | 84.5% | 77.5% | 88.4% | 5 of 27 | 4 of 162 |
| mean | 90.2% | 87.3% | 95.5% | 93.7% | 2 of 27 | 1 of 162 |
| sharp | 70.7% | 70.4% | 71.2% | 86.9% | - | - |

Per volume, exact success (feature / mean / pixel), volumes that change by 2 points or more:

15: 95 / 95 / 99; 17: 0 / 0 / 10; 20: 97 / 97 / 99; 21: 27 / 31 / 46; 22: 32 / 34 / 35; 23: 59 / 59 / 71; 24: 53 / 53 / 64; 30: 28 / 32 / 38; 31: 74 / 76 / 81; 34: 85 / 86 / 98; 35: 94 / 96 / 96; 38: 87 / 88 / 93; 39: 21 / 20 / 41

mean: largest loss vol_25 -1.8 points; volumes losing > 10 points: 0

pix: largest loss vol_26 -1.5 points; volumes losing > 10 points: 0

Pixel value missing (synthetic margin frame) in 145 of 71776 rating lookups (pixel rule); the feature ranker's value was used there.
