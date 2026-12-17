| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | choosing days (exact / images) | vs reference: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature ranker > 0.2 (reference) | 71.0% | 19.81 / 24 | 77.3% | 85.0% | 4.7% | 23.0% | 56.2% | 70.0% | 70.9% | 75.2% / 19.31 | reference | |
| sharper AND mean(pixel, feature) > 0.2 | 71.6% | 19.47 / 24 | 78.1% | 85.6% | 4.7% | 23.3% | 57.0% | 70.7% | 71.6% | 75.9% / 19.25 | +0.68 (+0.31 to +1.12) | -0.34 (-0.90 to +0.04) |
| sharper AND pixel ranker > 0.2 | 75.1% | 18.58 / 22 | 83.8% | 98.0% | 4.8% | 24.1% | 59.6% | 74.4% | 75.1% | 79.8% / 18.58 | +4.10 (+1.99 to +6.75) | -1.23 (-2.21 to -0.45) |

Pairs within 2 steps of the optimum (single-knob neighbour, both recorded), % right; at the optimum: volumes whose optimum is rated worse than a neighbour, refused moves onto the optimum (of 6 per volume):

| rating | all pairs | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |
|---|---|---|---|---|---|---|
| pix | 90.0% | 86.8% | 95.8% | 94.4% | 1 of 27 | 1 of 162 |
| feat | 82.0% | 84.5% | 77.5% | 88.4% | 5 of 27 | 4 of 162 |
| mean | 90.4% | 87.4% | 95.5% | 93.8% | 2 of 27 | 1 of 162 |
| sharp | 70.7% | 70.4% | 71.2% | 86.9% | - | - |

Per volume, exact success (feature / mean / pixel), volumes that change by 2 points or more:

15: 95 / 95 / 99; 17: 0 / 0 / 8; 20: 97 / 97 / 99; 21: 27 / 31 / 34; 22: 32 / 34 / 35; 23: 59 / 59 / 71; 24: 53 / 53 / 65; 25: 83 / 84 / 85; 27: 71 / 71 / 73; 28: 100 / 100 / 98; 30: 28 / 32 / 39; 31: 74 / 76 / 82; 34: 85 / 86 / 98; 35: 94 / 96 / 96; 39: 21 / 23 / 50

mean: largest loss vol_29 -0.1 points; volumes losing > 10 points: 0

pix: largest loss vol_28 -2.5 points; volumes losing > 10 points: 0

Pixel value missing (synthetic margin frame) in 129 of 71083 rating lookups (pixel rule); the feature ranker's value was used there.
