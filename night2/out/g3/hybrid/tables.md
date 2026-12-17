| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days | vs reference, all 40: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature ranker > 0.2 (reference) | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 | reference | |
| sharper AND mean(pixel, feature) > 0.2 | 85.2% | 16.97 / 20 | 89.5% | 94.3% | 31.0% | 66.7% | 83.5% | 85.2% | 85.2% | 93.4% / 16.76 | 83.4% / 17.02 | 89.2% / 16.56 | +0.30 (-0.44 to +1.12) | -0.01 (-0.18 to +0.20) |
| sharper AND pixel ranker > 0.2 | 86.5% | 16.61 / 19 | 92.5% | 98.1% | 31.1% | 67.4% | 84.6% | 86.5% | 86.5% | 93.3% / 16.76 | 85.0% / 16.58 | 89.8% / 16.51 | +1.59 (-0.15 to +3.80) | -0.38 (-0.79 to -0.07) |

Choosing days, mean minus reference: +0.88 points (+0.17 to +1.92), -0.06 images (-0.13 to +0.00)
Choosing days, pix minus reference: +1.46 points (+0.13 to +3.08), -0.10 images (-0.19 to -0.01)

| rating (all 40, lso) | pairs within 2: all | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |
|---|---|---|---|---|---|---|
| pix | 91.1% | 87.9% | 96.8% | 94.2% | 2 of 40 | 4 of 240 |
| feat | 90.5% | 90.4% | 90.5% | 93.2% | 6 of 40 | 4 of 240 |
| mean | 92.3% | 89.7% | 97.0% | 95.0% | 3 of 40 | 3 of 240 |
| sharp | 74.7% | 72.4% | 78.6% | 89.1% | - | - |

mean: volumes losing > 10 points: 1; losing > 5: 1; gaining > 5: 2
  choosing-day volumes changing by 2 points or more: 24 +3; 02 +6; 39 +10
pix: volumes losing > 10 points: 1; losing > 5: 1; gaining > 5: 4
  choosing-day volumes changing by 2 points or more: 22 -4; 23 +2; 24 +4; 02 +6; 21 +11; 39 +14

Pixel value missing (synthetic margin frame) in 425 of 47557 rating lookups (pixel rule); feature ranker used there.
