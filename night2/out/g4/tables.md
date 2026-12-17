| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days | vs reference, all 40: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature ranker > 0.2 (reference) | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 | reference | |
| sharper AND mean(pixel, feature) > 0.2 | 84.9% | 16.97 / 20 | 89.5% | 94.3% | 30.9% | 66.4% | 83.2% | 84.9% | 84.9% | 91.9% / 16.74 | 83.4% / 17.02 | 89.2% / 16.56 | +0.03 (-1.26 to +1.08) | -0.02 (-0.18 to +0.20) |
| sharper AND pixel ranker > 0.2 | 82.1% | 16.55 / 19 | 92.4% | 98.1% | 30.5% | 64.4% | 80.2% | 82.1% | 82.1% | 68.8% / 16.40 | 85.0% / 16.58 | 85.1% / 16.45 | -2.73 (-7.75 to +1.26) | -0.44 (-0.86 to -0.14) |

Choosing days, mean minus reference: +0.88 points (+0.17 to +1.92), -0.05 images (-0.13 to +0.01)
Choosing days, pix minus reference: -3.24 points (-9.56 to +1.29), -0.16 images (-0.29 to -0.06)

| rating (all 40, lso) | pairs within 2: all | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |
|---|---|---|---|---|---|---|
| pix | 89.6% | 86.1% | 95.8% | 90.1% | 6 of 40 | 26 of 240 |
| feat | 90.5% | 90.4% | 90.5% | 93.2% | 6 of 40 | 4 of 240 |
| mean | 90.9% | 87.9% | 96.2% | 91.6% | 7 of 40 | 4 of 240 |
| sharp | 74.7% | 72.4% | 78.6% | 89.1% | - | - |

mean: volumes losing > 10 points: 1; losing > 5: 1; gaining > 5: 2
  choosing-day volumes changing by 2 points or more: 24 +3; 02 +6; 39 +10
pix: volumes losing > 10 points: 5; losing > 5: 5; gaining > 5: 3
  choosing-day volumes changing by 2 points or more: 01 -85; 03 -79; 02 -60; 22 -4; 23 +2; 24 +4; 21 +11; 39 +14

Pixel value missing (synthetic margin frame) in 425 of 47873 rating lookups (pixel rule); feature ranker used there.
