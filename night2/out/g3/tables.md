| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days | vs reference, all 40: points (95%) | images (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sharper AND feature ranker > 0.2 (reference) | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 | reference | |
| sharper AND mean(pixel, feature) > 0.2 | 84.1% | 16.94 / 20 | 89.6% | 94.2% | 30.7% | 65.9% | 82.5% | 84.1% | 84.1% | 93.4% / 16.76 | 82.1% / 16.97 | 87.6% / 16.56 | -0.76 (-3.46 to +1.02) | -0.05 (-0.22 to +0.16) |
| sharper AND pixel ranker > 0.2 | 80.2% | 16.48 / 19 | 92.9% | 98.1% | 29.6% | 61.4% | 78.1% | 80.1% | 80.2% | 93.3% / 16.76 | 77.4% / 16.42 | 78.8% / 16.37 | -4.66 (-12.05 to +1.92) | -0.50 (-0.93 to -0.17) |

Choosing days, mean minus reference: -0.75 points (-4.82 to +1.80), -0.05 images (-0.11 to -0.01)
Choosing days, pix minus reference: -9.52 points (-20.22 to -1.08), -0.24 images (-0.39 to -0.10)

| rating (all 40, lso) | pairs within 2: all | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |
|---|---|---|---|---|---|---|
| pix | 93.2% | 91.1% | 97.0% | 92.4% | 6 of 40 | 20 of 240 |
| feat | 90.5% | 90.4% | 90.5% | 93.2% | 6 of 40 | 4 of 240 |
| mean | 94.2% | 92.5% | 97.2% | 93.9% | 7 of 40 | 6 of 240 |
| sharp | 74.7% | 72.4% | 78.6% | 89.1% | - | - |

mean: volumes losing > 10 points: 2; losing > 5: 2; gaining > 5: 2
  choosing-day volumes changing by 2 points or more: 38 -39; 24 +3; 02 +6; 39 +11
pix: volumes losing > 10 points: 6; losing > 5: 6; gaining > 5: 5
  choosing-day volumes changing by 2 points or more: 38 -76; 36 -58; 39 -51; 37 -39; 24 -26; 23 +2; 14 +4; 22 +6; 02 +6; 21 +11

Pixel value missing (synthetic margin frame) in 281 of 47408 rating lookups (pixel rule); feature ranker used there.
