
## cv5 (all 40 volumes, 25346 starts, 50-image budget)

| controller | exact | images mean / p90 | > 25 images | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | images before finish | exact vs reorder (95%) | images vs reorder (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reorder (J1 B) | 87.19% | 16.55 / 19 | 2.7% | 90.4% | 93.7% | 46.0% | 75.6% | 85.9% | 87.1% | 87.2% | 7.99 | |
| reorder, walk limit 3 | 87.53% | 16.50 / 19 | 2.1% | 90.9% | 93.7% | 46.0% | 75.6% | 86.0% | 87.5% | 87.5% | 7.99 | +0.35 (-0.02 to +1.05) | -0.05 (-0.13 to +0.03) |
| C + reorder | 85.77% | 14.84 / 18 | 1.7% | 88.6% | 92.7% | 67.9% | 81.4% | 85.1% | 85.7% | 85.8% | 7.03 | -1.42 (-3.11 to +0.07) | -1.71 (-1.97 to -1.49) |
| C + reorder, walk limit 3 | 85.80% | 14.71 / 18 | 1.0% | 88.9% | 92.6% | 67.9% | 81.4% | 85.1% | 85.8% | 85.8% | 7.03 | -1.38 (-2.96 to +0.03) | -1.85 (-2.08 to -1.64) |
| D + reorder | 84.54% | 14.22 / 18 | 1.6% | 87.3% | 91.0% | 72.1% | 80.9% | 83.8% | 84.5% | 84.5% | 6.26 | -2.64 (-4.90 to -0.74) | -2.33 (-2.53 to -2.13) |
| D + reorder, walk limit 3 | 84.36% | 14.10 / 17 | 1.0% | 87.4% | 91.0% | 72.1% | 80.9% | 83.7% | 84.3% | 84.4% | 6.26 | -2.82 (-5.19 to -0.87) | -2.45 (-2.67 to -2.23) |

Budget columns: true reruns of the finish at that budget. Groups (exact / mean images):

| controller | raster 01-13 | outward 14-40 | choosing days |
|---|---|---|---|
| reorder (J1 B) | 98.4% / 15.66 | 84.8% / 16.74 | 90.7% / 16.15 |
| reorder, walk limit 3 | 98.4% / 15.66 | 85.2% / 16.68 | 91.3% / 16.10 |
| C + reorder | 97.7% / 13.92 | 83.2% / 15.03 | 88.6% / 14.62 |
| C + reorder, walk limit 3 | 97.7% / 13.91 | 83.3% / 14.88 | 88.7% / 14.47 |
| D + reorder | 97.2% / 13.40 | 81.8% / 14.39 | 86.9% / 13.91 |
| D + reorder, walk limit 3 | 97.1% / 13.38 | 81.6% / 14.25 | 86.6% / 13.80 |

Per volume, exact success change against reorder (volumes changing by more than 2 points; * = scoring day, number withheld):

- reorder, walk limit 3: 14 +6.8; volumes losing > 5 points: 0
- C + reorder: 21 -14.5, 14 -12.8, 27*, 34 -4.1, 10*, 15 -3.7, 02 -3.5, 22 -3.4, 35 +2.3, 25*, 39 +5.3, 30*; volumes losing > 5 points: 3
- C + reorder, walk limit 3: 21 -14.5, 14 -11.3, 27*, 34 -4.1, 10*, 15 -3.9, 02 -3.5, 22 -3.4, 35 +2.3, 25*, 39 +5.3, 30*; volumes losing > 5 points: 3
- D + reorder: 21 -24.6, 14 -15.6, 22 -11.8, 34 -11.5, 24 -4.8, 10*, 12*, 27*, 20 -3.2, 15 -2.8, 13*, 02 -2.3, 38 -2.1, 35 +2.2, 39 +3.0, 25*, 30*; volumes losing > 5 points: 4
- D + reorder, walk limit 3: 21 -24.6, 14 -16.8, 22 -11.8, 34 -11.5, 12*, 24 -4.8, 10*, 15 -4.0, 27*, 13*, 20 -3.2, 02 -2.3, 38 -2.1, 35 +2.2, 39 +3.0, 25*, 30*; volumes losing > 5 points: 5

By start distance (largest offset of the start; exact / mean images):

| start distance | n | reorder (J1 B) | reorder, walk limit 3 | C + reorder | C + reorder, walk limit 3 | D + reorder | D + reorder, walk limit 3 |
|---|---|---|---|---|---|---|---|
| 0 | 40 | 90.0% / 14.62 | 90.0% / 14.57 | 87.5% / 12.15 | 87.5% / 12.25 | 90.0% / 12.85 | 90.0% / 12.82 |
| 1 | 1040 | 91.5% / 15.61 | 91.5% / 15.61 | 90.1% / 13.87 | 90.0% / 13.88 | 89.7% / 13.50 | 89.6% / 13.44 |
| 2 | 3920 | 89.8% / 16.00 | 89.8% / 15.97 | 89.2% / 14.25 | 89.2% / 14.21 | 87.7% / 13.63 | 87.7% / 13.60 |
| 3 | 8720 | 90.1% / 16.22 | 90.2% / 16.19 | 89.7% / 14.35 | 89.7% / 14.31 | 88.1% / 13.89 | 88.1% / 13.83 |
| 4 | 10422 | 86.1% / 16.75 | 86.3% / 16.73 | 84.5% / 15.11 | 84.5% / 14.97 | 83.2% / 14.39 | 83.1% / 14.28 |
| 5 | 1204 | 63.4% / 19.92 | 67.9% / 19.41 | 53.2% / 18.83 | 53.9% / 17.73 | 55.6% / 17.68 | 52.6% / 16.73 |

Margin-free starts (no image before the finish was a synthetic margin frame; bookkeeping only), each controller on its own margin-free starts next to reorder on the same starts:

- reorder (J1 B): 16.4% of starts; 85.51% / 16.15 images, reorder on the same starts 85.51% / 16.15
- reorder, walk limit 3: 16.4% of starts; 85.73% / 16.11 images, reorder on the same starts 85.51% / 16.15
- C + reorder: 51.1% of starts; 87.64% / 14.54 images, reorder on the same starts 88.90% / 16.29
- C + reorder, walk limit 3: 51.1% of starts; 87.61% / 14.47 images, reorder on the same starts 88.90% / 16.29
- D + reorder: 70.4% of starts; 87.74% / 13.93 images, reorder on the same starts 90.01% / 16.31
- D + reorder, walk limit 3: 70.4% of starts; 87.58% / 13.85 images, reorder on the same starts 90.01% / 16.31

## lso (all 40 volumes, 25346 starts, 50-image budget)

| controller | exact | images mean / p90 | > 25 images | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | images before finish | exact vs reorder (95%) | images vs reorder (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reorder (J1 B) | 84.87% | 16.98 / 20 | 2.3% | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 7.99 | |
| reorder, walk limit 3 | 85.63% | 16.89 / 20 | 1.4% | 89.6% | 93.3% | 31.0% | 66.5% | 83.3% | 85.6% | 85.6% | 7.99 | +0.75 (-0.02 to +2.25) | -0.09 (-0.18 to -0.02) |
| C + reorder | 84.07% | 15.36 / 19 | 1.8% | 87.5% | 91.8% | 58.3% | 76.8% | 83.1% | 84.0% | 84.1% | 7.15 | -0.80 (-2.53 to +0.96) | -1.62 (-1.83 to -1.42) |
| C + reorder, walk limit 3 | 84.27% | 15.18 / 18 | 0.7% | 88.0% | 91.8% | 58.3% | 76.8% | 83.1% | 84.2% | 84.3% | 7.15 | -0.60 (-2.42 to +1.11) | -1.80 (-2.06 to -1.56) |
| D + reorder | 82.09% | 14.90 / 19 | 2.0% | 85.4% | 89.3% | 62.3% | 75.7% | 80.9% | 82.0% | 82.1% | 6.43 | -2.79 (-5.03 to -0.60) | -2.09 (-2.38 to -1.75) |
| D + reorder, walk limit 3 | 81.97% | 14.72 / 18 | 1.1% | 85.5% | 89.3% | 62.3% | 75.7% | 80.9% | 81.9% | 82.0% | 6.43 | -2.90 (-5.14 to -0.70) | -2.26 (-2.59 to -1.92) |

Budget columns: true reruns of the finish at that budget. Groups (exact / mean images):

| controller | raster 01-13 | outward 14-40 | choosing days |
|---|---|---|---|
| reorder (J1 B) | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 |
| reorder, walk limit 3 | 94.0% / 16.76 | 83.8% / 16.92 | 89.5% / 16.55 |
| C + reorder | 93.3% / 15.04 | 82.1% / 15.43 | 87.3% / 15.01 |
| C + reorder, walk limit 3 | 92.9% / 15.00 | 82.4% / 15.22 | 87.8% / 14.84 |
| D + reorder | 93.3% / 14.40 | 79.7% / 15.00 | 84.4% / 14.48 |
| D + reorder, walk limit 3 | 92.6% / 14.34 | 79.7% / 14.80 | 84.4% / 14.32 |

Per volume, exact success change against reorder (volumes changing by more than 2 points; * = scoring day, number withheld):

- reorder, walk limit 3: 14 +14.5; volumes losing > 5 points: 0
- C + reorder: 21 -17.3, 34 -13.0, 22 -9.2, 13*, 08*, 12*, 27*, 10*, 38 -2.6, 14 -2.5, 03 +2.0, 24 +4.5, 02 +6.7, 30*, 39 +15.5; volumes losing > 5 points: 4
- C + reorder, walk limit 3: 21 -17.3, 34 -13.0, 22 -9.2, 13*, 12*, 08*, 27*, 10*, 38 -2.6, 03 +2.0, 14 +3.2, 24 +4.5, 02 +6.7, 30*, 39 +15.5; volumes losing > 5 points: 5
- D + reorder: 21 -22.4, 22 -20.2, 34 -16.0, 24 -11.1, 38 -9.9, 12*, 13*, 23 -6.6, 14 -6.5, 20 -5.6, 15 -2.9, 31*, 32 +2.1, 03 +4.4, 30*, 02 +6.7, 39 +12.6; volumes losing > 5 points: 10
- D + reorder, walk limit 3: 21 -22.4, 22 -20.2, 34 -16.0, 12*, 13*, 24 -11.1, 38 -9.9, 23 -6.6, 14 -5.6, 20 -5.6, 15 -3.2, 08*, 31*, 32 +2.1, 03 +4.4, 30*, 02 +6.7, 39 +12.6; volumes losing > 5 points: 10

By start distance (largest offset of the start; exact / mean images):

| start distance | n | reorder (J1 B) | reorder, walk limit 3 | C + reorder | C + reorder, walk limit 3 | D + reorder | D + reorder, walk limit 3 |
|---|---|---|---|---|---|---|---|
| 0 | 40 | 90.0% / 15.10 | 90.0% / 15.03 | 87.5% / 12.80 | 87.5% / 12.75 | 90.0% / 12.90 | 90.0% / 12.82 |
| 1 | 1040 | 90.6% / 15.60 | 90.6% / 15.57 | 89.1% / 14.11 | 89.1% / 14.07 | 88.4% / 13.98 | 88.3% / 13.92 |
| 2 | 3920 | 86.8% / 16.62 | 86.8% / 16.55 | 87.8% / 14.75 | 87.7% / 14.70 | 85.7% / 14.32 | 85.5% / 14.22 |
| 3 | 8720 | 87.9% / 16.67 | 88.1% / 16.63 | 87.8% / 15.01 | 87.6% / 14.91 | 85.8% / 14.52 | 85.6% / 14.41 |
| 4 | 10422 | 84.3% / 17.15 | 84.8% / 17.06 | 82.4% / 15.68 | 82.8% / 15.50 | 80.4% / 15.24 | 80.4% / 15.06 |
| 5 | 1204 | 56.6% / 20.23 | 66.9% / 19.65 | 55.1% / 18.34 | 57.5% / 17.08 | 52.2% / 17.42 | 52.0% / 16.41 |

Margin-free starts (no image before the finish was a synthetic margin frame; bookkeeping only), each controller on its own margin-free starts next to reorder on the same starts:

- reorder (J1 B): 16.4% of starts; 83.49% / 16.32 images, reorder on the same starts 83.49% / 16.32
- reorder, walk limit 3: 16.4% of starts; 83.78% / 16.24 images, reorder on the same starts 83.49% / 16.32
- C + reorder: 48.5% of starts; 86.86% / 14.89 images, reorder on the same starts 87.03% / 16.58
- C + reorder, walk limit 3: 48.5% of starts; 86.93% / 14.80 images, reorder on the same starts 87.03% / 16.58
- D + reorder: 66.9% of starts; 85.84% / 14.35 images, reorder on the same starts 87.95% / 16.68
- D + reorder, walk limit 3: 66.9% of starts; 85.87% / 14.25 images, reorder on the same starts 87.95% / 16.68

## r2o (all 40 volumes, 25346 starts, 50-image budget; raster volumes repeat cv5)

| controller | exact | images mean / p90 | > 25 images | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | images before finish | exact vs reorder (95%) | images vs reorder (95%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reorder (J1 B) | 75.78% | 19.08 / 24 | 6.8% | 81.2% | 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | 7.93 | |
| reorder, walk limit 3 | 76.24% | 18.72 / 23 | 5.1% | 81.7% | 87.8% | 14.5% | 34.1% | 63.6% | 75.4% | 76.2% | 7.93 | +0.46 (-0.02 to +1.36) | -0.36 (-0.69 to -0.13) |
| C + reorder | 67.94% | 17.38 / 23 | 6.6% | 71.2% | 75.9% | 29.9% | 47.4% | 62.7% | 67.6% | 67.9% | 7.02 | -7.85 (-11.82 to -4.07) | -1.69 (-2.12 to -1.29) |
| C + reorder, walk limit 3 | 67.64% | 16.92 / 22 | 4.1% | 71.4% | 76.0% | 29.9% | 47.4% | 62.7% | 67.4% | 67.6% | 7.02 | -8.14 (-12.13 to -4.36) | -2.15 (-2.71 to -1.71) |
| D + reorder | 66.52% | 16.77 / 23 | 6.5% | 69.8% | 73.8% | 37.0% | 52.3% | 62.9% | 66.2% | 66.5% | 6.40 | -9.26 (-13.74 to -5.08) | -2.31 (-2.78 to -1.81) |
| D + reorder, walk limit 3 | 66.33% | 16.28 / 22 | 3.9% | 69.9% | 73.8% | 37.0% | 52.3% | 62.9% | 66.2% | 66.3% | 6.40 | -9.45 (-13.89 to -5.29) | -2.79 (-3.34 to -2.32) |

Budget columns: true reruns of the finish at that budget. Groups (exact / mean images):

| controller | raster 01-13 | outward 14-40 | choosing days |
|---|---|---|---|
| reorder (J1 B) | 98.4% / 15.66 | 71.0% / 19.81 | 78.6% / 18.71 |
| reorder, walk limit 3 | 98.4% / 15.66 | 71.5% / 19.37 | 79.3% / 18.49 |
| C + reorder | 97.7% / 13.92 | 61.6% / 18.12 | 67.9% / 17.19 |
| C + reorder, walk limit 3 | 97.7% / 13.91 | 61.2% / 17.56 | 67.9% / 16.77 |
| D + reorder | 97.2% / 13.40 | 60.0% / 17.49 | 65.7% / 16.51 |
| D + reorder, walk limit 3 | 97.1% / 13.38 | 59.8% / 16.90 | 65.8% / 16.07 |

Per volume, exact success change against reorder (volumes changing by more than 2 points; * = scoring day, number withheld):

- reorder, walk limit 3: 14 +8.7; volumes losing > 5 points: 0
- C + reorder: 34 -41.8, 23 -37.7, 24 -33.5, 15 -25.2, 38 -21.1, 22 -19.8, 20 -15.9, 31*, 21 -9.5, 30*, 14 -4.4, 10*, 28*, 02 -3.5, 26*, 35 -2.3, 29*, 36 -2.2; volumes losing > 5 points: 10
- C + reorder, walk limit 3: 34 -41.8, 23 -37.7, 24 -33.5, 15 -25.6, 38 -21.1, 22 -19.8, 20 -15.9, 31*, 21 -9.5, 30*, 28*, 26*, 10*, 02 -3.5, 35 -3.3, 29*, 36 -3.2, 19 -2.5, 25*, 32 -2.5, 18 -2.1; volumes losing > 5 points: 11
- D + reorder: 34 -47.5, 23 -43.2, 24 -42.1, 38 -35.3, 22 -20.7, 20 -19.3, 15 -18.6, 21 -15.4, 14 -12.2, 31*, 32 -7.0, 39 -6.2, 30*, 10*, 25*, 12*, 13*, 02 -2.3, 29*, 40 +2.1; volumes losing > 5 points: 13
- D + reorder, walk limit 3: 34 -47.5, 23 -43.2, 24 -42.1, 38 -35.7, 22 -20.7, 20 -19.3, 15 -19.2, 21 -15.4, 14 -9.2, 31*, 32 -7.5, 25*, 39 -6.2, 30*, 12*, 28*, 10*, 29*, 13*, 02 -2.3, 19 -2.3; volumes losing > 5 points: 15

By start distance (largest offset of the start; exact / mean images):

| start distance | n | reorder (J1 B) | reorder, walk limit 3 | C + reorder | C + reorder, walk limit 3 | D + reorder | D + reorder, walk limit 3 |
|---|---|---|---|---|---|---|---|
| 0 | 40 | 87.5% / 14.53 | 87.5% / 14.53 | 75.0% / 14.18 | 75.0% / 14.10 | 77.5% / 14.55 | 75.0% / 14.53 |
| 1 | 1040 | 85.7% / 16.06 | 85.7% / 15.72 | 80.7% / 15.11 | 80.6% / 14.85 | 79.2% / 15.03 | 79.1% / 14.74 |
| 2 | 3920 | 78.0% / 18.14 | 78.1% / 17.78 | 77.7% / 16.32 | 77.7% / 15.98 | 75.6% / 15.44 | 75.5% / 15.13 |
| 3 | 8720 | 82.3% / 18.00 | 82.3% / 17.74 | 75.9% / 16.52 | 75.8% / 16.23 | 73.3% / 16.02 | 73.1% / 15.63 |
| 4 | 10422 | 70.3% / 20.31 | 70.7% / 19.92 | 59.5% / 18.61 | 58.7% / 17.98 | 58.6% / 17.94 | 58.1% / 17.33 |
| 5 | 1204 | 60.0% / 21.94 | 65.9% / 21.17 | 40.4% / 18.56 | 42.4% / 17.67 | 45.4% / 17.85 | 47.3% / 17.09 |

Margin-free starts (no image before the finish was a synthetic margin frame; bookkeeping only), each controller on its own margin-free starts next to reorder on the same starts:

- reorder (J1 B): 16.4% of starts; 73.04% / 18.50 images, reorder on the same starts 73.04% / 18.50
- reorder, walk limit 3: 16.4% of starts; 73.21% / 18.04 images, reorder on the same starts 73.04% / 18.50
- C + reorder: 42.8% of starts; 71.86% / 16.89 images, reorder on the same starts 77.24% / 18.48
- C + reorder, walk limit 3: 42.8% of starts; 71.69% / 16.50 images, reorder on the same starts 77.24% / 18.48
- D + reorder: 58.9% of starts; 72.41% / 16.13 images, reorder on the same starts 80.12% / 18.63
- D + reorder, walk limit 3: 58.9% of starts; 72.50% / 15.76 images, reorder on the same starts 80.12% / 18.63

## Rule (exact not lower by more than 0.5 points under lso and r2o, mean images lower, no volume losing > 5 points)

- C + reorder: FAIL. lso: -0.80 points (-2.53 to +0.96), -1.62 images (-1.83 to -1.42), 4 volumes losing > 5; r2o: -7.85 points (-11.82 to -4.07), -1.69 images (-2.12 to -1.29), 10 volumes losing > 5; trade: lso 1.62 images saved for 0.80 points; r2o 1.69 images saved for 7.85 points
- D + reorder: FAIL. lso: -2.79 points (-5.03 to -0.60), -2.09 images (-2.38 to -1.75), 10 volumes losing > 5; r2o: -9.26 points (-13.74 to -5.08), -2.31 images (-2.78 to -1.81), 13 volumes losing > 5; trade: lso 2.09 images saved for 2.79 points; r2o 2.31 images saved for 9.26 points
- C + reorder, walk limit 3: FAIL. lso: -0.60 points (-2.42 to +1.11), -1.80 images (-2.06 to -1.56), 5 volumes losing > 5; r2o: -8.14 points (-12.13 to -4.36), -2.15 images (-2.71 to -1.71), 11 volumes losing > 5; trade: lso 1.80 images saved for 0.60 points; r2o 2.15 images saved for 8.14 points
- D + reorder, walk limit 3: FAIL. lso: -2.90 points (-5.14 to -0.70), -2.26 images (-2.59 to -1.92), 10 volumes losing > 5; r2o: -9.45 points (-13.89 to -5.29), -2.79 images (-3.34 to -2.32), 15 volumes losing > 5; trade: lso 2.26 images saved for 2.90 points; r2o 2.79 images saved for 9.45 points
