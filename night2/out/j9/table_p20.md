n = 800 episodes (40 volumes) per row

| perturbation | exact | mean images | within 1 step | change in exact vs unperturbed (points, 95% CI) | change in images |
|---|---|---|---|---|---|
| unperturbed | 89.4% | 16.37 | 92.6% | (reference) | |
| gain x0.7 | 89.5% | 16.40 | 92.2% | +0.1 (-0.4 to +0.6) | +0.03 (-0.04 to +0.09) |
| gain x1.3 | 89.8% | 16.54 | 91.4% | +0.4 (-0.4 to +1.2) | +0.17 (+0.00 to +0.39) |
| offset -10% | 84.9% | 16.82 | 89.0% | -4.5 (-11.6 to +0.6) | +0.45 (-0.02 to +1.20) |
| offset +10% | 89.5% | 16.29 | 94.2% | +0.1 (-0.6 to +0.8) | -0.08 (-0.28 to +0.07) |
| gamma 0.8 | 89.6% | 16.42 | 92.4% | +0.2 (-0.5 to +1.0) | +0.05 (-0.03 to +0.12) |
| gamma 1.25 | 89.8% | 16.33 | 92.5% | +0.4 (-0.5 to +1.5) | -0.04 (-0.20 to +0.07) |
| noise sd 2% | 82.6% | 16.93 | 86.4% | -6.8 (-11.5 to -2.5) | +0.56 (+0.17 to +1.08) |
| noise sd 5% | 74.2% | 18.41 | 78.9% | -15.1 (-24.8 to -6.9) | +2.04 (+1.41 to +2.78) |
| 2x down + up | 71.0% | 18.33 | 77.8% | -18.4 (-28.0 to -10.1) | +1.96 (+1.56 to +2.39) |
| centre 80% crop + resize | 85.9% | 16.75 | 93.0% | -3.5 (-8.8 to -0.4) | +0.38 (+0.12 to +0.61) |

- gain x0.7: episodes changed 5 (lost 2, gained 3); volumes losing: vol_14 -5, vol_24 -5
- gain x1.3: episodes changed 9 (lost 3, gained 6); volumes losing: vol_14 -5, vol_21 -5
- offset -10%: episodes changed 52 (lost 44, gained 8); volumes losing: vol_37 -100, vol_24 -85, vol_15 -10, vol_34 -5, vol_38 -5, vol_21 -5, vol_25 -5
- offset +10%: episodes changed 11 (lost 5, gained 6); volumes losing: vol_24 -10
- gamma 0.8: episodes changed 10 (lost 4, gained 6); volumes losing: vol_30 -5, vol_34 -5, vol_39 -5
- gamma 1.25: episodes changed 15 (lost 6, gained 9); volumes losing: vol_30 -5, vol_34 -5, vol_21 -5
- noise sd 2%: episodes changed 82 (lost 68, gained 14); volumes losing: vol_37 -50, vol_21 -45, vol_22 -40, vol_24 -40, vol_20 -30, vol_23 -30, vol_34 -25, vol_39 -15, vol_08 -5, vol_15 -5, vol_31 -5, vol_38 -5
- noise sd 5%: episodes changed 149 (lost 135, gained 14); volumes losing: vol_37 -100, vol_24 -85, vol_34 -85, vol_22 -75, vol_21 -70, vol_15 -45, vol_23 -45, vol_20 -40, vol_39 -40, vol_09 -15, vol_12 -15, vol_25 -15, vol_13 -5, vol_31 -5, vol_38 -5, vol_27 -5
- 2x down + up: episodes changed 173 (lost 160, gained 13); volumes losing: vol_37 -100, vol_35 -95, vol_39 -90, vol_34 -65, vol_22 -60, vol_24 -55, vol_23 -50, vol_21 -50, vol_15 -45, vol_25 -30, vol_38 -25, vol_20 -15, vol_31 -15, vol_32 -15, vol_14 -10, vol_03 -10, vol_08 -5, vol_13 -5, vol_30 -5, vol_12 -5
- centre 80% crop + resize: episodes changed 54 (lost 41, gained 13); volumes losing: vol_39 -90, vol_24 -15, vol_21 -10, vol_30 -10, vol_34 -10, vol_22 -5, vol_31 -5, vol_38 -5, vol_10 -5, vol_27 -5
