n = 200 episodes (40 volumes) per row

| perturbation | exact | mean images | within 1 step | change in exact vs unperturbed (points, 95% CI) | change in images |
|---|---|---|---|---|---|
| unperturbed | 91.5% | 16.09 | 94.0% | (reference) | |
| gain x0.7 | 92.0% | 16.11 | 94.5% | +0.5 (+0.0 to +1.5) | +0.02 (-0.06 to +0.10) |
| gain x1.3 | 91.5% | 16.22 | 92.5% | +0.0 (+0.0 to +0.0) | +0.12 (-0.03 to +0.34) |
| offset -10% | 85.0% | 16.69 | 90.0% | -6.5 (-14.5 to -0.5) | +0.59 (-0.01 to +1.52) |
| offset +10% | 92.0% | 16.04 | 95.0% | +0.5 (+0.0 to +1.5) | -0.06 (-0.22 to +0.07) |
| gamma 0.8 | 92.0% | 16.15 | 94.0% | +0.5 (+0.0 to +1.5) | +0.06 (-0.02 to +0.14) |
| gamma 1.25 | 91.5% | 16.11 | 94.5% | +0.0 (+0.0 to +0.0) | +0.01 (-0.15 to +0.14) |
| noise sd 2% | 84.5% | 16.59 | 89.0% | -7.0 (-13.5 to -2.0) | +0.49 (+0.14 to +0.89) |
| noise sd 5% | 75.5% | 18.22 | 78.5% | -16.0 (-25.5 to -8.0) | +2.12 (+1.46 to +2.98) |
| 2x down + up | 74.0% | 18.62 | 79.5% | -17.5 (-28.0 to -8.5) | +2.53 (+1.82 to +3.40) |
| centre 80% crop + resize | 88.5% | 16.46 | 94.5% | -3.0 (-9.5 to +1.5) | +0.36 (+0.08 to +0.66) |

- gain x0.7: episodes changed 1 (lost 0, gained 1); volumes losing: none
- gain x1.3: episodes changed 0 (lost 0, gained 0); volumes losing: none
- offset -10%: episodes changed 13 (lost 13, gained 0); volumes losing: vol_24 -100, vol_37 -100, vol_30 -40, vol_25 -20
- offset +10%: episodes changed 1 (lost 0, gained 1); volumes losing: none
- gamma 0.8: episodes changed 1 (lost 0, gained 1); volumes losing: none
- gamma 1.25: episodes changed 0 (lost 0, gained 0); volumes losing: none
- noise sd 2%: episodes changed 16 (lost 15, gained 1); volumes losing: vol_21 -80, vol_37 -80, vol_22 -40, vol_24 -40, vol_14 -20, vol_13 -20
- noise sd 5%: episodes changed 36 (lost 34, gained 2); volumes losing: vol_24 -100, vol_37 -100, vol_21 -80, vol_22 -80, vol_23 -60, vol_34 -60, vol_15 -40, vol_39 -40, vol_02 -20, vol_08 -20, vol_13 -20, vol_32 -20, vol_38 -20
- 2x down + up: episodes changed 41 (lost 38, gained 3); volumes losing: vol_35 -100, vol_37 -100, vol_39 -100, vol_21 -80, vol_24 -80, vol_34 -60, vol_15 -40, vol_22 -40, vol_23 -40, vol_25 -20, vol_18 -20, vol_32 -20, vol_38 -20
- centre 80% crop + resize: episodes changed 12 (lost 9, gained 3); volumes losing: vol_39 -100, vol_10 -40, vol_21 -20, vol_24 -20
