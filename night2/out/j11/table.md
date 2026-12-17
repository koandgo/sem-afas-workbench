Folds done: [0, 1, 2, 3, 4] (40 volumes, 800 episodes per row; J9 seeds, 20 starts per volume)

| test images | baseline exact | augmented exact | change, points (95% CI over volumes) | baseline images | augmented images | change in images |
|---|---|---|---|---|---|---|
| unperturbed | 89.4% | 88.2% | -1.1 (-3.4 to +0.8) | 16.37 | 16.48 | +0.11 (-0.07 to +0.30) |
| noise sd 2% | 82.6% | 85.4% | +2.8 (-0.4 to +6.1) | 16.93 | 16.67 | -0.26 (-0.52 to -0.01) |
| noise sd 5% | 74.2% | 79.4% | +5.1 (+1.0 to +9.8) | 18.41 | 17.79 | -0.62 (-1.05 to -0.02) |
| offset -10% | 84.9% | 79.0% | -5.9 (-13.2 to -0.5) | 16.82 | 18.04 | +1.22 (+0.04 to +2.98) |
| 2x down + up | 71.0% | 77.5% | +6.5 (+2.8 to +11.1) | 18.33 | 17.15 | -1.18 (-1.46 to -0.88) |
| centre 80% crop + resize | 85.9% | 85.6% | -0.2 (-2.0 to +1.4) | 16.75 | 16.70 | -0.06 (-0.23 to +0.12) |

Share of each perturbed loss recovered (loss = clean baseline minus perturbed baseline, on these episodes):

- noise sd 2%: baseline loss 6.8 points, augmented gains +2.7 points = 41% of the loss; augmented vs clean baseline -4.0 points
- noise sd 5%: baseline loss 15.1 points, augmented gains +5.1 points = 34% of the loss; augmented vs clean baseline -10.0 points
- offset -10%: baseline loss 4.5 points, augmented gains -5.9 points = -131% of the loss; augmented vs clean baseline -10.4 points
- 2x down + up: baseline loss 18.4 points, augmented gains +6.5 points = 35% of the loss; augmented vs clean baseline -11.9 points
- centre 80% crop + resize: baseline loss 3.5 points, augmented gains -0.3 points = -7% of the loss; augmented vs clean baseline -3.8 points

Per volume, change in exact (augmented - baseline, points), clean | noise 2% | noise 5% | offset -10% | 2x down-up | crop:
- vol_01: +0 | +0 | +0 | +0 | +0 | +0
- vol_02: -20 | -15 | +0 | -20 | -10 | +5
- vol_03: +0 | +0 | +0 | +0 | +10 | +0
- vol_04: +0 | +0 | +0 | +0 | +0 | +0
- vol_05: +0 | +0 | +0 | +0 | +0 | +0
- vol_06: +0 | +0 | +0 | +0 | +0 | +0
- vol_07: +0 | +0 | +0 | +0 | +0 | +0
- vol_08: +0 | +5 | -15 | +0 | +0 | +0
- vol_09: +0 | +0 | +15 | +0 | +0 | +0
- vol_10: +15 | +10 | +0 | +5 | +0 | +15
- vol_11: +0 | +0 | +0 | +0 | +0 | +0
- vol_12: +5 | +0 | +5 | +5 | +5 | -5
- vol_13: +0 | +0 | +5 | +0 | +5 | +0
- vol_14: +0 | -5 | -10 | +0 | +5 | -20
- vol_15: +0 | +5 | +30 | +5 | +20 | +0
- vol_16: +0 | +0 | -10 | +0 | +0 | +0
- vol_17: +0 | +0 | +0 | +0 | +0 | +0
- vol_18: +0 | +0 | +0 | +0 | +0 | +0
- vol_19: +0 | +0 | +0 | +0 | +0 | +0
- vol_20: +0 | +30 | +40 | -5 | +10 | +0
- vol_21: -20 | -10 | +0 | -15 | +15 | +5
- vol_22: +5 | +30 | -5 | -5 | +50 | +10
- vol_23: -5 | +30 | +40 | -100 | +45 | +0
- vol_24: -20 | +15 | +0 | +0 | +0 | -5
- vol_25: +0 | +5 | +20 | +5 | +15 | +0
- vol_26: +0 | +0 | +0 | +0 | +0 | +0
- vol_27: -10 | -15 | +5 | -10 | -10 | -10
- vol_28: +0 | +0 | +0 | +0 | +0 | +0
- vol_29: +0 | +0 | +0 | +0 | +0 | +0
- vol_30: +5 | +10 | +0 | -90 | +15 | +5
- vol_31: -5 | +5 | +5 | -5 | +5 | -15
- vol_32: +10 | +5 | +5 | +10 | +20 | +0
- vol_33: +0 | +0 | +0 | +0 | +0 | +0
- vol_34: +0 | +20 | +55 | -10 | +50 | +0
- vol_35: +5 | +0 | +0 | +0 | +0 | +0
- vol_36: +0 | +0 | +0 | +0 | +0 | +0
- vol_37: +0 | -20 | +0 | +0 | +0 | +0
- vol_38: -5 | +5 | -5 | +0 | +10 | +5
- vol_39: -5 | +0 | +25 | -5 | +0 | +0
- vol_40: +0 | +0 | +0 | +0 | +0 | +0
