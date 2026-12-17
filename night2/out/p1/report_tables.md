## Headline (cv5, all 40 volumes, 25,346 starts)

| Evaluator | exact | mean images | p90 | within 1 | within 2 | <=10 | <=12 | <=15 | <=20 | <=25 |
|---|---|---|---|---|---|---|---|---|---|---|
| real_v3 | 85.22% | 17.851 | 24 | 89.0% | 93.4% | 0.0% | 0.0% | 45.9% | 77.2% | 83.1% |
| rep_v3 | 85.22% | 17.851 | 24 | 89.0% | 93.4% | 0.0% | 0.0% | 45.9% | 77.2% | 83.1% |
| real_ro | 87.19% | 16.553 | 19 | 90.4% | 93.7% | 0.0% | 0.0% | 46.5% | 86.0% | 87.1% |
| rep_ro | 87.19% | 16.553 | 19 | 90.4% | 93.7% | 0.0% | 0.0% | 46.5% | 86.0% | 87.1% |

Budget columns: success with at most that many images, read off the 50-image run (truncation, a lower bound of a rerun).
- real_v3 vs rep_v3: charged positions identical move by move in 100.00% of episodes; episodes with different image count 0, different outcome 0
- real_ro vs rep_ro: charged positions identical move by move in 100.00% of episodes; episodes with different image count 0, different outcome 0

## Images by purpose (mean per episode; share of episodes with at least one)

| Part | rep_v3 | rep_ro |
|---|---|---|
| start | 1.000 (100.0%) | 1.000 (100.0%) |
| probe | 6.000 (100.0%) | 6.000 (100.0%) |
| landing | 0.990 (99.0%) | 0.990 (99.0%) |
| acc | 1.507 (67.8%) | 1.449 (67.7%) |
| rej | 7.355 (100.0%) | 6.114 (100.0%) |
| left | 0.000 (0.0%) | 0.000 (0.0%) |
| ret | 1.000 (100.0%) | 1.000 (100.0%) |
| total | 17.851 | 16.553 |

Ledger adds up to the image count in every episode (checked).

## By landing distance (rep_ro; L1 steps from landing to optimum)

| Landing | share | images | acc | rej | ret | exact | floor walk | floor path | floor confirm |
|---|---|---|---|---|---|---|---|---|---|
| exact | 31.3% | 15.13 | 0.14 | 6.00 | 1.00 | 97.3% | 7.99 | 8.13 | 15.02 |
| 1 off | 34.8% | 16.07 | 1.23 | 5.85 | 1.00 | 93.2% | 8.99 | 9.22 | 15.13 |
| 2 off | 19.2% | 17.42 | 2.25 | 6.18 | 1.00 | 82.5% | 9.99 | 10.24 | 16.21 |
| 3+ off | 14.7% | 19.60 | 3.71 | 6.90 | 1.00 | 57.4% | 12.02 | 11.70 | 17.67 |
| all | 100.0% | 16.55 | 1.45 | 6.11 | 1.00 | 87.2% | 9.31 | 9.44 | 15.68 |

## Free comparisons and repeats

- rep_v3: landing on an already imaged position 1.03% of episodes (not charged); neighbour compared from a stored image (start or probe): 0.100 per episode, in 8.5% of episodes (394 led to a move); charged images at an already imaged position other than the final return: 0
- rep_ro: landing on an already imaged position 1.03% of episodes (not charged); neighbour compared from a stored image (start or probe): 0.144 per episode, in 12.1% of episodes (605 led to a move); charged images at an already imaged position other than the final return: 0

- Hypothetical 'return to B after every rejected check': 21.68 images, 87.19% exact (+5.13 images vs rep_ro).
- Final return charged in 100.0% of episodes (rep_ro); it is required: stop() scores the position the microscope is at.

## Splits (rep_ro)

- raster vol_01-13: reorder 98.4% / 15.66 (p90 18); v3 98.3% / 16.07
- outward vol_14-40: reorder 84.8% / 16.74 (p90 20); v3 82.4% / 18.23
- choosing days: reorder 90.7% / 16.15 (p90 18); v3 88.2% / 17.51
