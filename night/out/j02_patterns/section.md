<!-- theme: 2 -->
### Probe patterns: fewer probes, one-sided probes, bigger steps, combined moves (J02)

Each pattern below is the set of probe images taken around the start before the jump. "Images to landing" counts the start, the probes and the landing image. All models are clean and trained per fold; the finish is the unchanged clean six-neighbour ring, so differences come from the probe stage only.

**Where the jump lands.** Step-3 probes can fall outside the allowed area from an edge start, which ends the episode; "probes legal" is the share of starts where that does not happen, and the accuracy columns are for those starts only.

| Probe pattern | Images to landing | Probes legal | Lands exactly | Within 1 step | Within 2 steps | Focus exact | Stig x exact | Stig y exact |
|---|---|---|---|---|---|---|---|---|
| +2 focus only | 3 | 100.0% | 5.9% | 52.8% | 81.4% | 49% | 31% | 31% |
| ±2 focus only | 4 | 100.0% | 8.4% | 61.5% | 87.0% | 61% | 34% | 33% |
| +2 focus, two diagonal stigmator probes | 5 | 100.0% | 14.9% | 71.8% | 90.8% | 56% | 45% | 44% |
| +2 on each of the three knobs | 5 | 100.0% | 15.8% | 72.5% | 90.9% | 56% | 47% | 46% |
| four probes moving all three knobs at once (tetrahedron) | 6 | 100.0% | 18.9% | 75.5% | 93.0% | 58% | 50% | 49% |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 6 | 100.0% | 17.9% | 75.9% | 92.5% | 64% | 48% | 45% |
| ±2 on both stigmators, no focus probe | 6 | 100.0% | 19.6% | 77.1% | 93.4% | 45% | 59% | 60% |
| ±2 focus, +2 on each stigmator (one-sided) | 6 | 100.0% | 18.7% | 77.1% | 93.0% | 64% | 49% | 48% |
| ±2 focus, −2 on each stigmator (one-sided) | 6 | 100.0% | 19.3% | 77.0% | 93.1% | 64% | 49% | 49% |
| +2 focus, ±2 both stigmators | 7 | 100.0% | 25.4% | 83.5% | 95.7% | 58% | 60% | 60% |
| ±2 focus, ±2 stig x, +2 stig y | 7 | 100.0% | 23.2% | 81.5% | 95.1% | 64% | 60% | 49% |
| ±2 on focus, stig x, stig y (current) | 8 | 100.0% | 29.2% | 86.2% | 96.9% | 65% | 61% | 60% |
| ±2 focus, four diagonal stigmator probes | 8 | 100.0% | 26.5% | 85.7% | 96.6% | 65% | 57% | 57% |
| ±1 on all three knobs | 8 | 100.0% | 15.0% | 71.6% | 91.3% | 55% | 47% | 47% |
| ±2 focus, ±1 both stigmators | 8 | 100.0% | 18.3% | 76.0% | 93.0% | 64% | 49% | 48% |
| ±2 focus, ±3 both stigmators | 8 | 59.5% | 37.9% | 91.7% | 97.9% | 67% | 68% | 69% |
| ±3 focus, ±2 both stigmators | 8 | 77.1% | 34.4% | 89.4% | 98.0% | 71% | 64% | 63% |
| ±3 on all three knobs | 8 | 46.0% | 45.2% | 94.4% | 99.2% | 73% | 72% | 71% |
| current cross plus two diagonal stigmator probes | 10 | 100.0% | 30.2% | 86.5% | 97.0% | 66% | 61% | 61% |

**End to end with the same finish** (all starts; an illegal probe counts as a failure). The last column is the paired difference in exact success against the current cross, resampling volumes.

| Probe pattern | Images to landing | Exact success (50) | Weak 8 | Other 32 | Mean images | Left area | Exact success (25 budget) | Change vs current cross, points (95% interval) |
|---|---|---|---|---|---|---|---|---|
| +2 focus only | 3 | 66.5% | 16.4% | 83.5% | 16.24 | 0.5% | 65.4% | -13.3 (-18.3 to -8.7) |
| ±2 focus only | 4 | 69.7% | 19.7% | 86.7% | 16.21 | 0.2% | 69.1% | -10.0 (-14.2 to -6.2) |
| +2 focus, two diagonal stigmator probes | 5 | 72.7% | 24.9% | 88.9% | 16.41 | 0.4% | 71.8% | -7.0 (-9.8 to -4.4) |
| +2 on each of the three knobs | 5 | 73.0% | 24.9% | 89.4% | 16.27 | 0.1% | 72.4% | -6.7 (-9.6 to -4.2) |
| four probes moving all three knobs at once (tetrahedron) | 6 | 73.9% | 25.8% | 90.3% | 16.94 | 0.1% | 73.3% | -5.8 (-8.8 to -3.4) |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 6 | 74.4% | 25.8% | 90.9% | 16.90 | 0.0% | 73.6% | -5.4 (-8.0 to -3.1) |
| ±2 on both stigmators, no focus probe | 6 | 76.1% | 31.8% | 91.2% | 17.00 | 0.7% | 75.2% | -3.6 (-5.6 to -1.7) |
| ±2 focus, +2 on each stigmator (one-sided) | 6 | 75.4% | 28.7% | 91.2% | 16.87 | 0.0% | 74.7% | -4.4 (-6.5 to -2.5) |
| ±2 focus, −2 on each stigmator (one-sided) | 6 | 76.0% | 29.2% | 92.0% | 16.77 | 0.0% | 75.4% | -3.7 (-5.4 to -2.0) |
| +2 focus, ±2 both stigmators | 7 | 78.2% | 35.0% | 92.9% | 17.26 | 0.4% | 77.5% | -1.6 (-2.6 to -0.7) |
| ±2 focus, ±2 stig x, +2 stig y | 7 | 77.6% | 33.2% | 92.7% | 17.46 | 0.0% | 77.0% | -2.1 (-3.5 to -1.0) |
| ±2 on focus, stig x, stig y (current) | 8 | 79.7% | 37.7% | 94.0% | 17.96 | 0.0% | 79.0% | reference |
| ±2 focus, four diagonal stigmator probes | 8 | 78.5% | 34.1% | 93.6% | 18.04 | 0.0% | 77.8% | -1.2 (-2.2 to -0.4) |
| ±1 on all three knobs | 8 | 74.0% | 26.9% | 90.0% | 19.37 | 0.1% | 72.4% | -5.8 (-8.2 to -3.6) |
| ±2 focus, ±1 both stigmators | 8 | 75.2% | 27.9% | 91.2% | 18.87 | 0.0% | 74.0% | -4.6 (-6.6 to -2.8) |
| ±2 focus, ±3 both stigmators | 8 | 48.8% | 26.2% | 56.5% | 12.56 | 40.5% | 48.5% | -30.9 (-35.6 to -26.3) |
| ±3 focus, ±2 both stigmators | 8 | 62.7% | 31.8% | 73.2% | 14.18 | 22.9% | 62.5% | -17.0 (-19.8 to -14.2) |
| ±3 on all three knobs | 8 | 38.6% | 23.9% | 43.7% | 10.14 | 54.0% | 38.5% | -41.1 (-47.3 to -34.7) |
| current cross plus two diagonal stigmator probes | 10 | 79.6% | 37.5% | 94.0% | 19.84 | 0.0% | 78.7% | -0.1 (-0.5 to +0.3) |

A pattern that saves probe images but lands worse makes the finish longer; "Mean images" is the net effect.

**By how distorted the start image looks** (ellipticity of the start image's spectrum, quartiles; quartile 1 = least elongated). Each cell: exact success / mean images.

| Start ellipticity | ±2 on focus, stig x, stig y (current) | +2 focus only | ±2 focus, +2 on each stigmator (one-sided) | +2 focus, ±2 both stigmators | ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | four probes moving all three knobs at once (tetrahedron) | ±2 focus only | ±2 focus, ±3 both stigmators | ±3 on all three knobs |
|---|---|---|---|---|---|---|---|---|---|
| Quartile 1 | 78.6% / 18.1 | 66.2% / 16.6 | 73.6% / 17.3 | 77.5% / 17.6 | 73.1% / 17.4 | 73.6% / 17.4 | 68.1% / 16.5 | 50.7% / 12.7 | 36.8% / 9.7 |
| Quartile 2 | 78.0% / 17.8 | 65.9% / 16.2 | 72.9% / 16.7 | 77.5% / 17.1 | 72.2% / 16.9 | 72.7% / 16.9 | 68.0% / 16.1 | 51.1% / 12.7 | 39.9% / 10.1 |
| Quartile 3 | 77.5% / 18.0 | 63.4% / 15.9 | 72.8% / 16.7 | 74.9% / 17.2 | 72.0% / 16.7 | 71.4% / 16.7 | 67.7% / 15.9 | 48.9% / 13.1 | 40.3% / 10.8 |
| Quartile 4 | 84.9% / 17.9 | 70.3% / 16.2 | 82.0% / 16.7 | 82.7% / 17.1 | 80.2% / 16.7 | 77.8% / 16.7 | 75.1% / 16.4 | 44.6% / 11.8 | 37.6% / 10.0 |

**By true distance of the start from the optimum** (largest offset on any axis; not known to the controller, shown to see where each pattern breaks). Each cell: exact success / mean images.

| Start distance | ±2 on focus, stig x, stig y (current) | +2 focus only | ±2 focus, +2 on each stigmator (one-sided) | +2 focus, ±2 both stigmators | ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | four probes moving all three knobs at once (tetrahedron) | ±2 focus only | ±2 focus, ±3 both stigmators | ±3 on all three knobs |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 83.8% / 16.0 | 78.4% / 14.1 | 79.9% / 14.8 | 85.8% / 15.2 | 80.3% / 14.6 | 81.0% / 14.7 | 78.0% / 13.8 | 84.1% / 16.0 | 85.4% / 16.0 |
| 2 | 82.6% / 16.6 | 74.5% / 14.5 | 80.0% / 15.6 | 81.7% / 16.0 | 79.2% / 15.5 | 78.2% / 15.5 | 76.1% / 14.6 | 86.5% / 16.5 | 89.6% / 16.3 |
| 3 | 84.7% / 17.0 | 73.2% / 15.2 | 81.1% / 15.8 | 83.0% / 16.3 | 80.1% / 16.1 | 79.3% / 16.1 | 76.5% / 15.2 | 62.2% / 14.1 | 56.4% / 12.7 |
| 4 | 76.9% / 18.3 | 60.5% / 16.9 | 71.0% / 17.2 | 74.8% / 17.6 | 69.9% / 17.2 | 69.7% / 17.3 | 64.4% / 16.9 | 23.7% / 9.6 | 4.2% / 5.8 |
| 5 | 55.4% / 28.1 | 31.9% / 25.6 | 52.2% / 28.0 | 53.4% / 27.2 | 50.2% / 27.0 | 50.9% / 27.1 | 38.7% / 25.7 | 14.7% / 11.6 | 0.0% / 4.2 |

**Choosing the pattern from the start image.** Policy: if the start image's ellipticity is above (or below) a cut, use pattern A, otherwise the current cross. Cuts are quartile boundaries of start ellipticity. This is exploratory: several policies were tried on the evaluation data.

| Pattern A | Used when the start image is in the | Exact success | Mean images | Success change (points) | Images change |
|---|---|---|---|---|---|
| ±2 focus, +2 on each stigmator (one-sided) | most elongated quarter | 79.0% | 17.66 | -0.7 | -0.30 |
| ±2 focus, +2 on each stigmator (one-sided) | most elongated half | 77.8% | 17.35 | -1.9 | -0.60 |
| ±2 focus, +2 on each stigmator (one-sided) | least elongated quarter | 78.5% | 17.75 | -1.2 | -0.21 |
| ±2 focus, +2 on each stigmator (one-sided) | least elongated half | 77.2% | 17.48 | -2.5 | -0.48 |
| +2 focus, ±2 both stigmators | most elongated quarter | 79.2% | 17.76 | -0.5 | -0.20 |
| +2 focus, ±2 both stigmators | most elongated half | 78.5% | 17.56 | -1.2 | -0.40 |
| +2 focus, ±2 both stigmators | least elongated quarter | 79.5% | 17.82 | -0.3 | -0.14 |
| +2 focus, ±2 both stigmators | least elongated half | 79.4% | 17.65 | -0.4 | -0.30 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | most elongated quarter | 78.6% | 17.64 | -1.2 | -0.32 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | most elongated half | 77.2% | 17.31 | -2.6 | -0.64 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | least elongated quarter | 78.4% | 17.76 | -1.4 | -0.19 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | least elongated half | 76.9% | 17.54 | -2.8 | -0.41 |
| four probes moving all three knobs at once (tetrahedron) | most elongated quarter | 78.0% | 17.64 | -1.8 | -0.31 |
| four probes moving all three knobs at once (tetrahedron) | most elongated half | 76.4% | 17.34 | -3.3 | -0.62 |
| four probes moving all three knobs at once (tetrahedron) | least elongated quarter | 78.5% | 17.77 | -1.2 | -0.18 |
| four probes moving all three knobs at once (tetrahedron) | least elongated half | 77.2% | 17.56 | -2.5 | -0.40 |
| ±2 focus only | most elongated quarter | 77.3% | 17.57 | -2.4 | -0.38 |
| ±2 focus only | most elongated half | 74.8% | 17.04 | -4.9 | -0.91 |
| ±2 focus only | least elongated quarter | 77.1% | 17.55 | -2.6 | -0.41 |
| ±2 focus only | least elongated half | 74.6% | 17.12 | -5.1 | -0.84 |
| ±2 focus, ±3 both stigmators | most elongated quarter | 69.7% | 16.43 | -10.1 | -1.53 |
| ±2 focus, ±3 both stigmators | most elongated half | 62.5% | 15.22 | -17.2 | -2.74 |
| ±2 focus, ±3 both stigmators | least elongated quarter | 72.8% | 16.59 | -7.0 | -1.37 |
| ±2 focus, ±3 both stigmators | least elongated half | 66.0% | 15.30 | -13.7 | -2.66 |
| ±3 on all three knobs | most elongated quarter | 67.9% | 15.98 | -11.8 | -1.98 |
| ±3 on all three knobs | most elongated half | 58.6% | 14.17 | -21.1 | -3.78 |
| ±3 on all three knobs | least elongated quarter | 69.3% | 15.84 | -10.4 | -2.12 |
| ±3 on all three knobs | least elongated half | 59.8% | 13.92 | -20.0 | -4.04 |
| ±3 focus, ±2 both stigmators | most elongated quarter | 74.5% | 17.05 | -5.2 | -0.91 |
| ±3 focus, ±2 both stigmators | most elongated half | 70.8% | 16.17 | -9.0 | -1.79 |
| ±3 focus, ±2 both stigmators | least elongated quarter | 75.6% | 16.94 | -4.1 | -1.02 |
| ±3 focus, ±2 both stigmators | least elongated half | 71.7% | 15.97 | -8.0 | -1.99 |

Upper bound for any pattern-choosing rule: if an oracle picked, per episode, the cheapest pattern that succeeds among those in the first table, success would be 90.7% at 14.01 images.

