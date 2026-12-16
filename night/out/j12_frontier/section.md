<!-- theme: 5 -->
### Success against images: probe pattern × finish × budget (J12)

Probe pattern × finish rule × image budget, all clean, all 40 volumes and every start. Each budget is a true rerun (the controller must return to its best position and stop within the budget).

**Exact success at a 50-image budget / mean images** (5 folds):

| Probe pattern (images to landing) | Sharpness only, full ring | Sharper AND ranker, full ring | Sharper AND ranker, one-sided ring (0.05) | Sharper AND ranker, one-sided ring (0.2) | Sharper AND ranker (0.1) + best diagonal |
|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) (8) | 83.1% / 18.6 | 83.9% / 17.5 | 83.5% / 16.7 | 82.6% / 15.9 | 84.0% / 19.4 |
| +2 focus, ±2 both stigmators (7) | 81.5% / 18.0 | 82.9% / 16.9 | 82.4% / 16.0 | 81.3% / 15.2 | 83.1% / 18.8 |
| ±2 focus, +2 on each stigmator (one-sided) (6) | 78.6% / 17.8 | 79.6% / 16.5 | 79.3% / 15.7 | 78.0% / 14.9 | 80.6% / 18.7 |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) (6) | 77.7% / 17.9 | 78.9% / 16.6 | 78.3% / 15.7 | 76.9% / 15.0 | 80.0% / 18.8 |
| four probes moving all three knobs at once (tetrahedron) (6) | 76.8% / 18.0 | 78.7% / 16.6 | 78.2% / 15.8 | 76.5% / 14.9 | 79.4% / 18.9 |
| +2 on each of the three knobs (5) | 75.8% / 17.4 | 78.2% / 16.0 | 77.8% / 15.1 | 76.1% / 14.3 | 79.0% / 18.4 |
| ±2 focus only (4) | 72.5% / 17.7 | 74.0% / 15.9 | 73.8% / 15.0 | 72.2% / 14.3 | 75.7% / 18.8 |
| current cross plus two diagonal stigmator probes (10) | 83.2% / 20.4 | 84.0% / 19.4 | 83.5% / 18.6 | 82.7% / 17.8 | 84.0% / 21.3 |
| ±2 focus, four diagonal stigmator probes (8) | 82.2% / 18.7 | 82.7% / 17.6 | 82.3% / 16.8 | 81.2% / 16.0 | 82.9% / 19.6 |

**Same, with whole acquisition days held out** (main patterns only):

| Probe pattern (images to landing) | Sharpness only, full ring | Sharper AND ranker, full ring | Sharper AND ranker, one-sided ring (0.05) | Sharper AND ranker, one-sided ring (0.2) | Sharper AND ranker (0.1) + best diagonal |
|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) (8) | 77.7% / 20.1 | 79.1% / 19.0 | 77.9% / 18.2 | 77.4% / 17.7 | 81.0% / 21.1 |
| +2 focus, ±2 both stigmators (7) | 74.9% / 19.9 | 76.7% / 18.5 | 75.5% / 17.7 | 74.8% / 17.1 | 79.1% / 20.9 |
| ±2 focus, +2 on each stigmator (one-sided) (6) | 72.3% / 20.1 | 73.5% / 18.4 | 72.4% / 17.6 | 71.9% / 17.0 | 76.7% / 21.1 |
| four probes moving all three knobs at once (tetrahedron) (6) | 73.1% / 19.2 | 74.3% / 17.8 | 72.9% / 17.0 | 72.3% / 16.4 | 76.9% / 20.1 |

**Best exact success at each image budget** (5 folds; the best cell of a sweep is optimistic):

| Budget (images) | Best | Second | Third | Current cross + sharpness-only ring |
|---|---|---|---|---|
| 12 | 64.2%: +2 focus, ±2 both stigmators; Sharper AND ranker, one-sided ring (0.2) | 63.8%: +2 focus, ±2 both stigmators; Sharper AND ranker, one-sided ring (0.05) | 63.6%: +2 focus, ±2 both stigmators; Sharpness only, full ring | 62.6% |
| 15 | 75.2%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, one-sided ring (0.05) | 74.9%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, full ring | 74.9%: ±2 on focus, stig x, stig y (current); Sharpness only, full ring | 74.9% |
| 20 | 81.2%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, full ring | 81.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 81.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, one-sided ring (0.05) | 80.6% |
| 25 | 83.3%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 83.3%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, full ring | 83.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker, one-sided ring (0.05) | 82.6% |
| 30 | 83.9%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 83.8%: current cross plus two diagonal stigmator probes; Sharper AND ranker, full ring | 83.8%: current cross plus two diagonal stigmator probes; Sharper AND ranker (0.1) + best diagonal | 82.9% |
| 50 | 84.0%: current cross plus two diagonal stigmator probes; Sharper AND ranker, full ring | 84.0%: ±2 on focus, stig x, stig y (current); Sharper AND ranker (0.1) + best diagonal | 84.0%: current cross plus two diagonal stigmator probes; Sharper AND ranker (0.1) + best diagonal | 83.1% |

**Success against budget for the current cross and the cheapest useful patterns** (finish: sharper AND ranker, one-sided ring 0.05):

| Probe pattern | 12 images | 15 images | 20 images | 25 images | 30 images | 50 images |
|---|---|---|---|---|---|---|
| ±2 on focus, stig x, stig y (current) | 61.8% | 75.2% | 81.0% | 83.0% | 83.4% | 83.5% |
| +2 focus, ±2 both stigmators | 63.8% | 74.6% | 80.4% | 81.9% | 82.3% | 82.4% |
| ±2 focus, +2 on each stigmator (one-sided) | 61.3% | 71.6% | 77.2% | 78.8% | 79.2% | 79.3% |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | 59.8% | 70.1% | 76.0% | 77.6% | 78.2% | 78.3% |
| four probes moving all three knobs at once (tetrahedron) | 59.8% | 69.9% | 76.1% | 77.7% | 78.0% | 78.2% |
| +2 on each of the three knobs | 61.3% | 70.3% | 75.6% | 77.3% | 77.6% | 77.8% |
| ±2 focus only | 56.2% | 66.7% | 71.8% | 73.2% | 73.6% | 73.8% |
| current cross plus two diagonal stigmator probes | 44.2% | 68.1% | 79.6% | 82.5% | 83.4% | 83.5% |
| ±2 focus, four diagonal stigmator probes | 60.4% | 73.4% | 79.7% | 81.7% | 82.2% | 82.3% |

**Weak 8 / other 32 at 50 images** for the current cross under each finish: Sharpness only, full ring: 47.4% / 95.2%; Sharper AND ranker, full ring: 44.7% / 97.2%; Sharper AND ranker, one-sided ring (0.05): 44.9% / 96.7%; Sharper AND ranker, one-sided ring (0.2): 44.8% / 95.5%; Sharper AND ranker (0.1) + best diagonal: 43.9% / 97.6%.

**Does a cheaper probe stage pay?** Paired against the current cross with the same finish (sharper AND ranker, one-sided ring 0.05), 50-image budget:

| Probe pattern | Probe images saved (−) or added (+) | Change in exact success, points (95% interval) | Net change in mean images (95% interval) |
|---|---|---|---|
| +2 focus, ±2 both stigmators | -1 | -1.1 (-1.9 to -0.5) | -0.64 (-0.89 to -0.35) |
| ±2 focus, +2 on each stigmator (one-sided) | -2 | -4.2 (-6.5 to -2.3) | -0.99 (-1.23 to -0.71) |
| ±2 focus, two diagonal stigmator probes (+2,+2) and (−2,−2) | -2 | -5.2 (-7.7 to -3.0) | -0.91 (-1.14 to -0.67) |
| four probes moving all three knobs at once (tetrahedron) | -2 | -5.3 (-8.3 to -2.9) | -0.90 (-1.15 to -0.61) |
| +2 on each of the three knobs | -3 | -5.8 (-8.4 to -3.5) | -1.53 (-1.80 to -1.20) |
| ±2 focus only | -4 | -9.8 (-14.2 to -5.8) | -1.60 (-2.03 to -1.16) |
| current cross plus two diagonal stigmator probes | 2 | -0.0 (-0.5 to +0.5) | +1.90 (+1.85 to +1.94) |
| ±2 focus, four diagonal stigmator probes | 0 | -1.3 (-2.1 to -0.5) | +0.14 (+0.07 to +0.21) |

If the net change in images is smaller than the probe images saved, the finish is paying back part of the saving.

