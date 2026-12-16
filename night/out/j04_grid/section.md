<!-- theme: 4 -->
### Finish rules on identical episodes (J04)

All rows use the same clean jump (six probes at ±2) and differ only in the finish. "Days held out" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**

**Acceptance rule (when is a neighbour taken as better)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND pair check above 0.05 | 80.8% | 74.9% | 39.1% | 95.0% | 18.06 | 80.2% | +1.1 (-0.8 to +3.3) | +0.11 |
| Sharper AND pair check above 0.1 | 80.9% | 74.9% | 37.6% | 95.6% | 17.96 | 80.2% | +1.2 (-0.4 to +3.2) | +0.01 |
| Sharper AND pair check above 0.3 | 79.5% | 73.4% | 38.0% | 93.5% | 17.70 | 78.8% | -0.3 (-1.5 to +0.7) | -0.26 |
| Sharper AND pair check above 0.4 | 78.4% | 72.1% | 37.6% | 92.3% | 17.53 | 77.8% | -1.3 (-3.7 to +0.7) | -0.43 |
| Sharper AND pair check above 0.5 | 77.0% | 72.4% | 37.1% | 90.6% | 17.30 | 76.4% | -2.8 (-6.2 to +0.2) | -0.65 |
| Sharper only (no pair check) | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Pair check only, above 0.5 (ignores sharpness) | 69.6% | 68.3% | 28.3% | 83.6% | 18.01 | 68.8% | -10.1 (-20.8 to -1.0) | +0.06 |
| Neighbour order fixed instead of guided by the jump residual | 79.9% | 75.2% | 36.7% | 94.6% | 17.96 | 79.4% | +0.1 (-0.9 to +1.1) | +0.01 |

**Other clean comparison scores**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Score = high-band minus low-band power, no pair check | 63.1% | 54.8% | 25.9% | 75.7% | 18.93 | 62.3% | -16.6 (-28.7 to -5.6) | +0.97 |
| Score = high-band minus low-band power, with pair check 0.2 | 69.8% | 61.5% | 29.4% | 83.5% | 17.12 | 69.2% | -9.9 (-17.5 to -3.4) | -0.84 |
| Score = upper-band minus mid-band power, no pair check | 49.5% | 39.7% | 22.8% | 58.5% | 21.93 | 49.5% | -30.3 (-44.6 to -15.9) | +3.97 |
| Score = upper-band minus mid-band power, with pair check 0.2 | 59.5% | 48.5% | 21.6% | 72.4% | 16.71 | 59.5% | -20.2 (-29.7 to -11.3) | -1.24 |
| Score = high-band power over noise, no pair check | 65.8% | 59.8% | 37.2% | 75.5% | 17.38 | 64.9% | -14.0 (-26.0 to -3.1) | -0.58 |
| Score = high-band power over noise, with pair check 0.2 | 72.5% | 65.6% | 34.3% | 85.5% | 17.19 | 71.6% | -7.2 (-16.0 to -0.1) | -0.77 |
| Score = spectral cut-off, no pair check | 52.0% | 40.4% | 40.5% | 56.0% | 16.84 | 51.9% | -27.7 (-40.9 to -14.2) | -1.12 |
| Score = spectral cut-off, with pair check 0.2 | 58.2% | 46.7% | 32.5% | 67.0% | 16.56 | 57.9% | -21.5 (-31.8 to -11.8) | -1.40 |
| Score = normalised variance + half the band ratio, no pair check | 73.4% | 68.4% | 39.6% | 84.9% | 18.89 | 72.6% | -6.3 (-16.9 to +3.0) | +0.94 |
| Score = normalised variance + half the band ratio, with pair check 0.2 | 76.3% | 70.1% | 31.4% | 91.6% | 17.55 | 75.6% | -3.4 (-8.8 to +0.6) | -0.41 |

**Adding diagonal (two-knob) checks after the ring**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Full ring, then test the best 1 two-knob diagonals; pair check 0.2 | 80.8% | 76.2% | 37.8% | 95.4% | 19.63 | 80.0% | +1.1 (+0.2 to +2.3) | +1.67 |
| Full ring, then test the best 2 two-knob diagonals; pair check 0.2 | 81.1% | 76.8% | 37.8% | 95.8% | 20.78 | 80.3% | +1.4 (+0.2 to +2.8) | +2.82 |
| Full ring, then test the best 4 two-knob diagonals; pair check 0.2 | 81.9% | 78.2% | 40.2% | 96.1% | 23.15 | 80.8% | +2.2 (+0.6 to +4.2) | +5.19 |
| Full ring, then test the best all two-knob diagonals; pair check 0.2 | 82.0% | 78.6% | 40.2% | 96.2% | 29.80 | 80.9% | +2.3 (+0.7 to +4.3) | +11.84 |
| Full ring, then test the best 1 two- and three-knob diagonals; pair check 0.2 | 80.8% | 76.3% | 37.8% | 95.4% | 19.63 | 80.0% | +1.1 (+0.2 to +2.3) | +1.67 |
| Full ring, then test the best 2 two- and three-knob diagonals; pair check 0.2 | 81.2% | 76.9% | 38.2% | 95.8% | 20.77 | 80.4% | +1.5 (+0.3 to +3.0) | +2.81 |
| Full ring, then test the best 4 two- and three-knob diagonals; pair check 0.2 | 81.7% | 77.8% | 39.4% | 96.1% | 22.97 | 80.7% | +2.0 (+0.6 to +3.7) | +5.02 |
| Full ring, then test the best all two- and three-knob diagonals; pair check 0.2 | 82.1% | 78.7% | 40.6% | 96.2% | 37.02 | 80.9% | +2.4 (+0.8 to +4.4) | +19.06 |
| Full ring, then best 2 two-knob diagonals; sharper only | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Full ring, then best 4 two-knob diagonals; sharper only | 85.0% | 81.7% | 48.8% | 97.3% | 22.91 | 84.3% | +5.3 (+1.1 to +10.3) | +4.95 |
| Full ring, then best all two-knob diagonals; sharper only | 85.1% | 82.3% | 48.8% | 97.5% | 29.54 | 84.4% | +5.4 (+1.2 to +10.4) | +11.58 |

**One-sided ring: one image per axis when the model is sure**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.02 | 79.7% | 73.0% | 37.9% | 93.9% | 17.55 | 79.0% | -0.1 (-0.4 to +0.1) | -0.41 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.05 | 79.7% | 73.1% | 37.9% | 94.0% | 17.15 | 79.1% | -0.0 (-0.3 to +0.2) | -0.81 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.1 | 79.0% | 73.3% | 37.8% | 93.1% | 16.69 | 78.5% | -0.7 (-1.9 to +0.1) | -1.27 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.2 | 78.6% | 73.1% | 37.3% | 92.7% | 16.33 | 78.1% | -1.1 (-2.4 to -0.0) | -1.63 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.35 | 78.5% | 72.8% | 37.6% | 92.4% | 15.88 | 78.0% | -1.3 (-2.6 to -0.0) | -2.08 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.5 | 78.3% | 71.4% | 38.2% | 91.9% | 15.61 | 77.8% | -1.5 (-3.2 to +0.0) | -2.35 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < always | 65.2% | 47.1% | 32.7% | 76.2% | 13.63 | 65.2% | -14.6 (-22.6 to -8.9) | -4.32 |

**Skipping the finish when the jump is confident**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Stop at the landing without checking when the jump's rounding residual < 0.05 | 79.7% | 74.2% | 37.7% | 94.0% | 17.94 | 79.0% | -0.0 (-0.1 to -0.0) | -0.01 |
| Stop at the landing without checking when the jump's rounding residual < 0.1 | 79.4% | 74.0% | 37.7% | 93.6% | 17.87 | 78.7% | -0.3 (-0.5 to -0.2) | -0.09 |
| Stop at the landing without checking when the jump's rounding residual < 0.15 | 78.7% | 73.1% | 37.4% | 92.8% | 17.67 | 78.0% | -1.0 (-1.3 to -0.8) | -0.29 |
| Stop at the landing without checking when the jump's rounding residual < 0.2 | 77.2% | 71.2% | 36.7% | 90.9% | 17.29 | 76.5% | -2.6 (-3.2 to -2.0) | -0.66 |
| Stop at the landing without checking when the jump's rounding residual < 0.25 | 74.4% | 67.8% | 35.6% | 87.6% | 16.65 | 73.8% | -5.3 (-6.5 to -4.3) | -1.30 |
| Stop at the landing without checking when the jump's rounding residual < 0.3 | 70.3% | 62.6% | 34.0% | 82.6% | 15.74 | 69.7% | -9.4 (-11.3 to -7.6) | -2.22 |
| Stop at the landing without checking when the jump's rounding residual < 0.4 | 55.3% | 44.9% | 28.4% | 64.5% | 12.71 | 55.0% | -24.4 (-28.8 to -19.8) | -5.25 |

**Combinations**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Confident-stop 0.15 + one-sided ring 0.05 | 78.7% | 72.0% | 37.5% | 92.7% | 16.89 | 78.1% | -1.0 (-1.5 to -0.7) | -1.06 |
| Confident-stop 0.15 + one-sided ring 0.2 | 77.6% | 72.0% | 37.0% | 91.5% | 16.10 | 77.1% | -2.1 (-3.6 to -0.9) | -1.86 |
| Confident-stop 0.25 + one-sided ring 0.05 | 74.4% | 66.7% | 35.8% | 87.6% | 15.97 | 73.8% | -5.3 (-6.5 to -4.2) | -1.98 |
| Confident-stop 0.25 + one-sided ring 0.2 | 73.6% | 66.7% | 35.3% | 86.6% | 15.27 | 73.1% | -6.2 (-8.1 to -4.6) | -2.68 |
| One-sided ring 0.05 + best 2 two-knob diagonals | 81.0% | 75.9% | 38.0% | 95.6% | 19.92 | 80.3% | +1.2 (+0.3 to +2.5) | +1.96 |
| One-sided ring 0.05 + pair check 0.4 | 78.5% | 71.2% | 37.7% | 92.3% | 16.66 | 77.9% | -1.3 (-3.6 to +0.8) | -1.30 |
| One-sided ring 0.2 + best 2 two-knob diagonals | 80.2% | 76.0% | 37.4% | 94.8% | 19.23 | 79.6% | +0.5 (-0.9 to +1.9) | +1.27 |
| One-sided ring 0.2 + pair check 0.4 | 77.4% | 71.1% | 37.1% | 91.1% | 15.87 | 77.0% | -2.3 (-5.0 to +0.0) | -2.09 |
| Pair check 0.4 + best 2 two-knob diagonals | 79.9% | 74.7% | 37.7% | 94.3% | 20.68 | 79.3% | +0.2 (-2.3 to +2.6) | +2.72 |

**Oracles (not controllers: they show what is possible)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| ORACLE score (true distance), full ring: best any six-neighbour ring can do | 100.0% | 100.0% | 100.0% | 100.0% | 17.67 | 97.2% | +20.3 (+10.6 to +31.3) | -0.29 |
| ORACLE score, ring + all two-knob diagonals | 100.0% | 100.0% | 100.0% | 100.0% | 28.20 | 97.2% | +20.3 (+10.6 to +31.3) | +10.24 |
| ORACLE score, ring + all diagonals | 100.0% | 100.0% | 100.0% | 100.0% | 35.85 | 97.2% | +20.3 (+10.6 to +31.3) | +17.90 |
| No finish at all: stop where the jump lands | 29.2% | 14.2% | 17.4% | 33.3% | 8.00 | 29.2% | -50.5 (-59.2 to -41.4) | -9.96 |

**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Stop at the landing without checking when the jump's rounding residual < 0.4 | 55.3% | 44.9% | 28.4% | 64.5% | 12.71 | 55.0% | -24.4 (-28.8 to -19.8) | -5.25 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < always | 65.2% | 47.1% | 32.7% | 76.2% | 13.63 | 65.2% | -14.6 (-22.6 to -8.9) | -4.32 |
| Confident-stop 0.25 + one-sided ring 0.2 | 73.6% | 66.7% | 35.3% | 86.6% | 15.27 | 73.1% | -6.2 (-8.1 to -4.6) | -2.68 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.5 | 78.3% | 71.4% | 38.2% | 91.9% | 15.61 | 77.8% | -1.5 (-3.2 to +0.0) | -2.35 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.35 | 78.5% | 72.8% | 37.6% | 92.4% | 15.88 | 78.0% | -1.3 (-2.6 to -0.0) | -2.08 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.2 | 78.6% | 73.1% | 37.3% | 92.7% | 16.33 | 78.1% | -1.1 (-2.4 to -0.0) | -1.63 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.1 | 79.0% | 73.3% | 37.8% | 93.1% | 16.69 | 78.5% | -0.7 (-1.9 to +0.1) | -1.27 |
| One-sided ring: skip the opposite neighbour when P(optimum on other side) < 0.05 | 79.7% | 73.1% | 37.9% | 94.0% | 17.15 | 79.1% | -0.0 (-0.3 to +0.2) | -0.81 |
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Neighbour order fixed instead of guided by the jump residual | 79.9% | 75.2% | 36.7% | 94.6% | 17.96 | 79.4% | +0.1 (-0.9 to +1.1) | +0.01 |
| Sharper AND pair check above 0.1 | 80.9% | 74.9% | 37.6% | 95.6% | 17.96 | 80.2% | +1.2 (-0.4 to +3.2) | +0.01 |
| Sharper only (no pair check) | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Full ring, then best 2 two-knob diagonals; sharper only | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Full ring, then best 4 two-knob diagonals; sharper only | 85.0% | 81.7% | 48.8% | 97.3% | 22.91 | 84.3% | +5.3 (+1.1 to +10.3) | +4.95 |
| Full ring, then best all two-knob diagonals; sharper only | 85.1% | 82.3% | 48.8% | 97.5% | 29.54 | 84.4% | +5.4 (+1.2 to +10.4) | +11.58 |

**Reading the oracles.** With a perfect comparison score the six-neighbour ring reaches 100.0% at 17.67 images. The gap between that and the clean reference (79.7%) is what a better *score* could gain; what the oracle still loses is the *procedure* (budget and area limits). The diagonal oracle rows show whether diagonal moves are needed at all when the score is right.

