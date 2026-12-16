<!-- theme: 4 -->
### Finish rules, second round: combining the first round's winners (J04b)

Chosen after seeing the first round, so even more exploratory. The days-held-out column is the safer guide.

All rows use the same clean jump (six probes at ±2) and differ only in the finish. "Days held out" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**

**Acceptance rule (when is a neighbour taken as better)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only, full ring | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |

**Adding diagonal (two-knob) checks after the ring**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only + best 1 two-knob diagonals | 84.1% | 79.8% | 47.5% | 96.5% | 19.72 | 83.5% | +4.4 (+0.2 to +9.6) | +1.76 |
| Sharper only + best 2 two-knob diagonals | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Sharper only + best 3 two-knob diagonals | 84.7% | 81.1% | 48.1% | 97.2% | 21.81 | 84.0% | +5.0 (+0.8 to +10.1) | +3.85 |
| Sharper only + best 4 two-knob diagonals | 85.0% | 81.7% | 48.8% | 97.3% | 22.91 | 84.3% | +5.3 (+1.1 to +10.3) | +4.95 |
| Sharper only + best 6 two-knob diagonals | 85.0% | 82.1% | 48.8% | 97.4% | 24.96 | 84.3% | +5.3 (+1.2 to +10.3) | +7.01 |

**One-sided ring: one image per axis when the model is sure**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.02) | 82.7% | 76.2% | 47.6% | 94.7% | 18.07 | 82.2% | +3.0 (-0.9 to +7.9) | +0.11 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.05) | 82.8% | 76.4% | 47.6% | 94.8% | 17.60 | 82.3% | +3.1 (-0.8 to +8.0) | -0.36 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.1) | 82.1% | 76.3% | 47.5% | 93.8% | 17.04 | 81.6% | +2.3 (-1.7 to +7.4) | -0.92 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.2) | 81.5% | 76.0% | 46.2% | 93.5% | 16.60 | 81.1% | +1.8 (-2.2 to +6.8) | -1.36 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.35) | 81.2% | 75.1% | 46.1% | 93.1% | 16.23 | 80.8% | +1.4 (-2.4 to +6.5) | -1.72 |

**Combinations**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only + one-sided ring 0.05 + best 1 two-knob diagonals | 83.5% | 78.5% | 47.6% | 95.7% | 18.79 | 83.0% | +3.8 (-0.1 to +8.9) | +0.83 |
| Sharper only + one-sided ring 0.1 + best 1 two-knob diagonals | 82.9% | 78.4% | 47.5% | 95.0% | 18.31 | 82.4% | +3.2 (-0.8 to +8.4) | +0.35 |
| Sharper only + one-sided ring 0.2 + best 1 two-knob diagonals | 82.5% | 77.9% | 46.3% | 94.8% | 18.01 | 82.0% | +2.7 (-1.1 to +7.9) | +0.05 |
| Sharper only + one-sided ring 0.05 + best 2 two-knob diagonals | 84.2% | 79.3% | 47.8% | 96.5% | 19.85 | 83.6% | +4.4 (+0.4 to +9.5) | +1.90 |
| Sharper only + one-sided ring 0.1 + best 2 two-knob diagonals | 83.5% | 79.3% | 47.7% | 95.6% | 19.42 | 83.0% | +3.7 (-0.4 to +8.8) | +1.46 |
| Sharper only + one-sided ring 0.2 + best 2 two-knob diagonals | 83.2% | 79.1% | 46.7% | 95.6% | 19.14 | 82.7% | +3.4 (-0.6 to +8.6) | +1.18 |
| Sharper only + one-sided ring 0.05 + best 4 two-knob diagonals | 84.7% | 80.9% | 48.7% | 97.0% | 21.90 | 84.1% | +5.0 (+0.9 to +9.9) | +3.94 |
| Sharper only + one-sided ring 0.1 + best 4 two-knob diagonals | 84.5% | 80.9% | 48.7% | 96.7% | 21.51 | 83.9% | +4.8 (+0.7 to +9.8) | +3.56 |
| Sharper only + one-sided ring 0.2 + best 4 two-knob diagonals | 84.2% | 80.7% | 47.6% | 96.7% | 21.27 | 83.7% | +4.5 (+0.5 to +9.4) | +3.32 |
| Sharper AND pair check above 0.02 + best 2 two-knob diagonals | 83.9% | 78.4% | 44.8% | 97.2% | 20.78 | 83.1% | +4.1 (+0.8 to +7.9) | +2.82 |
| Sharper AND pair check above 0.02 + best 4 two-knob diagonals | 84.7% | 79.9% | 46.7% | 97.6% | 23.09 | 83.6% | +4.9 (+1.6 to +8.7) | +5.13 |
| Sharper AND pair check above 0.05 + best 2 two-knob diagonals | 82.3% | 77.5% | 39.2% | 97.0% | 20.75 | 81.5% | +2.6 (+0.3 to +5.1) | +2.80 |
| Sharper AND pair check above 0.05 + best 4 two-knob diagonals | 83.2% | 79.1% | 41.6% | 97.4% | 23.07 | 82.0% | +3.5 (+1.1 to +6.2) | +5.11 |
| Sharper AND pair check above 0.1 + best 2 two-knob diagonals | 82.3% | 77.4% | 37.7% | 97.5% | 20.67 | 81.5% | +2.6 (+0.5 to +5.1) | +2.71 |
| Sharper AND pair check above 0.1 + best 4 two-knob diagonals | 83.3% | 79.0% | 40.2% | 98.0% | 23.05 | 82.1% | +3.6 (+1.3 to +6.2) | +5.09 |
| Sharper only + best 2 two- and three-knob diagonals | 84.6% | 80.8% | 48.2% | 97.0% | 20.77 | 84.0% | +4.9 (+0.5 to +10.3) | +2.81 |
| Sharper only + best 4 two- and three-knob diagonals | 85.0% | 81.6% | 48.7% | 97.3% | 22.85 | 84.3% | +5.3 (+0.9 to +10.6) | +4.90 |

**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.35) | 81.2% | 75.1% | 46.1% | 93.1% | 16.23 | 80.8% | +1.4 (-2.4 to +6.5) | -1.72 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.2) | 81.5% | 76.0% | 46.2% | 93.5% | 16.60 | 81.1% | +1.8 (-2.2 to +6.8) | -1.36 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.1) | 82.1% | 76.3% | 47.5% | 93.8% | 17.04 | 81.6% | +2.3 (-1.7 to +7.4) | -0.92 |
| Sharper only + one-sided ring (skip opposite when P(other side) < 0.05) | 82.8% | 76.4% | 47.6% | 94.8% | 17.60 | 82.3% | +3.1 (-0.8 to +8.0) | -0.36 |
| Sharper only + one-sided ring 0.1 + best 1 two-knob diagonals | 82.9% | 78.4% | 47.5% | 95.0% | 18.31 | 82.4% | +3.2 (-0.8 to +8.4) | +0.35 |
| Sharper only, full ring | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Sharper only + one-sided ring 0.05 + best 1 two-knob diagonals | 83.5% | 78.5% | 47.6% | 95.7% | 18.79 | 83.0% | +3.8 (-0.1 to +8.9) | +0.83 |
| Sharper only + best 1 two-knob diagonals | 84.1% | 79.8% | 47.5% | 96.5% | 19.72 | 83.5% | +4.4 (+0.2 to +9.6) | +1.76 |
| Sharper only + one-sided ring 0.05 + best 2 two-knob diagonals | 84.2% | 79.3% | 47.8% | 96.5% | 19.85 | 83.6% | +4.4 (+0.4 to +9.5) | +1.90 |
| Sharper only + best 2 two-knob diagonals | 84.5% | 80.5% | 47.6% | 97.0% | 20.75 | 83.8% | +4.7 (+0.5 to +9.9) | +2.79 |
| Sharper only + best 2 two- and three-knob diagonals | 84.6% | 80.8% | 48.2% | 97.0% | 20.77 | 84.0% | +4.9 (+0.5 to +10.3) | +2.81 |
| Sharper only + best 3 two-knob diagonals | 84.7% | 81.1% | 48.1% | 97.2% | 21.81 | 84.0% | +5.0 (+0.8 to +10.1) | +3.85 |
| Sharper only + best 4 two- and three-knob diagonals | 85.0% | 81.6% | 48.7% | 97.3% | 22.85 | 84.3% | +5.3 (+0.9 to +10.6) | +4.90 |
| Sharper only + best 6 two-knob diagonals | 85.0% | 82.1% | 48.8% | 97.4% | 24.96 | 84.3% | +5.3 (+1.2 to +10.3) | +7.01 |


