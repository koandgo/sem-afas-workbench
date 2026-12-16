<!-- theme: 4 -->
### Finish rules, third round: the learned ranker combined with diagonals and the one-sided ring (J04c)

Chosen after seeing the first round, so even more exploratory. The days-held-out column is the safer guide.

All rows use the same clean jump (six probes at ±2) and differ only in the finish. "Days held out" repeats the run with models that never saw any volume from the same acquisition day. The change column is paired on identical episodes against the clean reference (95% interval from resampling volumes). **This is a sweep: treat the best row of each table as optimistic.**

**Acceptance rule (when is a neighbour taken as better)**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper only, full ring | 83.1% | 77.7% | 47.4% | 95.2% | 18.56 | 82.6% | +3.3 (-0.8 to +8.5) | +0.60 |
| Sharper AND ranker agrees above 0.05 | 83.1% | 79.1% | 42.6% | 96.9% | 17.81 | 82.4% | +3.4 (+1.3 to +6.0) | -0.15 |
| Sharper AND ranker agrees above 0.1 | 83.4% | 79.8% | 43.9% | 96.8% | 17.74 | 82.7% | +3.6 (+1.4 to +6.3) | -0.21 |
| Sharper AND ranker agrees above 0.2 | 83.9% | 79.1% | 44.7% | 97.2% | 17.51 | 83.3% | +4.1 (+1.9 to +6.8) | -0.45 |
| Sharper AND ranker agrees above 0.3 | 83.3% | 80.2% | 45.9% | 96.1% | 17.34 | 82.7% | +3.6 (+0.3 to +6.7) | -0.61 |
| Sharper AND ranker agrees above 0.5 | 83.3% | 79.1% | 47.3% | 95.5% | 17.16 | 82.7% | +3.5 (+0.1 to +6.6) | -0.80 |

**Adding diagonal (two-knob) checks after the ring**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND ranker above 0.1 + best 1 two-knob diagonals | 84.0% | 81.0% | 43.9% | 97.6% | 19.43 | 83.3% | +4.2 (+1.9 to +7.0) | +1.47 |
| Sharper AND ranker above 0.1 + best 2 two-knob diagonals | 84.2% | 81.2% | 44.0% | 97.8% | 20.54 | 83.5% | +4.4 (+2.1 to +7.3) | +2.58 |
| Sharper AND ranker above 0.1 + best 4 two-knob diagonals | 84.5% | 82.0% | 45.2% | 97.9% | 22.86 | 83.7% | +4.8 (+2.3 to +7.7) | +4.90 |
| Sharper AND ranker above 0.2 + best 1 two-knob diagonals | 83.7% | 80.2% | 41.9% | 97.9% | 19.44 | 83.1% | +4.0 (+1.9 to +6.5) | +1.49 |
| Sharper AND ranker above 0.2 + best 2 two-knob diagonals | 83.9% | 80.5% | 42.0% | 98.1% | 20.52 | 83.2% | +4.1 (+2.0 to +6.7) | +2.56 |
| Sharper AND ranker above 0.2 + best 4 two-knob diagonals | 84.2% | 81.1% | 43.0% | 98.2% | 22.74 | 83.5% | +4.5 (+2.2 to +7.1) | +4.78 |
| Sharper AND ranker above 0.5 + best 1 two-knob diagonals | 83.5% | 79.5% | 44.1% | 96.8% | 19.38 | 82.8% | +3.7 (+0.5 to +6.7) | +1.43 |
| Sharper AND ranker above 0.5 + best 2 two-knob diagonals | 83.6% | 79.8% | 44.2% | 97.1% | 20.55 | 83.0% | +3.9 (+0.7 to +6.9) | +2.60 |
| Sharper AND ranker above 0.5 + best 4 two-knob diagonals | 83.9% | 80.4% | 45.2% | 97.1% | 22.77 | 83.2% | +4.2 (+0.9 to +7.2) | +4.81 |

**One-sided ring: one image per axis when the model is sure**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND ranker above 0.1 + one-sided ring 0.05 | 83.3% | 78.7% | 44.0% | 96.7% | 16.82 | 82.7% | +3.6 (+1.4 to +6.2) | -1.14 |
| Sharper AND ranker above 0.1 + one-sided ring 0.1 | 82.6% | 78.6% | 43.9% | 95.7% | 16.40 | 82.0% | +2.8 (+0.2 to +5.7) | -1.56 |
| Sharper AND ranker above 0.1 + one-sided ring 0.2 | 81.9% | 78.2% | 42.4% | 95.3% | 16.06 | 81.3% | +2.1 (-0.3 to +4.7) | -1.89 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 | 83.5% | 77.9% | 44.9% | 96.7% | 16.65 | 83.0% | +3.8 (+1.3 to +6.5) | -1.31 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 | 82.8% | 77.5% | 44.8% | 95.7% | 16.21 | 82.3% | +3.0 (+0.2 to +6.1) | -1.74 |
| Sharper AND ranker above 0.2 + one-sided ring 0.2 | 82.6% | 77.4% | 44.8% | 95.5% | 15.87 | 82.1% | +2.9 (+0.0 to +5.9) | -2.08 |

**Combinations**

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Clean reference: sharper AND pair check above 0.2, full ring | 79.7% | 74.3% | 37.7% | 94.0% | 17.96 | 79.0% | reference | +0.00 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 + best 1 two-knob diagonals | 83.6% | 79.3% | 42.0% | 97.8% | 18.48 | 83.0% | +3.9 (+1.8 to +6.3) | +0.52 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 + best 2 two-knob diagonals | 83.9% | 79.7% | 42.1% | 98.1% | 19.63 | 83.3% | +4.2 (+2.0 to +6.7) | +1.67 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 + best 1 two-knob diagonals | 83.1% | 79.3% | 41.9% | 97.1% | 18.10 | 82.5% | +3.4 (+1.0 to +6.0) | +0.15 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 + best 2 two-knob diagonals | 83.4% | 79.7% | 41.9% | 97.5% | 19.31 | 82.8% | +3.6 (+1.3 to +6.2) | +1.35 |

**Best trade-offs found (no other rule in the sweep is both cheaper and more accurate).** Check the days-held-out column before trusting a row.

| Finish rule | Exact success | Exact, days held out | Weak 8 | Other 32 | Mean images | Exact at 25-image budget | Change vs reference, points | Images change |
|---|---|---|---|---|---|---|---|---|
| Sharper AND ranker above 0.2 + one-sided ring 0.2 | 82.6% | 77.4% | 44.8% | 95.5% | 15.87 | 82.1% | +2.9 (+0.0 to +5.9) | -2.08 |
| Sharper AND ranker above 0.2 + one-sided ring 0.1 | 82.8% | 77.5% | 44.8% | 95.7% | 16.21 | 82.3% | +3.0 (+0.2 to +6.1) | -1.74 |
| Sharper AND ranker above 0.2 + one-sided ring 0.05 | 83.5% | 77.9% | 44.9% | 96.7% | 16.65 | 83.0% | +3.8 (+1.3 to +6.5) | -1.31 |
| Sharper AND ranker agrees above 0.2 | 83.9% | 79.1% | 44.7% | 97.2% | 17.51 | 83.3% | +4.1 (+1.9 to +6.8) | -0.45 |
| Sharper AND ranker above 0.1 + best 1 two-knob diagonals | 84.0% | 81.0% | 43.9% | 97.6% | 19.43 | 83.3% | +4.2 (+1.9 to +7.0) | +1.47 |
| Sharper AND ranker above 0.1 + best 2 two-knob diagonals | 84.2% | 81.2% | 44.0% | 97.8% | 20.54 | 83.5% | +4.4 (+2.1 to +7.3) | +2.58 |
| Sharper AND ranker above 0.2 + best 4 two-knob diagonals | 84.2% | 81.1% | 43.0% | 98.2% | 22.74 | 83.5% | +4.5 (+2.2 to +7.1) | +4.78 |
| Sharper AND ranker above 0.1 + best 4 two-knob diagonals | 84.5% | 82.0% | 45.2% | 97.9% | 22.86 | 83.7% | +4.8 (+2.3 to +7.7) | +4.90 |


