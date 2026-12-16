<!-- theme: 1 -->
### Clean reference and what the quirks are worth (J01)

This job retrains the existing recipe (6 probes at ±2, jump, six-neighbour finish) with the suspect inputs removed, so every later experiment has a clean baseline.

**The jump, by feature set** (5 folds, all starts):

| Feature set | Lands exactly | Within 1 step | Within 2 steps | Focus exact | Stig x exact | Stig y exact |
|---|---|---|---|---|---|---|
| Legacy features (brightness + context), retrained | 32.1% | 87.0% | 96.9% | 65.1% | 64.1% | 64.1% |
| No brightness features | 32.5% | 87.2% | 96.9% | 65.5% | 64.2% | 64.2% |
| No context | 28.8% | 86.5% | 97.0% | 64.8% | 60.4% | 60.1% |
| Clean (neither) | 29.2% | 86.2% | 96.9% | 65.3% | 60.9% | 60.4% |
| Clean (neither), whole days held out | 14.2% | 80.1% | 96.4% | 50.4% | 47.5% | 46.5% |
| Legacy features (brightness + context), retrained, whole days held out | 19.1% | 82.1% | 96.2% | 52.0% | 55.7% | 54.3% |

**End to end** (jump plus the unchanged six-neighbour finish, 50-image budget):

| Controller | Exact success | Mean over volumes | Weak 8 volumes | Other 32 | Mean images | Stops within 1 step | Left area |
|---|---|---|---|---|---|---|---|
| Existing v2_stencil, cached models (legacy) | 82.6% | 86.2% | 39.7% | 97.1% | 17.31 | 91.7% | 0.00% |
| Legacy features (brightness + context), retrained | 82.6% | 86.2% | 39.7% | 97.1% | 17.31 | 91.7% | 0.00% |
| No brightness features | 80.7% | 84.4% | 37.1% | 95.6% | 17.77 | 89.5% | 0.00% |
| No context | 82.2% | 85.8% | 40.2% | 96.6% | 17.52 | 91.8% | 0.00% |
| Clean (neither) | 79.7% | 83.2% | 37.7% | 94.0% | 17.96 | 89.6% | 0.00% |
| Clean, sharpness only (no pair check) | 83.1% | 86.9% | 47.4% | 95.2% | 18.56 | 86.6% | 0.02% |
| Clean, whole days held out | 74.3% | 78.0% | 26.9% | 90.4% | 19.09 | 87.1% | 0.00% |
| Legacy, whole days held out | 80.4% | 83.8% | 39.5% | 94.2% | 18.40 | 90.2% | 0.00% |
| Clean, 25-image budget | 79.0% | 82.8% | 37.2% | 93.3% | 17.24 | 89.5% | 0.00% |
| Legacy, 25-image budget | 82.2% | 86.1% | 39.2% | 96.8% | 17.01 | 91.7% | 0.00% |

- Clean versus legacy (both retrained, same episodes): -2.8 points (95% interval -6.1 to +0.0; better in 4 volumes, worse in 11).
- Clean with whole days held out versus clean under the 5 folds: -5.4 points (95% interval -9.2 to -2.2; better in 3 volumes, worse in 20).
- Legacy with whole days held out versus legacy under the 5 folds: -2.2 points (95% interval -4.8 to +0.2; better in 3 volumes, worse in 16).
- Pair check on versus off (clean): -3.3 points (95% interval -8.5 to +0.8; better in 11 volumes, worse in 5).

**The clean reference for the rest of this report is the row "Clean (neither)": 79.7% exact success at 17.96 images.** Later tables compare against it on identical episodes.

Per-volume success for the weak volumes and the largest movers (legacy retrained / clean / clean with days held out):

| Volume | Legacy | Clean | Clean, days held out |
|---|---|---|---|
| vol_14 | 20% | 20% | 17% |
| vol_16 | 0% | 0% | 0% |
| vol_17 | 0% | 0% | 0% |
| vol_21 | 48% | 50% | 38% |
| vol_22 | 57% | 75% | 65% |
| vol_24 | 73% | 70% | 65% |
| vol_36 | 70% | 73% | 23% |
| vol_38 | 66% | 28% | 16% |
| vol_10 | 85% | 41% | 65% |
| vol_35 | 100% | 76% | 67% |
| vol_34 | 98% | 80% | 92% |
| vol_25 | 98% | 89% | 80% |

