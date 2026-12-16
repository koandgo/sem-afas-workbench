### Measured in the audit job (J01)

**How much the existing controller leans on the suspect inputs.** Same recipe, retrained with inputs removed:

| Inputs removed | Exact success | Change against legacy (retrained) |
|---|---|---|
| Legacy features (brightness + context), retrained | 82.6% | reference |
| No brightness features | 80.7% | -1.8 points (95% interval -4.6 to +0.6; better in 4 volumes, worse in 10) |
| No context | 82.2% | -0.3 points (95% interval -1.6 to +1.2; better in 4 volumes, worse in 10) |
| Clean (neither) | 79.7% | -2.8 points (95% interval -6.1 to +0.0; better in 4 volumes, worse in 11) |

Holding out whole acquisition days changes the legacy controller by -2.2 points (95% interval -4.8 to +0.2; better in 3 volumes, worse in 16) and the clean one by -5.4 points (95% interval -9.2 to -2.2; better in 3 volumes, worse in 20). A large drop means the 5-fold number partly reflects same-day siblings in training.

**What the brightness quirk would be worth in the finish (measured, not used).** Clean jump, then the six-neighbour finish with a different comparison score:

| Finish score | Exact success | Weak 8 | Other 32 | vol_16 | vol_17 | vol_14 |
|---|---|---|---|---|---|---|
| Normalised variance (clean, in use) | 83.1% | 47.4% | 95.2% | 0% | 0% | 19% |
| Total power, feature 136 (QUIRK) | 89.3% | 74.8% | 94.3% | 59% | 77% | 74% |
| Total power + pair check (QUIRK) | 84.8% | 58.2% | 93.8% | 59% | 77% | 48% |
| Mean brightness alone, feature 134 (QUIRK) | 23.9% | 33.8% | 20.5% | 37% | 72% | 16% |

If "mean brightness alone" finds the optimum at all, that is the acquisition-order drift speaking, not image quality.

**Synthetic margin frames.** Landing accuracy split by whether any of the six probes fell on a synthetic frame (edge starts):

| Jump model | Starts | n | Lands exactly | Within 1 step |
|---|---|---|---|---|
| Clean, trained on all starts | no probe in the margin | 4162 | 31.2% | 88.2% |
| Clean, trained on all starts | at least one probe in the margin | 21184 | 28.9% | 85.8% |
| Clean, trained only on starts whose probes stay on recorded frames | no probe in the margin | 4162 | 38.0% | 87.7% |
| Clean, trained only on starts whose probes stay on recorded frames | at least one probe in the margin | 21184 | 2.4% | 29.0% |

End to end, the model that never saw a margin frame in training scores 61.5% against 79.7% (-18.2 points (95% interval -24.8 to -12.3; better in 0 volumes, worse in 26)). If edge starts land *better* than interior starts for the all-starts model, or the gap between the two models is large on edge starts, the model is reading the synthetic frames.

A classifier trained on other volumes can tell a synthetic margin frame from a recorded one, using clean single-image features, with area under the ROC curve 1.000 (per fold: 1.000, 1.000, 1.000, 1.000, 1.000). 0.5 would mean undetectable.

