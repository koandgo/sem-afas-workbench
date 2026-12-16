<!-- theme: 5 -->
### Official-simulator check of the new finishers (J10)

Every number in this report comes from a fast replay that looks up precomputed model outputs. This job checks that shortcut twice for two of the new clean finishers: against the repo's own evaluator with live models, and against the real simulator on real images.

| Controller | Comparison | Exact success (first) | Mean images (first) | Exact success (second) | Mean images (second) | Verdict |
|---|---|---|---|---|---|---|
| Sharper only, full ring | live models, table evaluator, all starts vs fast replay | 83.07% | 18.561 | 83.07% | 18.561 | identical |
| Sharper only, full ring | official simulator vs table evaluator, fold 0, 20 starts per volume (160 episodes) | 83.75% | 17.325 | 83.75% | 17.325 | identical |
| Sharper only, full ring | official simulator vs table evaluator, fold 3, 20 starts per volume (160 episodes) | 85.00% | 19.956 | 85.00% | 19.956 | identical |
| Sharper only + best 2 two-knob diagonals | live models, table evaluator, all starts vs fast replay | 84.47% | 20.746 | 84.47% | 20.746 | identical |
| Sharper only + best 2 two-knob diagonals | official simulator vs table evaluator, fold 0, 20 starts per volume (160 episodes) | 83.75% | 19.725 | 83.75% | 19.725 | identical |
| Sharper only + best 2 two-knob diagonals | official simulator vs table evaluator, fold 3, 20 starts per volume (160 episodes) | 85.62% | 22.062 | 85.62% | 22.062 | identical |

**All checks identical.** Not checked on the real simulator: the one-sided ring and the learned ranker (their models are stored as tables only).

