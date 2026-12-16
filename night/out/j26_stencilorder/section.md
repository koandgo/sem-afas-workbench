<!-- theme: 1 -->
### Stencil: direct order test and raster-only training (J26, plan step 6c)

**Question.** Does the stencil second opinion gain from recording order in the shell-ordered volumes? It cannot be trained order-blind. **Direct test.** Positions within 2 steps of the optimum whose six neighbours are recorded frames, choosing-day volumes only, each scored by a model that held its day out. For a knob that is exactly one step off, the prediction is right if it rounds to that one step. "One shell" means the centre and both neighbours on that knob were recorded in the same shell, so recording order carries no distance information there. A model that reads order would be right far more often in the EARLIER column than in the LATER column.

| Test volumes | Stencil trained on | One step off, one shell: right when the closer neighbour was recorded EARLIER (cases) | ... recorded LATER (cases) | One step off, neighbours in different shells: right | On the knob's optimum, one shell: says stay | Lean toward the earlier neighbour (steps) | At the optimum: says stay on all three knobs | One step away: points exactly to the optimum |
|---|---|---|---|---|---|---|---|---|
| Shell-ordered (choosing days) | All volumes from other days (current stencil) | 73.8% (810) | 66.1% (918) | 77.4% (972) | 76.3% (1,296) | -0.012 | 61.1% | 50.9% |
| Shell-ordered (choosing days) | Raster-ordered volumes only | 57.4% (810) | 62.4% (918) | 66.5% (972) | 69.0% (1,296) | -0.050 | 88.9% | 41.0% |
| Shell-ordered (choosing days) | 13 shell-ordered volumes (3 draws pooled) | 68.5% (2,430) | 60.9% (2,754) | 72.7% (2,916) | 74.0% (3,888) | +0.019 | 61.1% | 43.9% |
| Raster-ordered (choosing days) | All volumes from other days (current stencil) | 68.2% (336) | 49.4% (336) | 66.4% (378) | 58.7% (504) | +0.025 | 57.1% | 31.9% |
| Raster-ordered (choosing days) | Raster-ordered volumes only | 47.6% (336) | 49.4% (336) | 47.1% (378) | 78.8% (504) | +0.014 | 57.1% | 13.7% |
| Raster-ordered (choosing days) | 13 shell-ordered volumes (3 draws pooled) | 56.4% (1,008) | 41.7% (1,008) | 60.1% (1,134) | 51.9% (1,512) | +0.031 | 57.1% | 21.2% |

End-to-end scores for the same stencils come from `score.py` (file `out/j26_stencilorder/R.npz`, names `ring`, `sten_all`, `sten_raster`, `sten_shell13_0` to `_2`).

