# Metrics

## Scores for a controller

| Metric | Definition | How we compute it |
|---|---|---|
| Success | The final answer is exactly the expert's setting on all three knobs. One step off counts as failure | `outcome == "success"` in `search.run` |
| Images | Number of image requests until it answers. The start image is 1, repeats count, the limit is the maximum | `Episode.steps` |
| Limit 25 / 50 | Most images allowed. Our search answers after 24 (or 48) at the latest. The RL agent must stop by itself within the limit | `cap` |
| Left area | Asked for a setting more than 2 steps outside the recorded grid. Ends the run as a failure | `LeftArea` |
| Per sample | Mean of the 40 samples' own means, so every sample counts equally. The benchmark and our pages use this | `reproduce.py score`, first columns |
| Per start | Mean over all 25,346 starts, so large grids count more (1,331 starts vs 343). `night/` uses this | last column |
| Range over samples | 95% bootstrap range: draw 40 samples with replacement 10,000 times, take the mean gain each time | `reproduce.py score` |
| Gain | Difference in success on exactly the same starts | same starts for both methods |
| Net score | Success in points minus 1 point per image. Used only to choose between settings | `source/local/tunelib.py` |
| Simulated use | Share of searches that asked for at least one margin image | `Episode.simulated` |
| RL scores | Mean of three separately trained agents, each tested on samples it never saw | `rl_cap*_seed*` columns |

RL at limit 25 and at limit 50 are two separate benchmark evaluations, not one run cut short.

## Sharpness measures for an image

| Name | Definition | Notes |
|---|---|---|
| `lmin` | Gradient energy along the image's weakest direction: the smaller eigenvalue of the averaged gradient matrix, after a blur of 2 pixels, on the raw 8-bit image | Our score. Astigmatism sharpens one direction and blurs the other, so the weakest direction exposes it. Also one of the RL agent's two inputs. **Not brightness-corrected** |
| `ptot` | Total gradient-type energy (the benchmark's `polar_total`) | The RL agent's other input |
| `lmin_over_mean2` | `lmin` / (mean brightness)^2 | Removes brightness scaling |
| `lmin_over_variance` | `lmin` / image variance | Removes brightness and contrast scaling; a weaker signal |
| `tenengrad`, `normvar` | Standard gradient energy; variance / mean | Used by our first GP search |

We also computed 46 measures per image, plus a 6x6 grid of local values, for all samples (`source/baselines/sharpness_bank.py`). Ranking them is not finished.

## Judging a sharpness measure

`python reproduce.py brightness` reports, on recorded images only:

- **Rank of the best setting**: 1 means no other setting scores higher.
- **Neighbours beaten**: how many of the 6 one-step neighbours score lower.
- **Brightness at the best setting vs the far edge**: how strongly brightness gives the answer away.

## How sure the search is

`sure` is the search's own probability for its favourite. It is too confident on hard samples, which is why wrong early stops happen (see FINDINGS.md).
