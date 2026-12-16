# Bayesian search for SEM focus and astigmatism: what we did and found

Status: 16 December 2026. Work by Kohen G with Claude Code, on the SEM-FASTGym V1.0 benchmark.

We built a search that finds the best focus and stigmator setting in fewer images than the benchmark's RL agent, with no neural network and no Claude calls. It scores well under the published rules. **Part of that score comes from quirks in the dataset, and the corrected scores are not finished.** Read the next two sections before quoting any number.

## Results under the published rules

All 40 samples, all 25,346 starts, success = stopping exactly on the expert's setting. Success % / mean images, averaged per sample.

| Method | Limit 25 images | Limit 50 images |
|---|---|---|
| RL agent (PPO, the benchmark's best model) | 65.7 / 19.5 | 78.6 / 22.8 |
| **Our search, stop when 80% sure** | **86.0 / 14.5** | 87.3 / 16.4 |
| **Our search, stop when 90% sure** | **87.7 / 15.9** | 88.7 / 18.9 |
| Your probe-jump, no stencil (replay) | 88.4 / 16.9 | 88.6 / 17.3 |
| Your probe-jump with stencil (replay, provisional) | 90.7 / 17.4 | 91.2 / 18.0 |

Your `night/` pages average per start, which gives lower numbers for every method. Both averages are in [RESULTS.md](RESULTS.md).

## Read this before quoting those numbers

1. **Brightness gives the answer away on samples 14 to 40.** They were recorded outward from the best setting while brightness drifted, so brightness tracks distance from the answer. Our sharpness score (`lmin`) and the RL agent's two inputs are not brightness-corrected. With brightness divided out, our search falls from 88.0% to **72.5%** on the same 640 starts. Samples 14-40 fall from 85.6% to 63.0%; samples 1-13 barely change (92.8% to 92.3%). The 72.5% is provisional. Against the published RL agent it is +6.9 points with a range of -2 to +16, so not a clear win.
2. **About 60% of our searches used at least one simulated image** from the two-step margin around the recorded grid. If the RL agent is refused those images it drops from 65.7% to 50.3% (it was trained with them, so this is harsh on it). We have no trustworthy recorded-only number for our own search yet.
3. **No sample is untouched.** Settings were picked on 20 samples and then frozen. The other 20 score about the same (85.6% vs 86.0% overall), but we have since looked at all 40.

## Where to look

| You want | Open |
|---|---|
| The pages with charts and images | [view/summary.html](view/summary.html) (download, then open in a browser), [view/summary.csv](view/summary.csv) |
| Every result and how it was measured | [RESULTS.md](RESULTS.md) |
| What each metric means | [METRICS.md](METRICS.md) |
| How the search works | [METHOD.md](METHOD.md) |
| What we tried, what failed, what is left | [FINDINGS.md](FINDINGS.md) |
| How to rerun it | [REPRODUCE.md](REPRODUCE.md) |
| Instructions for a coding agent | [AGENTS.md](AGENTS.md) |
| Every number in one machine-readable table | [results/claims.csv](results/claims.csv) |

Quick start, numpy only, no image download:

```
cd bayes_search
python search.py            # one search, printed image by image
python reproduce.py score   # the tables above, from saved per-start results
```

## Suggested next steps for the two projects

- Agree on one scoring rule: recorded images only, brightness-corrected, whole recording days held out. `night/SCORING.md` already points this way.
- Feed your difference-based jump into our search as its starting belief. Your jump is within one step 86% of the time; our search is good at confirming and at knowing how sure it is.
- Check your jump and ranker for the simulated margin and for recording order, as we are doing for ours.
