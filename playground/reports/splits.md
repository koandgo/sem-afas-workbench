# What each method was trained and tested on

Each cell is the share of runs that stop exactly at the expert's setting / images per run. All methods follow the same rules (see fairness.md).

**Choosing days** (25 samples: 1 to 7, 14, 15, 18 to 24, 32 to 40) are where the team may tune. **Scoring days** (15 samples: 8 to 13, 16, 17, 25 to 31) are for the final check.

| Method | All 25,346 starts | Samples its settings were chosen on | Samples they weren't | Choosing days | Scoring days | Scoring days without 25 to 31 | Earlier 400 starts |
|---|---|---|---|---|---|---|---|
| Probe-jump v4, day held out | 85.2% / 16.9 | 89.8% / 16.5 | 76.2% / 17.7 | 89.8% / 16.5 | 76.2% / 17.7 | 50.3% / 19.2 | 85.8% / 16.9 |
| Bayesian search | 82.0% / 15.9 | 92.9% / 15.6 | 78.0% / 16.0 | 76.7% / 15.8 | 92.2% / 16.2 | 85.2% / 16.0 | 82.0% / 15.9 |
| RL agent, held out | 76.7% / 23.2 | n/a | n/a | 73.9% / 22.9 | 82.0% / 23.7 | 69.9% / 25.5 | 79.1% / 23.0 |
| RL agent, as published | 86.3% / 21.8 | 86.3% / 21.8 | n/a | 85.3% / 21.5 | 88.4% / 22.4 | 77.0% / 25.0 | 84.0% / 22.0 |

| Method | Trained on | Settings chosen on | How to read the score |
|---|---|---|---|
| Probe-jump v4, day held out | Recordings from the other 6 days. Each sample is scored by a model that saw nothing from its day. I trained these 7 models with jclmb7's code. | Thresholds chosen on the 25 samples from the choosing days. | The scoring days are the cleaner number. Earlier versions of the thresholds were looked at on all 40 samples, so no sample is fully untouched. |
| Bayesian search | Nothing. It starts from zero on every sample. | Stop rule and search neighbourhood picked from 12 combinations on 10 samples (2, 6, 10, 15, 19, 22, 26, 30, 34, 38). | The other 30 samples had no part in choosing settings, though they were looked at lightly during development. |
| RL agent, held out | 32 samples. The other 8 are scored, over 5 folds and 3 repeats each. Same-day samples are on both sides. | By the benchmark's authors. They don't say on which samples. | The benchmark's own test. The saved results have scores only, so the page can't replay these runs. |
| RL agent, as published | All 40 samples, including the one being scored. 3.5 million practice steps. | By the benchmark's authors. They don't say on which samples. | Not a fair test: it has practised on these same images. Use the held-out row to judge the method. |
