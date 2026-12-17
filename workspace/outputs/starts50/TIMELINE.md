# Baseline run on the 2,000 standard starts: timeline (16 December 2026, laptop: 4 cores / 8 threads, GTX 1650)

Rates measured on this machine in the first minutes of each job. Estimates are for finishing; the actual times are added when each job ends.

| # | Stage | Where | How long | Started | Expected finish | Status |
|---|---|---|---|---|---|---|
| 1 | Classical methods (12) and the RL agents (published, 3 seeds; retrained on recorded images, raw and corrected, 3 seeds each): read from saved benchmark runs, nothing to run | laptop | 1 min | 19:00 | 19:02 | done |
| 2 | Our search, 4 variants (known and new, raw and corrected), 8,000 searches at about 2.7 searches per second plus model fits | laptop GPU | about 55 to 65 min | 19:03 | about 20:05 | running |
| 3 | Their `v3_clean`: train 5 fold models (about 2.2 min each) and run the 2,000 starts | laptop CPU | about 13 min | 19:03 | about 19:17 | running |
| 4 | Their direction-model finish, step 1 (`fc01`: jump and ranker tables for every start of every volume, from the cached fold models) | laptop CPU | about 3 min | after 3 | about 19:20 | queued |
| 5 | Their direction-model finish, step 2 (`fc02`: 12 direction models per fold, then thresholds 0 to 0.3); they report about 10 min on 16 cores | laptop CPU | about 30 to 40 min while stage 2 is running | after 4 | about 20:00 | queued |
| 6 | Combine into one table (mean ± SD between samples, groups 1-13 and 14-40) and per-sample files | laptop | 5 min | after 2 and 5 | about 20:10 | not started |

Everything runs here, so molab is not used: the search needs the GPU (molab's default notebooks have about 4 CPUs and no GPU, so it would run slower), and the other jobs are small. Uploading code and tables to molab would also need your sign-in and your go-ahead.

Not run, and why:

| Model | Reason |
|---|---|
| Their `v2_stencil` and the stencil second opinion | Use brightness and acquisition context, which the agreed rules exclude; comparison only |
| Claude (Sonnet) checking each stop | Costs money (about $25 for 1,200 searches earlier); the fair rerun is not finished |
| DeepFocus | A different dataset |
| Our earlier searches under the old rules (`landscape_bo`) | Superseded by the two-settings search |
