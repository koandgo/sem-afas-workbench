# Update, 17 December 2026 (reruns since the 16 December push)

Mean ± SD is the spread between samples, not a confidence interval. Ranges are paired bootstrap over samples.
Every row is BO-Focus (our calibrated Bayesian search, no training) unless it says otherwise. Recorded images only, 25-image limit, refused moves cost an image, no search is told where the edges are.
All numbers below come from the text files in `results/`; scripts are in `scripts/` (they read local `outputs/` and data, so they are for reading, not for running from this repo).

## 1. Head-to-head with v4, shared rules (`results/head_to_head_v4.txt`)
v4 retrained on recorded images only with days held out; 30 test samples, 1,794 non-edge starts.

| | Success | Images |
|---|---|---|
| v4 (retrained, recorded only) | 74.7 ± 33.8% | 17.1 ± 1.1 |
| BO-Focus, brightness left in | 89.5 ± 26.5% | 15.0 ± 2.1 |
| BO-Focus, brightness divided out | 76.9 ± 40.8% | 15.1 ± 2.6 |
| RL agent, recorded only | 71.7 ± 25.5% | 18.2 ± 2.7 |

- Left in minus v4: **+14.8 points (+1.8 to +27.9), 2.1 fewer images**. Divided out: +2.2 (−10.8 to +13.9), a tie, still 1.9 fewer images.
- Where all six of v4's probes were recorded (its jump can fire, 427 starts): v4 87.0%, BO-Focus 90.8% left in / 78.1% divided out. v4 jumped in only 32% of runs.
- **MoS2 STEM series** (343 images, new specimen, settings fixed beforehand): BO-Focus 93.6% (left in) / 92.8% (divided out) on 125 non-edge starts in 16.5 images; v4 38.4%. Ranges resample starts, so they are too narrow.

## 2. Edge starts put back in (`results/edge_starts.txt`)
Same methods and rules, all 4,000 starts (1,794 non-edge + 2,206 edge); 30 test samples, brightness left in.

| | All starts | Edge starts only | Non-edge only |
|---|---|---|---|
| BO-Focus (calibrated Bayesian) | 84.0 ± 28.7% in 17.3 | 79.2 ± 32.6% in 19.2 | 89.5 ± 26.5% in 15.0 |
| Trained search + climb | 78.0 ± 32.4% in 16.2 | 74.7 ± 33.9% in 17.0 | 81.8 ± 31.3% in 15.2 |
| RL, recorded only | 47.7 ± 17.8% in 20.8 | **29.3 ± 14.6% in 22.8** | 71.7 ± 25.5% in 18.2 |
| RL as published (simulated frames) | 63.5 ± 27.0% in 19.6 | 56.4 ± 30.1% in 20.8 | 72.0 ± 25.5% in 18.2 |

RL's recorded-only score falls to 29% on edge starts, so its non-edge score leans on the grid shape; BO-Focus drops about 10 points.

## 3. Released rules, standard 50 starts (`results/released_rules_50_starts.txt`, `v4_released_rules.txt`)
Simulated 2-step margin allowed, edge starts included, 40 samples.
- BO-Focus left in **92.7 ± 22.1% in 14.0 ± 1.4**; divided out 80.2 ± 36.5% in 14.1 ± 1.7.
- vs v4 as published (90.7% in 15.8): **+2.0 points (−6.2 to +10.8), 1.85 fewer images**; no proven accuracy lead, a proven image saving.
- vs RL as published: +17.7 points (+10.8 to +25.4), 3.7 fewer images left in; divided out +5.1 (−4.9 to +15.3), not proven.
- Letting the search use the simulated frames changes almost nothing (`with_simulated_frames.txt`): +0.4 points, within the noise. The simulated frames are not what carries our score.
- Re-tuning step and stop on FASTGym instead of DeepFocus: +0.5 points (+0.2 to +0.85) for 0.8 more images (`tuning_check.txt`), a trade, not a gain.

## 4. DeepFocus images (`results/overnight_report_deepfocus.md`, `results/rl_on_deepfocus.txt`)
47 fields, 530 starts; choices made on the 40 training fields, the 7 test fields scored once.
- Plain Bayesian search: 79.7 ± 28.3% in 12.3 images (random about 20%).
- The blur-formula jump helps on the 40 training fields (+4 to +15 points) but is **suggestive, not proven, on the 7 test fields**; after calibrating the step it adds nothing on the original test fields (Bayesian alone is at 97–100% there). On FASTGym it makes no proven difference, so we use the plain search.
- The RL agent on DeepFocus images: **1.1% pooled** within half a step. It does not transfer.

## 5. DeepFocus paper's own results
The paper reports no percent-correct, only mean residuals. Counting their 9 Fig. 5 trajectories against their own margins (1 µm, 0.25 stig): DeepFocus 7/9 at iteration 2 and 9/9 at iteration 3, MAPFoSt 9/9 at iteration 6. Their starts are their own (8–12 µm, 2–4 stig), so this is not comparable with our scores. Our PyTorch reimplementation of their recipe (`baselines/deepfocus_style.py`) has not been run on our starts.

## Caveats
- The 30 FASTGym test samples have been scored with many versions over two days, so they are not untouched.
- Brightness-divided-out scores are lower mainly on samples 14–40 (recorded radially); our correction may over-correct.
- Nothing here has been run on a live microscope.

## What else is in this folder (added later the same day)
- `outputs_all/`: every summary text, markdown, json and csv from our `outputs/` (files over 1 MB and the raw Claude-agent logs left out).
- `local_all/`: all our `local/` scripts and reports, including the DeepFocus search, combined-search and model-search code.
- `baselines/`: our baseline and search code (`guided_search.py`, `landscape_bo.py`, `agentic_bo.py`, `claude_*.py`, the modified `methods.py`, and so on).
- `paper/`: outline, summary draft and figure scripts (files over 5 MB left out).
Zips, image data and `data_mos2/` are not included. `local_all/molab_search.py` embeds a data table, not a key.
