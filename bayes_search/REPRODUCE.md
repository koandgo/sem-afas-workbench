# Reproduce

## A. From this folder (numpy only, no images)

| Command | Gives | Time |
|---|---|---|
| `python search.py` | One search, image by image | seconds |
| `python reproduce.py score` | RESULTS.md section 1, our search and RL | seconds |
| `python reproduce.py brightness` | The brightness check per sample | seconds |
| `python reproduce.py rules` | Other stopping rules on the saved runs | about 30 seconds |
| `python reproduce.py check 100` | Re-runs 100 random starts and compares with the saved results | about 1 s per start |
| `python reproduce.py run out.csv` | Full benchmark again, stop 80%, limit 25 | hours |
| `python reproduce.py run out.csv sides=axis --starts 12` | Any setting from `DEFAULTS` in `search.py` | about 10 minutes |
| `python reproduce.py run out.csv measure=lmin_over_variance` | Another score table | hours |

What we checked: 12 random starts matched the saved runs exactly (result and number of images), and `score` gives the table in RESULTS.md. A larger `check` has not been run. Tested on Windows with Python 3.12.

`measure=lmin_over_mean2` runs, but will **not** give the 72.5% in RESULTS.md: that run also shifts the corrected score to `lmin`'s level (a constant per fold, from training samples). It lives in the fast GPU version (`source/baselines/fast_search.py`, option `level`).

Expected from `score`, limit 25, per sample: RL 65.7 / 19.5, stop 80% 86.0 / 14.5, stop 90% 87.7 / 15.9.

## B. From the images

1. Clone `https://github.com/zzy-kevin/SEM-FASTGym` (we used commit `95d5048`) and install it as its README says.
2. Download SEM-FASTGym V1.0: doi 10.5281/zenodo.25042491, CC BY 4.0.
3. `python scripts/build_feature_tables.py --workers 8`, then `python scripts/build_oob_tables.py`. The second gives `lmin` and `ptot` including simulated images. `tables/lmin.npz` is its first channel with one outer shell removed.
4. Train and evaluate the RL agent (`scripts/run_cv5.py`) and the baselines (`scripts/run_benchmark.py`) as its README says.
5. Copy `source/baselines/*.py` into `baselines/` and `source/local/*.py` into `local/`, then run from the repository root.

| Result | Command |
|---|---|
| Full benchmark | `python local/full_bench.py`, then `local/full_report.py` |
| Comparison with probe-jump | `python local/vs_afas.py` (needs `jmgerac/night-survey` in `local/sem-afas-review`) |
| Brightness check | `python baselines/sharpness_bank.py`, then `local/brightness_check.py` |
| Overfitting test | `python local/overfit.py normal "no same day" "no same step" "only 16 a" "only 8 a"` |
| Next-image rules | `python local/acq.py` (GPU) |
| Early-stop fixes | `python local/lab_stop.py 'axis={"sides":"axis"}'` |
| RL with simulated images refused | `python local/real_use_rl.py` |
| Claude tests | `baselines/claude_*.py`, `local/claude_run.py`; needs an API key and costs money |

Section B's commands are how the results were made. They have not been rerun from a fresh clone. `full_bench.py` also expects `outputs/claude_agents/final.json` and `sets.json`; both are in `source/config/`.

## Settings of the published runs

`tail 3, soft 4, risk 0.05, noise 0.1, grow 0.15, temper 0.5, switch 0.5, scales 0.75/1/1.33, mirrored maps, 24 images`. Chosen on 20 tuning samples and then frozen. The samples are listed in `source/config/sets.json`.
