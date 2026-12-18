# SEM-FASTGym benchmark: handoff context

Paste or point the Claude desktop app at this file first. Written 2026-12-15 ~1:50 PM.

## Goal
Run the full SEM-FASTGym V1.0 baseline benchmark (paper: "SEM-FASTGym: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on SEM") as fast as possible. **DeepFocus is skipped for now.** The user wants to speed things up by also running parts on other machines, specifically a marimo **molab** notebook (and possibly Google Colab or another computer).

## Where things are
- Project (local-only, NOT in OneDrive): `C:\Users\koand\Projects\SEM-FASTGym`
- Python env: `.venv` in the project (Python 3.12, torch 2.5.1+cu121, GTX 1650 4 GB works). Always call `.venv\Scripts\python.exe` by full path. Use `-I` / don't run Python from inside the dataset folder.
- Dataset: `data/sem_fastgym_v1/` (40 volumes x 729 images, extracted). Source zip: `resources/SEM-FASTGym_v1.0.zip` (2.7 GB). Zenodo DOI 10.5281/zenodo.25042491; `scripts/download_dataset.py` re-downloads it.
- `local/`: run script `run-fastgym-baselines.ps1`, old logs, `sem-fastgym-code.zip` (205 KB, code only: no data, outputs or venv, for uploading to other machines), this file. `resources/` and `local/` are gitignored.
- Git: the `origin` remote was removed on purpose; the repo is fully disconnected from the original (which was only a local clone in Downloads). History kept, branch `main`. Do not re-add a remote or push anywhere unless the user asks.
- The old OneDrive copy under `Documents\Codex\...\work` is stale and being deleted. Never use it.

## Machine
Laptop i7-1065G7 (4 cores / 8 threads, throttles), 32 GB RAM, GTX 1650 Max-Q. Per-core speed is the bottleneck, which is why other machines help. The GPU only matters for DeepFocus (skipped) and the RL/imitation net training.

## Status (as of ~1:47 PM)
- Done: all 40 recorded-image tables (`outputs/baselines/tables`, + manifest); stop-at-start control run (`outputs/stop-at-start`, success 0.18%, wrong_spot 98.7%); 19 tests pass.
- Running now: `python -m baselines.tables_open --workers 7` (open-world tables), 13 of 40 done at 1:47, roughly 1 table per 1.5-2 min, so done about 2:30-2:45 PM.
- Queued: a hidden PowerShell process (PID 21032) runs `local/run-fastgym-baselines.ps1 -Workers 7 -SkipDeepFocus -ImitationWorkers 5`. It waits for PID 10636 (the tables_open run) to exit, then runs the remaining stages in order:
  tables (skips built) -> open-tables -> open-frames -> median-tables -> classical-50 / classical-25 (stop_at_start, random_sampling, coordinate_sweep, hill_climb, quadratic_line_search, nelder_mead, beacon, gpr_exploit, ong1997) -> agent-features -> agent-boundary -> dagger -> interpolation -> dagger-augmented -> mapfost-tables -> mapfost-50/25 -> comparison plots.
  Per-stage logs and `status.txt` go to `outputs/run-logs/<timestamp>/` (stage `.log` + `.err`).
- NOT started: 5-fold RL CV (`scripts/run_cv5.py`), cap-25 RL re-eval, deployment ONNX export, DeepFocus.
- Do not kill PIDs 10636 / 24748 / 21032 or their workers. Do not let the laptop sleep. All stages resume from on-disk caches if restarted.

## Ways to speed up (user's idea: use molab)
Everything per-fold is independent. `configs/folds_cv5.json` has 5 folds (8 val / 32 train volumes each, split_seed 0).
- Classical baselines: `scripts/run_baselines.py --main-budget 50|25 --workers N --no-plot --methods ... --folds K`
- Imitation: `python -m baselines.imitation --workers N [--augment] --folds K`
- Prerequisite caches must exist on the machine first: `outputs/baselines/tables`, `tables_open`, frames/median (`frames_open`, `tables_open --add-median`), `mapfost_tables`, plus `outputs/feature_tables/...` (`scripts/build_feature_tables.py`, `build_oob_tables.py`, `precompute_interpolation_tables.py`) for imitation. The baseline caches are only a few MB, so build once and copy them; do not rebuild per machine.
- molab (marimo cloud notebooks): per its docs ~4 CPUs / 32 GB RAM default, free, ~12 h session cap, "reasonable use" policy (abuse can get an account banned), no documented idle timeout. Free-tier Colab: CPU count unpublished, ~12 h / ~90 min idle are third-party figures. Check live with `nproc`.
- molab has no GitHub repo to clone (we removed the remote). Upload `local/sem-fastgym-code.zip`, then run `scripts/download_dataset.py` inside the notebook to fetch the 2.7 GB dataset from Zenodo (avoids uploading it), then copy in the finished cache folders (zip `outputs/baselines` and `outputs/feature_tables` once they exist).
- Best plan: wait for the laptop to finish building caches (~2:45 PM), then give folds 1-4 to 2-3 molab notebooks while the laptop runs fold 0 (or the RL-CV stage on the GPU), then copy each fold's result folders back into `outputs/` here and run `scripts/plot_baselines.py --budget 50` / `25`.
- Hazel (NCSU HPC) might be an option if the user has access; there is a `hazel_gp_workflow` folder in Downloads. Ask the user.

## Rules for the next session
- I cannot log in to molab/Colab myself; with computer-use the user must approve each step. Never ask for or enter the user's passwords or tokens. Ask before uploading anything to an external service. Uploading the code zip is small, but the dataset is public (Zenodo), so prefer re-downloading it over uploading.
- The user wants it done ASAP; keep the laptop job running while setting up the molab side.
- First action in the new session: run `Get-CimInstance Win32_Process` for python/powershell to confirm PIDs 10636 or 21032 are still alive, and read the newest `outputs/run-logs/*/status.txt`.
