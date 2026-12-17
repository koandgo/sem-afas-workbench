# J2: how to reproduce

From `probe-jump/` in a checkout that has `tables/` (the per-image feature tables) and the `sem-fastgym` env.
`PY` = the env's python (`C:\Users\jessi\miniconda3\envs\sem-fastgym\python.exe` on Jess). Times are Jess (16 threads).
Run the official-simulator steps only where SEM-FASTGym and its dataset are present (`env.py`: `../SEM-FASTGym` or
`SEM_FASTGYM_DIR`).

## 0. Prerequisite: J1 (dumps and direction models)

    PY night2/j1_baseline.py                              # ~40 min: night2/out/j1/{dump,cache,parts}, cv5/lso/r2o.npz

J1 reads cv5 models from `v3_clean/cache` and `finish/cache` when present; without them it trains them (longer).

## 1. Add-backs under cv5, lso, r2o

    PY night2/j2_addbacks.py                              # ~23 min, 13 parts, 7 at a time x 2 threads
    PY night2/j2_addbacks.py --part cv5:0 --check         # one part, ~3 min (smoke test)
    PY night2/j2_addbacks.py --report                     # seconds: night2/out/j2/{cv5,lso,r2o}.npz and tables.md

Each part checks that form a equals J1's controller B on every column at every budget. Near-weighted rankers: read from
`finish/cache/rank_all_near_<key>.joblib` (cv5) or trained into `night2/out/j2/cache/` (~1.5 min each).

## 2. The simple entry as real code

    PY night2/j2_realcode.py --table                      # ~10 min: v4/ctrl.py via env.TableEp, all 25,346 starts, 5 folds in parallel
    PY night2/j2_realcode.py --table --report             # seconds: totals and identical-episode count again
    PY night2/j2_realcode.py --official                   # ~3.5 min: 200 episodes, forms a and d, official + table + replay
    PY night2/j2_realcode.py --official --n 3             # smoke test

`--official` needs `night2/out/j2/cv5.npz` (step 1) and `v4_reorder/cache/models_<key>.joblib` for the five cv5 folds
(form d; it stops rather than train into `v4_reorder/`).

## 3. Final model (all 40 volumes)

    PY night2/j2_final.py --train                         # ~15 min (10 threads): night2/out/j2/final_model/v4_all40.joblib
    PY night2/j2_final.py --episode vol_05                # load it and run one episode on the feature table
    PY night2/j2_final.py --official 40                   # ~20 s: one start per volume, official vs table (IN-SAMPLE)

In code: `ctrl = importlib`-load `v4/ctrl.py`, then `c = ctrl.load_final()`; `c(ep)` runs one episode on any `env.py`
episode object (`env.TableEp` or `env.OfficialEp`).
