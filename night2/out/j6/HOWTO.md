# v4 entry: how to reproduce (J2's how-to, updated by J6a: walk limit R = 3 is now the default)

From `probe-jump/` in a checkout that has `tables/` (the per-image feature tables) and the `sem-fastgym` env.
`PY` = the env's python (`C:\Users\jessi\miniconda3\envs\sem-fastgym\python.exe` on Jess). Times are Jess (16 threads).
Run the official-simulator steps only where SEM-FASTGym and its dataset are present (`env.py`: `../SEM-FASTGym` or
`SEM_FASTGYM_DIR`).

## What changed in J6a

`v4/ctrl.py` now has `walk_limit` (default `WALK_LIMIT = 3`): the finish never checks or accepts a neighbour more than 3
steps (largest offset on any knob) from the landing (J4's rule). `walk_limit=None` gives the old behaviour exactly.
The episode code is now a copy of `v4_reorder`'s (with the limit added), not an import; models and cache lookup are unchanged.

    controller(models)                      # default: walk limit 3
    controller(models, walk_limit=None)     # J2's v4 (no limit)
    make_controller(train_vols, walk_limit=...), load_final(walk_limit=...)

The walk limit changes no model: the final model is still `night2/out/j2/final_model/v4_all40.joblib`.

## 0. Prerequisite: J1 (dumps and direction models)

    PY night2/j1_baseline.py                              # ~40 min: night2/out/j1/{dump,cache,parts}, cv5/lso/r2o.npz

J1 reads cv5 models from `v3_clean/cache` and `finish/cache` when present; without them it trains them (longer).

## 1. Replay of the walk limit (J4)

    PY night2/j4_walk.py --run --report                   # night2/out/j4/{cv5,lso,r2o}.npz, keys <setting>|<budget>|<vol>

## 2. The entry as real code (J6a)

    PY night2/j6a_realcode.py --table                     # ~10 min: v4/ctrl.py via env.TableEp, all 25,346 starts, walk limit
                                                          # 3 vs J4 ref_R3 and None vs J1 B (10 processes, 1 thread each)
    PY night2/j6a_realcode.py --table --report            # seconds: totals and identical-episode counts again
    PY night2/j6a_realcode.py --official                  # ~5 min: J2's 200 episodes, walk limit 3, official + table + replay
    PY night2/j6a_realcode.py --official --n 5            # smoke test

(J2's `night2/j2_realcode.py` imports `v4/ctrl.py` and so now runs the default, walk limit 3; its comparison targets are
J1's B, so use `j6a_realcode.py` instead.)

## 3. Final model (all 40 volumes), unchanged from J2

    PY night2/j2_final.py --train                         # ~15 min (10 threads): night2/out/j2/final_model/v4_all40.joblib
    PY night2/j2_final.py --episode vol_05                # load it and run one episode (now with walk limit 3)
    PY night2/j2_final.py --official 40                   # ~20 s: one start per volume, official vs table (IN-SAMPLE)

In code: `ctrl = importlib`-load `v4/ctrl.py`, then `c = ctrl.load_final()` (walk limit 3) or
`ctrl.load_final(walk_limit=None)`; `c(ep)` runs one episode on any `env.py` episode object (`env.TableEp` or `env.OfficialEp`).

## 4. "Fast" setting (policy C + the same finish), cv5 folds only

    PY night2/j6a_fast_train.py                           # rebuilds P2's stage models as files from P2's cached predictions
                                                          # (needs night2/out/j6/inputs/p2cache): night2/out/j6/fast_models/
    PY night2/j6a_realcode.py --table --fast              # v4/ctrl_fast.py vs P3's C_R3 episodes (night2/out/j6/inputs/p3_cv5.npz)
    PY night2/j6a_realcode.py --official --fast           # J2's 200 episodes on the official simulator

There is no all-40 model for the fast setting (P2's inner out-of-fold scheme would have to be rerun on all 40 volumes).
