# J6a: walk limit R = 3 in `v4/ctrl.py` (default), real code vs replay and official simulator; fast setting (policy C)

**Conclusion.** `v4/ctrl.py` now runs the walk limit R = 3 by default (`walk_limit=None` = old behaviour). Real code equals the
replay on every one of the 25,346 cv5 episodes, with and without the limit, and the official simulator equals both on J2's 200
episodes. The limit changes no model: `night2/out/j2/final_model/v4_all40.joblib` is still the final model.

| check (cv5 models, each volume scored by the fold that holds it out) | result |
|---|---|
| `v4/ctrl.py`, `walk_limit=None`, `env.TableEp`, all 25,346 starts, vs J1 B | 87.19% / 16.553 both; **25,346 / 25,346 identical** |
| `v4/ctrl.py`, `walk_limit=3` (default), all 25,346 starts, vs J4 `ref_R3` | 87.53% / 16.504 both; **25,346 / 25,346 identical** |
| Official simulator, J2's 200 episodes (5 per volume, seed 0), walk limit 3 | 92.0% / 16.02; **200 / 200** official = table = replay |
| Same 200 vs J2's form a (no limit) | 6 episodes differ; 92.0% / 16.02 vs 91.5% / 16.09 |

"Identical" = success, image count and final position all equal.

**Fast setting (step 5): policy C + the same finish, walk limit 3, as real code `v4/ctrl_fast.py`** (cv5 folds only)

| check | result |
|---|---|
| `v4/ctrl_fast.py`, all 25,346 starts, vs P3 `C_R3` (`night2/out/p3/cv5.npz`) | 85.80% / 14.707 both; **25,346 / 25,346 identical** |
| Official simulator, the same 200 episodes | 88.0% / 14.54; **200 / 200** official = table = replay |

Stage models: P2 saved only predictions, so `night2/j6a_fast_train.py` refits them (20 = 5 folds x 4 stages, P2's recipe) and
checks the held-out predictions equal P2's cached ones exactly (max difference 0). 17 of 20 matched at once. Fold 1 stages 1-3
did not: P2's driver changes `Traj.active` in place while tasks are still being sent to workers, so fold 1's outer models had
trained without the stays of the groups already moved on (stage 1: group 0; stage 2: group 0 and the first 2 volumes of group
1; stage 3: group 0); with early stopping's random validation split that gives a different model. Refitting with exactly those
rows (found from P2's log timing) matches exactly. This is a reproducibility quirk of P2's fold-1 models, not a leak (only
fewer training rows of training volumes). No all-40 model for the fast setting.

## What it shows
- The walk limit is implemented exactly as J4 defines it (`night2/j3_stop.py` `inbox`: a neighbour p of the current best is a
  candidate only if max over knobs |p - landing| <= 3; unavailable neighbours cost no image).
- `v4/ctrl.py` no longer imports `v4_reorder`'s episode function; it holds a copy (PHI override off, plain ranker) with the
  limit added. `v4_reorder/` was not edited. With `walk_limit=None` the copy reproduces J1 B on every episode.

## Limits
- Fast setting: cv5 only; its stage models exist only for the five cv5 folds (`night2/out/j6/fast_models/`, 106 MB).
- cv5 only, as asked (no lso / r2o real-code run; J4's replay covers those). Official check on 200 episodes.
- `night2/j2_realcode.py` imports `v4/ctrl.py`, so rerunning it now runs the limit; use `night2/j6a_realcode.py`.

Files: `v4/ctrl.py`, `v4/ctrl_fast.py`, `night2/j6a_realcode.py` (`--fast` for policy C), `night2/j6a_fast_train.py`;
`night2/out/j6/`: logs, `real_table_cv5_wl{None,3}.npz`, `real_table_cv5_wl3_fast.npz`, `official_wl3.npz`,
`official_fast_wl3.npz` (rows: official 5 | table 5 | replay 5), `fast_models/`, `HOWTO.md`. Same on Jess (plus `inputs/`).
