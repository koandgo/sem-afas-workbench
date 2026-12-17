# P1: image audit of the finish (cv5, all 40 volumes, 25,346 starts)

| Controller (evaluator) | exact | mean images | p90 | within 1 | within 2 | <=10 | <=12 | <=15 | <=20 | <=25 |
|---|---|---|---|---|---|---|---|---|---|---|
| `v3_clean`, real code via `env.TableEp` | 85.22% | 17.851 | 24 | 89.0% | 93.4% | 0.0% | 0.0% | 45.9% | 77.2% | 83.1% |
| `v3_clean`, replay (fc02 order "v3") | 85.22% | 17.851 | 24 | 89.0% | 93.4% | 0.0% | 0.0% | 45.9% | 77.2% | 83.1% |
| Reorder, real code (`v4_reorder` episode code, PHI off, v3 ranker, fc02 `dir_all`) | 87.19% | 16.553 | 19 | 90.4% | 93.7% | 0.0% | 0.0% | 46.5% | 86.0% | 87.1% |
| Reorder, replay (fc02 order "model", tau 0) | 87.19% | 16.553 | 19 | 90.4% | 93.7% | 0.0% | 0.0% | 46.5% | 86.0% | 87.1% |

Budget columns: truncation of the 50-image run (a rerun can only do as well or better). Raster `vol_01`-`13`: reorder 98.4% / 15.66, v3 98.3% / 16.07. Outward `vol_14`-`40`: reorder 84.8% / 16.74, v3 82.4% / 18.23. Choosing days: reorder 90.7% / 16.15, v3 88.2% / 17.51.

**Where the images go** (mean per episode; share of episodes with at least one)

| Part | `v3_clean` | Reorder |
|---|---|---|
| Start | 1.00 (100%) | 1.00 (100%) |
| Probes | 6.00 (100%) | 6.00 (100%) |
| Jump landing | 0.99 (99.0%; 1.0% land on the start or a probe, free) | 0.99 |
| Neighbour checks that led to a move | 1.51 (67.8%) | 1.45 (67.7%) |
| Neighbour checks rejected | 7.36 (100%): about 5.2 at the final position, 2.2 at earlier ones | 6.11 (100%): 5.2 final, 0.9 earlier |
| Return to the final position | 1.00 (100%) | 1.00 (100%) |
| Total (ledger = image count in every episode; none left the area) | 17.85 | 16.55 |

| Landing (reorder) | share | images | moves | rejected | exact | floor walk | floor own path | floor confirm |
|---|---|---|---|---|---|---|---|---|
| exact | 31.3% | 15.13 | 0.14 | 6.00 | 97.3% | 7.99 | 8.13 | 15.02 |
| 1 off | 34.8% | 16.07 | 1.23 | 5.85 | 93.2% | 8.99 | 9.22 | 15.13 |
| 2 off | 19.2% | 17.42 | 2.25 | 6.18 | 82.5% | 9.99 | 10.24 | 16.21 |
| 3+ off | 14.7% | 19.60 | 3.71 | 6.90 | 57.4% | 12.02 | 11.70 | 17.67 |
| all | 100% | 16.55 | 1.45 | 6.11 | 87.2% | 9.31 | 9.44 | 15.68 |

Floors, same landing. Walk: one image per step on a shortest path, no checks. Own path: the controller's accepted moves only.
Confirm: own path + every neighbour of the final position not already imaged + one return (least cost of checking all six).

## What it shows
- **No free saving exists.** Every image charged is either the start, a probe, the landing, a neighbour check, or the one
  final return. No charged image is at a position imaged earlier, except the final return (0 such images in 25,346 episodes, both controllers).
- **Returns: both controllers go straight from one neighbour to the next** (`look()` in `v3_clean/ctrl.py` and
  `v4_reorder/ctrl.py` moves to the next neighbour directly; only the stop is preceded by `move_to(b)`). The rules
  (`env.py`, and `sem_fastgym/simulator.py` `step`/`move_to`/`stop`) charge one image for any move of any length and
  score `stop()` at the current position, so exactly one return is needed, and it is always paid once (100% of episodes; the last
  image before stopping is always a rejected neighbour). Moving back to B after every rejected check would cost +5.13 images (21.68).
- **Positions already imaged:** the start or a probe is a neighbour of B in 8.5% (v3) / 12.1% (reorder) of episodes; it is
  compared from the stored image at no cost (0.10 / 0.14 per episode; 394 / 605 of these comparisons led to a move). Earlier B's and rejected
  positions are skipped without a comparison or an image.
- **Evaluators agree exactly.** Real code and replay charge the same positions in the same order in 100% of episodes (both
  controllers), same image counts and outcomes. The official simulator matches the table run on 80 of 80 episodes (40 starts,
  fold 0, 5 per volume, both controllers): same outcome and image count.
- **The cost is the confirmation rule, not waste.** After an exact landing the reorder finish spends 7.1 images (6 checks + return),
  against a confirm floor of 7.0 (15.02 - 8). Over all episodes it is 0.87 images above the confirm floor: that is the wrong turns
  (rejected checks at positions it later left), roughly the most a better order could save without skipping checks. Going below about 15.7 images means
  not checking every neighbour of the stop (J3) or replacing the walk with a second jump (J5); both can change where it stops.
- Not run (changes where it stops): free comparisons first in `v3_clean` (reorder already does); a second jump for far landings.

## Limits
- cv5 only; days held out and raster-trained models not run (the counts are a property of the code, not the split).
- Official check: 80 episodes, fold 0 only. fc02's `simulate` puts the microscope at a free landing (1%); harmless here, as
  every episode made a paid check. The final/earlier split of rejected checks is approximate (about 0.03 images).

Files: `night2/p1_audit.py`; `night2/out/p1/p1.log`, `p1_official.log`, `report_tables.md`, `p1_fold{0-4}.npz` (per-episode ledgers). Inputs copied from Jess: `night2/out/p1/dump/`, `night2/out/p1/cache/`.
