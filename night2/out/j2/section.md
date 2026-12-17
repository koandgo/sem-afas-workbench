# J2: add-backs with days held out; v4 (simple form) as real code and on the official simulator; final model

All 40 volumes, every start (25,346 episodes), 50-image budget, table replay on identical episodes. Budget columns are true
reruns. a = reorder only (= J1's B, reproduced on every column at every budget in all 13 parts); b = + near-weighted
ranker; c = + 0.97 ranker-alone override (plain ranker); d = both (= `v4_reorder` as committed). r2o: vol_01-13 repeat cv5.

| split | form | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | choosing days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cv5 | a | 87.2% | 16.55 / 19 | 90.4% | 93.7% | 46.0% | 75.6% | 85.9% | 87.1% | 87.2% | 98.4% / 15.66 | 84.8% / 16.74 | 90.7% / 16.15 |
| cv5 | b | 87.6% | 16.47 / 19 | 90.7% | 94.1% | 46.1% | 76.0% | 86.3% | 87.6% | 87.6% | 99.7% / 15.67 | 85.1% / 16.64 | 91.1% / 16.11 |
| cv5 | c | 87.6% | 16.55 / 19 | 90.6% | 93.7% | 46.0% | 76.1% | 86.6% | 87.6% | 87.6% | 99.0% / 15.66 | 85.2% / 16.74 | 91.3% / 16.14 |
| cv5 | d | 88.0% | 16.46 / 19 | 90.9% | 94.1% | 46.1% | 76.3% | 86.9% | 88.0% | 88.0% | 100.0% / 15.67 | 85.5% / 16.63 | 91.5% / 16.09 |
| lso | a | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 |
| lso | b | 83.8% | 16.97 / 20 | 89.4% | 93.9% | 30.7% | 65.7% | 82.2% | 83.8% | 83.8% | 91.7% / 16.73 | 82.1% / 17.02 | 87.4% / 16.53 |
| lso | c | 85.0% | 17.01 / 20 | 89.1% | 93.2% | 31.0% | 67.0% | 83.7% | 85.0% | 85.0% | 92.3% / 16.91 | 83.5% / 17.03 | 89.3% / 16.61 |
| lso | d | 84.4% | 16.96 / 20 | 89.6% | 93.9% | 30.7% | 66.2% | 82.8% | 84.4% | 84.4% | 93.2% / 16.75 | 82.5% / 17.01 | 88.2% / 16.52 |
| r2o | a | 75.8% | 19.08 / 24 | 81.2% | 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | (cv5) | 71.0% / 19.81 | 78.6% / 18.71 |
| r2o | b | 72.1% | 19.01 / 23 | 81.4% | 87.7% | 14.4% | 33.3% | 60.9% | 71.6% | 72.1% | (cv5) | 66.2% / 19.73 | 72.7% / 18.60 |
| r2o | c | 76.8% | 19.10 / 24 | 81.8% | 87.8% | 14.5% | 34.9% | 65.0% | 76.1% | 76.8% | (cv5) | 72.1% / 19.84 | 79.9% / 18.80 |
| r2o | d | 72.8% | 19.03 / 23 | 81.8% | 87.7% | 14.4% | 33.9% | 61.9% | 72.4% | 72.8% | (cv5) | 66.9% / 19.75 | 73.5% / 18.64 |

Against a (paired, 95% interval from resampling volumes). Per-volume numbers for choosing-day volumes only; scoring-day volumes are named only when they lose > 5 points.

| split | form | exact (points) | images | volumes losing > 5 points | choosing-day volumes changing > 2 points |
|---|---|---|---|---|---|
| cv5 | b | +0.45 (+0.10 to +0.98) | -0.08 (-0.21 to +0.01) | none | 35 +2.6, 02 +3.2, 24 +3.3 |
| cv5 | c | +0.44 (+0.13 to +0.83) | -0.00 (-0.02 to +0.01) | none | 32 +4.7, 02 +6.1 |
| cv5 | d | +0.82 (+0.37 to +1.45) | -0.09 (-0.22 to +0.01) | none | 35 +2.6, 24 +3.3, 32 +4.4, 02 +6.1 |
| lso | b | -1.10 (-4.01 to +0.78) | -0.01 (-0.17 to +0.21) | 10, 37 | 37 -40.1, 24 +2.9, 02 +5.0, 39 +10.7 |
| lso | c | +0.16 (-1.59 to +1.33) | +0.03 (-0.01 to +0.08) | 10 | 14 +2.1, 32 +3.0, 22 +3.4, 03 +6.4, 02 +15.7 |
| lso | d | -0.49 (-3.55 to +1.56) | -0.02 (-0.18 to +0.20) | 10, 37 | 37 -40.1, 14 +2.4, 24 +2.9, 32 +3.0, 22 +3.4, 03 +6.4, 39 +10.7, 02 +15.7 |
| r2o | b | -3.67 (-10.06 to +0.70) | -0.06 (-0.19 to +0.06) | 37, 38 | 38 -85.0, 37 -56.8, 24 -3.0, 39 +3.3 |
| r2o | c | +1.01 (+0.39 to +1.86) | +0.03 (-0.09 to +0.16) | none | 40 +2.3, 35 +6.0, 32 +11.4 |
| r2o | d | -3.03 (-9.55 to +1.49) | -0.04 (-0.17 to +0.08) | 37, 38 | 38 -85.0, 37 -56.8, 24 -3.2, 40 +2.3, 21 +2.7, 39 +4.7, 35 +6.0, 32 +6.3 |

**Rule (gain under lso AND r2o, no volume losing > 5 points): b FAILS, c FAILS, d FAILS.** The entry stays the simple form a.

**Real code and official simulator** (cv5 models, each volume scored by the fold that holds it out):

| check | result |
|---|---|
| `v4/ctrl.py` via `env.TableEp`, all 25,346 starts, vs J1 B | 87.19% / 16.553 both; **25,346 / 25,346 identical** (success, images, final position) |
| Official simulator, 200 episodes (5 starts per volume, seed 0), form a | 91.5% / 16.09; **200 / 200** official = table = replay |
| Same 200 episodes, form d (`v4_reorder/ctrl.py` unmodified, its cache) | 91.5% / 16.09; **200 / 200** official = table = replay (d differs from a on 5 of these episodes: 4 on vol_17, 1 on vol_24) |
| Final model (all 40 volumes), official simulator, 40 episodes (1 per volume) | 92.5% / 15.28; 40 / 40 official = table. **In-sample**: shows the pipeline runs, not a score |

## What it shows
- Both add-backs gain under cv5 only. With days held out the near-weighted ranker costs 1.1 points and on raster-to-outward
  3.7 points, and collapses single volumes (vol_37 -40 under lso; vol_38 -85, vol_37 -57 under r2o). In those episodes the optimum is
  imaged and then not taken: the near-weighted ranker refuses the last step into the optimum.
- The 0.97 override gains under lso (+0.16, interval includes zero) and r2o (+1.01, interval excludes zero), but one
  scoring-day volume (vol_10) loses more than 5 points under lso, so it fails the volume rule. Neither add-back changes images (under 0.1 per episode).
- `v4/ctrl.py` imports `v4_reorder`'s episode code and sets the simple configuration (plain ranker, override off); it is the
  replay episode for episode, and the official simulator agrees on every episode checked, for both forms.

## Limits
- r2o rows reuse cv5 for vol_01-13 (as J1), so r2o totals include the cv5 raster gains of b and d. Thresholds (0.2, 0.97) and the weighting power were not re-chosen per split; official check on 200 cv5 episodes only. cv5 near rankers read from `finish/cache` (fc13); lso/r2o ones trained here (same recipe, in `night2/out/j2/cache/` on Jess).

Files: `night2/j2_{addbacks,realcode,final}.py`, `v4/ctrl.py`; `night2/out/j2/{cv5,lso,r2o}.npz` (keys `<a|b|c|d>|<budget>|<vol>`, J1's layout), `real_table_cv5.npz`, `official.npz`, `final_official.npy`, `tables.md`, logs, `HOWTO.md`, `final_model/v4_all40.joblib`.
