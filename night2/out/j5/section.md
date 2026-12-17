# J5: second jump from the neighbour images the finish takes anyway (lso headline; r2o, cv5)

All 40 volumes, 25,346 episodes, budget 50, replay on identical episodes (J1's dumps and direction models). `ref` = reorder
finish, reproduced from J1: 84.87% / 16.984 (lso), 87.19% / 16.553 (cv5), 75.78% / 19.076 (r2o), identical to J1's B on
every episode, column and budget. Budget columns: true reruns. Differences vs `ref`, 95% interval from resampling volumes.
r2o rows for vol_01-13 are the cv5 results (J1's convention). `*` = scoring-day volume (number withheld).

| split | setting | exact | images mean / p90 | over 25 | w1 | w2 | @10 | @12 | @15 | @20 | @25 | points | images | volumes > 2 points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lso | ref | 84.87% | 16.98 / 20 | 2.30% | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | | | |
| lso | nb_m6 | 85.12% | 17.00 / 20 | 2.30% | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 85.1% | 85.1% | +0.25 (+0.07, +0.49) | +0.02 (+0.01, +0.04) | 02 +3.8, 03 +2.9, 32 +2.1, 31*+ |
| lso | all_m6 | 85.00% | 17.00 / 20 | 2.30% | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 85.0% | 85.0% | +0.13 (+0.02, +0.28) | +0.02 (+0.00, +0.04) | 32 +2.1 |
| r2o | ref | 75.78% | 19.08 / 24 | 6.83% | 81.2% | 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | | | |
| r2o | nb_m6 | 75.87% | 19.08 / 24 | 6.83% | 81.3% | 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.9% | +0.08 (+0.00, +0.25) | +0.01 (+0.00, +0.02) | 32 +2.6 |
| r2o | all_m6 | 75.78% | 19.08 / 24 | 6.83% | 81.2% | 87.6% | 14.5% | 34.1% | 63.6% | 75.0% | 75.8% | +0.00 | +0.00 | none |
| cv5 | ref / nb_m6 / all_m6 | 87.19 / 87.32 / 87.31% | 16.55 / 16.56 / 16.58 | 2.70% (all) | 90.4% | 93.7% | 46.0% | 75.6% | 85.9% | 87.1-87.2% | 87.2-87.3% | +0.13 ; +0.12 | +0.01 ; +0.03 | 32 +3.7 ; 32 +2.2 |
| lso | ref_R3 (J4) | 85.63% | 16.89 / 20 | 1.45% | 89.6% | 93.3% | 31.0% | 66.5% | 83.3% | 85.6% | 85.6% | +0.75 (-0.02, +2.25) | -0.09 (-0.18, -0.02) | 14 +14.5 |
| lso | nb_m6_R3 | 85.88% | 16.91 / 20 | 1.45% | 89.7% | 93.3% | 31.0% | 66.5% | 83.3% | 85.8% | 85.9% | +1.00 (+0.09, +2.54) | -0.07 (-0.16, +0.01) | 14 +14.5, 02, 03, 32, 31*+ |
| r2o | ref_R3 / nb_m6_R3 / all_m6_R3 | 76.24 / 76.32 / 76.24% | 18.72 / 18.73 / 18.72 | 5.06% | 81.7-81.8% | 87.8% | 14.5% | 34.1% | 63.6% | 75.4% | 76.2-76.3% | +0.46 / +0.54 / +0.46 | -0.36 / -0.35 / -0.36 | 14 +8.7 (all three) |

Settings: `<nb|all>_<trigger>`; nb = neighbours only, all = also start, six probes and the jump vector. Trigger choice on the
lso choosing days (pre-declared: fewest images with exact no more than 0.25 points below `ref` there): both pick **m6** (ask only
once all six landing neighbours are rejected). Every trigger costs images on the choosing days (+0.02 to +0.10); m6 costs least.
All triggers (lso, all 40, points / images vs ref): nb m2 +0.17 / +0.06, m3 +0.24 / +0.07, mv2 +0.18 / +0.04, mv1 +0.15 / +0.06;
all m2 +0.17 / +0.04, m3 +0.13 / +0.04, mv2 +0.26 / +0.03, mv1 +0.25 / +0.06. r2o: all within +0.20 points and +0.02 images.
nb m2 / m3 lose vol_38 3-7 points (lso) and 11-21 (cv5). Full tables: `tables.md`.

**How often it fires (lso).** m6: asked in 20% of episodes, fires in 0.3% (nb) / 0.4% (all). mv2: asked 48%, fires 4.5% / 2.6%;
mv1: fires 7.4% / 3.8%. Of fired re-jumps only 14-39% (lso) were asked where the offset really was 2+ on a knob, and the
target is further from the optimum (L1) than where it jumped from in 55-80% of fired cases (nb m6 is the exception: 67% closer,
but 0.3% of episodes). Under r2o the `all` model almost never fires (0.0-0.4%): trained on 8.9k raster rows, its predictions shrink.
**By landing error (lso, nb_m6 vs ref):** L1 0: 97.6% / 15.04 both; 1: 93.5% / 16.11 both; 2: +0.34 points, +0.02 images;
3+: +0.75 points, +0.07 images (fires on 1.0%). It does not touch the 14-17-image episodes it was meant for.

**Diagnostic (`diag.md`): the estimate itself.** At the landing with all six neighbours imaged, the re-jump estimate is exact on
all three knobs in 36.6% (nb) / 45.5% (all) of lso episodes against 19.3% for the landing (r2o: 20% against 1.9%; mean L1 error
1.66 to 0.97 lso, 3.07 to 1.95 r2o). So the images do carry position information, but mostly 1-step corrections the finish
makes anyway; for the "2+ on some knob" decision the precision is 36-42% (lso) and recall 30-57%.

**Entry rule** (lso AND r2o: points >= -0.5, images lower, no volume losing > 5): **nb_m6 and all_m6 FAIL** (images +0.02 lso,
+0.01 / +0.00 r2o; no volume loses). With R = 3 both "pass" vs `ref`, but only through the walk limit: against `ref_R3` the
re-jump adds +0.25 / +0.13 points (lso) and +0.02 images. The two do not overlap because the re-jump hardly fires.

## What it shows
- The second jump from neighbour images does not cut images under any trigger or split. When the landing is 2+ off, the first
  check usually finds a sharper neighbour and the finish starts walking, so "no accepted move" triggers rarely ask where it
  matters; the "after moves" triggers ask there but the model's 2+ calls are wrong more often than right.
- The small exact gains (+0.1 to +0.25 points, intervals touching or near zero) come from a handful of stuck episodes
  (vol_02, vol_03, vol_32), not from saved walking. vol_14 is not helped (its fix is J4's walk limit).

## Limits
- Replay only. One model size; fire threshold fixed at "rounded 2+" (as asked); relaxed rules (L1 >= 2, lower threshold) and
  asking at the landing before any check were not run. The r2o `all` model has little data; a weighted or larger one untested.
- nb training weights per knob were set from J1's lso and r2o landing distributions (all 40 volumes; a weighting, not an input).
- The lso inner split for `all` groups by day; cv5 / r2o by volume (j % 4).

Files: `night2/j5_rejump.py` (models, engine, runs), `j5_report.py`, `j5_diag.py`; `night2/out/j5/`: `tables.md`, `diag.md`, logs,
`named.json`, `{cv5,lso,r2o}.npz` (keys `<ref|nb_m6|all_m6|ref_R3|nb_m6_R3|all_m6_R3>|<budget>|<vol>`; J1's 12 columns, then 12 asked,
13 fired, 14 L1 where asked, 15 L1 of the re-jump target (99 = outside), 16-18 offset where asked). Models and parts on Jess in
`out/j5/cache/`, `out/j5/parts/`.
