# J3: early stopping on the reorder finish (lso headline; r2o, cv5)

All 40 volumes, 25,346 episodes, budget 50, replay on identical episodes with J1's dumps and models; `ref` = J1's B on every
episode, column and budget. Budget columns: true reruns. Points/images vs `ref`, 95% interval over volumes. `*` = scoring-day
volume (number withheld). Q = the direction model's rating of the best unchecked side. Every setting tried is listed (the frontier).

| lso | exact | images mean / p90 | w1 | w2 | @10 | @12 | @15 | @20 | @25 | raster | outward | choosing days | points | images | volumes losing > 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 84.9% | 16.98 / 20 | 88.8% | 93.2% | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 94.0% / 16.76 | 82.9% / 17.03 | 88.3% / 16.61 | | | |
| abs02 | 84.5% | 14.93 / 18 | 88.8% | 94.1% | 31.0% | 66.4% | 83.0% | 84.5% | 84.5% | 92.9% / 14.94 | 82.7% / 14.93 | 88.1% / 14.34 | -0.34 (-0.84, 0.00) | -2.05 (-2.34, -1.77) | 10*, 36 -3.4 |
| abs05 | 83.0% | 13.90 / 17 | 89.5% | 95.6% | 31.0% | 65.7% | 81.5% | 83.0% | 83.0% | 92.5% / 14.08 | 81.0% / 13.86 | 85.9% / 13.30 | -1.85 (-3.09, -0.71) | -3.09 (-3.58, -2.65) | 10*, 36 -14.1, 20 -11.0, 33, 21, 40, 11*, 35 |
| rel05 | 84.7% | 16.41 / 20 | 88.7% | 93.4% | 31.0% | 66.5% | 83.1% | 84.7% | 84.7% | 93.0% / 16.04 | 82.9% / 16.49 | 88.3% / 16.08 | -0.18 (-0.60, 0.00) | -0.58 (-0.79, -0.39) | 10* |
| rel10 | 84.6% | 15.71 / 19 | 88.8% | 94.0% | 31.0% | 66.5% | 83.1% | 84.6% | 84.6% | 92.9% / 15.27 | 82.9% / 15.80 | 88.3% / 15.17 | -0.23 (-0.72, 0.00) | -1.28 (-1.55, -1.01) | 10* |
| rel20 | 83.8% | 14.41 / 17 | 89.2% | 95.3% | 31.0% | 66.2% | 82.2% | 83.8% | 83.8% | 92.6% / 14.53 | 81.9% / 14.39 | 87.0% / 14.07 | -1.07 (-1.84, -0.42) | -2.57 (-2.99, -2.19) | 10*, 35 -7.4, 32 -5.3, 36, 40, 21, 06 |
| abs05m2 | 83.6% | 13.96 / 17 | 89.5% | 95.6% | 31.0% | 66.2% | 82.0% | 83.6% | 83.6% | 92.5% / 14.18 | 81.7% / 13.92 | 86.8% / 13.39 | -1.31 (-2.25, -0.46) | -3.02 (-3.49, -2.61) | 10*, 20 -11.0, 21 -7.8, 36 -6.7, 11*, 35, 33 |
| abs05m3 | 84.6% | 14.31 / 17 | 89.3% | 95.3% | 31.0% | 66.5% | 83.0% | 84.5% | 84.6% | 93.7% / 14.58 | 82.6% / 14.26 | 88.0% / 13.85 | -0.32 (-0.85, -0.02) | -2.67 (-3.07, -2.34) | 21 -7.8, 10* |
| rel20m3 | 84.7% | 15.06 / 18 | 89.2% | 94.5% | 31.0% | 66.5% | 83.1% | 84.7% | 84.7% | 93.7% / 15.02 | 82.8% / 15.07 | 88.2% / 14.78 | -0.18 (-0.48, 0.00) | -1.92 (-2.24, -1.62) | 10*, 21 -4.1 |
| fp_abs02 | 84.7% | 16.25 / 19 | 88.8% | 94.2% | 31.0% | 66.4% | 83.1% | 84.7% | 84.7% | 93.2% / 15.97 | 82.9% / 16.31 | 88.3% / 15.77 | -0.15 (-0.50, 0.00) | -0.74 (-0.94, -0.55) | 10* |
| fp_abs05 | 84.6% | 15.46 / 19 | 89.3% | 95.2% | 31.0% | 66.3% | 83.0% | 84.6% | 84.6% | 92.9% / 15.31 | 82.8% / 15.49 | 88.2% / 14.97 | -0.26 (-0.73, 0.00) | -1.52 (-1.89, -1.22) | 10*, 36 -2.2 |
| fp_rel20 | 84.8% | 16.70 / 20 | 88.8% | 93.7% | 31.0% | 66.4% | 83.2% | 84.8% | 84.8% | 93.7% / 16.41 | 82.9% / 16.76 | 88.3% / 16.38 | -0.04 (-0.16, +0.03) | -0.29 (-0.46, -0.15) | 10* (under 5) |
| jg20_abs05 | 84.0% | 14.72 / 18 | 89.3% | 95.2% | 31.0% | 66.1% | 82.4% | 84.0% | 84.0% | 93.0% / 14.94 | 82.1% / 14.67 | 87.3% / 14.23 | -0.86 (-1.58, -0.27) | -2.27 (-2.64, -1.94) | 10*, 20 -8.1, 36 -6.0, 40, 21, 33 |
| jg35_abs05 | 83.5% | 14.42 / 18 | 89.3% | 95.3% | 31.0% | 65.9% | 81.9% | 83.5% | 83.5% | 92.8% / 14.65 | 81.5% / 14.37 | 86.6% / 13.88 | -1.36 (-2.32, -0.51) | -2.56 (-2.98, -2.19) | 10*, 20 -10.3, 36 -9.6, 40 -5.3, 33, 21, 35, 11* |
| jg20_fp_abs05 | 84.7% | 15.80 / 19 | 89.1% | 94.9% | 31.0% | 66.3% | 83.1% | 84.7% | 84.7% | 93.1% / 15.73 | 82.9% / 15.81 | 88.3% / 15.38 | -0.19 (-0.59, 0.00) | -1.19 (-1.49, -0.92) | 10* |

| setting | r2o exact / images | r2o points | r2o images | r2o volumes losing > 5 | cv5 exact / images | cv5 points |
|---|---|---|---|---|---|---|
| ref | 75.8% / 19.08 | | | | 87.2% / 16.55 | |
| abs02 / abs05 | 73.4% / 17.19 ; 69.6% / 15.86 | -2.41 ; -6.19 | -1.88 ; -3.22 | 20 -30.0, 38, 21, 33, 10* ; 10 volumes | 86.6% / 14.12 ; 85.9% / 13.16 | -0.60 ; -1.26 |
| rel05 / rel10 / rel20 | 75.6 / 18.45 ; 74.9 / 17.50 ; 69.2 / 15.91 | -0.19 ; -0.87 ; -6.61 | -0.62 ; -1.57 ; -3.17 | 10* ; 10*, 20 -10.0 ; 15 volumes | 87.0 / 15.93 ; 86.9 / 14.89 ; 86.2 / 13.80 | -0.18 ; -0.33 ; -0.95 |
| abs05m2 / abs05m3 / rel20m3 | 69.8 / 15.88 ; 70.9 / 16.07 ; 72.4 / 16.56 | -5.95 ; -4.89 ; -3.37 | -3.20 ; -3.00 ; -2.52 | 10 ; 8 ; 10 volumes (20 -35.5, 36 -34.0 ...) | 86.1 / 13.29 ; 86.5 / 13.73 ; 87.0 / 14.64 | -1.04 ; -0.67 ; -0.17 |
| fp_abs02 / fp_abs05 / fp_rel20 | 75.4 / 18.47 ; 75.1 / 17.54 ; 75.7 / 18.64 | -0.35 ; -0.67 ; -0.04 | -0.61 ; -1.54 ; -0.43 | 10* ; 10*, 24 -5.3 ; none | 86.8 / 15.44 ; 86.8 / 14.76 ; 87.2 / 16.20 | -0.37 ; -0.38 ; -0.03 |
| jg20_abs05 / jg35_abs05 / jg20_fp_abs05 | 72.1 / 16.93 ; 71.4 / 16.72 ; 75.3 / 17.96 | -3.73 ; -4.38 ; -0.52 | -2.15 ; -2.35 ; -1.12 | 8 ; 8 ; 10* | 86.5 / 13.95 ; 86.2 / 13.61 ; 86.9 / 15.09 | -0.73 ; -1.03 ; -0.30 |

**Rules.** 2: stop when Q < bar. 3 (relative): stop when Q < c times the rating the model gave the side most recently checked and
rejected at the current best; so the bar scales with how this specimen's ratings run, and it resets after every move. 4: rule 2/3
may stop only once k neighbours are known worse (previous best counts). 5: both focus neighbours checked before any stop. 6 (declared
after rules 2-5 ran, before rule 4's fix): no stop while the jump's remaining estimate points > h steps toward an unchecked side.

**Picks (choosing days, lso)** default-pick / fast-pick: abs02 / abs02; rel10 / rel20; rel20m3 / abs05m2; fp_abs05 / fp_abs05;
jg20_fp_abs05 / jg35_abs05. **No pick passes the default rule on all 40.** Closest: jg20_fp_abs05 (lso -0.19, r2o -0.52 points,
-1.19 / -1.12 images; blocked by vol_10* under both splits and by r2o's -0.52), fp_abs05 (-0.26 / -0.67; vol_10*, r2o vol_24 -5.3),
rel20m3 (passes lso: -0.18, -1.92 images; r2o -3.37 with 10 volumes > 5). Of all 15 settings, only **fp_rel20** passes
(lso -0.04 points, -0.29 images; r2o -0.04, -0.43): named **default**, but it was NOT the choosing-day pick and saves under half an image.
**Fast: abs05m2**: lso 83.6% / 13.96 (-1.31 points, -3.02 images; worst volume vol_20 -11.0), at or above v3_clean's 83.0%. Under
r2o it costs 5.95 points with 10 volumes losing more than 5 (vol_20 -35.5, vol_36 -34.0): not robust to an unseen recording type.
## What it shows
- vol_10* blocks most rules: it loses more than 5 points under lso for every setting except abs05m3, rel20m3 and fp_rel20 (48
  of its episodes fail under each of abs02, rel10, fp_abs05, mostly stopping one step off on stig y), and under r2o for all but fp_rel20.
- The relative bar does what it was meant to under lso (rel10: -0.23 points for -1.28 images, only vol_10* > 2), but under r2o
  rel20 collapses like abs05: a raster-trained model's ratings are not consistently scaled on outward volumes either.
- Forcing the focus pair is the most robust guard: fp_abs05 halves abs05's saving but cuts its loss from -1.85 to -0.26 (lso) and
  from -6.19 to -0.67 (r2o); the focus misses of vol_20, vol_21 go away. Min checks do not fix vol_21 (-7.8 under abs05m3).
- r2o is the binding control: the raster-trained direction model is over-confident on outward volumes (abs02 alone: -2.4 points,
  vol_20 -30). No stop that leans on its ratings without the focus pair passes r2o.
## Limits
- Replay only; ranker bar 0.2 and models unchanged. Rule 6 was declared after seeing rules 2-5 on all 40 (incl. vol_10*). Rule 4's
  first run had an inverted condition; fixed and rerun before any choice.
- Untested: fp combined with min checks; the rel rule excluding forced checks from its reference; why vol_10* fails.
Files: `night2/j3_stop.py` (engine), `j3_report.py`, `j3_diag.py`; `night2/out/j3/`: `tables.md` (full tables, picks, blockers), logs,
`{cv5,lso,r2o}.npz` (keys `<ref|default|fast|fp_abs05|jg20_fp_abs05>|<budget>|<vol>`, J1's layout); parts on Jess in `out/j3/parts/`.
