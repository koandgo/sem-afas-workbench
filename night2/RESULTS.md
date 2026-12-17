# Final results of the second overnight session (J6b, 17 December 2026)

**Conclusion.** The entry is DEFAULT: the reorder finish with a walk limit of 3 steps (`v4/ctrl.py`, `walk_limit=3`).
With each recording day held out from training (lso, the headline) it stops exactly on the optimum in **85.63%** of
all 25,346 starts, using **16.89 images** on average. The committed `v3_clean` gets 83.02% in 18.74 images. On the
three scoring days, opened once tonight, DEFAULT still uses about 1.9 fewer images than `v3_clean`. Its success gain
there is smaller: +1.07 points against +3.41 on the choosing days. The walk limit's own gain does not appear on the
scoring days (-0.01 points), because all of it comes from one choosing-day volume (vol_14). FAST saves about 1.7 more
images and costs 1.35 points under lso. It loses 8.6 points when the stage models have never seen an outward-recorded
volume (r2o), so it is a labelled option, not the entry.

Every number below is computed from the saved episode arrays by `night2/j6b_final.py` (log:
`night2/out/j6/j6b_final.log`). Settings were all chosen on the choosing days (03-29, 08-24, 10-08, 10-31) before the
scoring days (04-03, 08-27, 10-29) were opened. Nothing was changed after opening them.

## 1. Headline (all 40 volumes, 25,346 starts, 50-image budget)

Exact = stopped exactly on the labelled optimum. cv5 = 5 folds; lso = each recording day held out (headline); r2o =
models trained on the raster volumes 01-13, tested on the outward volumes 14-40 (volumes 01-13 repeat cv5).

| controller | cv5 exact / images | **lso exact / images** | r2o exact / images |
|---|---|---|---|
| **DEFAULT**: reorder + walk limit 3 (the entry) | 87.53% / 16.50 | **85.63% / 16.89** | 76.24% / 18.72 |
| FAST: policy C + reorder + walk limit 3 (labelled option) | 85.80% / 14.71 | 84.27% / 15.18 | 67.64% / 16.92 |
| `v3_clean` (committed reference) | 85.22% / 17.85 | 83.02% / 18.74 | 70.91% / 22.38 |
| reorder, no walk limit (reference) | 87.19% / 16.55 | 84.87% / 16.98 | 75.78% / 19.08 |

Under lso: success if the run is cut off at a given number of images (true reruns at that budget), and how close
the final position is (largest offset on any knob):

| controller | by 10 | by 12 | by 15 | by 20 | by 25 | within 1 step | within 2 steps | 90% of runs use at most |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 31.0% | 66.5% | 83.3% | 85.6% | 85.6% | 89.6% | 93.3% | 20 images |
| FAST | 58.3% | 76.8% | 83.1% | 84.2% | 84.3% | 88.0% | 91.8% | 18 |
| `v3_clean` | 30.6% | 50.9% | 69.4% | 80.3% | 82.7% | 87.2% | 92.6% | 25 |
| reorder | 31.0% | 66.5% | 83.3% | 84.9% | 84.9% | 88.8% | 93.2% | 20 |

Paired differences on identical starts (95% interval from resampling volumes):

| split | DEFAULT - `v3_clean` | DEFAULT - reorder | FAST - DEFAULT |
|---|---|---|---|
| cv5 | +2.31 points (+0.75 to +4.62), -1.35 images | +0.35 (-0.02 to +1.05), -0.05 | -1.73 (-3.94 to +0.03), -1.80 |
| lso | +2.61 (+0.97 to +4.84), -1.85 images (-2.70 to -1.14) | +0.75 (-0.02 to +2.25), -0.09 (-0.18 to -0.02) | -1.35 (-3.35 to +0.71), -1.71 |
| r2o | +5.33 (+2.61 to +8.47), -3.66 images | +0.46 (-0.02 to +1.36), -0.36 | -8.60 (-12.47 to -4.86), -1.80 |

FAST's worst volumes against DEFAULT: lso vol_21 -17.3, vol_34 -13.0, vol_14 -11.3; r2o vol_34 -41.8, vol_23 -37.7, vol_24 -33.5.

## 2. Scoring days, opened once (lso)

Exact / mean images. Choosing days: 25 volumes, scoring days: 15 volumes.

| controller | choosing days | **scoring days** | 04-03 | 08-27 | 10-29 | 03-29 | 08-24 | 10-08 | 10-31 |
|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 89.48% / 16.55 | **78.14% / 17.56** | 90.7% / 17.06 | 0.0% / 21.83 | 95.4% / 16.55 | 96.8% / 16.51 | 69.3% / 18.63 | 87.6% / 16.20 | 96.5% / 15.98 |
| FAST | 87.76% / 14.84 | 77.51% / 15.85 | 87.0% / 15.80 | 0.0% / 19.25 | 95.8% / 14.89 | 98.0% / 14.31 | 63.3% / 16.33 | 84.3% / 15.06 | 96.6% / 14.26 |
| `v3_clean` | 86.08% / 18.36 | 77.07% / 19.48 | 90.8% / 18.80 | 0.0% / 27.09 | 93.6% / 17.58 | 97.1% / 17.88 | 58.2% / 25.03 | 82.7% / 17.35 | 96.0% / 16.62 |
| reorder | 88.34% / 16.61 | 78.15% / 17.70 | 90.7% / 17.06 | 0.0% / 22.58 | 95.4% / 16.57 | 96.8% / 16.51 | 62.1% / 18.98 | 87.6% / 16.23 | 96.5% / 15.99 |

| paired difference (95% interval over volumes of that group) | choosing days | scoring days |
|---|---|---|
| DEFAULT - `v3_clean` | +3.41 points (+1.02 to +6.56), -1.82 images (-2.96 to -0.84) | **+1.07 points (+0.00 to +2.37), -1.91 images (-3.04 to -1.15)** |
| DEFAULT - reorder | +1.15 points (-0.02 to +3.34), -0.07 images | **-0.01 points (-0.04 to +0.00), -0.14 images (-0.32 to -0.01)** |
| FAST - DEFAULT | -1.73 points (-4.66 to +1.18), -1.70 images | -0.63 points (-2.21 to +1.00), -1.72 images |

**Do the gains hold?** The image saving holds fully: about 1.9 images against `v3_clean` and 1.7 for FAST against
DEFAULT, the same as on the choosing days. The success gain over `v3_clean` holds in sign but is a third of its
choosing-day size, and its interval just touches zero. The walk limit adds nothing to success on the scoring days.
That was expected: its whole gain was vol_14, a choosing-day volume. On the scoring days it trims 0.14 images and
changes the result of one start (vol_29, now missed). The scoring days are harder for every controller: vol_16 and vol_17 (day 08-27) are 0% for
all four, and vol_10 is about 48%. P4 found the labelled optimum in vol_16/17 is not a sharpness peak.

Scoring-day volumes, exact (DEFAULT / reorder / `v3_clean` / FAST): 08 99.4/99.4/99.4/94.8 · 09 100/100/100/99.7 ·
10 48.1/48.1/48.4/44.9 · 11 100 for all · 12 98.8/98.8/98.5/92.1 · 13 98.0/98.0/98.5/90.4 · 16 0 for all · 17 0 for all ·
25 96.7/96.7/94.8/97.4 · 26 100 for all · 27 94.4/94.4/88.1/90.8 · 28 100/100/100/99.6 · 29 99.9/100/100/100 ·
30 83.3/83.3/78.7/90.1 · 31 93.6/93.6/93.3/93.0.

## 3. DEFAULT per volume (lso, exact success, sorted; S = scoring day, r = raster-recorded)

| volume | day | exact | images | | volume | day | exact | images |
|---|---|---|---|---|---|---|---|---|
| vol_16 | 08-27 S | 0.0% | 20.60 | | vol_38 | 10-31 | 98.1% | 16.03 |
| vol_17 | 08-27 S | 0.0% | 23.07 | | vol_12 r | 04-03 S | 98.8% | 17.86 |
| vol_14 | 08-24 | 38.8% | 19.69 | | vol_08 r | 04-03 S | 99.4% | 17.10 |
| vol_10 r | 04-03 S | 48.1% | 16.42 | | vol_20 | 10-08 | 99.7% | 16.28 |
| vol_21 | 10-08 | 52.1% | 18.23 | | vol_15 | 08-24 | 99.8% | 17.56 |
| vol_39 | 10-31 | 76.0% | 16.53 | | vol_29 | 10-29 S | 99.9% | 16.18 |
| vol_22 | 10-08 | 81.1% | 16.00 | | vol_35 | 10-31 | 99.9% | 16.21 |
| vol_30 | 10-29 S | 83.3% | 17.45 | | vol_40 | 10-31 | 100% | 15.53 |
| vol_02 r | 03-29 | 84.3% | 16.71 | | vol_33 | 10-31 | 100% | 15.62 |
| vol_24 | 10-08 | 86.8% | 15.86 | | vol_18 | 10-08 | 100% | 15.70 |
| vol_23 | 10-08 | 93.1% | 15.56 | | vol_37 | 10-31 | 100% | 15.72 |
| vol_31 | 10-29 S | 93.6% | 16.29 | | vol_11 r | 04-03 S | 100% | 15.74 |
| vol_03 r | 03-29 | 93.6% | 16.48 | | vol_19 | 10-08 | 100% | 15.77 |
| vol_27 | 10-29 S | 94.4% | 16.42 | | vol_36 | 10-31 | 100% | 15.98 |
| vol_25 | 10-29 S | 96.7% | 16.44 | | vol_05 r | 03-29 | 100% | 16.13 |
| vol_32 | 10-31 | 97.0% | 16.14 | | vol_26 | 10-29 S | 100% | 16.15 |
| vol_34 | 10-31 | 97.4% | 16.09 | | vol_06 r, 07 r, 04 r, 01 r | 03-29 | 100% | 16.34-16.72 |
| vol_13 r | 04-03 S | 98.0% | 17.92 | | vol_28, vol_09 r | 10-29 S, 04-03 S | 100% | 16.91, 17.32 |

## 4. What was tried tonight and left out (lso all 40, from the arrays unless marked; "vs reorder" paired, 95% interval)

- **J2 add-backs** (ranker tweaks): near-weighted ranker 83.77% / 16.97 (-1.10, vol_37 -40, vol_10 -34); 0.97 override 85.03% / 17.01
  (+0.16, vol_10 -48); both 84.38%. Each fails because one volume collapses.
- **J3 early stopping**: `fp_rel20` 84.83% / 16.70 (-0.04 points, saves 0.29 images; with walk limit 3: 85.58% / 16.61, i.e.
  -0.05 points and -0.28 images against DEFAULT). Left out: not the choosing-day pick, and it saves under a third of an image.
  Fast early stop `abs05m2` 83.57% / 13.96 (-1.31, -3.02 images; vol_10 -14, vol_20 -11, vol_21 -8); r2o 69.84% (-5.95). Fails.
- **J5 second jump** `nb_m6`: 85.12% / 17.00 (+0.25 (+0.07 to +0.49), +0.02 images); with walk limit 3: 85.88% / 16.91, +0.25
  against DEFAULT. Left out: it never cuts images (the entry rule needs fewer images); it fires in 0.3% of runs.
- **J7 gate "S OR column 132"** (no walk limit): 86.03% / 17.03 (+1.16 (+0.09 to +2.42)); r2o 78.36% (+2.58). Left out: two
  scoring-day volumes lose more than 5 points (vol_10 -14.3, vol_25 -6.0). Against DEFAULT +0.40 (-1.55 to +2.20). Not
  combined with the walk limit.
- **J8 adaptive probing** E T1_3 + walk limit 3: 85.04% / 16.45 (vs DEFAULT -0.59 (-1.67 to +0.18) points, -0.44 images; worst
  vol_21 -3.0 vs reorder). Left out: loses more than the 0.5-point guard against DEFAULT; r2o was not run (its r2o mode is broken).
- **P2 / P3 fewer probes**: P2's gate failed (best 82.2% within 1 step at 6 images against 86.6% at 8; section). End to end,
  policy C 84.07% / 15.36 (-0.80, -1.62 images; r2o -7.85), policy D + walk limit 3 81.97% / 14.72 (-2.90; r2o -9.45). C + walk
  limit 3 is FAST.
- **G1-G3 pixel ranker** (image network as the second check): G1 found the network wrongly refuses the move onto the optimum
  on stigmator knobs when trained with outward volumes (section). G2 (r2o, outward only) +4.30 points (section). G3 as
  planned -4.66 under lso, five choosing-day volumes collapse (section). G3 B, post hoc (raster-only net on outward volumes):
  86.46% / 16.61, +1.59 (-0.15 to +3.80) vs reorder, vol_10 -14.0. Left out: chosen after seeing lso results.
- **G4** (raster-only networks on every day; finished during J6b, numbers from its section, not re-checked here): 82.1% / 16.55,
  -2.73 points; raster volumes 01-03 collapse. Fails.
- **J9** (robustness: images changed at test time only; real controller without walk limit, official simulator, held-out folds,
  800 episodes; numbers from its section, not re-checked here): gain x0.7 / x1.3, offset +10%, gamma 0.8 / 1.25: -0.4 to +1.5 points
  (no effect). Centre 80% crop -3.5 (-8.8 to -0.4). Offset -10% -4.5 (-11.6 to +0.6). Noise sd 2% -6.8 (-11.5 to -2.5).
  Noise sd 5% -15.1. 2x downsample-upsample -18.4. Losses fall on a few outward-recorded volumes (vol_37, 24, 34, 22, 21, 35, 39).
- **J10** (ranker with relative inputs only; vs DEFAULT): the current ranker already sees only neighbour-minus-current differences.
  Adding both frames relative to the start image: lso +0.18 (-0.47 to +0.96), r2o -0.36, cv5 -0.48; vol_38 -5.9 under r2o. Fails.
  Scaling differences by the episode's probe spread: lso -1.55, r2o -2.18, cv5 -2.30. Fails. Idea came from vol_10 (scoring day)
  after the scoring days were opened, so its scoring-day numbers are not a clean test.
- **J11** (all models retrained on clean + two perturbed copies of each training volume; 5 folds, 800 official episodes, augmented
  minus baseline): clean -1.1 (-3.4 to +0.8); noise 2% +2.8 (-0.4 to +6.1); noise 5% +5.1 (+1.0 to +9.8); 2x down-up +6.5
  (+2.8 to +11.1); offset -10% -5.9 (-13.2 to -0.5; vol_23 and vol_30 collapse); crop -0.2. About a third of the noise and
  blur loss comes back, at a cost on clean images above the 0.5-point limit. Left out.
- **P4b** (diagnosis of vol_10, scoring day; no setting changed): sharpness and label agree (optimum is the only peak). 48.1%
  with its day held out, 86.6% under cv5. All 178 misses stop one step from the optimum after imaging it: the ranker rates
  the move onto it at 0.2 or below. Cause not established (J10 ruled out "ranker reads absolute level").

## 5. What is verified, and what is not

Checked episode by episode:
- DEFAULT as real code (`v4/ctrl.py`, walk limit 3) equals the replay on all 25,346 cv5 starts (success and images; J6a's
  file re-read here). The official simulator equals table and replay on 200 of 200 episodes (5 per volume): 92.0% / 16.02.
- FAST as real code (`v4/ctrl_fast.py`) equals P3's replay on all 25,346 cv5 starts; official simulator 200 of 200, 88.0% / 14.54.
- Arrays from different jobs agree wherever they overlap: J4, J2, J7 and G3's reorder rows equal J1's reorder; P3's and J5's
  walk-limit rows equal J4's (lso, r2o, cv5); J3's `fp_rel20` equals J4's.
- The replay tables reproduce the official simulator (earlier checks: P1, 80 episodes; J2, 200 episodes; J2's final model, 40).

Not verified:
- lso and r2o numbers are replay only. No real-code or official run was made with lso or r2o models.
- FAST has no model trained on all 40 volumes (stage models exist for the five cv5 folds only), so it cannot be shipped as is.
  DEFAULT's all-40 model is `night2/out/j2/final_model/v4_all40.joblib`; the walk limit needs no model.
- Candidates in section 4 are replay only. Every model is one seed. The walk limit's +0.75 rests on vol_14 alone.
- J8's lso arrays exist (`out/j8/lso_E.npz`, `report_lso.md`), but its `section.md` still says lso was not run.

## 6. Known quirks and labels

- The jump model trains on synthetic margin frames (`night/CHEATS.md` row 9). This is labelled, and it is in every row above.
- `vol_14`-`40` were recorded outward from the optimum, so recording order follows distance. No model sees recording order.
  The rankers train only on pairs inside one recording shell in those volumes. The direction models are not trained this
  way; swapping them for ones trained only on raster-recorded volumes changes success by -0.03 points (-0.66 to +0.53) and
  costs 0.22 images (cv5, no walk limit; `finish/fc14_dir_order.py`, added after this session).
- Nothing above uses the brightness columns 134-136, acquisition context (magnification, DAC step), volume id, absolute
  lattice position, or whether a frame is synthetic.
- r2o rows reuse cv5 results for volumes 01-13 (J1's convention).
