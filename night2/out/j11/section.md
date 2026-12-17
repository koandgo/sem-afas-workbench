# J11: does training on clean + perturbed images recover J9's losses? (all 5 cv5 folds)

**Conclusion: no, not with this recipe.** On clean images the augmented models lose 1.1 points (89.4% -> 88.2%, 95% CI
-3.4 to +0.8), more than the 0.5-point limit (not significant, but it fails the bar). They recover about a third of
the noise and blur losses: noise 2% +2.8 of 6.8 points, noise 5% +5.1 of 15.1, 2x down-up +6.5 of 18.4. They do NOT fix
offset -10%: it gets worse, -5.9 points (CI -13.2 to -0.5), almost all on vol_23 (-100) and vol_30 (-90), and the two
dark volumes that failed in J9 (vol_24, vol_37) are not recovered. Crop: no change. Fold 0 alone (the 6:15 answer) said
the same: clean -3.1, noise 5% +8.8, down-up 0.

| test images (800 episodes each) | baseline exact | augmented exact | change, points (95% CI over volumes) | baseline images | augmented images | change in images |
|---|---|---|---|---|---|---|
| unperturbed | 89.4% | 88.2% | -1.1 (-3.4 to +0.8) | 16.37 | 16.48 | +0.11 (-0.07 to +0.30) |
| noise sd 2% | 82.6% | 85.4% | +2.8 (-0.4 to +6.1) | 16.93 | 16.67 | -0.26 (-0.52 to -0.01) |
| noise sd 5% | 74.2% | 79.4% | +5.1 (+1.0 to +9.8) | 18.41 | 17.79 | -0.62 (-1.05 to -0.02) |
| offset -10% | 84.9% | 79.0% | -5.9 (-13.2 to -0.5) | 16.82 | 18.04 | +1.22 (+0.04 to +2.98) |
| 2x down + up | 71.0% | 77.5% | +6.5 (+2.8 to +11.1) | 18.33 | 17.15 | -1.18 (-1.46 to -0.88) |
| centre 80% crop + resize | 85.9% | 85.6% | -0.2 (-2.0 to +1.4) | 16.75 | 16.70 | -0.06 (-0.23 to +0.12) |

Share of each J9 loss recovered: noise 2% 41%, noise 5% 34%, 2x down-up 35%, offset -10% -131% (worse), crop -7%.

Setup: v4 controller code (`night2/j9_v4ctrl_snapshot.py`, walk_limit=None, as J9), official SEM-FASTGym simulator,
cv5 (every episode out of sample), J9's 800-episode plan (20 starts per volume, seed 0), J9's perturbation code and
noise seeds, so both arms see identical images. Baseline = J9 `p20.npz` (clean models). Augmented = the same three model
kinds (3 jump regressors, plain ranker, 6 direction models), same code and settings, trained on every training volume
three times: clean, copy A (offset -10% then noise sd 2%), copy B (1.5x down-up then noise sd 4%).
Control: J9's clean models run through this harness reproduce J9 p20 in 160/160 fold-0 episodes.

## What it shows
- Noise and blur gains sit on the outward-recorded volumes J9 flagged: vol_34 (+55 noise 5%, +50 down-up), vol_22
  (+50 down-up), vol_23 (+40/+45), vol_20 (+40 noise 5%), vol_15 (+30), vol_39 (+25 noise 5%).
- Clean losses: vol_02, vol_21, vol_24 (-20 each), vol_27 (-10); gains vol_10 (+15), vol_32 (+10).
- Offset: training offset only together with noise did not teach the models to ignore a darker image; on vol_23 and
  vol_30 a clean-but-darker image now stops wrong every time (+1.2 images on average). Possibly the models learned
  "darker = noisier"; not checked.
- Untrained perturbations: noise 5% and 2x blur (stronger than trained) gain partly; crop (not trained) gains nothing.

## How it was done
- `j11_tables.py`: build_table.py's lattice (recorded points + 2-step synthetic margin, rendered by the official
  simulator's `_render_at`); every rendered uint8 frame, margin frames included, is perturbed before `feat.extract`,
  as at test time, where J9's PertEp perturbs whatever frame the simulator serves (margin frames too). Clipped 0-255,
  rounded to uint8. Noise drawn once per lattice point (fixed seed per volume and copy).
- `j11_train.py`: each copy is its own table ("volume"), so every training row comes from one copy. The ranker's
  250,000-pair cap was kept, so it sees a random 250k of a 3x larger pool. No reduction of training starts was needed
  (18-23 min per fold; folds 0, 2, 4 on Jess CPU, 1, 3 here). `j11_eval.py`: episodes and the table.
- Model inputs unchanged: columns 0-133 only; no 134-136, context, recording order, lattice position or margin flags.

## Limits
- One fixed recipe, no tuning; cv5 only (no days held out); 800 episodes per row, not all 25,346 starts.
- The ranker cap gives the augmented ranker fewer clean pairs than the baseline; may explain part of the clean loss.
- Files: `out/j11/table.md` (per volume), `aug_episodes.npz`, `parts/`, `log_*.txt`, `cache/` (fold models), `tables/`.
