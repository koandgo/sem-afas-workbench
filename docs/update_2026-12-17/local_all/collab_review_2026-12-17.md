# Review of the collaborator's second overnight study (jmgerac/night-survey, 17 Dec 2026)

Branch head 5c5d824 (4 new commits since our last read at fd79e7c). Read: `README.md`, `UPDATE.md`, `night2/RESULTS.md`,
`night/CHEATS.md`, `night/QUIRKS.md`, `stem/README.md`, `curve/out/run.log`, `v4/ctrl.py`.

## What they did

- **New entry `v4`** = `v3_clean` (probes, trained jump, plain ranker) + a direction model that orders the six neighbour
  checks + a walk limit of 3 steps from the landing. Same inputs as `v3_clean`: no brightness columns, no magnification
  or DAC step, no volume id.
- **Pre-registered day split.** Settings chosen on 4 recording days, the other 3 opened once at the end.

| Their numbers (per start, all 25,346 starts, 50 images) | v4 | v3_clean | RL (given) |
|---|---|---|---|
| Official 5 folds (same-day samples in training) | 87.53% / 16.50 | 85.22% / 17.85 | 78.9% |
| Each recording day held out | 85.63% / 16.89 | 83.02% / 18.74 | |
| Scoring days only (15 volumes, opened once) | 78.14% / 17.56 | 77.07% / 19.48 | |

- The image saving (about 1.9 images) holds on the scoring days. The success gain shrinks to +1.07 points (+0.00 to
  +2.37). The walk limit adds nothing on the scoring days; its whole gain was one choosing-day volume (vol_14).
- Ten other ideas were tried and left out with their numbers (early stopping, second jump, fewer probes, image network,
  relative inputs, training on perturbed images).
- **Robustness (J9):** image noise of 2% costs 6.8 points, 5% costs 15.1, a 2x blur 18.4. Brightness and gamma changes
  cost nothing. Training on perturbed copies (J11) wins back about a third, at a cost on clean images.
- **STEM transfer:** the finish alone, no retraining, from all 343 positions of one MoS2 series: 72-88% exact, 95-97%
  within one grid point, about 15 images.
- **Learning curve:** `v3_clean` with 2 training volumes 68%, 8 volumes 80%, 32 volumes 85%.

## What is good

- Settings chosen before the scoring days were opened, and both sets of numbers reported.
- Negative results kept, with numbers.
- Real code checked against the replay on every start, and against the official simulator (200 of 200).
- A cheat ledger that lists each dataset shortcut and what it is worth.

## Problems, judged by our rules

1. **Edge starts and simulated off-grid images.** Every headline number uses all starts, edge starts included. The jump
   still trains on the simulated frames 1-2 steps off the grid. Their own ledger (row 9) calls this edge use, measures
   it at up to 18 points for the old recipe, and keeps it "labelled" in every number. Our rules: non-edge starts,
   recorded images only.
2. **Same-day samples.** The 87.5% headline uses the official folds, which put same-day samples in training (their
   ledger row 4, about 2 points). Our Known setting allows other days only: their 85.6% is the comparable figure.
3. **Per-start averages.** Theirs weight volumes by start count; ours average per sample. Convert before comparing.
4. **The walk limit** was kept on the strength of one volume and adds nothing on the scoring days. Harmless, but it
   is a tuned assumption about how far the jump can miss.
5. **STEM crop chosen on the answer.** The central crop put the sharpness peak away from the labelled optimum (29-36%
   exact); the bottom-left crop was picked because it put the peak on it. Their image-only optimum fit backs the
   label, but the crop rule should be fixed before scoring, on a second series.
6. **Noise.** The replay frames never change on re-imaging; their own test shows the controller loses 7-15 points to
   realistic noise. That is the biggest open risk for a real microscope. Our search has not been tested for noise
   either.
7. **vol_16 and vol_17** score 0% for every controller of theirs: the labelled best is not the sharpest frame. Our
   raw-brightness search finds it there through brightness drift, which their ledger (row 14) correctly counts as a
   cheat. Our brightness-corrected numbers are the fair ones.

## Side by side on our rules

Their `v4` code, unmodified, run on our 1,794 non-edge starts (`local/v4_inner.py`). Each sample was run with the
official-fold models that never saw it; the models were cached from our Dec 16 run of their code, so nothing was
retrained. Scored like ours: 25-image limit, averaged per sample, 30 test samples, mean ± SD between samples, paired
bootstrap over samples (`local/v4_inner_score.py`, output `outputs/v4_inner/compare.txt`). Setup check: the same code
and models rerun on all 25,346 starts give 87.53% in 16.50 images, exactly their published headline.

| 30 test samples, non-edge starts, 25 images | success | images |
|---|---|---|
| Their `v4` | 88.7 ± 27.4% | 16.1 ± 1.8 |
| Our Bayesian search, brightness left in | 88.8 ± 26.7% | 14.2 ± 1.7 |
| Our Bayesian search, brightness divided out | 74.7 ± 40.2% | 14.4 ± 2.1 |
| RL agent, recorded images only | 71.7 ± 25.5% | 18.2 ± 2.7 |

| Paired difference | success | images |
|---|---|---|
| `v4` minus ours, divided out | **+13.9 points (+4.6 to +25.1)** | +1.69 (+1.31 to +2.07) |
| `v4` minus ours, left in | -0.2 (-12.1 to +11.1) | +1.91 (+1.36 to +2.53) |
| `v4` minus RL | +17.0 (+6.1 to +27.4) | -2.16 (-3.05 to -1.23) |

- `v4` gets the same success at 25 images as at 50.
- **68% of these non-edge runs still imaged a simulated off-grid frame.** Their probes reach 2 steps out, so a start
  one step in from an edge sees past it. Our rules would have refused those settings.
- **That is not where its lead comes from.** On the 423 starts where `v4` never saw a simulated frame: `v4` 88.5 ±
  27.5% in 15.7, ours divided out 75.2 ± 38.8% in 12.5, difference +13.4 (+4.4 to +24.0).
- **Same-day samples:** these runs use the official folds. With each day held out, their per-volume table averaged
  over our 30 test samples gives 87.3 ± 27.6% (all starts, 50 images), so the lead over our brightness-free search
  holds at about +12 under the Known rule. A direct run with day-held-out models would need 7 model sets trained
  (about 1.5 to 2 hours here).
- **Where ours loses:** with brightness divided out, our search fails on vol_24 (0% against their 80%), vol_28 (4%
  against 100%), vol_37 (0% against 100%), vol_35 (48% against 98%) and vol_21 (31% against 59%). Their sharpness test
  (normalised variance plus a trained ranker) holds up there; our brightness-free score does not.
- vol_14, 16 and 17 are hard for everyone; on vol_16 and 17 only our brightness-left-in search succeeds, through the
  brightness drift.

## Bottom line

- Under our rules, their trained `v4` is the strongest brightness-free method we have measured: about 14 points ahead
  of our untrained Bayesian search with brightness divided out, for 1.7 more images. It ties our brightness-left-in
  search, which their ledger rightly counts as a cheat.
- Their own fair test (scoring days opened once) shows a small success gain over `v3_clean` (+1.1) and a solid image
  saving (1.9).
- Open risks for a real microscope: image noise (7-15 points lost), the jump's use of simulated off-grid frames, and a
  STEM crop picked on the answer.
- Worth trying on our side: their normalised-variance sharpness, or their ranker, as the score inside our Bayesian
  search, on the design samples first.

## Follow-up: their sharpness score inside our search (design samples only)

`local/nv_search.py`, output `outputs/combined/nv_search.txt`. Their normalised variance (feature 133, a formula, no
model) swapped in for our score, 10 design samples, non-edge starts, 25 images. Rule fixed beforehand: take it to the
test samples only if it gains more than 1 point with brightness divided out.

| Score | Answer sharpest | Bayesian search |
|---|---|---|
| Ours, brightness left in (log lmin2) | 10 of 10 samples | 97.6 ± 5.6% in 13.6 |
| Theirs, brightness left in (log variance) | 8 of 10 | 57.9 ± 40.1% in 18.4 |
| Ours, brightness divided out (log lmin2 / mean²) | 9 of 10 | 84.2 ± 28.6% in 14.1 |
| Theirs, brightness divided out (log normalised variance) | 6 of 10 | 51.4 ± 44.4% in 18.1 |

Theirs minus ours: -39.7 points (-61.6 to -18.7) left in, -32.8 (-54.7 to -13.3) divided out; worse on 8-9 of 10
samples, better on none. Rule: no. Their lead comes from the trained models (jump and ranker), not from the score.
