# Review of `jmgerac/probe-jump` at `fd79e7c` (15:23, 16 December 2026)

Read: `UPDATE.md`, `night/CHEATS.md`, `v3_clean/ctrl.py`, `run.py`, `env.py`, `finish/README.md`, the header and code of `finish/fc02_skip.py`, `finish/fc07.log`. Read-only copy refreshed in `local/sem-afas-review/` (now at `fd79e7c`). Nothing was rerun except the margin count below; the 85.2% and the direction-model rows were not reproduced.

## Checked and confirmed

- **83.6% of starts have a probe on a synthetic margin frame.** Recounted from their `tables/*.npz` with the same ±2 cross probes: 21,184 of 25,346 starts. Per-sample share ranges from 74.2% to 92.1%. No start has an illegal probe set.
- **Environment rules match the official simulator.** `env.py` copies the margin of 2, the step-1 start image, and stop-at-current-position scoring, which is what we found in our own live check. Image counts therefore include the return move, like ours.
- **Honest labelling of the thresholds.** `UPDATE.md` and `fc07.log` both say the 0 and 0.02 thresholds were first seen on all 40 volumes. Their recommendation (adopt reorder-only, choose the threshold on the choosing days) is sound.
- **Days-held-out result (83.0%)** and the margin-free test are the two most useful numbers in the update. They match what our feature audit found from the other side (the jump's two best margin detectors have AUC 1.0).

## Problems found

1. **The 25-image baseline is wrong.** `UPDATE.md` line 19 gives "46.6% (best baseline at 25)" for the RL agent. Our own summary at budget 25 (`outputs/baselines/comparison_b25/results.md`) has the RL agent at 64.3 to 67.0% over three seeds (65.7% for seed 0). 46.6% is the **imitation (DAgger) + augmentation** row (0.466), not RL. The real gap to `v3_clean`'s 83.1% at 25 is about 17 points, not 36.
2. **The 50-image baseline does not match the summary table either.** The same file at budget 50 gives the RL agent 79.9% (seed 0), 78.1% and 77.9% (mean 78.6%), not 78.9%. Different by at most 1 point, but the source should be named: `night/README.md` and `README.md` both say "the benchmark summary".
3. **"Trustworthy" and "no lattice-edge use" are contradicted in the same repo.** The docstring of `v3_clean/ctrl.py` says "no lattice-edge use" and `UPDATE.md` marks the entry "Trustworthy". `jump_data` keeps every start whose probes satisfy `rows >= 0`, which includes the margin, and `CHEATS.md` row 9 says so (the "known exception"). I confirmed it in the code. Suggested wording until the margin-free test is settled: "trustworthy apart from the margin-frame jump (CHEATS row 9)". The ranker is clean in this respect (it drops margin pairs), the jump is not.
4. **The jump probably learns the start distance.** It regresses the start's offset on the probe differences, trained on the benchmark's own start distribution. Our audit found its predictions flatten at about 3.5 to 3.8 steps and starts 5 steps out land within 1 step only 21% of the time. Under the rules we have both agreed to (no assumption about how many steps the start is from the best setting) this is a learned distance prior. It is probably unavoidable for a regressor, but it should be a row in `CHEATS.md`.
5. **The ranker threshold (`PTHR = 0.2`) was picked from the overnight sweeps on all 40 volumes.** `CHEATS.md` row 12 admits this in general, but `ctrl.py` presents it as fixed. A rerun with 0.2 chosen on the choosing days would show how much of the 85.2% it carries.
6. **Samples where the two methods disagree most (`vol_37`).** `v3_clean` scores 100% there, our search 4 to 11% (corrected) and 32% (new, raw). `CHEATS.md` row 14 shows our finish dropping from 100% to 6% on `vol_37` when put after their jump, so the pair of methods behaves very differently on it. A quick check, not yet run: score `v3_clean`'s jump on `vol_37` starts with and without a margin probe.
7. **Small doc issue.** In `finish/README.md` the 'Option 4' rows sit below a blank line, so they render outside the headline table.

## Not checked

- The 85.2% / 17.85 itself, the direction-model rows, the confidence ranges, and `night/` jobs J01 to J32. The 12-minute reproduction command in `UPDATE.md` was not run.
- Whether the 200-episode official-simulator run (87.0%) is a random subset; it is higher than the 85.2% replay and the sample is small.

## What to ask them

- Correct the 25-image RL figure (item 1) before the update is shared further.
- Add a ledger row for the learned start distance (item 4) and the picked ranker threshold (item 5).
- Run `fc07`-style margin-free training with days held out, since both teams now think the margin frames are the largest open issue.
