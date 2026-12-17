# Second overnight survey (16 to 17 December 2026)

**Start with [`RESULTS.md`](RESULTS.md).** It has the final numbers, what was tried and left out, and what is and is
not verified. [`PLAN.md`](PLAN.md) is the plan and the rules written before anything ran.

## The outcome in five lines

- **The entry is `v4/ctrl.py` with a walk limit of 3 steps** ("DEFAULT"): `v3_clean`'s probes and jump, then a finish
  whose neighbour checks are ordered by a direction model, never straying more than 3 steps from the landing.
- **With each recording day held out: 85.63% exact in 16.89 images** over all 40 volumes and 25,346 starts.
  `v3_clean` on the same test: 83.02% in 18.74. With the official 5 folds: 87.53% in 16.50.
- **On the three scoring days, opened once:** 78.14% in 17.56 images against 77.07% in 19.48 for `v3_clean`. The
  saving of about 1.9 images holds; the success gain shrinks to +1.07 points and its interval touches zero.
- **A faster labelled option ("FAST", `v4/ctrl_fast.py`)** uses 1.7 fewer images for 1.35 points, but loses 8.6 points
  when its models have never seen an outward-recorded volume. It is not the entry.
- **Nothing else tried overnight earned a place** (each candidate is listed in `RESULTS.md` section 4).

## Where each job is written up

Each job has a script here and a write-up in `out/<job>/section.md`, with its tables and logs beside it.

| Job | Question | Answer in one line |
|---|---|---|
| [J1](out/j1/section.md) | `v3_clean` and reorder under three splits (5 folds, days held out, raster to outward) | Reorder 84.87% / 16.98 with days held out, against 83.02% / 18.74 |
| [J2](out/j2/section.md) | Ranker add-backs; `v4` as real code and on the official simulator | Add-backs fail (one volume collapses each); `v4` matches its replay |
| [J3](out/j3/section.md) | Early stopping | Safe version saves under a third of an image; fast version loses 1.3 points |
| [J4](out/j4/section.md) | Limit on how far the finish may walk | Limit 3 adopted: +0.75 points, all from `vol_14` |
| [J5](out/j5/section.md) | A second jump from the neighbour images | +0.25 points, no images saved, fires in 0.3% of runs. Left out |
| [J6a](out/j6/section_a.md) | DEFAULT and FAST as real code against replay and the official simulator | Both match on all 25,346 starts and 200 of 200 official episodes |
| [J7](out/j7/section.md) | A different sharpness gate | +1.16 points, but two scoring-day volumes lose more than 5. Left out |
| [J8](out/j8/section.md) | Adaptive probing | -0.59 points for 0.44 images. Left out |
| [J9](out/j9/section.md) | Robustness to image changes at test time | Gain, offset up, gamma: no effect. Noise and blur cost 7 to 18 points |
| [J10](out/j10/section.md) | A ranker with relative inputs only | No gain. Fails |
| [J11](out/j11/section.md) | Training on perturbed images | Recovers a third of J9's losses, costs 1.1 points on clean images. Left out |
| [P1](out/p1/section.md) | Where the finish spends its images | Audit of all 25,346 starts |
| [P2](out/p2/section.md) | Fewer probes: landing accuracy against images used | 6 images reach 82.2% within one step against 86.6% at 8 |
| [P3](out/p3/section.md) | Fewer probes, end to end | Policy C + walk limit 3 becomes FAST |
| [P4](out/p4/section.md), [P4b](out/p4/section_vol10.md) | Why `vol_16`, `17`, `14`, `21` and `vol_10` miss | In `vol_16` and `17` the labelled optimum is not a sharpness peak; `vol_10` cause not found |
| [G1](out/g1/section.md) to [G4](out/g4/section.md) | An image network as the second check | Gains on raster to outward, collapses with days held out. Left out |

The final numbers come from `j6b_final.py` (log: `out/j6/j6b_final.log`). How to run the entry: `out/j6/HOWTO.md`.

## Not in git

Episode arrays (`*.npz`, about 200 MB) and the fold and stage model files (about 430 MB) are left out to keep the repo
small. They are on the laptop and on the GPU machine; ask if you need them.

The one model in git is the entry's, trained on all 40 volumes: `out/j2/final_model/v4_all40.joblib` (18 MB), loaded
by `ctrl.load_final()` in `v4/ctrl.py`. It is a joblib file, so load it only from this repo.
