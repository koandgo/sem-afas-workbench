# P2: every image is a move. Landing accuracy against images used (cv5, all 40 volumes, 25,346 starts)

**Gate (at least 86% within one step in 6 images or fewer): FAILED.** Best was D at 6 images: 82.2% within one step,
31.0% exact. The cross gets 86.6% / 31.3% in 8. P3 was not run.

The held position after at most k images is the latest landing (a probe is not a landing). "Moves" = single-knob steps
still needed. "Images" = images actually used (a stay, or a landing on a position already imaged, costs nothing).

| Policy | k | exact | within 1 | within 2 | moves | left area | images |
|---|---|---|---|---|---|---|---|
| A: start, focus ±2, then jump after every image | 4 / 5 / 6 / 8 | 8.2 / 12.3 / 13.9 / 14.1% | 60.7 / 68.5 / 70.9 / 71.8% | 86.2 / 88.5 / 89.5 / 90.0% | 2.51 / 2.23 / 2.12 / 2.07 | 0.16-0.26% | 4.00 / 4.56 / 4.83 / 5.03 |
| B: start, focus +2, then jump after every image | 3 / 4 / 6 / 8 | 5.0 / 7.9 / 10.7 / 10.8% | 50.9 / 59.9 / 65.2 / 65.7% | 80.4 / 84.1 / 86.3 / 86.7% | 3.01 / 2.69 / 2.43 / 2.41 | 0.21-0.34% | 3.00 / 3.64 / 4.23 / 4.42 |
| C: A to L1 (image 4), 2 stigmator probes, jump (7), jump (8) | 4 / 6 / 7 / 8 | 8.1 / 10.1 / 34.9 / 36.0% | 60.6 / 64.5 / 84.5 / 84.5% | 86.2 / 87.1 / 93.9 / 93.9% | 2.52 / 2.41 / 1.37 / 1.35 | 0.16-0.25% | 4.00 / 5.99 / 6.82 / 7.03 |
| D (own): B to L1 (image 3), 2 stigmator probes, jump (6), jumps | 3 / 5 / 6 / 8 | 5.0 / 6.8 / **31.0** / 33.2% | 50.7 / 54.1 / **82.2** / 82.7% | 80.3 / 81.2 / 92.5 / 92.6% | 3.02 / 2.92 / 1.54 / 1.48 | 0.21-0.52% | 3.00 / 4.99 / 5.87 / 6.26 |
| Cross ±2 + v3_clean jump (reference) | 8 | 31.3% | 86.6% | 96.7% | 1.32 | 0% | 8.00 |

Every k from 3 to 8 is in `report_cv5.md`. For comparison, the j02 fixed patterns land within one step 52.8 / 61.5 / 72.5 / 77.1 / 83.5 / 86.2% at 3 / 4 / 5 / 6 / 7 / 8 images.
The first stage here (B at 3 images: 50.9%; A at 4: 60.7%) reproduces j02's "+2 focus" and "±2 focus" rows to within 2 points.

Paired against the cross on identical episodes (95% interval from resampling volumes):
- D after 6 images: exact −0.3 (−4.0 to +3.5) points, within 1 −4.4 (−8.0 to −1.3), within 2 −4.2 (−6.8 to −1.9).
- C after 7 images: exact +3.7 (−1.0 to +8.3), within 1 −2.1 (−5.2 to +0.7), within 2 −2.8 (−4.7 to −1.1).

| Within 1 by group | A k=6 | B k=6 | C k=7 | D k=6 | cross k=8 |
|---|---|---|---|---|---|
| Start distance 1 / 2 / 3 | 88.8 / 85.7 / 78.2% | 87.9 / 80.8 / 72.0% | 91.7 / 91.1 / 89.5% (k=8) | 90.3 / 88.9 / 86.3% | 97.5 / 93.1 / 91.7% |
| Start distance 4 / 5 | 64.4 / 10.1% | 57.7 / 10.3% | 84.1 / 24.0% (k=8) | 82.2 / 24.3% | 86.4 / 21.2% |
| Raster `vol_01`-`13` / outward `vol_14`-`40` | 84.7 / 67.9% | 80.7 / 61.9% | 91.0 / 83.1% (k=8) | 89.6 / 80.6% | 98.0 / 84.2% |
| No margin frame imaged so far / some margin frame imaged | 72.5 / 69.1% | 67.8 / 58.0% | 86.8 / 82.0% (k=8) | 85.7 / 73.8% | n/a |

On D's margin-free episodes (71% of all), D at 6 images gets 85.7% / 32.1% (within 1 / exact). The cross gets 89.4% / 33.4% on those same episodes.
On choosing days, D at 6 gets 81.3% / 33.6% and C at 7 gets 83.7% / 38.3%. The cross gets 84.6% / 34.3%.

## What it shows
- **Jumping without new probes stalls.** A and B re-estimate from every landing, but within one step levels off at 72% and 66%.
  In 86% of their episodes the estimate rounds to "stay" by stage 5, and the stigmators stay unresolved: about 40% exact, against 62% for the cross.
  A landing near the start's stigmator setting adds focus information, not stigmator information.
- **Stigmator probes at the first landing are what work.** One landing plus two stigmator probes lifts within one step from 51% to 82% (D) and from 61% to 85% (C).
  Exact rises from 5-8% to 30-35%. Stigmator x and y exact go from about 30% to about 60%, the cross's level.
  In exact terms, D matches the cross with 2 fewer images (31.0% at 5.87 images used, against 31.3% at 8). C beats the cross by 3.7 points at 7 images, but the interval includes zero.
- **The cost is the far tail, and it is not closed.** D at 6 images is 4.4 points worse within one step and 4.2 points worse within two.
  So more episodes land 2 or more steps off, and those are the expensive ones for the finish.
- **What limits it** (`limits_cv5.md`):
  - The stigmators are the main limit. In D at 6 images, x and y are more than one step off in 9.5% and 9.1% of episodes, against 5.5% for the cross. Focus: 8.1% against 6.0%.
  - The first landing is the next limit. When L1 is within one step (51% of D's episodes), the next landing is within one step 96-97% of the time. When L1 is 3 or more off (20% for D, 14% for C), only 39% / 35%.
  - Probes taken at a far landing are blurred and say little.
  - Later stages add almost nothing: the jumps after the probe jump change within one step by at most 0.6 points (D 82.1 → 82.7%; C 84.7 → 84.6%).
  - The loss is spread over start distances 1 to 4 (4 to 7 points each). It is larger on raster volumes (89.6% against 98.0%) and on episodes that imaged a margin frame.

## Limits
- cv5 only. Days held out was not run: P3 and its controls were skipped because of the gate.
- One run per policy. Policy D was added after a fold-0 smoke run (50 boosting rounds) showed A and B stall and C's probes help. No other variants were tried.
- Probe signs follow the stage estimate. Probe step 2 was not varied.
- Stage models see only differences to the current image and the relative moves, as the brief specifies, not the current image's own features. j02's models also saw the start image's own features.
- Landing accuracy only, no end-to-end numbers. `night2/p3_e2e.py` (hand-off to the reorder finish) was written and checked on fold-0 smoke models but not run. Days-held-out ranker tables and direction models from J1 were copied to `night2/out/p3/j1/` for a later run.

Files: `night2/p2_stages.py` (models and policies), `night2/p2_report.py`, `night2/p2_limits.py`, `night2/p3_e2e.py` (not run).
Outputs: `night2/out/p2/p2_cv5.log`, `report_cv5.md`, `limits_cv5.md`, `p2_cv5_{A,B,C,D}.npz` (per episode: images, landings, stage estimates, held position per budget, left area, margin flag), `cache/` (predictions per fit task).

Follow-up (asked for after the gate): P3 was run end to end for C and D anyway; see `night2/out/p3/section.md`.
