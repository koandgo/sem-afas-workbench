# P4: why B (reorder) misses on vol_16, vol_17, vol_14, vol_21 (lso, all starts, 50-image budget)

**Conclusion.** No miss in these four volumes is a ranker veto. vol_16 and vol_17: the label and our sharpness score
disagree. The labelled optimum is not even a local peak of S (two neighbours score higher), so we cannot reach it
without breaking the rule "move to the sharper image". vol_14: 73% of misses are a label/sharpness disagreement too
(the focus curve has two peaks, at 0 and +2, and +2 scores higher). The other 27% are an avoidable jump failure: the
jump lands far up in focus (+5/+6) on a flat, blurred stretch and the walk stops there. vol_21: the optimum IS a strict
local peak, but the surface is noisy and has many peaks (the optimum ranks 121st of 729). The jump lands 3+ steps away
in 71% of misses, and the walk climbs to a different, higher peak.

| vol (exact) | misses: most common final offsets (f, sx, sy) | opt rank by S | opt a local peak? | stop vs opt S |
|---|---|---|---|---|
| vol_16 (0%) | (0,-1,-1) 61%, (1,-3,-1) 15%, (1,4,-2) 12%, (0,-2,3) 8% | 184 / 729 | no: (0,-1,0) +0.05, (0,0,-1) +0.07 | +0.09 |
| vol_17 (0%) | (0,-3,-1) 45%, (0,-2,-4) 31%, (-1,3,0) 10%, (0,-2,4) 7% | 466 / 729 | no: (0,-1,0) +0.11, (0,0,-1) +0.06, (0,0,1) +0.03 | +0.44 |
| vol_14 (24.3%) | (2,0,0) 73%, (6,2,-1) 13%, (5,-1,-1) 5%, (6,1,-2) 3% | 2 / 1331 | yes; (2,0,0) is the top of S | +0.12 |
| vol_21 (52.1%) | (-1,-2,1) 42%, (-1,-4,1) 34%, (1,0,-1) 11%, (0,-2,2) 6% | 121 / 729 | yes, by 0.23-0.37 | +0.08 |
S = column 133 (log normalised variance; 134-136 unused). A "local peak" beats all 6 one-step neighbours.
Causes among misses (taken from the episode record in `j1/lso.npz` plus S from the tables):

| cause | vol_16 | vol_17 | vol_14 | vol_21 |
|---|---|---|---|---|
| held the optimum, then left it for a sharper neighbour | 26.5% | 26.3% | 0% | 0% |
| imaged the optimum, stayed because the stop is sharper | 16.6% | 14.7% | 0.3% | 0.9% |
| never imaged the optimum, stopped at a point sharper than it | 56.7% | 59.0% | 73.1% | 81.7% |
| never imaged it, landed 2+ off, stuck below the optimum's S | 0.3% | 0% | 26.6% | 14.3% |
| never imaged it, landed 0-1 off, stuck below it | 0% | 0% | 0% | 3.2% |
| optimum imaged and sharper but not taken (ranker veto) | 0% | 0% | 0% | 0% |
| ran out of budget | 0% | 0% | 0% | 0% |

## What it shows
- Scattered or consistent? vol_14 has one main offset (focus +2: 73% of misses). vol_16 has one main stop, (0,-1,-1),
  in 61% of misses, plus three other far peaks. vol_17 and vol_21 split between two main peaks (77% and 76% of misses).
  The main stops are all local peaks of S (others not checked). All misses in vol_16/17 stop at a point that scores higher than the optimum, as
  do 73% in vol_14 and 83% in vol_21.
- 1-D profiles through the optimum. vol_16 is flat and noisy: S varies by under 0.3 over the whole lattice in stigx and
  stigy. vol_17 rises steadily towards stigx -3/-4 and stigy +-4, away from the label. In vol_14, focus reads
  -3.33 / -2.69 / -2.79 / -2.57 / -2.84 at -1..+3 (two peaks, 2 steps apart), and stig is clean and single-peaked.
  vol_21 zigzags: along stigx and stigy, even offsets score clearly above odd ones (stigy -4..4: -5.60 -5.96 -5.57
  -5.68 -5.41 -5.78 -5.59 -5.88 -5.49). That looks like an acquisition artefact, not optics.
- Landing. The jump lands 3+ steps off (sum over knobs) in 37% / 26% / 86% / 44% of all starts (vol_16/17/14/21).
  In vol_14 only 1% land exactly; exact landings succeed 100% of the time in vol_14 and vol_21.
- Frames (`<vol>_frames.png`, crop plus log spectrum). vol_16: all frames look almost the same, with one diagonal
  streak in every spectrum; the knobs hardly change the image. vol_17: the label is brighter and smoother, and the stop
  (0,-3,-1) is darker and grainier with a cross-shaped spectrum, but not clearly sharper to the eye. Normalised variance
  divides by brightness, so darker may score higher (not measured). vol_14: the label and (2,0,0) both look in focus
  ((2,0,0) has slightly crisper grain), while -1 and +3 are blurred. Focus seems good over 0..+2, and the label and S
  pick opposite ends. vol_21: very noisy, low signal (S about -5.4, against about -2 elsewhere). The stop frames show a
  vertical line through the spectrum centre (a line artefact), which adds high-frequency power and raises S.
## Fix ideas (not implemented, not tuned)
- vol_16/17: a better walk on S cannot fix these (the walk held the label and left it because S said to). Only idea:
  a score that ignores brightness (high-band over total spectral energy). Check: is the label a local peak of it in
  vol_16/17, with no loss on other volumes (choosing days first)? If not, treat these misses as label noise.
- vol_14, the far landings only: if the neighbours are about equal (a flat stretch), probe +-2 in focus before
  stopping. Check: replay with cv5/lso on choosing days, scoring exact success and images.
- vol_21: drop the zero-frequency row and column of the spectrum (line artefacts) from the score. Check: does the
  optimum become the top of S in vol_21, with no change elsewhere? Do not exploit the even/odd zigzag (a recording quirk).

## Limits
- Causes come from the saved episode columns plus S, not a step-by-step re-run. Brightness was not measured
  (vol_17's explanation is visual only). Only B under lso; nothing was retrained.
