# P4b: why B (reorder) misses on vol_10 (lso, all 343 starts, 50-image budget)

**Conclusion.** vol_10 is a ranker failure under a day shift, not a sharpness or label problem. S (col 133) is clean:
the labelled optimum is the top of S among all 343 recorded points and the only local peak. A pure "move to the sharper
neighbour" rule would end there from anywhere. Yet under lso B gets 48.1% exact (16.4 images); under cv5 (vol_10's day
in training) 86.6% (16.8 images). **100% of the 178 lso misses stop one step from the optimum, after imaging it, because
the ranker vetoed the move onto it** (P <= 0.2 while S said move). On vol_10 the ranker ratings are inverted: moves onto
the optimum are rated low, moves off it high. Only S stops the walk from leaving. That is why any change that trusts the
ranker more, or leans on its ratings, breaks vol_10.

| ranker P (lso) | from/to (0,-1,0) | (0,1,0) | (0,0,-1) | (0,0,1) | (-1,0,0) | (1,0,0) |
|---|---|---|---|---|---|---|
| S(opt) - S(neighbour) | +0.034 | +0.073 | +0.082 | +0.014 | +0.226 | +0.157 |
| vol_10 lso: onto opt | **0.19 veto** | **0.07 veto** | **0.05 veto** | 0.22 | 0.49 | 0.49 |
| vol_10 lso: off opt | 0.81 | 0.92 | **0.98** | 0.78 | 0.75 | 0.51 |
| vol_10 cv5: onto / off | 0.24 / 0.80 | 0.30 / 0.86 | **0.12 veto** / 0.94 | 0.37 / 0.74 | 0.68 / 0.68 | 0.79 / 0.26 |
| vol_09 lso (same day, healthy): onto / off | 0.997 / 0.005 | 0.997 / 0.002 | 0.999 / 0.001 | 0.97 / 0.04 | 0.999 / 0.001 | 1.000 / 0.000 |

"Onto": rating for the move from that neighbour to the optimum (needs > 0.2). "Off": rating for leaving the optimum
towards that neighbour (it leaves only if S is also higher there, which never happens on vol_10).
## Answers
1. Final offsets (misses, lso): (0,+1,0) 43%, (0,-1,0) 31%, (0,0,-1) 26%. Exactly the three vetoed neighbours; focus is
   always right. Consistent, not scattered. Under cv5: (0,0,-1) 83%, (0,0,+2) 17%.
2. S: opt -1.874, rank 1/343, the only local peak; neighbours 0.014-0.226 below (stig 0.014-0.082: the thinnest margin
   of any raster volume). Commonest stop (0,1,0) is 0.073 below. 1-D profiles smooth, single-peaked. Label and S agree.
3. Ranker: vol_09 near certain (0.97-1.00 onto, <= 0.04 off); vol_10 near a coin flip or inverted in both splits, one
   veto left under cv5 (83% of cv5 misses). Mainly a day shift (48 -> 87 with the day in training) plus a residual
   weakness. Likely reason (one measurement): vol_10's opt S (-1.87) is the highest of the 13 raster volumes; with
   04-03 held out the highest in training is -2.74 (vol_07), so the ranker extrapolates. Features driving it not checked.
4. Causes, lso misses: ranker veto at a neighbour 100%; S rejection, far jump, left the optimum, other: 0% each. (cv5:
   ranker 83%, jumped 3+ off 11%, other 7%.) By landing distance 0/1/2/3+ success is 100/48/34/52%: approach side decides.
5. Panel `vol_10_frames.png`: the optimum is the crispest frame, (0,+-1,0) slightly softer, (0,2,0) clearly softer; round,
   similar spectra; nothing odd.
**Why fragile.** S overrules the ranker's "leave" ratings; its small-margin vetoes are the price. The ranker override
(> 0.97) would leave the optimum towards (0,0,-1) (P 0.979). Early stop, the gate and the pixel ranker also lean on a
learned rater (mechanism for these three inferred, not re-run step by step).
**Kind of fix (general, not tuned).** A ranker robust to a shift in absolute image level (scale-free or per-volume
normalised inputs), or let S decide alone when its margin is clear and the ranker is unsure. Check on choosing days.
**Limits.** Ratings from J1's dumps (static P), causes from episode columns plus P, no re-run. J4's R 3 default gives
the same 48.1% on vol_10. Feature-level cause of the ranker shift not measured.
