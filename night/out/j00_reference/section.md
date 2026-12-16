<!-- theme: 1 -->
### Reference run and harness check (J00)

**Gate: PASS.** The fast replay harness gives 82.55% exact success at 17.31 images on all 25346 episodes; the repo's stored result is 82.55% at 17.31. Largest per-volume difference: 0.0e+00 in success, 0.0e+00 in images.

This row is the existing `v2_stencil` with its cached models. It uses brightness and context features, so it is the *legacy* reference, not the clean one (see the audit below).

**Success against image budget (true reruns at each budget, legacy reference):**

| Budget | Exact success | Weak 8 | Other 32 | Mean images | Ran out of images |
|---|---|---|---|---|---|
| 15 | 75.0% | 36.8% | 88.0% | 14.86 | 0.0% |
| 17 | 78.3% | 37.5% | 92.1% | 15.77 | 0.0% |
| 20 | 80.8% | 38.3% | 95.3% | 16.52 | 0.0% |
| 25 | 82.2% | 39.2% | 96.8% | 17.01 | 0.0% |
| 30 | 82.5% | 39.4% | 97.1% | 17.18 | 0.0% |
| 50 | 82.6% | 39.7% | 97.1% | 17.31 | 0.0% |

**Where the jump lands (legacy reference, all episodes):**

| Episodes | n | Lands exactly | 1 step off | 2 off | More | Final success | Mean images |
|---|---|---|---|---|---|---|---|
| All | 25346 | 32.1% | 55.0% | 9.9% | 3.1% | 82.6% | 17.31 |
| Weak 8 volumes | 6434 | 18.5% | 51.0% | 19.8% | 10.7% | 39.7% | 19.45 |
| Other 32 | 18912 | 36.7% | 56.3% | 6.5% | 0.5% | 97.1% | 16.59 |

By distance of the start from the optimum (largest offset on any axis):

| Start distance | n | Lands exactly | Within 1 | Final success | Mean images |
|---|---|---|---|---|---|
| 0 | 40 | 25.0% | 87.5% | 85.0% | 15.55 |
| 1 | 1040 | 44.0% | 97.5% | 88.6% | 15.59 |
| 2 | 3920 | 40.5% | 93.6% | 86.1% | 16.09 |
| 3 | 8720 | 38.5% | 92.5% | 86.9% | 16.62 |
| 4 | 10422 | 26.1% | 85.7% | 80.1% | 17.52 |
| 5 | 1204 | 0.0% | 28.9% | 55.6% | 26.11 |

Per axis: focus exact 65.1%, mean error +0.07, stig x exact 64.1%, mean error +0.01, stig y exact 64.1%, mean error -0.01.

**Where the finish images go:**

| Landing error | Share of episodes | Mean finish images | Success |
|---|---|---|---|
| 0 | 32.1% | 7.05 | 97.3% |
| 1 | 55.0% | 9.31 | 83.5% |
| 2 | 9.9% | 14.19 | 50.8% |
| 3+ | 3.1% | 17.32 | 13.7% |

In successful episodes, 6.26 images on average are taken after the controller's best position is already the optimum (pure confirmation), which is 37.7% of all images in successful episodes.

**Failures** (4422 episodes, 3877 in the weak 8 volumes):

| Kind | Share of failures |
|---|---|
| Optimum never imaged | 71.0% |
| Optimum imaged but not kept | 29.0% |
| Stopped 1 step away (any axis) | 52.3% |
| Final error on one axis only | 31.5% |
| Final error on two or three axes (diagonal) | 68.5% |
| Left the area | 0.0% |
| Ran out of images | 0.0% |

**Ceilings implied by the landing (legacy reference):** a perfect finish whenever the jump lands within 1 step would give 87.0%; within 2 steps, 96.9%. The optimum is among the imaged positions in 87.6% of episodes.

**Per-volume success (legacy reference), lowest 12:** vol_17 0%, vol_16 0%, vol_14 20%, vol_21 48%, vol_22 57%, vol_38 66%, vol_36 70%, vol_24 73%, vol_30 82%, vol_10 85%, vol_27 86%, vol_39 88%.

