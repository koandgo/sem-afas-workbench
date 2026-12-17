# J9: does the real controller survive image changes from a different session?

**Conclusion.** Brightness and contrast changes do no harm: gain ×0.7 or ×1.3, offset +10% and gamma 0.8 or 1.25 all stay within 0.5 points. Four changes cost points. Resolution loss and noise cost a lot: 2× down-and-up −18 points, noise sd 5% −15, noise sd 2% −7. Darkening by 10% (offset −10%) costs about 5 points, almost all of it on two dark volumes. A centre crop (field of view) costs about 3.5 points, mostly on one volume. On 200 episodes, changes under about 4 points are noise.

Real code: `v4/ctrl.py` (byte snapshot `night2/j9_v4ctrl_snapshot.py`, `walk_limit=None`, the form J2 checked). Official SEM-FASTGym simulator, cv5 fold models, every episode out of sample. Only the served image is changed (clipped to 0-255 and rounded back to uint8) before feature extraction; models are untouched. Each change applies to every image in the episode. Noise is fresh for each image (fixed seed).

**Main table: J2's 200 episodes (5 starts per volume, seed 0).** The unperturbed row reproduces J2 exactly (91.5% / 16.09).

| perturbation | exact | mean images | within 1 step | change in exact (points, 95% CI over volumes) | change in images |
|---|---|---|---|---|---|
| unperturbed | 91.5% | 16.09 | 94.0% | reference | |
| gain ×0.7 | 92.0% | 16.11 | 94.5% | +0.5 (+0.0 to +1.5) | +0.02 |
| gain ×1.3 | 91.5% | 16.22 | 92.5% | +0.0 | +0.12 |
| offset −10% | 85.0% | 16.69 | 90.0% | −6.5 (−14.5 to −0.5) | +0.59 |
| offset +10% | 92.0% | 16.04 | 95.0% | +0.5 (+0.0 to +1.5) | −0.06 |
| gamma 0.8 | 92.0% | 16.15 | 94.0% | +0.5 (+0.0 to +1.5) | +0.06 |
| gamma 1.25 | 91.5% | 16.11 | 94.5% | +0.0 | +0.01 |
| noise sd 2% | 84.5% | 16.59 | 89.0% | −7.0 (−13.5 to −2.0) | +0.49 |
| noise sd 5% | 75.5% | 18.22 | 78.5% | −16.0 (−25.5 to −8.0) | +2.12 |
| 2× down + up | 74.0% | 18.62 | 79.5% | −17.5 (−28.0 to −8.5) | +2.53 |
| centre 80% crop + resize | 88.5% | 16.46 | 94.5% | −3.0 (−9.5 to +1.5) | +0.36 |

**Rerun on 800 episodes (20 starts per volume, seed 0), all conditions** (runs were fast, so all of them, not just the two worst). Unperturbed 89.4% / 16.37. Changes in exact (points, 95% CI):
gain ×0.7 +0.1 (−0.4 to +0.6) · gain ×1.3 +0.4 · offset −10% **−4.5 (−11.6 to +0.6)** · offset +10% +0.1 · gamma 0.8 +0.2 · gamma 1.25 +0.4 ·
noise 2% **−6.8 (−11.5 to −2.5)** · noise 5% **−15.1 (−24.8 to −6.9)** · 2× down+up **−18.4 (−28.0 to −10.1)** · crop 80% **−3.5 (−8.8 to −0.4)**.
Full table: `table_p20.md`.

## What it shows
- Each lost episode is a wrong stop. The controller still lands close (within 1 step falls far less than exact) but uses about 2 more images under noise or blur.
- The losses sit on a few volumes, almost all recorded outward from the optimum. Resolution loss on 800 episodes: vol_37 −100, vol_35 −95, vol_39 −90, vol_34 −65, vol_22 −60. Noise 5%: vol_37 −100, vol_24 −85, vol_34 −85, vol_22 −75, vol_21 −70. The raster volumes 01-13 lose at most 15 points.
- Offset −10% fails on vol_37 (−100) and vol_24 (−85). These are dark volumes (mean intensity about 55 of 255) with nothing clipped, so the cause is not clipping. Some features are normalised by mean brightness (for example log(sd²/mean²)), and on a dark image a fixed offset changes the mean by about 45%. The same shift upward (+10%) is harmless.
- vol_21 has very low contrast (image sd about 4.7 grey levels), so even 2% noise (sd 5.1) hides the focus signal.
- The crop loss is almost all vol_39 (−90 on 800 episodes).

## Limits
- Only synthetic changes of one fixed size each; no sweep of strength. Real session changes (drift, charging, a different detector) were not tested.
- cv5 only (no days held out); 200 and 800 episodes, not all 25,346 starts.
- Noise is added after the simulator's own noise and quantised to uint8. Down-sampling is a 2×2 block mean followed by bilinear upsampling.
- No fix was tried (for example augmenting training images, or normalising for the mean).

Files: `night2/j9_robust.py`, `night2/j9_v4ctrl_snapshot.py`, `out/j9/{p5,p20}.npz` (per episode: condition, volume, start index, success, images, final position), `table_p5.md`, `table_p20.md`, `log_p5.txt`, `log_p20.txt`, `cache/` (cv5 direction models copied from Jess).
