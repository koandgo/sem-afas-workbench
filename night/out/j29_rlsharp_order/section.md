<!-- theme: 1 -->
### Do the RL sharpness measures read brightness or recording order? (J29)

Adjacent pairs of recorded frames, first frame within 2 steps of the optimum, choosing-day volumes. A score picks the frame it rates higher; the pick is right if that frame is closer to the optimum. No training. Intervals are 95%, from resampling volumes.

**Test 1, recording order.** Right when the closer frame was recorded earlier / later. A score that reads focus has a gap near zero.

| Volumes | Score | Pairs (earlier / later) | All knobs: earlier / later | Stigmator knobs only: earlier / later | Pairs in different shells: right |
|---|---|---|---|---|---|
| Raster-ordered (vol_01 to 07), all pairs | Normalised variance (current) | 2,625 / 2,625 | 90.2% / 85.4%, gap +4.9 (-2.8 to +13.6) | 92.7% / 91.3%, gap +1.4 (-0.5 to +3.7) | n/a |
| Raster-ordered (vol_01 to 07), all pairs | Gradient energy (steer_lmin_s2) | 2,625 / 2,625 | 96.3% / 98.6%, gap -2.2 (-5.8 to +0.5) | 97.3% / 98.4%, gap -1.1 (-3.2 to +0.2) | n/a |
| Raster-ordered (vol_01 to 07), all pairs | Fourier band (polar_total) | 2,625 / 2,625 | 84.2% / 82.2%, gap +1.9 (-2.6 to +7.5) | 87.7% / 85.9%, gap +1.7 (-0.1 to +3.2) | n/a |
| Raster-ordered (vol_01 to 07), all pairs | Gradient energy / mean^2 | 2,625 / 2,625 | 96.3% / 98.9%, gap -2.6 (-6.0 to +0.0) | 97.3% / 98.4%, gap -1.1 (-3.2 to +0.2) | n/a |
| Raster-ordered (vol_01 to 07), all pairs | Fourier band / mean | 2,625 / 2,625 | 83.5% / 83.4%, gap +0.2 (-3.7 to +4.8) | 87.8% / 86.6%, gap +1.1 (-1.3 to +3.0) | n/a |
| Raster-ordered (vol_01 to 07), all pairs | Mean brightness (reference, excluded) | 2,625 / 2,625 | 59.3% / 20.8%, gap +38.6 (+8.1 to +62.1) | 51.9% / 23.4%, gap +28.6 (+8.2 to +50.7) | n/a |
| Raster-ordered (vol_01 to 07), all pairs | Un-normalised power (reference, excluded) | 2,625 / 2,625 | 88.6% / 79.5%, gap +9.1 (+1.4 to +18.6) | 89.1% / 86.1%, gap +3.0 (+1.3 to +5.8) | n/a |
| Shell-ordered (18 volumes), pairs inside one shell | Normalised variance (current) | 4,176 / 4,464 | 65.7% / 73.4%, gap -7.7 (-17.1 to +1.5) | 67.3% / 72.4%, gap -5.1 (-13.0 to +3.0) | 72.9% |
| Shell-ordered (18 volumes), pairs inside one shell | Gradient energy (steer_lmin_s2) | 4,176 / 4,464 | 91.3% / 90.3%, gap +1.0 (-3.6 to +5.9) | 92.8% / 89.8%, gap +3.0 (+0.1 to +6.0) | 98.0% |
| Shell-ordered (18 volumes), pairs inside one shell | Fourier band (polar_total) | 4,176 / 4,464 | 76.5% / 76.5%, gap -0.0 (-5.0 to +5.8) | 76.0% / 76.1%, gap -0.1 (-4.6 to +4.7) | 97.5% |
| Shell-ordered (18 volumes), pairs inside one shell | Gradient energy / mean^2 | 4,176 / 4,464 | 91.2% / 91.4%, gap -0.2 (-4.5 to +4.0) | 92.9% / 90.3%, gap +2.6 (+0.0 to +5.3) | 95.1% |
| Shell-ordered (18 volumes), pairs inside one shell | Fourier band / mean | 4,176 / 4,464 | 75.1% / 79.1%, gap -4.0 (-8.3 to +0.7) | 75.8% / 77.4%, gap -1.6 (-5.9 to +3.3) | 94.6% |
| Shell-ordered (18 volumes), pairs inside one shell | Mean brightness (reference, excluded) | 4,176 / 4,464 | 58.8% / 27.8%, gap +31.0 (+0.7 to +59.0) | 55.4% / 29.2%, gap +26.2 (+0.1 to +51.9) | 69.9% |
| Shell-ordered (18 volumes), pairs inside one shell | Un-normalised power (reference, excluded) | 4,176 / 4,464 | 69.5% / 66.1%, gap +3.4 (-5.6 to +13.2) | 68.8% / 68.9%, gap -0.1 (-7.2 to +7.6) | 85.8% |

**Test 2, brightness.** Same pairs. How often the score picks the brighter frame, and how often it is right when the closer frame is the brighter / the darker one.

| Volumes | Score | Picks the brighter frame | Pairs (closer is brighter / darker) | Right when closer is brighter / darker |
|---|---|---|---|---|
| Raster-ordered (vol_01 to 07), all pairs | Normalised variance (current) | 45.8% | 2,102 / 3,148 | 92.0% / 85.0%, gap +7.0 (+1.5 to +13.3) |
| Raster-ordered (vol_01 to 07), all pairs | Gradient energy (steer_lmin_s2) | 38.9% | 2,102 / 3,148 | 95.4% / 98.8%, gap -3.4 (-8.3 to +1.2) |
| Raster-ordered (vol_01 to 07), all pairs | Fourier band (polar_total) | 42.8% | 2,102 / 3,148 | 82.4% / 83.7%, gap -1.3 (-5.8 to +3.0) |
| Raster-ordered (vol_01 to 07), all pairs | Gradient energy / mean^2 | 38.6% | 2,102 / 3,148 | 95.2% / 99.2%, gap -4.0 (-8.7 to +0.1) |
| Raster-ordered (vol_01 to 07), all pairs | Fourier band / mean | 41.6% | 2,102 / 3,148 | 81.3% / 84.9%, gap -3.6 (-7.5 to -0.4) |
| Shell-ordered (18 volumes), pairs inside one shell | Normalised variance (current) | 43.9% | 3,694 / 4,946 | 65.9% / 72.5%, gap -6.6 (-16.5 to +2.4) |
| Shell-ordered (18 volumes), pairs inside one shell | Gradient energy (steer_lmin_s2) | 43.6% | 3,694 / 4,946 | 90.3% / 91.2%, gap -1.0 (-6.1 to +3.9) |
| Shell-ordered (18 volumes), pairs inside one shell | Fourier band (polar_total) | 46.3% | 3,694 / 4,946 | 76.7% / 76.3%, gap +0.4 (-5.3 to +5.9) |
| Shell-ordered (18 volumes), pairs inside one shell | Gradient energy / mean^2 | 42.7% | 3,694 / 4,946 | 89.8% / 92.4%, gap -2.6 (-7.6 to +1.8) |
| Shell-ordered (18 volumes), pairs inside one shell | Fourier band / mean | 43.6% | 3,694 / 4,946 | 74.3% / 79.4%, gap -5.1 (-11.0 to +0.2) |

**Test 3, the stop decision.** Volumes where the labelled optimum scores higher than all six of its neighbours.

| Score | Raster-ordered volumes | Shell-ordered volumes |
|---|---|---|
| Normalised variance (current) | 7 of 7 | 18 of 18 |
| Gradient energy (steer_lmin_s2) | 7 of 7 | 17 of 18 |
| Fourier band (polar_total) | 7 of 7 | 17 of 18 |
| Gradient energy / mean^2 | 7 of 7 | 16 of 18 |
| Fourier band / mean | 7 of 7 | 15 of 18 |
| Mean brightness (reference, excluded) | 0 of 7 | 10 of 18 |
| Un-normalised power (reference, excluded) | 7 of 7 | 18 of 18 |

