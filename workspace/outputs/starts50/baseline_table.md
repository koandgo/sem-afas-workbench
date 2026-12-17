| Method | Limit | Success % (all 40) | Images (all 40) | Success % 1-13 | Success % 14-40 | Note |
|---|---|---|---|---|---|---|
| v3_clean + direction model: reorder only, trained on all | 25 | 90.6 ± 23.6 | 15.9 ± 1.6 | 98.6 ± 3.4 | 86.7 ± 28.0 | their candidate; replay only |
| v3_clean + direction model: reorder only, raster-trained | 25 | 90.1 ± 23.8 | 16.1 ± 1.6 | 98.5 ± 4.4 | 86.1 ± 28.1 | their candidate; replay only |
| v3_clean + direction model: stop below 0.02, trained on all | 25 | 89.8 ± 23.9 | 13.5 ± 1.6 | 96.8 ± 9.9 | 86.4 ± 27.9 | their candidate; replay only |
| v3_clean (their main entry) | 25 | 88.6 ± 24.5 | 16.4 ± 2.0 | 98.6 ± 3.4 | 83.7 ± 28.6 | uses margin frames in the jump; replay |
| v3_clean + direction model: stop below 0.02, raster-trained | 25 | 88.0 ± 26.6 | 14.1 ± 1.7 | 94.5 ± 18.8 | 84.8 ± 29.5 | their candidate; replay only |
| Our search, known, raw, stop 80% | 25 | 79.9 ± 31.8 | 21.7 ± 3.3 | 72.5 ± 36.5 | 83.5 ± 29.4 | recorded images only |
| Our search, known, raw, stop 90% | 25 | 79.8 ± 32.1 | 22.9 ± 2.7 | 72.5 ± 36.5 | 83.4 ± 29.8 | recorded images only |
| RL agent as published, 3 seeds | 25 | 75.0 ± 26.5 | 17.7 ± 2.4 | 77.6 ± 30.7 | 73.8 ± 24.8 | official folds; trained with simulated images |
| Our search, known, corrected, stop 90% | 25 | 74.6 ± 38.4 | 23.8 ± 2.4 | 91.1 ± 12.5 | 66.7 ± 44.0 | recorded images only |
| Our search, known, corrected, stop 80% | 25 | 74.6 ± 38.3 | 23.2 ± 3.0 | 91.1 ± 12.5 | 66.6 ± 43.9 | recorded images only |
| RL retrained, recorded images only: raw | 25 | 69.8 ± 22.9 | 18.5 ± 2.1 | 66.4 ± 28.1 | 71.5 ± 20.3 | raw inputs, 3 seeds |
| guided_bo | 25 | 69.0 ± 35.4 | 23.8 ± 0.3 | 52.8 ± 38.6 | 76.9 ± 31.6 | classical / imitation, saved benchmark runs |
| Our search, new, raw, stop 80% | 25 | 69.0 ± 32.9 | 24.4 ± 1.0 | 69.2 ± 33.9 | 68.8 ± 33.0 | recorded images only |
| Our search, new, raw, stop 90% | 25 | 69.0 ± 32.9 | 24.6 ± 0.7 | 69.2 ± 33.9 | 68.8 ± 33.0 | recorded images only |
| Our search, new, corrected, stop 80% | 25 | 60.9 ± 36.7 | 24.4 ± 1.2 | 75.7 ± 21.9 | 53.8 ± 40.5 | recorded images only |
| Our search, new, corrected, stop 90% | 25 | 60.9 ± 36.7 | 24.6 ± 0.9 | 75.7 ± 21.9 | 53.8 ± 40.5 | recorded images only |
| RL retrained, recorded images only: corrected | 25 | 56.4 ± 28.5 | 20.0 ± 2.3 | 70.7 ± 22.2 | 49.5 ± 28.9 | brightness-corrected inputs, 3 seeds |
| imitation_dagger_aug | 25 | 56.3 ± 22.4 | 10.7 ± 3.0 | 61.4 ± 25.7 | 53.9 ± 20.6 | classical / imitation, saved benchmark runs |
| coordinate_sweep | 25 | 49.2 ± 28.1 | 18.0 ± 0.0 | 66.9 ± 29.7 | 40.7 ± 23.4 | classical / imitation, saved benchmark runs |
| imitation_dagger | 25 | 47.5 ± 26.4 | 12.7 ± 4.9 | 57.5 ± 22.0 | 42.7 ± 27.4 | classical / imitation, saved benchmark runs |
| quadratic_line_search | 25 | 45.1 ± 20.8 | 21.1 ± 1.3 | 43.5 ± 22.2 | 45.9 ± 20.5 | classical / imitation, saved benchmark runs |
| hill_climb | 25 | 37.2 ± 18.7 | 22.9 ± 1.5 | 50.5 ± 23.6 | 30.9 ± 11.8 | classical / imitation, saved benchmark runs |
| beacon | 25 | 28.3 ± 23.2 | 21.7 ± 1.1 | 35.4 ± 20.3 | 24.9 ± 24.1 | classical / imitation, saved benchmark runs |
| gpr_exploit | 25 | 21.8 ± 18.0 | 9.9 ± 1.0 | 36.5 ± 15.2 | 14.7 ± 14.8 | classical / imitation, saved benchmark runs |
| nelder_mead | 25 | 20.9 ± 14.6 | 22.4 ± 2.3 | 34.3 ± 10.1 | 14.4 ± 11.7 | classical / imitation, saved benchmark runs |
| ong1997 | 25 | 15.1 ± 33.5 | 19.2 ± 7.5 | 26.2 ± 43.3 | 9.8 ± 27.0 | classical / imitation, saved benchmark runs |
| random_sampling | 25 | 8.3 ± 6.7 | 11.0 ± 0.0 | 15.2 ± 7.7 | 5.0 ± 2.0 | classical / imitation, saved benchmark runs |
| mapfost | 25 | 6.8 ± 16.8 | 8.0 ± 1.9 | 12.2 ± 27.2 | 4.2 ± 7.8 | classical / imitation, saved benchmark runs |
| stop_at_start | 25 | 0.0 ± 0.0 | 1.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | classical / imitation, saved benchmark runs |
| v3_clean + direction model: reorder only, trained on all | 50 | 90.6 ± 23.6 | 15.9 ± 1.7 | 98.6 ± 3.4 | 86.7 ± 28.0 | their candidate; replay only |
| v3_clean + direction model: reorder only, raster-trained | 50 | 90.2 ± 23.7 | 16.1 ± 1.8 | 98.6 ± 3.9 | 86.1 ± 28.0 | their candidate; replay only |
| v3_clean + direction model: stop below 0.02, trained on all | 50 | 89.8 ± 23.9 | 13.5 ± 1.7 | 96.8 ± 9.9 | 86.4 ± 27.9 | their candidate; replay only |
| v3_clean (their main entry) | 50 | 89.4 ± 24.3 | 16.7 ± 2.9 | 98.6 ± 3.4 | 84.9 ± 28.5 | uses margin frames in the jump; replay |
| v3_clean + direction model: stop below 0.02, raster-trained | 50 | 88.0 ± 26.6 | 14.1 ± 1.7 | 94.5 ± 18.8 | 84.9 ± 29.4 | their candidate; replay only |
| quadratic_line_search | 50 | 83.3 ± 26.6 | 23.1 ± 2.8 | 74.2 ± 29.9 | 87.7 ± 24.3 | classical / imitation, saved benchmark runs |
| RL agent as published, 3 seeds | 50 | 82.1 ± 25.5 | 20.4 ± 5.8 | 82.8 ± 30.0 | 81.8 ± 23.6 | same |
| hill_climb | 50 | 80.6 ± 26.1 | 32.4 ± 2.4 | 76.0 ± 32.9 | 82.8 ± 22.6 | classical / imitation, saved benchmark runs |
| guided_bo | 50 | 77.6 ± 35.5 | 47.6 ± 0.7 | 62.8 ± 42.8 | 84.7 ± 29.6 | classical / imitation, saved benchmark runs |
| imitation_dagger_aug | 50 | 58.5 ± 22.8 | 11.4 ± 4.1 | 64.8 ± 27.9 | 55.5 ± 19.8 | classical / imitation, saved benchmark runs |
| coordinate_sweep | 50 | 56.5 ± 35.2 | 30.0 ± 0.0 | 74.0 ± 36.8 | 48.1 ± 31.7 | classical / imitation, saved benchmark runs |
| imitation_dagger | 50 | 53.0 ± 27.1 | 15.0 ± 8.8 | 66.0 ± 22.8 | 46.8 ± 27.2 | classical / imitation, saved benchmark runs |
| beacon | 50 | 51.8 ± 36.7 | 45.1 ± 0.0 | 70.8 ± 27.0 | 42.7 ± 37.7 | classical / imitation, saved benchmark runs |
| nelder_mead | 50 | 45.4 ± 29.5 | 28.3 ± 3.4 | 67.5 ± 14.9 | 34.7 ± 29.0 | classical / imitation, saved benchmark runs |
| random_sampling | 50 | 29.0 ± 8.9 | 50.0 ± 0.0 | 34.0 ± 8.7 | 26.5 ± 8.1 | classical / imitation, saved benchmark runs |
| gpr_exploit | 50 | 21.9 ± 18.0 | 9.9 ± 1.0 | 36.5 ± 15.2 | 14.8 ± 14.8 | classical / imitation, saved benchmark runs |
| ong1997 | 50 | 21.6 ± 38.8 | 37.9 ± 17.0 | 33.8 ± 47.2 | 15.7 ± 33.5 | classical / imitation, saved benchmark runs |
| mapfost | 50 | 6.8 ± 16.8 | 8.0 ± 1.9 | 12.2 ± 27.2 | 4.2 ± 7.8 | classical / imitation, saved benchmark runs |
| stop_at_start | 50 | 0.0 ± 0.0 | 1.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | classical / imitation, saved benchmark runs |
