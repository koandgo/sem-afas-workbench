<!-- theme: 4 -->
### Finish rules, fourth round: diagonals that need the ranker's agreement (J15)

All rows use the difference-only jump. In the earlier grids a diagonal test moved whenever the diagonal neighbour was sharper, which undid the ranker's gain on vol_16. Here a diagonal move also needs the ranker's agreement. The ranker's threshold is swept as well, because the ranker blocks correct moves in vol_38 and vol_10. Exploratory sweep; the days-held-out column is the safer guide.

| Finish rule | Exact success / mean images (5 folds) | Exact success / mean images (days held out) | Weak 8 | Other 32 | Exact at 25 images | vol_16 | vol_38 | vol_10 | Change vs candidate C, points (95% interval) |
|---|---|---|---|---|---|---|---|---|---|
| Sharper AND ranker above 0.2 (candidate C) | 84.4% / 17.47 | 80.6% / 18.46 | 47.0% | 97.2% | 84.0% | 29% | 33% | 43% | reference |
| Sharper AND ranker above 0.02 | 83.3% / 17.98 | 80.8% / 18.92 | 43.2% | 97.0% | 82.7% | 0% | 33% | 88% | -1.1 (-3.7 to +1.3) |
| Sharper AND ranker above 0.05 | 83.5% / 17.77 | 81.6% / 18.77 | 43.7% | 97.0% | 82.9% | 0% | 33% | 64% | -0.9 (-3.3 to +1.0) |
| Sharper AND ranker above 0.1 | 83.7% / 17.71 | 82.1% / 18.68 | 44.8% | 96.9% | 83.2% | 0% | 33% | 48% | -0.8 (-3.0 to +1.0) |
| Sharper AND ranker above 0.35 | 83.6% / 17.25 | 80.9% / 18.27 | 49.0% | 95.4% | 83.1% | 36% | 33% | 17% | -0.8 (-3.6 to +0.9) |
| Sharper AND ranker above 0.5 | 83.3% / 17.11 | 80.4% / 18.00 | 48.9% | 95.0% | 82.8% | 30% | 33% | 20% | -1.1 (-4.0 to +0.7) |
| Sharper AND ranker above 0.05; best 1 diagonal test(s) that also need the ranker (above 0.05) | 84.2% / 18.84 | 82.4% / 19.95 | 43.8% | 97.9% | 83.5% | 0% | 33% | 64% | -0.3 (-2.8 to +2.0) |
| Sharper AND ranker above 0.05; best 2 diagonal test(s) that also need the ranker (above 0.05) | 84.4% / 20.02 | 82.6% / 21.06 | 43.8% | 98.1% | 83.7% | 0% | 33% | 64% | -0.1 (-2.6 to +2.1) |
| Sharper AND ranker above 0.05; best 4 diagonal test(s) that also need the ranker (above 0.05) | 84.9% / 22.13 | 83.6% / 23.25 | 45.7% | 98.2% | 84.1% | 0% | 33% | 64% | +0.5 (-2.1 to +2.7) |
| Sharper AND ranker above 0.1; best 1 diagonal test(s) that also need the ranker (above 0.1) | 84.3% / 18.81 | 82.7% / 19.77 | 44.9% | 97.7% | 83.7% | 0% | 33% | 48% | -0.2 (-2.6 to +1.8) |
| Sharper AND ranker above 0.1; best 2 diagonal test(s) that also need the ranker (above 0.1) | 84.4% / 20.00 | 82.8% / 20.92 | 44.9% | 97.9% | 84.0% | 0% | 33% | 48% | -0.0 (-2.4 to +2.1) |
| Sharper AND ranker above 0.1; best 4 diagonal test(s) that also need the ranker (above 0.1) | 84.8% / 22.09 | 83.5% / 23.01 | 46.1% | 98.0% | 84.3% | 0% | 33% | 48% | +0.4 (-2.0 to +2.4) |
| Sharper AND ranker above 0.2; best 1 diagonal test(s) that also need the ranker (above 0.2) | 85.0% / 18.66 | 81.1% / 19.52 | 47.1% | 97.8% | 84.5% | 29% | 33% | 43% | +0.5 (+0.0 to +1.4) |
| Sharper AND ranker above 0.2; best 2 diagonal test(s) that also need the ranker (above 0.2) | 85.4% / 19.79 | 81.3% / 20.70 | 48.3% | 98.1% | 84.9% | 40% | 33% | 43% | +1.0 (+0.2 to +2.1) |
| Sharper AND ranker above 0.2; best 4 diagonal test(s) that also need the ranker (above 0.2) | 85.7% / 22.01 | 81.9% / 22.81 | 49.2% | 98.2% | 85.2% | 40% | 33% | 43% | +1.3 (+0.4 to +2.5) |
| Sharper AND ranker above 0.2; best 1 diagonal(s) needing the ranker above 0.5 | 85.0% / 18.50 | 81.1% / 19.50 | 47.1% | 97.8% | 84.5% | 29% | 33% | 43% | +0.5 (+0.0 to +1.4) |
| Sharper AND ranker above 0.2; one-sided ring 0.05; best 1 diagonal(s) needing the ranker | 84.7% / 17.67 | 80.6% / 18.80 | 47.1% | 97.5% | 84.3% | 29% | 33% | 32% | +0.3 (-0.4 to +1.2) |
| Sharper AND ranker above 0.2; best 2 diagonal(s) needing the ranker above 0.5 | 85.1% / 19.57 | 81.6% / 20.59 | 47.1% | 98.1% | 84.6% | 29% | 33% | 43% | +0.7 (+0.0 to +1.6) |
| Sharper AND ranker above 0.2; one-sided ring 0.05; best 2 diagonal(s) needing the ranker | 85.2% / 18.76 | 80.7% / 19.94 | 48.4% | 97.8% | 84.8% | 40% | 33% | 35% | +0.8 (+0.0 to +1.9) |
| Sharper AND ranker above 0.05; one-sided ring 0.05 | 83.2% / 16.86 | 80.8% / 18.05 | 43.8% | 96.6% | 82.7% | 0% | 33% | 39% | -1.2 (-3.5 to +0.6) |
| Sharper AND ranker above 0.05; one-sided ring 0.1 | 82.6% / 16.37 | 80.7% / 17.81 | 43.7% | 95.9% | 82.1% | 0% | 33% | 36% | -1.8 (-4.2 to +0.2) |
| Sharper AND ranker above 0.05; one-sided ring 0.2 | 82.2% / 16.07 | 80.6% / 17.48 | 42.4% | 95.7% | 81.7% | 0% | 33% | 35% | -2.3 (-4.6 to -0.5) |
| Sharper AND ranker above 0.1; one-sided ring 0.05 | 83.5% / 16.77 | 81.3% / 17.97 | 44.9% | 96.6% | 83.0% | 0% | 33% | 31% | -1.0 (-3.2 to +0.8) |
| Sharper AND ranker above 0.1; one-sided ring 0.1 | 82.9% / 16.34 | 81.1% / 17.74 | 44.8% | 95.8% | 82.5% | 0% | 33% | 27% | -1.6 (-3.9 to +0.4) |
| Sharper AND ranker above 0.1; one-sided ring 0.2 | 82.4% / 16.01 | 81.0% / 17.42 | 43.3% | 95.7% | 82.0% | 0% | 33% | 27% | -2.1 (-4.4 to -0.3) |

