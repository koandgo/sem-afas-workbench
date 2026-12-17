# Standard test starts: 50 per sample (`fixed_starts_50.csv`)

2,000 starts: 50 unique starts for each of the 40 samples. Built so everyone tests on the same starts without running a full search of the lattice. Made 16 December 2026 by `local/make_starts_50.py` (about a second; rerunning gives the same file).

## How they were chosen

Stratified random sampling without replacement. Nothing about the images, scores, dates or earlier results is used. Strata are set by how far the start is from the middle of the recorded grid, which is the best setting (the dataset puts the answer there):

| Stratum | Rule (half = grid size // 2) | Per sample | Share |
|---|---|---|---|
| edge | Chebyshev distance from the best = half: at least one knob at its first or last recorded position (same rule as `on_edge` in `fixed_starts_100.csv`) | 5 | 10% |
| border | = half - 1: the shell just inside the edge | 5 (19 for 7 × 7 × 7 grids) | 19% |
| inner | everything closer, except the best setting itself | 40 (26 for 7 × 7 × 7 grids) | 71% |

- The best setting is never a start (`is_best` is 0 on every row).
- A 7 × 7 × 7 grid (13 samples: 1 to 13) has only 26 inner points, so those samples get 5 edge, 19 border and 26 inner. Samples 14 and 15 have 11 × 11 × 11 grids; the other 25 have 9 × 9 × 9.
- Within each stratum the starts are drawn uniformly at random, with a fixed seed per sample: numpy `default_rng(SeedSequence([20261216, sample number]))`. The 50 are then shuffled, so `order` 1 to N is also a random draw of N starts.
- All 2,000 (sample, setting) pairs are unique.

## Columns

First ten match `fixed_starts_100.csv`, so existing scripts that read `volume_id, order, iz, ix, iy, focus_dac, stig_x_dac, stig_y_dac, on_edge, is_best` work unchanged.

| Column | Meaning |
|---|---|
| `iz, ix, iy` | start position as an index into the recorded grid (0 to grid size - 1); focus, stigmator x, stigmator y |
| `focus_dac, stig_x_dac, stig_y_dac` | offset from the best setting in DAC units (steps × the sample's DAC step from `volumes.csv`) |
| `on_edge` | 1 if stratum is edge |
| `stratum` | edge, border or inner |
| `off_z, off_x, off_y` | offset from the best setting in steps |
| `chebyshev, manhattan` | largest and summed absolute offset, in steps |
| `grid_size` | 7, 9 or 11 |
| `probes_in_margin` | how many of the six ±2-step probes from this start leave the recorded grid and land on the simulated margin (0 to 6) |

The search must not be given `stratum`, `chebyshev`, `manhattan`, `grid_size` or `probes_in_margin`; they are for reporting. Only the start setting goes in.

## What this set is and is not

- **It is much easier than the full benchmark.** Because most starts are inner, they are close to the best setting: mean Manhattan distance 4.0 steps against 6.6 over all 25,346 starts; 81% of starts within 2 steps (Chebyshev) against 20% for the full lattice; 7% at 4 or 5 steps against 46%. Success on this set will read higher than on the full benchmark for the same method. Compare methods against each other on this set, not against the 25,346-start numbers.
- **Probes stay on recorded frames for 71% of starts.** All inner starts have all six ±2 probes on recorded images (0 in the margin); all edge and border starts have at least one on the simulated margin. That is 29.1% of the set against 83.6% of the full benchmark, so this set barely depends on the synthetic frames.
- **Few hard starts for the 7 × 7 × 7 samples.** None is more than 3 steps from the best.
- Starts from one sample are not independent. Report per-sample averages and the spread between samples, as in the other tables.
- Composition by grid size: 7 × 7 × 7: 52% within 1 step of the best, mean Manhattan distance 3.2; 9 × 9 × 9: 4.3; 11 × 11 × 11: 5.7.

## Using it

Run each method once from each row (for a search, the start is `iz, ix, iy`; for the official simulator, the same offset from the best). Score exact success and images per sample, then average over the 40 samples and quote the spread between them. If a method needs the margin, say so and report `probes_in_margin = 0` starts separately.
