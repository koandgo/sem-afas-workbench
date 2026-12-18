# Check that our runner reproduces their v3_clean headline

`code/run_v3_on_starts.py` was run on all 25,346 lattice starts (5 official folds, 50-image budget,
their code unmodified, CPU, same 200-iteration settings).

| | Their headline (UPDATE.md) | Our rerun |
|---|---|---|
| Pooled success | 85.2% | 85.22% (21,600 / 25,346) |
| Pooled mean images | 17.85 | 17.85 |
| Per-sample mean ± SD (40 samples) | - | 88.6 ± 25.1% success, 17.27 ± 3.01 images |

Per-fold running totals: fold 0 80.6%, fold 1 86.9% (cumulative), fold 2 88.6%, fold 3 87.4%, fold 4 85.2%.
Total time 13,090 s (3.6 h; fold 3 was slow because the laptop was busy with other jobs).

So the runner reproduces their number, and the 2,000-start results for v3_clean can be compared with the
other methods on equal footing. Episode file: `runs/v3_clean_all_25346_episodes.csv`; log: `runs/starts50_v3_full_check.log`.
