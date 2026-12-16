<!-- theme: 5 -->
### The all-40 model and time per step (J32)

Model trained on all 40 volumes: `out/j32_final_model/new_all40.joblib` (8.2 MB), used through `live.controller`. Sanity run on the tables (20 starts per volume, volumes it was trained on, so not a score): 93.0% exact, 15.67 steps.

Time on this machine, one process, 20 episodes on the official simulator:

| Part | Time |
|---|---|
| Feature extraction, per image | 11.3 ms |
| Jump (3 models), once per episode | 29.9 ms |
| Ranker, per call | 8.2 ms (0.8 calls per episode) |
| Our compute per step, averaged | 13.6 ms |
| Our compute per episode | 216 ms |
| Simulator serving one image (for reference) | 5.8 ms |
| Steps per episode in this sample | 15.9 |

