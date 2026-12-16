<!-- theme: 5 -->
### The new controller live, on the official simulator (J31)

The "new" controller without the stencil, run as live code (`live.py`): models are called on the images of the episode, nothing is looked up. Official simulator: `sem_fastgym.evaluate_controller`, every start, 50-step budget, all 40 volumes.

| Held out | Episodes | Official simulator: exact success | Mean steps | Live on tables (every start): exact success | Mean steps | Table episodes that differ from the replay | Official episodes that differ from the table run |
|---|---|---|---|---|---|---|---|
| 5 folds | 25,346 | 85.22% | 17.851 | 85.22% | 17.851 | 0 | 0 |
| Days held out | 25,346 | 83.02% | 18.742 | 83.02% | 18.742 | 0 | 0 |

Time: 0.45 s per episode on the official simulator (one core); jump call 12.5 ms, ranker call 4.3 ms.

