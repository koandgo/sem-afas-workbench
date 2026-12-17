## P2 headline (cv5, 40 volumes, 25346 starts): position held after at most k images

Held position = the latest landing taken within k images (a probe is not a landing). Within 1 / 2 = largest knob error <= 1 / 2 steps.
Moves = mean single-knob steps from the held landing to the optimum (episodes with a landing). Images = mean images actually used (stays and free repeats use fewer).

| Policy | k | exact | within 1 | within 2 | moves | left area | no landing yet | images used |
|---|---|---|---|---|---|---|---|---|
| A: start, focus +-2, jump after every image | 3 | 0.0% | 0.2% | 0.2% | 4.38 | 0.00% | 99.6% | 3.00 |
| A: start, focus +-2, jump after every image | 4 | 8.2% | 60.7% | 86.2% | 2.51 | 0.16% | 0.2% | 4.00 |
|  | 5 | 12.3% | 68.5% | 88.5% | 2.23 | 0.17% | 0.2% | 4.56 |
|  | 6 | 13.9% | 70.9% | 89.5% | 2.12 | 0.21% | 0.2% | 4.83 |
|  | 7 | 14.1% | 71.6% | 89.9% | 2.09 | 0.24% | 0.2% | 4.97 |
|  | 8 | 14.1% | 71.8% | 90.0% | 2.07 | 0.26% | 0.2% | 5.03 |
| B: start, focus +2, jump after every image | 3 | 5.0% | 50.9% | 80.4% | 3.01 | 0.21% | 0.2% | 3.00 |
|  | 4 | 7.9% | 59.9% | 84.1% | 2.69 | 0.24% | 0.2% | 3.64 |
|  | 5 | 10.1% | 63.6% | 85.6% | 2.50 | 0.26% | 0.2% | 4.02 |
|  | 6 | 10.7% | 65.2% | 86.3% | 2.43 | 0.28% | 0.2% | 4.23 |
|  | 7 | 10.9% | 65.6% | 86.6% | 2.41 | 0.30% | 0.2% | 4.36 |
|  | 8 | 10.8% | 65.7% | 86.7% | 2.41 | 0.34% | 0.2% | 4.42 |
| C: A to L1, 2 stigmator probes, jumps | 3 | 0.0% | 0.2% | 0.2% | 4.40 | 0.00% | 99.6% | 3.00 |
|  | 4 | 8.1% | 60.6% | 86.2% | 2.52 | 0.16% | 0.2% | 4.00 |
|  | 5 | 8.1% | 60.7% | 86.2% | 2.51 | 0.20% | 0.2% | 4.99 |
|  | 6 | 10.1% | 64.5% | 87.1% | 2.41 | 0.23% | 0.2% | 5.99 |
|  | 7 | 34.9% | 84.5% | 93.9% | 1.37 | 0.23% | 0.2% | 6.82 |
|  | 8 | 36.0% | 84.5% | 93.9% | 1.35 | 0.25% | 0.2% | 7.03 |
| D: B to L1 (image 3), 2 stigmator probes, jumps | 3 | 5.0% | 50.7% | 80.3% | 3.02 | 0.21% | 0.2% | 3.00 |
|  | 4 | 5.0% | 50.8% | 80.3% | 3.01 | 0.28% | 0.2% | 3.99 |
|  | 5 | 6.8% | 54.1% | 81.2% | 2.92 | 0.34% | 0.2% | 4.99 |
|  | 6 | 31.0% | 82.2% | 92.5% | 1.54 | 0.44% | 0.2% | 5.87 |
|  | 7 | 33.3% | 82.7% | 92.6% | 1.49 | 0.48% | 0.2% | 6.15 |
|  | 8 | 33.2% | 82.7% | 92.6% | 1.48 | 0.52% | 0.2% | 6.26 |
| cross +-2 (v3_clean jump, 8 images) | 8 | 31.3% | 86.6% | 96.7% | 1.32 | 0.00% | 0.0% | 8.00 |

j02 fixed patterns (night/out/j02_patterns, landing within 1 step; their models also saw the start image's own features): 3 images +2 focus only 52.8%; 4 images +-2 focus only 61.5%; 5 images +2 on each knob 72.5%; 6 images +-2 stigmators, no focus 77.1%; 7 images +2 focus, +-2 both stigmators 83.5%; 8 images cross +-2 (j02 run) 86.2%

**Gate (>= 86% within one step in 6 images or fewer): FAILED.** Best: policy D at 6 images, 82.2% within one step.
Paired against the 8-image cross on identical episodes: -4.4 points within one step (95% over volumes -8.0 to -1.3).

## Within one step by group (k = 4, 5, 6, 8)

| Group | A k=4 | A k=5 | A k=6 | A k=8 | B k=4 | B k=5 | B k=6 | B k=8 | C k=4 | C k=5 | C k=6 | C k=8 | D k=4 | D k=5 | D k=6 | D k=8 | cross k=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start distance 0 (n=40) | 72.5% | 85.0% | 85.0% | 82.5% | 87.5% | 80.0% | 87.5% | 90.0% | 72.5% | 72.5% | 80.0% | 85.0% | 72.5% | 82.5% | 92.5% | 90.0% | 95.0% |
| start distance 1 (n=1040) | 76.2% | 88.9% | 88.8% | 90.2% | 86.2% | 86.1% | 87.9% | 89.6% | 75.6% | 76.0% | 79.4% | 91.7% | 61.5% | 66.8% | 90.3% | 90.9% | 97.5% |
| start distance 2 (n=3920) | 76.6% | 84.3% | 85.7% | 86.1% | 77.6% | 79.5% | 80.8% | 81.2% | 76.5% | 76.7% | 79.7% | 91.1% | 67.8% | 70.9% | 88.9% | 89.4% | 93.1% |
| start distance 3 (n=8720) | 67.2% | 76.2% | 78.2% | 79.1% | 67.3% | 70.9% | 72.0% | 72.4% | 67.1% | 67.2% | 71.6% | 89.5% | 56.3% | 60.7% | 86.3% | 86.8% | 91.7% |
| start distance 4 (n=10422) | 54.1% | 60.9% | 64.4% | 65.5% | 50.5% | 55.6% | 57.7% | 58.0% | 54.1% | 54.1% | 58.0% | 84.1% | 44.2% | 46.8% | 82.2% | 82.4% | 86.4% |
| start distance 5 (n=1204) | 4.9% | 8.1% | 10.1% | 11.4% | 5.7% | 8.1% | 10.3% | 10.9% | 4.9% | 4.9% | 6.1% | 24.0% | 1.6% | 2.7% | 24.3% | 25.3% | 21.2% |
| raster vol_01-13 (n=4459) | 71.1% | 84.1% | 84.7% | 85.4% | 78.0% | 79.7% | 80.7% | 81.1% | 71.0% | 71.1% | 77.1% | 91.0% | 58.1% | 65.0% | 89.6% | 89.7% | 98.0% |
| outward vol_14-40 (n=20887) | 58.5% | 65.1% | 67.9% | 68.9% | 56.0% | 60.2% | 61.9% | 62.3% | 58.4% | 58.5% | 61.8% | 83.1% | 49.2% | 51.8% | 80.6% | 81.2% | 84.2% |

## Margin-free episodes (no image charged so far was a synthetic margin frame; evaluation-only bookkeeping)

| Policy | k | share margin-free | within 1 (margin-free) | within 1 (touched a margin frame) |
|---|---|---|---|---|
| A | 4 | 53.1% | 62.2% | 58.9% |
| A | 5 | 52.9% | 69.7% | 67.0% |
| A | 6 | 52.7% | 72.5% | 69.1% |
| A | 8 | 52.5% | 73.6% | 69.9% |
| B | 4 | 74.3% | 62.1% | 53.3% |
| B | 5 | 74.0% | 65.7% | 57.4% |
| B | 6 | 73.8% | 67.8% | 58.0% |
| B | 8 | 73.7% | 68.1% | 58.7% |
| C | 4 | 53.1% | 62.2% | 58.9% |
| C | 5 | 52.1% | 63.6% | 57.6% |
| C | 6 | 51.3% | 68.0% | 60.7% |
| C | 8 | 51.1% | 86.8% | 82.0% |
| D | 4 | 72.9% | 54.7% | 40.2% |
| D | 5 | 71.0% | 59.6% | 40.6% |
| D | 6 | 70.5% | 85.7% | 73.8% |
| D | 8 | 70.4% | 86.4% | 73.8% |

## Exact per knob (focus / stig x / stig y) and stays

- A: k=4: 64% / 33% / 33%; k=5: 65% / 40% / 39%; k=6: 66% / 42% / 40%; k=8: 66% / 42% / 41%; estimate said stay (episode settles) in 85.6% of episodes
- B: k=4: 52% / 35% / 34%; k=5: 55% / 38% / 36%; k=6: 56% / 39% / 37%; k=8: 57% / 39% / 38%; estimate said stay (episode settles) in 85.5% of episodes
- C: k=4: 64% / 33% / 33%; k=5: 64% / 33% / 33%; k=6: 64% / 35% / 35%; k=8: 74% / 64% / 60%; estimate said stay (episode settles) in 71.8% of episodes
- D: k=4: 50% / 29% / 28%; k=5: 50% / 31% / 30%; k=6: 68% / 61% / 57%; k=8: 70% / 62% / 58%; estimate said stay (episode settles) in 79.0% of episodes
- cross: k=8: 67% / 62% / 62%
