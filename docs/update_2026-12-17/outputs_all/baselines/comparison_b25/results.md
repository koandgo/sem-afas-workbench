# SEM-FASTGym V1.0 Benchmark Summary (budget 25)

| Method | Success | Within 1 | Wrong >=2 | Never term | OOB | Mean steps | Fail dist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RL agent (plain47 [64,64,32], seed 2) | 0.670 | 0.048 | 0.038 | 0.236 | 0.007 | 19.4 | 1.76 |
| RL agent (plain47 [64,64,32], seed 0) | 0.657 | 0.040 | 0.026 | 0.270 | 0.007 | 19.6 | 1.68 |
| RL agent (plain47 [64,64,32], seed 1) | 0.643 | 0.063 | 0.031 | 0.258 | 0.006 | 19.4 | 1.82 |
| Imitation (DAgger) + augmentation | 0.466 | 0.254 | 0.230 | 0.042 | 0.008 | 11.2 | 2.03 |
| Imitation (DAgger) | 0.441 | 0.198 | 0.201 | 0.142 | 0.018 | 13.7 | 2.19 |
| GP regression (exploitation only) | 0.155 | 0.164 | 0.578 | 0.001 | 0.102 | 10.3 | 4.70 |
| Fixed-step sweep (Batten 2000) | 0.144 | 0.106 | 0.751 | 0.000 | 0.000 | 18.0 | 4.41 |
| FFT-sector rule (Ong 1997) | 0.133 | 0.028 | 0.202 | 0.633 | 0.003 | 19.7 | 3.62 |
| Quadratic line search | 0.128 | 0.025 | 0.033 | 0.800 | 0.015 | 23.5 | 0.96 |
| BEACON (GP-BO) | 0.106 | 0.096 | 0.460 | 0.000 | 0.338 | 15.7 | 7.48 |
| Greedy hill climbing | 0.096 | 0.008 | 0.128 | 0.768 | 0.000 | 23.7 | 3.50 |
| Nelder-Mead simplex (Rudnaya 2011) | 0.083 | 0.028 | 0.101 | 0.612 | 0.177 | 21.7 | 4.64 |
| MAPFoSt (Binding 2013) | 0.069 | 0.219 | 0.686 | 0.000 | 0.025 | 8.0 | 3.30 |
| Random sampling | 0.018 | 0.057 | 0.925 | 0.000 | 0.000 | 11.0 | 4.98 |
| Stop at start | 0.002 | 0.011 | 0.987 | 0.000 | 0.000 | 1.0 | 6.26 |
