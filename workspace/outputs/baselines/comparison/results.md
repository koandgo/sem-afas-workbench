# SEM-FASTGym V1.0 Benchmark Summary (budget 50)

| Method | Success | Within 1 | Wrong >=2 | Never term | OOB | Mean steps | Fail dist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RL agent (plain47 [64,64,32], seed 0) | 0.799 | 0.066 | 0.034 | 0.091 | 0.011 | 23.1 | 2.42 |
| Quadratic line search | 0.787 | 0.099 | 0.081 | 0.017 | 0.016 | 28.0 | 4.83 |
| RL agent (plain47 [64,64,32], seed 2) | 0.781 | 0.072 | 0.052 | 0.086 | 0.010 | 22.4 | 2.47 |
| RL agent (plain47 [64,64,32], seed 1) | 0.779 | 0.079 | 0.046 | 0.087 | 0.009 | 22.8 | 2.42 |
| Greedy hill climbing | 0.709 | 0.045 | 0.157 | 0.083 | 0.006 | 37.6 | 2.35 |
| Imitation (DAgger) | 0.492 | 0.214 | 0.212 | 0.061 | 0.021 | 15.9 | 2.17 |
| Imitation (DAgger) + augmentation | 0.480 | 0.257 | 0.240 | 0.014 | 0.009 | 11.8 | 2.00 |
| Fixed-step sweep (Batten 2000) | 0.374 | 0.092 | 0.531 | 0.000 | 0.003 | 30.0 | 4.36 |
| Nelder-Mead simplex (Rudnaya 2011) | 0.372 | 0.114 | 0.312 | 0.025 | 0.177 | 28.6 | 5.19 |
| BEACON (GP-BO) | 0.247 | 0.021 | 0.171 | 0.000 | 0.560 | 22.8 | 11.19 |
| FFT-sector rule (Ong 1997) | 0.201 | 0.023 | 0.106 | 0.666 | 0.004 | 37.8 | 3.55 |
| GP regression (exploitation only) | 0.155 | 0.164 | 0.578 | 0.000 | 0.102 | 10.3 | 4.70 |
| Random sampling | 0.087 | 0.200 | 0.713 | 0.000 | 0.000 | 50.0 | 3.07 |
| MAPFoSt (Binding 2013) | 0.069 | 0.219 | 0.686 | 0.000 | 0.025 | 8.0 | 3.30 |
| Stop at start | 0.002 | 0.011 | 0.987 | 0.000 | 0.000 | 1.0 | 6.26 |
