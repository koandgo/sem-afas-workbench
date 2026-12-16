## Protocol (applies to every number unless a row says otherwise)

- **Metric.** Exact success: the controller stops exactly on the expert optimum. All 40 volumes, every start (25,346 episodes), each volume scored by models that never trained on it (the benchmark's 5 folds). Budget 50 images unless stated. "Weak 8" = vol_14, 16, 17, 21, 22, 24, 36, 38; "Other 32" = the rest.
- **Clean protocol.** Models and controllers in this survey do not use brightness-level features (mean brightness, total power), do not use acquisition context (magnification, DAC step size), and do not infer the lattice edge. Rows labelled *legacy* are the existing `v2_stencil`, which does use brightness and context; they are shown only as the reference.
- **Session check.** Volumes recorded on the same day look alike. Headline comparisons are repeated with whole acquisition days held out ("leave-session-out", 7 days). A gain that appears only under the 5 folds is not trusted.
- **Uncertainty.** Failures cluster by volume, so intervals come from resampling the 40 volumes (paired on identical episodes), not from episode counts. With 40 volumes, differences under about 1.5 points are usually not distinguishable.
- **Exploratory versus confirmed.** Tables that sweep many variants are exploratory: the best row of a sweep is biased upward. The synthesis says which findings were checked a second way.
- **Where things ran.** All production runs on the GPU machine (8 cores / 16 threads, RTX 4070); code in `probe-jump/night/`; raw outputs in `night/out/<job>/` on that machine, copied back at the end.
