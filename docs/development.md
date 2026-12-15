# Implementation sequence

1. Add a dataset audit and immutable split manifest under `data_tools/`.
   Verify grid completeness and group separation before building pairs.
2. Add single-frame gradient and directional FFT features. Add signed
   feature differences for consecutive frames as a separately tested input.
3. Fit axis correction and STOP estimators on grouped development data.
   Start with a lightweight model. Add the paired CNN as a comparison.
4. Implement single-frame, fixed-pair, reuse and adaptive controllers.
   Add matched-cost random probing. Convert fixed-pair predictions from
   the probe midpoint to the actual current position.
5. Evaluate all controllers at the same starts and caps. Begin at ten
   moves. Export exact success, wrong stops, mean moves, delivered images
   and final distance. Compare native FASTGym baselines under their
   documented accounting as well.
