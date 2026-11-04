# Interpretability results

Artifacts analyzed: 320.

The legacy numerical-experiment CSVs store regret/time trajectories, not final winner/loser datasets or seed identifiers. Synthetic artifacts in `datasets/` were therefore regenerated from the original acquisition loops and are versioned, resumable `.npz` files.


## Result-direction audit

- Branin 2D: GP L95 exceeded DT-PBO's mean leaf count.
- De Jong N.5 2D: GP L95 exceeded DT-PBO's mean leaf count.
- Holder 2D: GP L95 exceeded DT-PBO's mean leaf count.
- Levy 2D: GP L95 exceeded DT-PBO's mean leaf count.
- Michalewicz 5D: GP L95 exceeded DT-PBO's mean leaf count.
- Rosenbrock 5D: GP L95 exceeded DT-PBO's mean leaf count.
- Schwefel 5D: GP L95 exceeded DT-PBO's mean leaf count.
- Hartmann 6D: all runs were censored above the 4096-leaf grid.

SkewGP-HB-EI is intentionally out of scope: repeated perturbation refits are too costly for the rebuttal window, while GP-qEUBO provides the required post-hoc comparison.
