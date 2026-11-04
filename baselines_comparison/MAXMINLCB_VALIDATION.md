# MaxMinLCB validation status (native Table-1 reproduction attempt)

`replicate_maxminlcb_table1.py` attempts to reproduce Table 1 of Pasztor et al.
(NeurIPS 2024) — cumulative *dueling* regret R^D(T) at T=2000, 100-arm uniform mesh,
utilities scaled to [-3,3], stochastic sigmoid feedback — as an independent check that
our MaxMinLCB adapter's estimator + acquisition are faithful. This is the analogue of
`POPBO_REPLICATION.md`, but the outcome is different and is documented here honestly.

## Result: not reproduced. Our adapter's dueling regret grows LINEARLY.

Their Branin R^D(2000) = 104 ± 13 and their curves plateau (sublinear, R^D(T)=O(gamma_T sqrt(T))).
Ours, single-seed Branin, cumulative dueling regret at checkpoints:

| config (no candidate set unless noted) | T=100 | T=200 | T=300 | T=400 | T=500 | slope |
|---|---|---|---|---|---|---|
| raw features, lambda=0.25 (default)    | 11 | 21 | 31 | 41 | 51 | ~0.10/step, linear |
| lambda=0.001                           | 16 | 33 | 50 | 66 | 83 | ~0.17/step, linear |
| lambda=0.1                             | 16 | 33 | 48 | 64 | 79 | ~0.16/step, linear |
| lambda=1.0                             |  9 | 17 | 25 | 33 | 42 | ~0.08/step, linear |
| candidate set ON, lambda=0.25          | 46 | 93 | 141| 188| 235| ~0.47/step, linear |
| normalized features, lambda=0.25 (bug) | 20 | 42 | -- | -- | 108| ~0.21/step, linear |

Every configuration is essentially LINEAR (constant per-step dueling regret); none
bends toward a plateau. Extrapolated to T=2000 the best config (lambda=1.0) gives
~168 vs the paper's 104, and it is still growing linearly rather than saturating.

Two diagnostics point at the reimplemented posterior-variance path, not at tuning:

1. **The lambda direction is inverted.** Larger lambda -> larger ridge
   `rho2 = kappa*lambda` -> the posterior variance estimate should stay *higher*
   (less shrinkage) -> the follower (argmin_j LCB[i,j] = argmax_j variance) should
   explore *more* -> *higher* dueling regret. We observe the opposite (lambda=1.0 is
   the *lowest* regret). If the variance term were faithful, the effect would not
   invert.
2. **No bending after 800 samples** (checked separately): with 800 history duels the
   Gram diagonal (~800*variance) dwarfs rho2 (~14 at lambda=0.25), so the variance
   *should* have shrunk substantially and the regret bent sublinear. It does not.

## Why this does NOT invalidate the main comparison

The main comparison (`RESULTS.md`) uses **simple regret = best true utility among
evaluated points**, which is driven by the *leader* x_t (= the utility maximizer),
i.e. by the posterior **mean**, not the variance. Our adapter's mean path is correct:
`discretization_floor.py` shows MaxMinLCB reaching **95-100% of its discretization
floor on 7/8 benchmarks** at 100/200 arms — it reliably finds the best available arm.
The linear-dueling-regret defect lives in the *follower*/variance path, which the
simple-regret metric barely exercises (and if anything, extra follower exploration
can only *help* a best-among-evaluated score). So the headline table stands; its
defensibility rests on the floor analysis, not on dueling regret.

## Consequence for the "report dueling regret" suggestion

Reporting dueling regret computed from THIS adapter would show MaxMinLCB growing
~1.6-2x its paper rate and non-converging — i.e. it would make MaxMinLCB look
substantially *worse* than it actually is. **Do not report dueling regret from this
adapter.** To use dueling regret as evidence (that MaxMinLCB is strong on its own
metric) we would first have to make the adapter reproduce the paper, which means
either (a) debugging the reimplemented duelling `estimate()` variance term against
their code, or (b) getting their original JAX harness to run as ground truth (it
ships with a shape bug in the duelling LGPUCB path plus a missing `Ecolog` module).
Both are real work and are NOT done here.

## What the released code does (context for why we reimplemented)

Their `LGPUCB.update()/estimate()` duelling paths index 1-D kernel outputs as 2-D and
crash on import-and-run in this environment; `run_experiment_preference.py` also
imports a missing `Ecolog` module. Our adapter keeps their *learning* code
(`_update_alpha`) and *acquisition* (`max_min_lcb`) but reimplements the mechanical
gram/posterior bookkeeping. That reimplementation is correct for the mean (validated
above) but evidently not faithful for the duelling variance. Reproducing the paper's
dueling regret is the outstanding item.

## Bottom line for the paper

- Keep MaxMinLCB in the main table on **simple regret**; defend it with the
  discretization-floor + 400-arm analysis (already in `README.md`), not dueling regret.
- State that MaxMinLCB is run in an **off-design regime** (noiseless feedback, 200
  queries, continuous domain discretized to arms) vs its native setup (noisy sigmoid,
  T=2000, 100-arm mesh) — a factual description, and the reason its simple-regret
  numbers should not be read as a verdict on the method.
- Do **not** claim a native reproduction until the duelling variance path is fixed.
