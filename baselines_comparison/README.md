# Baseline comparison: POP-BO and MaxMinLCB under the DT-PBO protocol

This module runs two external preferential-optimization baselines under the exact
experimental protocol of `run_numerical_experiments_DT_and_GP_multiprocessing.py`,
producing CSVs that drop straight into `experimental_results/` and are picked up by
`experimental_results/plot_convergence.py`.

- **POP-BO** — "Principled Preferential Bayesian Optimization", Xu et al., ICML 2024
  (code: `~/POP-BO`).
- **MaxMinLCB** — "Bandits with Preference Feedback: A Stackelberg Game Perspective",
  Pásztor et al., 2024 (code: `~/MaxMinLCB`).

## Shared protocol (`protocol.py`)

Identical to the DT/GP harness:

- The same 8 benchmark problems, bounds, and (negated-minimization) utility functions.
- 20 initial comparisons from Latin Hypercube Sampling (same scipy sampler, same
  per-seed RNG stream, so the initial pairs are bit-identical to what DT/GP see),
  200 acquisition queries, 20 seeds.
- The same preference oracle as `OptimizationLoopWrapper._get_comparison_outcome`:
  independent `N(0, noise_level)` on each utility, deterministic winner. Noise levels
  map from `--noise-ratio` via `round(ratio * median_gap / sqrt(2), 2)`, as in the
  main driver. Default is the noiseless setting.
- The same trajectory convention: `trajectory[i]` = best (minimum) negated utility
  over all points queried within the first `20 + i + 1` comparisons. CSVs have one
  row per seed and 200 columns; time CSVs have 201 columns of cumulative seconds.

## How to run

Two dedicated conda envs were created (the baselines' dependency stacks are mutually
incompatible and incompatible with `bdt_env`):

- `popbo_cmp`: python 3.11 + numpy/scipy/pandas + `casadi==3.6.5` (bundles Ipopt).
- `maxminlcb_cmp`: python 3.11 + `jax[cpu]==0.4.21`, `flax==0.7.4`, `jaxopt==0.8.3`,
  chex, dm-tree, pandas, pyyaml, **`numpy==1.26.4`, `scipy==1.12.0`** (jax 0.4.21
  breaks on numpy>=2 and scipy>=1.13).

```bash
cd baselines_comparison

# Full protocol, all 8 problems (writes to experimental_results/{POPBO,MaxMinLCB}_results/)
~/miniconda3/envs/popbo_cmp/bin/python run_popbo.py --jobs 8
~/miniconda3/envs/maxminlcb_cmp/bin/python run_maxminlcb.py --jobs 4

# Noisy-feedback variants, e.g.
~/miniconda3/envs/popbo_cmp/bin/python run_popbo.py --noise-ratio 0.25
```

Both runners skip a (problem, noise) combination if its regret CSV already exists,
like the main driver. Useful flags: `--problems`, `--seeds`, `--iters`,
`--noise-ratio`, `--jobs`, `--out-dir`; MaxMinLCB additionally `--num-arms`,
`--length-scale`, `--use-candidate-set`.

**Measured costs** (this machine, single-threaded workers, 220 comparisons/seed):

| | MaxMinLCB (100 arms) | MaxMinLCB (400 arms) | POP-BO |
|---|---|---|---|
| time per seed | ~10 s | ~100 s | **~2.25 h** |
| peak RSS per worker | ~0.2 GB | ~0.65 GB | **~11 GB** |

POP-BO dominates the cost: both its per-comparison Ipopt time and its memory grow
steeply with the comparison count t (time ~t^3.3; RSS reaches ~11GB by t=220 and
then plateaus). The full 8 x 20 grid is ~360 core-hours.

Two things matter when running it on a shared machine:

- `max_tasks_per_child=1` on the process pool is **required**, not an optimisation.
  POP-BO's CasADi graphs are not released between seeds, so a reused worker starts
  its next seed already holding ~10GB and would peak near ~21GB. A fresh process per
  seed keeps peak RSS at the single-seed ~11GB. Note this switches Python to *spawn*,
  so worker processes no longer carry `run_popbo.py` in their command line — they
  appear as `multiprocessing.spawn.spawn_main`. Match on that when monitoring memory
  or killing runs.
- Budget concurrency as `workers x 11GB`. 60 workers is ~660GB. Per-seed checkpoints
  under `POPBO_results/partial/` make runs freely resumable, so it is always safe to
  kill and relaunch at a lower concurrency; finished seeds are never recomputed.

```bash
# one invocation per problem; 10 workers each -> 20 seeds in two batches
for p in Levy2D Rosenbrock5D Michalewicz5D hart6D Schwefel5D Branin2D Holder2D DeJong2D; do
  nohup nice -n 10 ~/miniconda3/envs/popbo_cmp/bin/python run_popbo.py \
      --problems $p --seeds 20 --jobs 10 > popbo_$p.log 2>&1 &
done
```

Then run `experimental_results/plot_convergence.py` (in `bdt_env`) — it now includes
POP-BO and MaxMinLCB series whenever their CSVs are present.

## Method-specific protocol decisions (disclose these in the paper)

### POP-BO (`run_popbo.py`)

- **Budget parity instead of initial comparisons.** POP-BO's likelihood hardcodes a
  chained duel (comparison *t* is always new point x_t vs previous point x_{t-1}),
  so the 20 LHS initial pairs cannot be fed into its model. Instead it runs its
  native chain for the same *total* budget (220 comparisons) and trajectory index i
  is aligned to "after 20 + i + 1 comparisons". This slightly favors POP-BO (220
  active queries vs 200 for the others).
- **Hyperparameters** follow the defaults its own `get_config()` applies to
  functions without hand-tuned values: Matérn-5/2 ARD kernel (variance 1,
  lengthscale = half the average bound width per dim), `norm_bound = 6`,
  `beta(t) = sqrt(t+1)`, objective standardized to zero mean/unit std over the grid,
  latent bounds ±3, continuous `co_opt` (Ipopt) query optimization.
- The 20-per-dim mesh `x_grid` used for NLP restarts is replaced by a same-size
  scrambled Sobol sample above 2D (a 20^5 mesh is infeasible); the grid only seeds
  restarts, it does not constrain the continuous query optimization.
- The GPy kernel object is replaced by a numpy duck-type with the identical
  Matérn-5/2 ARD formula (`Matern52ARD` in `run_popbo.py`), avoiding the
  GPy/safeopt/torch dependency stack; POP-BO's own code is used unmodified.

### MaxMinLCB (`run_maxminlcb.py`)

- **Finite arm set** (the method requires one): the 40 initial LHS points plus a
  scrambled Sobol fill, 100 arms for 2D problems and 200 for 5D/6D by default.
  Features are normalized to [0,1]^d for the kernel. Because the initial points are
  arms, the exact DT/GP initial comparisons are prefilled into its estimator.
- **Estimator hyperparameters** follow the repo's shipped configs: `delta=0.1`,
  `lambda_=0.25`, `nll_regularization_penalty=5.0`, `beta=1.0`, `rkhs_norm_ub=2.0`,
  LBFGS solver; RBF kernel with `length_scale=0.1` on normalized features
  (their configs use ≈0.07–0.13 of the domain width). Acquisition is
  `max_min_lcb_no_candidates`, the variant every shipped config runs.
- **Repo snapshot fixes.** The released code is an inconsistent snapshot: two
  imported modules are missing (`ContinuousDomain`, `Ecolog` — the former is stubbed
  here), and the *duelling* paths of `LGPUCB.update()/estimate()` crash on a shape
  bug (1-D kernel outputs indexed as 2-D). The adapter therefore keeps their
  learning code untouched — `LGPUCB._update_alpha` (regularized MLE fit) and
  `max_min_lcb` (acquisition) — and re-implements only the mechanical gram-matrix /
  posterior bookkeeping with correct shapes, using their exact formulas (duelling
  kernel `k(x1,y1)+k(x2,y2)-k(x1,y2)-k(x2,y1)`, sigmoid posterior mean,
  Cholesky/triangular-solve variance). It is also vectorized from a precomputed
  arm-level kernel matrix, which makes runs fast (~7 s per full seed at 100 arms).
- Following their runner, a self-duel (arm1 == arm2) does not update the estimator
  but still consumes one comparison of budget.

## Does our POP-BO match the published numbers?

Yes — see `POPBO_REPLICATION.md` (`replicate_popbo_table2.py`), which runs POP-BO
under its own published 30-comparison / no-init protocol. Two conventions in
the paper's Table 2 differ from our comparison tables and must both be matched
before the numbers are comparable:

1. **Units.** Their test functions are "divided by the standard deviation of samples
   over a grid" (Sec. 6.2), so their regrets are in std units. Our tables are in raw
   utility. Divide by the grid std to convert (values listed in the replication doc).
2. **Metric.** They report the maximizer of the min-norm MLE (Appendix P), a
   model-based recommendation. We record best-true-utility-among-evaluated-points
   for every method, which is an oracle lower bound on any recommendation rule.

With both applied, on the one genuinely shared and tuned benchmark we reproduce them:
**Holder Table 1.20 ± 0.11 vs their 1.22 ± 1.01**, and on Branin we get 0.05 vs
their 0.31 (better than published). Our raw-unit numbers are therefore not evidence
of a mis-run baseline.

## MaxMinLCB is limited by discretization, not by its algorithm

`discretization_floor.py` compares MaxMinLCB's final regret against the regret of
the *best arm in its own candidate set* (the floor it cannot beat by construction).
At 100/200 arms it sits at **95-100% of that floor on 7 of 8 benchmarks** — i.e. it
reliably finds the best available arm, and essentially all of its reported regret is
the finite candidate set rather than a failure of the acquisition rule. Rosenbrock
5D is the one exception (62%), where 200 arms in 5D leaves it genuinely unconverged.

Re-running every benchmark at a uniform 400 arms (`--num-arms 400`) lowers the floor
and improves MaxMinLCB substantially on the 2D problems — Holder 3.35 -> 1.14,
De Jong 30.3 -> 9.83 — but the floor then accounts for only 41-91% of its regret,
i.e. 200 queries are no longer enough to identify the best of 400 arms.

That is the honest characterisation to put in the paper: MaxMinLCB faces a bind at
PBO-scale budgets. Too few arms and the discretization floor dominates; too many and
the query budget cannot cover the candidate set. Both settings are reported, and in
both DT-PBO remains far ahead on the rugged functions (Holder, De Jong) — so the
conclusion does not depend on the arm count chosen.

**Split the explanation by dimension** rather than making one blanket claim; the
400-arm column already does the work. At **2D the binding constraint is horizon**:
going 100 -> 400 arms improves results substantially (Holder 3.35 -> 1.14, De Jong
30.3 -> 9.83), because more arms help once 200 queries can still cover them. At
**5-6D the binding constraint is dimensionality, not horizon**: 400 arms barely moves
Rosenbrock (3.97e3 -> 3.05e3) or Hartmann (1.27 -> 1.16). Two structural reasons,
both acknowledged by the authors: maintaining the plausible-maximizer set M_t needs a
`for all x' in X` check, and the Stackelberg acquisition is a bilevel program
(NP-hard even for linear objectives, their Sec. 5.2), neither of which has a validated
continuous-domain implementation — so in high dimension more arms mostly add cost, not
resolution. Being precise about which mechanism applies where reads as understanding;
one blanket "discretization" claim reads as deflection.

**Positioning vs POP-BO (their own observation).** The MaxMinLCB authors note that
POP-BO and MULTISBM are equivalent under shared confidence sets (Sec. 6.2), and
MULTISBM is MaxMinLCB's closest competitor in their Table 1; their claimed edge over
POP-BO is a factor of T^{1/4} in the regret bound — an asymptotic regime a 200-query
comparison does not probe. So on MaxMinLCB's own metric it is competitive-to-better
than the POP-BO-equivalent, and the simple-regret gap in our table is about regime and
metric, not about MaxMinLCB being a weaker acquisition. (Cite their Table 1 for this;
do not use our adapter's dueling regret — see `MAXMINLCB_VALIDATION.md`.)

Two consequences for the paper:

1. Do **not** describe MaxMinLCB as "converging poorly". At 100/200 arms it finds
   the best available arm essentially every time; it is handicapped by needing a
   discrete arm set, which is inherent to the dueling-bandit formulation, not a
   tuning artifact.
2. Report both arm settings and the floor, which pre-empts the "you handicapped the
   baseline" objection.

```bash
~/miniconda3/envs/maxminlcb_cmp/bin/python run_maxminlcb.py --num-arms 400 --jobs 6
~/miniconda3/envs/maxminlcb_cmp/bin/python discretization_floor.py
```

## Known data issue in experimental_results/ (fixed in the scripts)

DT and GP wrote their Schwefel 5D results as `schwefel5D` (lowercase) while skewGP
wrote `Schwefel5D`. `plot_convergence.py` looked up the capitalised name, so the
Schwefel panel of the committed `convergence_plot.pdf` silently contained only the
SkewGP curve — the DT-PBO and GP curves were dropped with a "File not found" line on
stdout. Both `plot_convergence.py` and `make_results_table.py` now resolve results
files case-insensitively. `make_results_table.py` additionally reads DT-PBO and
GP-qEUBO from `DT_results_head/` and `GP_results_head/` (the re-run of both at the
current code, which is what the paper's cross-method table reports); pass
`--legacy-dt-gp` for the older `DT_results/`, `GP_results/` directories. The
underlying data was fine: DT-PBO reaches 674 +/- 150 final regret on Schwefel 5D vs
822 (GP) and 796 (SkewGP), which supports the claim in
Section~\ref{sec:numerical_exp}.

## Fairness caveats to state in the paper

- Both baselines natively assume *stochastic logistic* (Bradley–Terry) feedback; the
  main comparison uses the paper's noiseless deterministic oracle. Run the
  `--noise-ratio` variants to cover their native noisy regime (with the paper's
  Gaussian/probit noise model, applied identically to every method).
- **The reporting-rule discriminator (not "cumulative vs simple regret").** POP-BO
  also proves a cumulative-regret bound (Thm. 5.2), so "cumulative vs simple" does not
  separate the two baselines. What separates them is that POP-BO *defines a reported
  solution* (Eq. 19) and proves a convergence rate for it (Thm. 5.4), so it is
  natively evaluable on final suboptimality — whereas MaxMinLCB defines *no* reporting
  rule; its published metric is cumulative dueling regret averaged over the whole
  query sequence and never requires committing to a point. To place it in a
  simple-regret table we must impose a rule the paper does not specify. We use
  best-true-utility-among-evaluated-points, applied identically to every method (the
  DT/GP harness convention); this is the *charitable* choice for MaxMinLCB, since it
  credits the best point either duel arm ever visited rather than requiring the model
  to identify it. If a reviewer prefers a model-based rule, the analogue would be
  argmax_x h_T(x, x_null) (the learned-utility maximizer, matching qEUBO's
  posterior-mean maximizer and POP-BO-max-MLE); we never report the last-queried x_T,
  which is an exploration point.
- **MaxMinLCB is run in an off-design regime** — a factual statement about their
  setup, not a complaint. Their experiments use a uniform 100-arm mesh at T=2000, and
  their Fig. 1b shows every algorithm incurring near-linear regret through the initial
  phase; a 200-query evaluation on a continuous domain discretized to arms is
  therefore outside the regime they designed and tuned for. On 5D/6D its discretization
  is a genuine handicap (see the discretization-floor section).
- **Do not report dueling regret from our MaxMinLCB adapter.** It would be the
  strongest evidence *if* the adapter reproduced the paper on that metric, but it does
  not: the reimplemented duelling posterior-variance path yields linear (non-plateauing)
  dueling regret under every tested config, ~1.6-2x the paper's rate, which would make
  MaxMinLCB look worse than it is. The simple-regret main comparison is unaffected
  (leader/mean path is correct; validated vs the discretization floor). Details and the
  path to a real fix are in `MAXMINLCB_VALIDATION.md`.
- POP-BO's per-function hand-tuned hyperparameters exist only for its own 2D suite;
  the defaults above are used for all 8 problems here. Its own experiments stop at
  30 comparisons; 220 comparisons of Ipopt NLPs make it by far the slowest method
  (its per-iteration cost also grows with t) — wall-clock time CSVs are saved for
  the runtime comparison.

### POP-BO kernel sweep

`run_popbo.py --kernel {rbf,matern52,matern32,matern12}` selects the kernel.
The default remains Matérn-5/2 and preserves the earlier result filenames.
Other kernels receive explicit filename/checkpoint tags. All other experimental
settings (variance, initial lengthscale, norm bound, beta, solver, restarts,
comparison chain, seeds and budgets) retain the existing baseline protocol.

The local `popbo_kernels.py` adapter subclasses upstream POP-BO; the external
`~/POP-BO` checkout is unchanged. RBF uses the upstream symbolic implementation.
Matérn-3/2 and Matérn-1/2 add both numerical `K` and symbolic `get_symb_K` /
`get_symb_kt` implementations, covering lengthscale optimization and acquisition
optimization. With ARD-scaled distance `r`, their formulas are respectively
`variance * (1 + sqrt(3)*r) * exp(-sqrt(3)*r)` and `variance * exp(-r)`.
Both new kernels use `r = sqrt(squared_distance + 1e-16)` consistently in
numerical and symbolic paths so Ipopt receives finite derivatives at coincident
points. This is a smoothed approximation, especially relevant for the inherently
nondifferentiable Matérn-1/2; the smoothing radius is `1e-8` in normalized units.
It must be disclosed when reporting those experiments.

Run all eight benchmarks in the requested order (RBF, then Matérn-3/2, then
Matérn-1/2), with 20 seeds and 20+200 comparisons each:

```bash
~/miniconda3/envs/popbo_cmp/bin/python baselines_comparison/run_popbo_kernel_sweep.py --jobs 20
```

Outputs live in `experimental_results/POPBO_kernel_sweep/`:

- `status.json`: active kernel and queue status; nonzero exit stops the queue.
- `logs/{rbf,matern32,matern12}.log`: per-seed progress every ten comparisons.
- `{kernel}/partial/`: completed-seed checkpoints, reused on restart.
- `{kernel}/{regret,time}/`: aggregated CSVs after each benchmark completes.
- `source_snapshot/` and `manifest.json`: exact runner, numerical/symbolic kernel,
  protocol, benchmark and upstream solver sources, hashes, package versions,
  and experimental configuration. Restarts reuse this snapshot, so subsequent
  working-tree edits do not change an ongoing experiment.

Use a new `--out-root` for a different experimental configuration. Each worker
uses one BLAS/OpenMP thread; `--jobs` controls parallel seeds. Kernel tests:

```bash
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/popbo_cmp/bin/python tests/test_popbo_kernels.py
```

### POP-BO likelihood, noise and dimension studies

`run_popbo_paper_studies.py` produces the POP-BO arms of fig:likelihood_ablation,
fig:noise_plot and fig:dimension_plot (20 seeds, 20+200 comparisons, default
hyperparameters and Matérn-5/2, as in the main runs):

- `likelihood`: `run_popbo.py --likelihood probit` on the eight benchmarks. POP-BO
  hardcodes Bradley-Terry; `popbo_likelihoods.py` compiles a copy of the upstream
  class with its six log-likelihood blocks replaced by `sum log Phi(s_k (y_{k+1} - y_k))`
  (DT-PBO's probit form with sigma = 1). The substitution count is checked, and the
  default logistic path is the unmodified upstream class (bit-identical trajectories).
- `noise`: noise ratios 0.05, 0.1, 0.25, 0.5, 1.0, 2.0 on the eight benchmarks
  (`noise_from_ratio`, the same mapping and rounding as the DT/GP driver).
- `dimension`: Levy/Schwefel/Rosenbrock/Michalewicz in 2..15D on the DT/GP driver's
  boxes (`protocol.get_problem` resolves `<family><dim>D`).

The r = 0, logistic and 2D/5D arms are the main `POPBO_results` runs and are not repeated.
The studies are 108 problem runs. Each child runs one problem with `--jobs` seed workers,
and `--concurrent` children run at once:

```bash
nohup ~/miniconda3/envs/popbo_cmp/bin/python baselines_comparison/run_popbo_paper_studies.py \
    --concurrent 4 --jobs 20 > experimental_results/POPBO_paper_studies.out 2>&1 &
# subset / order:  --studies likelihood noise dimension     list tasks:  --dry-run
```

Outputs go to `experimental_results/POPBO_paper_studies/` (`regret/`, `time/`,
`partial/`, `logs/<task>.log`, `status.json`, `manifest.json`, `source_snapshot/`), with
the same restart and snapshot semantics as the kernel sweep. File tags:
`results_POPBO_lik=probit_<problem>_noise=0.0.csv`, `results_POPBO_<problem>_noise=<sd>.csv`,
`results_POPBO_<family><dim>D_noise=0.0.csv`. The plotting scripts
(`experimental_results/{likelihood_ablation_plot,noise_plot,dimension_plot,kernel_plot}.py`)
pick up whatever has finished and skip the rest. Likelihood test:

```bash
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/popbo_cmp/bin/python tests/test_popbo_likelihoods.py
```
