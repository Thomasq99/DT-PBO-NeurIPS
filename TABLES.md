# Table → code map

Which script and which stored results produce each table in the paper. Every entry lists
the **producer** (the script that runs the experiment and writes the numbers), the
**data** it writes or reads, and the **renderer** that turns those numbers into the table.

Unless noted otherwise, run from the repository root in `bdt_env` with

```bash
export MKL_THREADING_LAYER=SEQUENTIAL MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```

(`PairwiseGP` hangs without a sequential BLAS on some MKL builds.)

---

## 1. λ sweep of the structural acquisition term (SUSHI-A)

*ρ-regret, top-1 rank error, and within-leaf pick rate for `λ ∈ {0, 0.1, 1, 10, ∞}`.*

| | |
|---|---|
| Producer | `use_cases/sushi_application/sushi_lambda_ablation.py` |
| Model code | `AcquisitionFunctionWrapper.structural_gain` and `.score_candidates(lam=…)` in `use_cases/sushi_application/sushi_pref_no_user.py` |
| Data | `use_cases/sushi_application/results/sushi_lambda_ablation_{runs,summary}.csv` |
| Renderer | `sushi_lambda_ablation_table.tex` (written by the same script) |
| Figures | `plots/sushi_lambda_ablation_{curves,sensitivity}.pdf`, raw arrays in `plots/sushi_lambda_ablation.npz` |
| Tests | `tests/test_lambda_ablation.py` |

The "within-leaf picks" column is `within_leaf_pick` in the summary CSV. `λ = ∞` and the
published within-leaf heuristic are separate arms and must agree decision by decision.

```bash
python -m use_cases.sushi_application.sushi_lambda_ablation --n-runs 20 --data-dir /path/to/sushi
```

## 2. Static score-scale baseline (SUSHI-A)

*ρ-regret after n ∈ {9, 15, 20, 43} comparisons, DT (random AF) vs score-scale (random AF).*

| | |
|---|---|
| Producer | `use_cases/sushi_application/static_score_baseline.py` |
| Data (baseline) | `use_cases/sushi_application/results/sushi_no_user_static_score_{rho,top1}.csv` |
| Data (DT/GP arms) | `plots/sushi_no_user_combined.npz`, written by `sushi_pref_no_user.py` |
| Renderer | `summarize_at_budgets(...)` in the same script, printed at the listed budgets |
| Figure | `plots/sushi_no_user_combined_with_static.pdf` |

Runs in true-rank position space, so it needs no raw SUSHI files.

```bash
python use_cases/sushi_application/static_score_baseline.py
```

The original results above use independently sampled comparisons. The paired
rerun uses identical comparison histories for both models for all 5,000 users:

- Producer: `use_cases/sushi_application/paired_static_score_baseline.py`.
- Results: `use_cases/sushi_application/results/sushi_static_paired_runs.csv` and
  `sushi_static_paired_summary.csv` (both metrics, four budgets, paired differences
  with 95% confidence intervals across users).
- Audit trail: `sushi_static_paired_comparisons.csv` records every user's held-out
  pair, four initial pairs, and random comparison sequence; `*_config.json`
  records settings and source hashes, and `*_audit.json` records validation.
- `sushi_static_paired_vs_original.csv` compares the new means with the original
  results. DT retains lower mean regret at all four budgets.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m use_cases.sushi_application.paired_static_score_baseline \
  --data-dir /path/to/sushi --jobs 16
```

The paired runner fits only at budgets 9, 15, 20, and 43: random acquisition is
independent of the fitted model, and each DT fit resets the tree. No intermediate
fits are needed to reproduce these endpoints.

## 3. Distillation complexity: DT-PBO leaves vs GP L90 / L95

*Plus the size-matched agreement column and the self-distillation control (L99).*

| | |
|---|---|
| Producer | `python -m interp.run_all --phase complexity` then `--phase distill` |
| Core code | `interp/complexity.py` (DT-PBO leaf counts), `interp/distill.py` (CART distillation, L90/L95/L99, size-matched fidelity, σ-L90) |
| Inputs | `results/interpretability/datasets/**.npz` — final comparison datasets, rebuilt with `--phase prepare --regenerate` |
| Data | `results/interpretability/{complexity,distill_thresholds,distill_matched,distill_control_thresholds,distill_sigma_thresholds}.csv` (+ `*_runs.csv`) |
| Renderer | `interp/latex_out.py` via `--phase latex` → `tables/L90_L95_table.tex` and `tables/distill_extended_table.tex` |
| Method sources | `interp/METHODS.md` |

The paper's combined table is `L90_L95_table.tex` (DT-PBO leaves, GP L90, GP L95) plus the
`GP F@L_DT` and `Control L99` columns of `distill_extended_table.tex`. Censoring is
reported at the largest tested budget: the committed run used 4096 leaves. An earlier run
capped the grid at 256 leaves and therefore reports "Timeout (>256)" counts instead; that
is the same pipeline with `--leaf-grid-max 256`, and its outputs are not committed.

```bash
python -m interp.run_all --phase prepare --regenerate --jobs 8
python -m interp.run_all --phase complexity --jobs 8
python -m interp.run_all --phase distill --jobs 8
python -m interp.run_all --phase latex
```

## 4. Cross-method comparison (DT-PBO, GP-qEUBO, SkewGP-HB-EI, POP-BO, MaxMinLCB)

| | |
|---|---|
| Renderer | `baselines_comparison/make_results_table.py` (`--format markdown\|latex\|both`) |
| DT-PBO | `experimental_results/DT_results_head/regret/` — the re-run at the current code |
| GP-qEUBO | `experimental_results/GP_results_head/regret/` |
| SkewGP-HB-EI | `experimental_results/skewGP_results/regret/`, from `numerical_experiments_skewGP*.py` |
| POP-BO | `experimental_results/POPBO_results/regret/`, from `baselines_comparison/run_popbo.py` |
| MaxMinLCB | `experimental_results/MaxMinLCB_results/regret/`, from `baselines_comparison/run_maxminlcb.py` (default arms and `--num-arms 400`) |
| Shared protocol | `baselines_comparison/protocol.py` |
| Stored output | `baselines_comparison/RESULTS.md` |

`--legacy-dt-gp` switches the first two rows back to `DT_results/` and `GP_results/`, which
hold the older run used by the convergence figures — those give different numbers.
Baseline fidelity checks: `replicate_popbo_table2.py`, `replicate_maxminlcb_table1.py`,
`discretization_floor.py`.

## 5. Acquisition-function ablation (EUBO, MPES, pairwise EI, pairwise TS, random)

| | |
|---|---|
| Producer | `run_numerical_experiments_DT_and_GP_multiprocessing.py` |
| Acquisition code | `tree_AFs.py` |
| Data | `experimental_results/acquisition_ablation_study/regret/results_DT_{af}_{problem}_ratio=0.25_noise=0.0.csv` |

Final regret is the last column of each CSV, offset by the benchmark optimum listed in
`FUNCTIONS` in `baselines_comparison/make_results_table.py`.

## 6. Best-of-q ablation on SUSHI-A (q ∈ {2, 3, 4}, DT and GP arms)

| | |
|---|---|
| Producer | `use_cases/sushi_application/sushi_q_ablation.py` |
| Model code | `AcquisitionFunctionWrapper._sample_leaf_utilities` / `._suggest_best_of_q` in `sushi_pref_no_user.py` |
| Data | `use_cases/sushi_application/results/sushi_q_ablation_{runs,summary}.csv` |
| Renderer | `sushi_q_ablation_table.tex` (written by the same script) |
| Figures | `plots/sushi_q_ablation_curves_{queries,comparisons}.pdf`, arrays in `plots/sushi_q_ablation.npz` |
| Tests | `tests/test_q_ablation.py` |

```bash
python -m use_cases.sushi_application.sushi_q_ablation --n-runs 100 --n-jobs 16 --data-dir /path/to/sushi
```

## 7. Best-of-q ablation on Michalewicz 5D (regret at 50 / 100 / 200 queries)

| | |
|---|---|
| Producer | `run_q_ablation_numerical.py` |
| Model code | `OptimizationLoopWrapper.calculate_EUBO_scores_mc`, `.leaf_level_suggest(q=…)`, `._get_best_of_q_outcome` in `bayesian_optimization_loop.py` |
| Data | `experimental_results/q_ablation_Michalewicz5D_{runs,summary}.csv`, per-q trajectories in `experimental_results/DT_results/{regret,time}/…_q={2,3,4}.csv` |
| Renderer | `experimental_results/q_ablation_Michalewicz5D_table.tex` |
| Figure | `experimental_results/q_ablation_Michalewicz5D.pdf` |

```bash
python run_q_ablation_numerical.py --problem Michalewicz5D --n-jobs 8
```

## 8. Likelihood ablation (Bradley-Terry / logistic vs Thurstone / probit)

| | |
|---|---|
| Producer | `run_numerical_experiments_DT_and_GP_multiprocessing.py` |
| Data | `experimental_results/likelihood_ablation_study/regret/results_DT_EUBO_{logistic,probit}_{problem}_ratio=0.25_noise=0.0.csv` |

Read the same way as the acquisition ablation: final column minus the benchmark optimum.

## 9. Leaf eligibility and within-leaf pair selection (SUSHI-A)

New 3 × 3 factorial experiment: top 1, top 3, or all item-containing leaves,
crossed with uniform, closest, or farthest pair selection. Each setting uses
the first 20 users, identical shuffled comparisons and coverage initialization,
one held-out comparison, four initial comparisons, and 40 acquisitions.

| | |
|---|---|
| Producer | `use_cases/sushi_application/sushi_leaf_policy_ablation.py` |
| Shared trajectory | `run_single_trajectory(..., pair_selector=...)` in `sushi_lambda_ablation.py` |
| Raw trajectories | `use_cases/sushi_application/results/sushi_leaf_policy_ablation_runs.csv` |
| Summary | `use_cases/sushi_application/results/sushi_leaf_policy_ablation_summary.csv` |
| Configuration, source/data hashes, versions | `use_cases/sushi_application/results/sushi_leaf_policy_ablation_config.json` |
| Renderer | `latex_table` in the producer → `sushi_leaf_policy_ablation_table.tex` |
| Tests | `tests/test_leaf_policy_ablation.py` |

Leaves are ranked by posterior mean **before** checking pair availability.
An eligible leaf with an available pair is chosen uniformly; then the pair
rule is applied within that leaf. Closest/farthest use mean absolute feature
distance normalized by `ITEM_BOUNDS`, with 0/1 mismatch for nominal feature 2.
Pair ties are randomized using a separate, paired RNG and a canonical feature
ordering, independent of true ranks. If eligible within-leaf pairs are depleted,
qEUBO selects a between-leaf pair; if those are also exhausted, qEUBO selects
from the remaining pool. The raw CSV records both fallback modes and leaf rank.
The strict top-1 policy therefore differs from the earlier heuristic, which
chooses the highest-mean leaf among all leaves with an available internal pair.

The table averages metrics over pre-query comparison budgets 4–43 for each
user, then reports mean ± 1.96 SE across users. One policy seed per user is
used; the intervals describe between-user variation, not repeated seeds for
each user. Raw data were downloaded from the author's
[SUSHI data page](https://www.kamishima.net/sushi/) into `/tmp`; they are not
redistributed. Supply a directory containing the original `sushi3.idata` and
`sushi3a.5000.10.order` files to reproduce:

```bash
MPLCONFIGDIR=/tmp/dt-pbo-mpl MKL_THREADING_LAYER=SEQUENTIAL MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m use_cases.sushi_application.sushi_leaf_policy_ablation --data-dir /path/to/sushi --n-runs 20 --jobs 4
```

## 10. Exploration–exploitation behavior (Michalewicz 2D)

*Normalized distance of queried items from the model's believed optimum for
DT-PBO, GP-qEUBO, and a greedy DT variant (mean ± sample SD across 20 seeds).*

| | |
|---|---|
| Producer | `explore_exploit_analysis/run_explore_exploit.py` (20 seeds × 200 queries after 20 LHS initial comparisons) |
| Analysis | `explore_exploit_analysis/analyze_explore_exploit.py`, `explore_exploit_analysis/reference_model_scoring.py` |
| Data | `explore_exploit_analysis/results/summary_per_seed.csv` (column `model_inc_dist_late`), `summary_metrics.csv`, raw `queries_Michalewicz2D.csv` and `trajectories.csv` |
| Figures | `explore_exploit_analysis/figures/fig_*.png` |
| Protocol and metric definitions | `explore_exploit_analysis/README.md` |

The paper table reports the sample standard deviation across seeds, not the SEM.

```bash
python explore_exploit_analysis/run_explore_exploit.py --seeds 20 --iterations 200
python explore_exploit_analysis/analyze_explore_exploit.py
python explore_exploit_analysis/reference_model_scoring.py
```
