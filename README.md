# DT-PBO: an Interpretable Tree-based Surrogate Model for Preferential Bayesian Optimization

## Table of Contents
1. [Project Overview](#project-overview)
2. [Installation](#installation)
3. [Code Structure](#code-structure)
4. [Reproducing Experimental Results](#reproducing-experimental-results)
5. [Generating All Plots](#generating-all-plots)
6. [Model Visualization](#model-visualization)
7. [Use Cases](#use-cases)
   - [Sushi Preference Application](#1-sushi-preference-application)
   - [BELA Discrete-Choice Experiment](#2-bela-discrete-choice-experiment)
   - [Presidential Candidate Preferences](#3-presidential-candidate-preferences)
   - [Patient Message Routing (PMR)](#4-patient-message-routing-pmr)
8. [Ablations, Baselines, and Interpretability](#ablations-baselines-and-interpretability)
   - [Cross-method baseline comparison](#cross-method-baseline-comparison)
   - [Interpretability / distillation study](#interpretability--distillation-study)
9. [Minimal Example](#minimal-example)

---

## Project Overview

We propose **DT-PBO** (Decision Tree – Preferential Bayesian Optimization), an interpretable alternative to GP-based PBO. DT-PBO uses a semi-Bayesian decision tree trained on pairwise comparison data as its surrogate model. The tree partitions the input space into hyperrectangular leaves and assigns each leaf a MAP-estimated utility value via Laplace approximation. An acquisition function (EUBO) then selects the most informative pair of points to compare next, making DT-PBO's learned utility model fully human-readable at every iteration.

We compare DT-PBO against a Gaussian Process (GP) surrogate and a Skewed GP (SkewGP) surrogate across eight synthetic benchmark functions, with ablations over noise level, kernel type, tree depth, and problem dimensionality. Beyond the synthetic study, the model is applied to four real-world preference-learning use cases.

---

## Installation

There are **two separate requirement files** due to package dependency conflicts between the main codebase and the SkewGP package.

### Main environment — DT-PBO, GP, and all use cases

```bash
pip install -r requirements.txt
```

Installs: `botorch`, `torch`, `gpytorch`, `scipy`, `numpy`, `pandas`, `matplotlib`.


### SkewGP environment

The SkewGP model depends on `GPy==1.10.0`, which conflicts with `botorch`'s version requirements. It **must** be installed in a separate Python environment:

```bash
pip install -r requirements_skewGP.txt
```

Installs: `GPy`, `paramz`, `tqdm`, and compatible versions of `numpy`, `scipy`, and `matplotlib`. The SkewGP source code is expected in a local `src/` directory (install via `pip install git+https://github.com/CyberAgentAILab/preferentialBO.git` or copy the package in manually).

> **Important:** Run all SkewGP scripts (`numerical_experiments_skewGP*.py` and `Function_model_visualization/model_representation_skewGP.py`) only in the SkewGP environment. Run all other scripts in the main environment.

---

## Code Structure

```
DT-PBO/
├── PC_BDT.py                          # Core: Bayesian Pairwise Decision Tree (DT-PBO surrogate)
├── bayesian_optimization_loop.py      # Active learning loop wrapping DT-PBO
├── bayesian_optimization_gp.py        # PBO loop using GP surrogate (BoTorch-based)
├── optimization_test_functions.py     # Eight synthetic benchmark functions
├── utils.py                           # Shared utilities (wrappers, median gap estimation)
│
├── run_numerical_experiments_DT_and_GP_not_multiprocessing.py   # Sequential DT+GP experiments
├── run_numerical_experiments_DT_and_GP_multiprocessing.py       # Parallel DT+GP experiments
├── numerical_experiments_skewGP.py                              # Sequential SkewGP experiments
├── numerical_experiments_skewGP_multiprocessing.py              # Parallel SkewGP experiments
├── run_q_ablation_numerical.py                                  # Best-of-q (q>2) ablation on the benchmarks
│
├── experimental_results/              # Pre-computed CSVs + all plotting scripts
│   ├── DT_results/regret/ + time/                # legacy DT-PBO run (convergence figures)
│   ├── GP_results/regret/ + time/                # legacy GP-qEUBO run (convergence figures)
│   ├── DT_results_head/regret/ + time/           # DT-PBO re-run at the current code
│   ├── GP_results_head/regret/ + time/           # GP-qEUBO re-run at the current code
│   ├── acquisition_ablation_study/               # EUBO / MPES / pairwise EI / pairwise TS / random
│   ├── likelihood_ablation_study/                # Bradley-Terry (logistic) vs Thurstone (probit)
│   ├── q_ablation_Michalewicz5D_*                # best-of-q results, summary, and LaTeX table
│   ├── MaxMinLCB_results/regret/ + time/
│   ├── POPBO_results/regret/ + time/
│   ├── skewGP_results/regret/ + time/
│   ├── plot_convergence.py
│   ├── kernel_plot.py
│   ├── noise_plot.py
│   ├── ratio_plot.py
│   ├── dimension_plot.py
│   ├── depth_plot.py
│   └── plot_time.py
│
├── Function_model_visualization/      # 3D surface comparisons of learned models
│   ├── Model_comparison_visualization.py   # Main 3D comparison plot (DT vs GP vs truth)
│   ├── model_representation_skewGP.py      # SkewGP surface generation (SkewGP env required)
│   ├── ruggedness.py                       # Ruggedness metric for benchmark functions
│   ├── z_skewGP_surfaces.npz               # Pre-computed SkewGP surfaces (saves re-running)
│   └── model_comparison_surfaces.png       # Output figure
│
├── use_cases/
│   ├── sushi_application/             # Sushi dataset preference learning
│   ├── BELA/                          # Discrete-choice experiment (breast cancer screening)
│   ├── presidential/                  # Presidential candidate preference ranking
│   └── PMR/                           # Patient Message Routing (LLM-assisted triage)
│
├── baselines_comparison/              # POP-BO and MaxMinLCB under the DT-PBO protocol
├── interp/                            # Interpretability / post-hoc distillation study
├── results/interpretability/          # Its metric CSVs + regenerable comparison datasets
├── tables/                            # LaTeX tables emitted by `python -m interp.run_all`
│
├── plots/                             # Output folder for use-case figures
├── tests/                             # Unit tests
├── TABLES.md                          # Which file produces which table in the paper
├── requirements.txt                   # Main environment dependencies
├── requirements_skewGP.txt            # SkewGP-specific environment dependencies
└── bdt_env.yml                        # Conda environment spec
```

---

## Reproducing Experimental Results

> **Note:** Pre-computed results are already in `experimental_results/`. You only need to re-run if you change parameters or want to verify reproducibility. All seeds are fixed for full reproducibility.

### DT-PBO and GP experiments (main environment)

```bash
# Sequential (safer, easier to debug)
python run_numerical_experiments_DT_and_GP_not_multiprocessing.py

# Parallel (faster on multi-core machines)
python run_numerical_experiments_DT_and_GP_multiprocessing.py
```

Results are saved to `experimental_results/DT_results/` and `experimental_results/GP_results/`, each with `regret/` and `time/` subfolders. Each script covers:

- **Eight synthetic benchmarks** (Levy 2D, Rosenbrock 5D, Michalewicz 5D, Hartmann 6D, Schwefel 5D, Branin 2D, Holder 2D, De Jong N.5 2D)
- **Noise ablation**: `r ∈ {0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}` times the median function gap
- **Kernel ablation** (GP only): RBF, Matérn-1/2, Matérn-3/2, Matérn-5/2
- **Dimension scaling** (2–15D): Levy, Schwefel, Rosenbrock, Michalewicz
- **Noise/prior ratio ablation** (DT-PBO only): 13 log-spaced ratios in `[0.1, 10]`
- **Max tree depth ablation** (DT-PBO only): `d \in [1, ..., 10]`

### SkewGP experiments (SkewGP environment)

```bash
python numerical_experiments_skewGP.py
# or in parallel:
python numerical_experiments_skewGP_multiprocessing.py
```

Results are saved to `experimental_results/skewGP_results/regret/` and `.../time/`.

---

## Generating All Plots

All plotting scripts live in `experimental_results/` and resolve paths automatically.

| Script | Output PDF | Description |
|---|---|---|
| `plot_convergence.py` | `convergence_plot.pdf` | 2×4 grid: regret vs. iteration for all benchmarks, DT vs. GP vs. SkewGP |
| `kernel_plot.py` | `kernel_plot_GP_vs_DT.pdf`, `kernel_plot_SkewGP_vs_DT.pdf` | Convergence grouped by kernel variant |
| `noise_plot.py` | `noise_final_regret_plot.pdf` | 2×4 grid: final regret vs. noise ratio for all models |
| `ratio_plot.py` | `ratio_plot_per_benchmark.pdf` | 2×4 grid: DT final regret vs. noise/prior ratio (ablation) |
| `dimension_plot.py` | `dimension_plot.pdf` | Final regret vs. problem dimension for 4 scalable functions |
| `depth_plot.py` | `depth_plot.pdf` | Final regret vs. max tree depth for all benchmarks |
| `plot_time.py` | `time_plot_appendix.pdf` | Average wall-clock time per model and benchmark |

```bash
cd experimental_results
python plot_convergence.py
python kernel_plot.py
python noise_plot.py
python ratio_plot.py
python dimension_plot.py
python depth_plot.py
python plot_time.py
```

---

## Model Visualization

**Location:** `Function_model_visualization/`

This folder contains scripts to visually compare how each surrogate model (PC-BDT, GP, SkewGP) represents the latent utility landscape, given the same set of pairwise comparisons.

### `Model_comparison_visualization.py` (main environment)

Generates a publication-quality grid of 3D surface plots — one row per benchmark function. Each row shows three panels side by side:

1. **Ground truth**: the actual 2D utility surface defined by the benchmark function
2. **DT-PBO representation**: the piecewise-constant surface learned by DT-PBO
3. **GP representation**: the smooth surface learned by PairwiseGP
4. **SkewGP representation** (cached, see below)
5. **POP-BO representation** (cached, see below; the column is omitted until it exists)

The colour scale is independent per panel (not shared per row), so each model's representation is shown on its own range. Run from the project root:

```bash
python Function_model_visualization/Model_comparison_visualization.py
```

Output: `Function_model_visualization/model_comparison_surfaces.png`

### `model_representation_skewGP.py` (SkewGP environment)

Generates the SkewGP learned surfaces for the same benchmark problems using the same pairwise comparison samples. Because running SkewGP is expensive, the results are cached to `z_skewGP_surfaces.npz` so that `Model_comparison_visualization.py` can load them without re-running SkewGP. Run this script first (in the SkewGP environment) if you want fresh SkewGP surfaces:

```bash
python Function_model_visualization/model_representation_skewGP.py
```

### `model_representation_popbo.py` (popbo_cmp environment)

Fits POP-BO's internal estimator (Bradley-Terry maximum likelihood under its RKHS-norm bound,
default kernel and hyperparameters) on the exact pairs `Model_comparison_visualization.py`
writes to `surface_pairs.npz`, and caches the min-norm-interpolant surfaces to
`z_POPBO_surfaces.npz` together with a hash of those pairs. The DT/GP fits draw from
`np.random`, so the plotting script only shows the POP-BO column when the hashes match:

```bash
python Function_model_visualization/Model_comparison_visualization.py      # writes surface_pairs.npz
~/miniconda3/envs/popbo_cmp/bin/python Function_model_visualization/model_representation_popbo.py
python Function_model_visualization/Model_comparison_visualization.py      # figure with POP-BO column
```

### `ruggedness.py` (main environment)

Computes a **ruggedness metric** for each benchmark function by measuring the average variation of the function value along random unit-direction walks through the input space (normalized). This is used to characterise how difficult each benchmark is for a pairwise surrogate and appears as a secondary analysis in the paper.

```bash
python Function_model_visualization/ruggedness.py
```

---

## Use Cases

The `use_cases/` folder contains four real-world applications of PC-BDT. All use cases require the **main environment** unless noted otherwise.

---

### 1. Sushi Preference Application

**Location:** `use_cases/sushi_application/`

**Data:** The Sushi dataset must be downloaded separately. Please refer to:

> Toshihiro Kamishima. *Nantonac collaborative filtering: Recommendation based on order responses.* In *Proceedings of the Ninth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, KDD '03, pages 583–588, New York, NY, USA, 2003. Association for Computing Machinery.

Download the dataset from [http://www.kamishima.net/sushi/](http://www.kamishima.net/sushi/) and place the following files into `use_cases/sushi_application/`:

```
sushi3.idata
sushi3.udata
sushi3a.5000.10.order
sushi3b.5000.10.order
```

The dataset contains 5000 users each ranking 10 sushi items described by 7 features (style, group, oiliness, price, commonness, etc.).

**Two experiments:**

- **Without user features** (`sushi_pref_no_user.py`): Fits a single DT-PBO model (and a GP baseline) on aggregate pairwise comparisons derived from population-level sushi rankings. Evaluates using rank-order regret, best-item regret, and Kendall's τ. Outputs convergence plots and tree visualisations to `plots/`.

- **With user features** (`sushi_pref_user.py`): Fits a hierarchical model that first segments users by demographic features (a `UserTree`), then fits a per-segment DT-PBO on that user group's pairwise preferences, capturing heterogeneous preferences.

```bash
python use_cases/sushi_application/sushi_pref_no_user.py
python use_cases/sushi_application/sushi_pref_user.py
```

Results are saved to `use_cases/sushi_application/results/` and tree plots to `plots/`.

**Ablation — strength of the structural term** (`sushi_lambda_ablation.py`): the within-leaf ("top-leaf pair") prioritization is the `λ → ∞` limit of the tree-aware acquisition function

```
α_DT(A, B) = qEUBO(A, B) + λ · I_struct(A, B),
```

where `I_struct` (`AcquisitionFunctionWrapper.structural_gain`) is the expected change in the within-leaf consistency score and is zero for between-leaf pairs. The script sweeps `λ ∈ {0, 0.1, 1, 10, ∞}` on the active-learning protocol above with paired runs (each arm sees the same user, shuffle, and initial design), reports ρ-regret and top-1 rank error with paired Wilcoxon tests against the limit, and runs the published heuristic as a reference arm to verify the equivalence decision by decision.

```bash
python -m use_cases.sushi_application.sushi_lambda_ablation --n-runs 20
python tests/test_lambda_ablation.py   # unit tests for I_struct and both λ limits
```

Writes `sushi_lambda_ablation_{summary,runs}.csv` and `sushi_lambda_ablation_table.tex` to `use_cases/sushi_application/results/`, and `sushi_lambda_ablation_{curves,sensitivity}.pdf` to `plots/`.

**Ablation — best-of-q queries** (`sushi_q_ablation.py`): generalizes the pairwise query to a best-of-`q` query, in which the user names their favourite among `q` items. The preference model is unchanged (a best-of-`q` answer is exactly `q - 1` pairwise statements); only the acquisition generalizes, and for `q > 2` `E[max_i f_i]` is estimated by Monte Carlo from the joint leaf posterior with common random numbers. Both a DT-qEUBO and a GP-qEUBO arm are swept over `q ∈ {2, 3, 4}` on the paired protocol above.

```bash
python -m use_cases.sushi_application.sushi_q_ablation --n-runs 100 --n-jobs 16
python tests/test_q_ablation.py        # MC vs closed form, q=2 equivalence, bookkeeping
```

Writes `sushi_q_ablation_{summary,runs}.csv` and `sushi_q_ablation_table.tex` to `use_cases/sushi_application/results/`, and `sushi_q_ablation_curves_{queries,comparisons}.pdf` to `plots/`. The matching benchmark-side experiment is `run_q_ablation_numerical.py`.

**Baseline — static score-scale ranking** (`static_score_baseline.py`): a static adaptation of Liu & Shih (2016). Fitted to a single subject without covariates their score-scale tree cannot split, so its leaf model is exactly the 2-1-0 score ranking of the observed comparisons, sampled uniformly at random. The script reuses the metrics and initial-design helpers of `sushi_pref_no_user.py` and runs in true-rank position space, so it needs no raw sushi files.

```bash
python use_cases/sushi_application/static_score_baseline.py
```

Writes `sushi_no_user_static_score_{rho,top1}.csv` to `use_cases/sushi_application/results/` and `sushi_no_user_combined_with_static.pdf` to `plots/`, and prints ρ-regret / top-1 error at fixed comparison budgets against the DT and GP arms stored in `plots/sushi_no_user_combined.npz`.

---

### 2. BELA Discrete-Choice Experiment

**Location:** `use_cases/BELA/`

**Data:** `BELA_dataset.xlsx` — a stated-preference discrete-choice experiment (DCE) for breast cancer screening. Each trial shows a respondent two screening alternatives (A and B) described by 10 model features (telephone invitation, travel time, cost, sensitivity etc.), plus an explicit opt-out. Respondents choose A, B, or neither.

**Key ideas:**
- Binary/boolean attributes remain binary; ordered attributes (travel time, wait time, cost, sensitivity) are kept continuous so the tree can learn meaningful numeric thresholds.
- **Opt-outs are skipped** for DT-PBO and GP fitting because they do not identify a strict preference between A and B.
- PC-BDT no longer has virtual-baseline/NaN-sentinel support. Comparisons passed to `BayesianPairwiseTree.fit()` must be strict physical item pairs without NaN rows.

**Key functions in `bela.py`:**

| Function | Description |
|---|---|
| `load_bela_trials()` | Parse the BELA Excel file into structured trial records (with pickle caching) |
| `trials_to_comparison_history()` | Convert strict A/B choices into `(winner, loser)` comparison rows; opt-outs are skipped |
| `fit_bela_tree()` | One-shot fit of a DT-PBO model on one respondent's strict A/B trials |
| `bela_tree_per_user()` | Fit one DT-PBO model per respondent and report train/test pairwise accuracy |
| `bela_gp_per_user()` | Fit one PairwiseGP per respondent and report train/test pairwise accuracy |
| `plot_bela_user_tree()` | Fit and plot one respondent's BELA preference tree |

```bash
python -c "from use_cases.BELA.bela import bela_tree_per_user; bela_tree_per_user(num_users=50)"
```

The trial cache (`BELA_dataset.xlsx.trials.pkl`) is created automatically on first run. Use `plot_bela_user_tree(...)` from Python to save individual respondent tree plots to `plots/`.

---

### 3. Presidential Candidate Preferences

**Location:** `use_cases/presidential/`

**Data:** `data-SSI.csv` - a survey of stated preferences over presidential candidate profiles. Each profile is described by 20 attributes, including gender, profession, largest campaign contributor, prior elected office, favourite music, favourite sport, state of residence, income, age, party affiliation, and policy positions.

**What it does:**
- Encodes mixed presidential profile features into numeric vectors while preserving categorical split handling for the tree.
- Converts each two-profile choice task into a winner/loser pairwise comparison.
- Fits one DT-PBO tree per respondent and reports train/test pairwise accuracy.
- Fits one PairwiseGP baseline per respondent when `torch`, `botorch`, and `gpytorch` are installed.
- Plots a single respondent's learned tree with readable feature names, category labels, and formatted income labels.

**Key functions in `presidential.py`:**

| Function | Description |
|---|---|
| `load_presidential_trials()` | Load `data-SSI.csv`, normalize attributes, encode candidate profiles, and return pairwise trial records |
| `presidential_tree_per_user()` | Fit one DT-PBO model per respondent; report train/test pairwise accuracy |
| `presidential_gp_per_user()` | Fit one PairwiseGP baseline per respondent; report train/test pairwise accuracy |
| `plot_presidential_user_tree()` | Fit and plot a single respondent's DT-PBO tree with decoded categorical labels |

```bash
python use_cases/presidential/presidential.py
```

Tree plots for individual users are saved to `plots/` (e.g. `presidential_user0_tree.pdf`).

---

### 4. Patient Message Routing (PMR)

**Location:** `use_cases/PMR/`

**Context:** Clinical triage — given pairwise comparisons of patient portal messages (which patient is more medically urgent?), PC-BDT learns an interpretable triage ranking tree from human or LLM-labelled pairwise data.

**Data:** The [PMP-Synth-AllPairs-Annotated](https://huggingface.co/datasets/PortalPal-AI/PMP-Synth-AllPairs-Annotated) dataset on HuggingFace (auto-fetched), or local Parquet files in the `PMR/` folder.

**Key ideas:**
- Patient messages and EHR records are described by structured features (e.g. `red_flag_present`, `time_since_onset`, `vulnerability`, `acute_vs_chronic`, `category`) extracted by an LLM using vLLM-compatible models.
- A **feature registry** (`feature_registry.json`) defines the typed schema. Supported types: `numeric`, `boolean`, `ordinal`, `categorical`, `multi_hot`.
- Extraction results are cached per-patient so re-running is fast.
- An **LLM-in-the-loop improvement cycle** is supported: the tree's highest-error leaves surface problematic pairs → a reasoning LLM explains the ground-truth label → a proposal LLM suggests a new discriminating feature → the feature is extracted and the tree is re-fitted.

**Key functions in `pmr.py`:**

| Function | Description |
|---|---|
| `load_pmr_dataset()` | Load a Parquet file of pairwise message comparisons |
| `extract_features_for_patients()` | LLM-based batch feature extraction with JSON caching |
| `encode_features()` | Convert extracted features to a numeric matrix for the tree |
| `fit_pairwise_tree_result()` | Fit a DT-PBO model and compute train/val/test accuracy |
| `propose_new_feature()` | LLM-driven feature proposal targeting the highest-error leaf |
| `vllm_triage_winners_for_pairs()` | Use an LLM to label additional comparison pairs |
| `save_registry() / load_registry()` | Persist and reload the feature schema |

```bash
# Auto-fetch from HuggingFace
python use_cases/PMR/pmr.py --data-source hf

# Or use local Parquet files in PMR/
python use_cases/PMR/pmr.py
```

> **Note:** Live LLM feature extraction requires `vllm`. Pre-cached features (`pmr_cache/`) are used automatically when available. Without vLLM and without a cache a `ModuleNotFoundError` is raised with an informative message.

---

## Ablations, Baselines, and Interpretability

`TABLES.md` maps every table in the paper to the script and result files that produce it.

### Best-of-q on the synthetic benchmarks

`run_q_ablation_numerical.py` is the benchmark-side counterpart of the sushi best-of-q
ablation: the same generalization of the leaf-level acquisition
(`OptimizationLoopWrapper.calculate_EUBO_scores_mc`), swept over `q in {2, 3, 4}` with
paired seeds, and read both per query and per implied pairwise comparison (cost matched).

```bash
python run_q_ablation_numerical.py --problem Michalewicz5D --n-jobs 8
python run_q_ablation_numerical.py --problem Michalewicz5D --verify-q2   # q=2 == the pairwise run
```

Writes `experimental_results/q_ablation_{problem}_{runs,summary}.csv`,
`q_ablation_{problem}_table.tex`, and `q_ablation_{problem}.pdf`. At `q = 2` it reproduces
`experimental_results/DT_results_head/regret/results_DT_EUBO_{problem}_ratio=0.25_noise=0.0.csv`
exactly, which is what `--verify-q2` checks.

### Cross-method baseline comparison

`baselines_comparison/` runs POP-BO and MaxMinLCB under the DT-PBO protocol and builds the
cross-method regret table. The two baselines need their own conda environments (their
dependency stacks are mutually incompatible and incompatible with `bdt_env`); see
`baselines_comparison/README.md` for the full protocol and the fairness caveats.

```bash
~/miniconda3/envs/popbo_cmp/bin/python     baselines_comparison/run_popbo.py --jobs 8
~/miniconda3/envs/maxminlcb_cmp/bin/python baselines_comparison/run_maxminlcb.py --jobs 4
~/miniconda3/envs/maxminlcb_cmp/bin/python baselines_comparison/run_maxminlcb.py --num-arms 400 --jobs 6

python baselines_comparison/make_results_table.py --format both   # -> RESULTS.md
```

`make_results_table.py` reads DT-PBO and GP-qEUBO from `DT_results_head/` and
`GP_results_head/` — the re-run of both methods at the current code, which is what the
paper's cross-method table reports. Pass `--legacy-dt-gp` to read the older
`DT_results/`, `GP_results/` directories that the convergence figures were made from.

`replicate_popbo_table2.py` / `replicate_maxminlcb_table1.py` check the two baseline
implementations against their own published numbers (`POPBO_REPLICATION.md`,
`MAXMINLCB_VALIDATION.md`); `discretization_floor.py` shows how much of MaxMinLCB's
regret is its finite arm set rather than its acquisition rule.

### Interpretability / distillation study

`interp/` answers "how much post-hoc machinery does an equally faithful explanation of
GP-qEUBO cost?" by distilling each fitted GP posterior mean into CART trees of growing
size and locating the leaf budget at which the distilled tree reaches 0.90 / 0.95 held-out
pairwise agreement (`L90` / `L95`), which is then compared against DT-PBO's own leaf count.
`interp/METHODS.md` maps every metric to the published procedure it comes from.

The metrics operate on saved final comparison datasets, not on the regret CSVs (those
store trajectories only). The datasets are versioned and resumable under
`results/interpretability/datasets/`; regenerate them with `--regenerate`.

```bash
export MKL_THREADING_LAYER=SEQUENTIAL MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m interp.run_all --phase prepare    --regenerate --jobs 8   # rebuild datasets/
python -m interp.run_all --phase complexity --jobs 8                # DT-PBO model complexity
python -m interp.run_all --phase distill    --jobs 8                # L90 / L95 / control / sigma
python -m interp.run_all --phase latex                              # tables/*.tex
```

Metric CSVs land in `results/interpretability/`; `--phase latex` emits
`tables/complexity_table.tex`, `tables/L90_L95_table.tex`, and
`tables/distill_extended_table.tex`.

---

## Minimal Example

The following shows how to run DT-PBO on the 2D Levy function with 20 initial comparisons and 50 optimization iterations:

```python
import numpy as np
import torch
from PC_BDT import BayesianPairwiseTree
from bayesian_optimization_loop import OptimizationLoopWrapper
from optimization_test_functions import levy_nD

# Problem setup
problem = {
    "name": "Levy2D",
    "dim": 2,
    "bounds": [(-10, 10), (-10, 10)],
    "utility_func": levy_nD,
}

NUM_ITERATIONS = 50
N_INITIAL      = 20    # number of initial random comparisons
NOISE_LEVEL    = 0.0   # noiseless comparisons
SEED           = 0

np.random.seed(SEED)
torch.manual_seed(SEED)

# Initialize the tree.
# noise_prior_ratio controls how strongly the prior regularises leaf utilities:
# a ratio of 1/4 means noise variance is 1/4 of the prior variance.
tree = BayesianPairwiseTree(
    bounds=problem["bounds"],
    noise_prior_ratio=1/4,
    max_depth=50,
)

# Wrap with the active-learning optimization loop
optimizer = OptimizationLoopWrapper(
    tree=tree,
    utility_func=problem["utility_func"],
    noise_level=NOISE_LEVEL,
    n_comparisons_initial=N_INITIAL,
    seed=SEED,
)

# Run the optimization — each iteration asks one pairwise comparison
optimizer.run_optimization(
    n_iterations=NUM_ITERATIONS,
    acquisition_params={},
    verbose=False,
)

# Extract the best utility value found after each iteration
trajectory = np.zeros(NUM_ITERATIONS)
full_history = optimizer.comparison_history
for i in range(NUM_ITERATIONS):
    current_slice = full_history[:N_INITIAL + i + 1]
    if not current_slice:
        continue
    points = np.unique(np.array([p for c in current_slice for p in c]), axis=0)
    # utility_func returns negative values; negate to recover the true function value
    trajectory[i] = np.min(-problem["utility_func"](points))

print("Regret per iteration (|best_found - global_optimum|):")
print(trajectory)
print(f"\nFinal regret: {trajectory[-1]:.6f}  (global optimum = 0)")
```

**Expected behaviour:** The Levy 2D function has a global optimum of 0. Regret should decrease as DT-PBO learns the utility landscape from pairwise comparisons, typically reaching low regret within 50–100 iterations.

---

## Fitting the Model Directly on Observed Comparisons

If you already have pairwise comparison data (without a known utility function), you can fit DT-PBO directly:

```python
import numpy as np
from PC_BDT import BayesianPairwiseTree

# comparisons shape: (N_comparisons, 2, N_features)
# comparisons[:, 0, :] = winner features
# comparisons[:, 1, :] = loser features
comparisons = np.array([
    [[0.9, 0.1], [0.2, 0.8]],   # item 1 preferred over item 2
    [[0.7, 0.3], [0.4, 0.6]],   # item 3 preferred over item 4
    # ...
])

bounds = [(0.0, 1.0), (0.0, 1.0)]  # one (min, max) per feature

tree = BayesianPairwiseTree(
    bounds=bounds,
    noise_prior_ratio=1/4,
    max_depth=10,
)
tree.fit(comparisons, verbose=True)

# Predict the utility of a new point
x_new = np.array([0.6, 0.4])
utility, std = tree.predict_utility(x_new)
print(f"Predicted utility: {utility:.3f} ± {std:.3f}")

# Print a feature-importance summary
print(tree.get_feature_split_summary(feature_names=["feature_0", "feature_1"]))
```
