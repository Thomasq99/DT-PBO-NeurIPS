"""Shared experimental protocol for comparing external baselines (POP-BO, MaxMinLCB)
against DT-PBO under the exact setup of run_numerical_experiments_DT_and_GP_multiprocessing.py.

Deliberately depends only on numpy/scipy/pandas so it can be imported from the
baseline-specific conda envs (popbo_cmp, maxminlcb_cmp) that do not have torch.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import qmc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from optimization_test_functions import (
    dejong5, holder, levy_nD, michalewicz_utility, rosen,
    hart6_not_scaled, braninmodif, schwefel,
)

NUM_ITERATIONS = 200
N_INITIAL = 20
N_REPETITIONS = 20

# Identical to the problem list in run_numerical_experiments_DT_and_GP_multiprocessing.py
SYNTHETIC_BENCHMARKS = [
    {"name": "Levy2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": levy_nD},
    {"name": "Rosenbrock5D", "dim": 5, "bounds": [*[(-5, 10)] * 5], "utility_func": rosen},
    {"name": "Michalewicz5D", "dim": 5, "bounds": [*[(0, np.pi)] * 5], "utility_func": michalewicz_utility},
    {"name": "hart6D", "dim": 6, "bounds": [*[(0, 1)] * 6], "utility_func": hart6_not_scaled},
    {"name": "Schwefel5D", "dim": 5, "bounds": [*[(-500, 500)] * 5], "utility_func": schwefel},
    {"name": "Branin2D", "dim": 2, "bounds": [(-5, 10), (0, 15)], "utility_func": braninmodif},
    {"name": "Holder2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": holder},
    {"name": "DeJong2D", "dim": 2, "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "utility_func": dejong5},
]


# Identical to the varying_dimensions list of the same driver (fig:dimension_plot):
# every family on the same per-coordinate box, dimensions 2..15. The 2D/5D members
# that are also in SYNTHETIC_BENCHMARKS resolve to those entries.
VARYING_DIMENSION_FAMILIES = {
    "Levy": ((-10, 10), levy_nD),
    "Schwefel": ((-500, 500), schwefel),
    "Rosenbrock": ((-5, 10), rosen),
    "Michalewicz": ((0, np.pi), michalewicz_utility),
}
VARYING_DIMENSIONS = range(2, 16)


def varying_dimension_names(families=tuple(VARYING_DIMENSION_FAMILIES), dims=VARYING_DIMENSIONS):
    return [f"{family}{dim}D" for family in families for dim in dims]


def get_problem(name):
    for p in SYNTHETIC_BENCHMARKS:
        if p["name"] == name:
            return p
    m = re.fullmatch(r"([A-Za-z]+?)(\d+)D", name)
    if m and m.group(1) in VARYING_DIMENSION_FAMILIES:
        dim = int(m.group(2))
        box, utility_func = VARYING_DIMENSION_FAMILIES[m.group(1)]
        return {"name": name, "dim": dim, "bounds": [box] * dim, "utility_func": utility_func}
    raise KeyError(f"Unknown problem {name!r}. Options: {[p['name'] for p in SYNTHETIC_BENCHMARKS]} "
                   f"or <family><dim>D with family in {list(VARYING_DIMENSION_FAMILIES)}")


def eval_utility(utility_func, point):
    """Evaluate the (maximization) utility of a single point as a float."""
    return float(np.asarray(utility_func(np.atleast_2d(np.asarray(point, dtype=float)))).ravel()[0])


def eval_utility_batch(utility_func, points):
    return np.array([eval_utility(utility_func, p) for p in np.atleast_2d(points)])


def generate_initial_pairs(bounds, n_initial, seed):
    """Identical to OptimizationLoopWrapper._generate_initial_comparisons /
    PreferenceBOOptimizer._generate_initial_comparisons: LHS with 2*n_initial points,
    shuffled with the global np.random state (callers seed np.random with the rep seed),
    paired consecutively."""
    n_dims = len(bounds)
    sampler = qmc.LatinHypercube(d=n_dims, seed=seed)
    samples = sampler.random(n=2 * n_initial)
    lower_bounds, upper_bounds = zip(*bounds)
    scaled_samples = qmc.scale(samples, lower_bounds, upper_bounds)
    np.random.shuffle(scaled_samples)
    return scaled_samples.reshape(n_initial, 2, n_dims)


def comparison_outcome(utility_func, point_a, point_b, noise_level):
    """Identical noise model to OptimizationLoopWrapper._get_comparison_outcome:
    independent N(0, noise_level) on each side, deterministic winner.
    Returns 1 if point_a wins, else 0. Uses the global np.random state."""
    u_a = eval_utility(utility_func, point_a) + np.random.normal(0, noise_level)
    u_b = eval_utility(utility_func, point_b) + np.random.normal(0, noise_level)
    return 1 if u_a > u_b else 0


def estimate_median_gap(utility_func, dim, bounds, n_samples=10000, seed=42):
    """Verbatim copy of utils.estimate_median_gap (kept here to avoid the torch import)."""
    rng = np.random.default_rng(seed)
    lows = np.array([b[0] for b in bounds])
    highs = np.array([b[1] for b in bounds])
    X_a = rng.uniform(lows, highs, size=(n_samples, dim))
    X_b = rng.uniform(lows, highs, size=(n_samples, dim))
    f_a = utility_func(X_a)
    f_b = utility_func(X_b)
    gaps = np.abs(f_a - f_b)
    return np.median(gaps)


def noise_from_ratio(problem, noise_ratio):
    """Same mapping as the main experiment driver: noise = round(ratio * median_gap / sqrt(2), 2)."""
    if noise_ratio == 0.0:
        return 0.0
    m = estimate_median_gap(problem["utility_func"], dim=problem["dim"], bounds=problem["bounds"])
    return round(noise_ratio * m / np.sqrt(2), 2)


def sobol_points(bounds, n, seed):
    """Scrambled Sobol sample of the box, in raw domain coordinates."""
    d = len(bounds)
    sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
    samples = sampler.random(n)
    lower_bounds, upper_bounds = zip(*bounds)
    return qmc.scale(samples, lower_bounds, upper_bounds)


def best_so_far(utility_func, points):
    """The stored trajectory value convention of the DT/GP harness: min of the negated
    utility over the given points (lower = better)."""
    return float(np.min(-eval_utility_batch(utility_func, points)))


def save_regret_csv(trajectories, num_iterations, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame(trajectories, columns=np.arange(num_iterations)).to_csv(csv_path, index=False)


def save_time_csv(time_histories, num_iterations, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame(time_histories, columns=np.arange(num_iterations + 1)).to_csv(csv_path, index=False)
