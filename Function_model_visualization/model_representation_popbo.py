"""POP-BO learned-utility surfaces for fig:surface_plots (popbo_cmp environment).

POP-BO's solver only ingests its own chain of duels (x_t vs x_{t-1}), so it cannot
be handed the 256 random pairs the other models see. Instead, this fits the estimator
POP-BO maintains internally (POPBO.update_MLL) on exactly those pairs: the
Bradley-Terry maximum-likelihood utility values y at the compared points, under
POP-BO's RKHS-norm constraint y^T K^{-1} y <= B^2 and box [-3, 3], with POP-BO's
default kernel/hyperparameters (baselines_comparison/run_popbo.build_popbo_config).
The surface is the minimum-norm interpolant k(x, X) K^{-1} y, as in
POPBO.get_maxLL_min_norm_inter. The only change is that the likelihood sums over
arbitrary (winner, loser) pairs instead of consecutive chain elements.

Run Model_comparison_visualization.py once first (bdt_env): it writes the exact pairs
to surface_pairs.npz. Then run this script, then Model_comparison_visualization.py again:

    ~/miniconda3/envs/popbo_cmp/bin/python Function_model_visualization/model_representation_popbo.py
"""
import hashlib
import os
import sys

import casadi
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines_comparison"))
from run_popbo import build_popbo_config  # noqa: E402
from optimization_test_functions import levy_nD, michalewicz_utility, rosen, braninmodif, schwefel, \
    holder, dejong5, hart3_slice  # noqa: E402

PAIRS_PATH = os.path.join(HERE, "surface_pairs.npz")
POPBO_SURFACES_PATH = os.path.join(HERE, "z_POPBO_surfaces.npz")
Y_LB, Y_UB = -3, 3                # POPBO(y_lb=-3, y_ub=3), as in run_popbo.py
NUMERICAL_EPSILON = 1e-6          # POPBO.numerical_epsilon

# Same names/domains as Model_comparison_visualization.py.
problem_setups = [
    {"name": "Hartmann", "dim": 2, "bounds": [*[(0, 1)] * 2], "utility_func": hart3_slice},
    {"name": "Rosenbrock", "dim": 2, "bounds": [*[(-5, 10)] * 2], "utility_func": rosen},
    {"name": "Branin", "dim": 2, "bounds": [(-5, 10), (0, 15)], "utility_func": braninmodif},
    {"name": "schwefel", "dim": 2, "bounds": [*[(-500, 500)] * 2], "utility_func": schwefel},
    {"name": "Levy_2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": levy_nD},
    {"name": "Michalewicz", "dim": 2, "bounds": [*[(0, np.pi)] * 2], "utility_func": michalewicz_utility},
    {"name": "Holder", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": holder},
    {"name": "DeJong", "dim": 2, "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "utility_func": dejong5},
]


def make_grid_2d(bounds, grid_size=60):
    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    x = np.linspace(x_min, x_max, grid_size)
    y = np.linspace(y_min, y_max, grid_size)
    x_mesh, y_mesh = np.meshgrid(x, y)
    grid_points = np.column_stack([x_mesh.ravel(), y_mesh.ravel()])
    return x_mesh, y_mesh, grid_points


def fit_popbo_mle(pair_samples, kernel, norm_bound):
    """pair_samples[i, 0] is preferred to pair_samples[i, 1]."""
    n_pairs, _, dim = pair_samples.shape
    X = pair_samples.reshape(-1, dim)           # rows 2i (winner) and 2i+1 (loser)
    K = kernel.K(X) + np.eye(len(X)) * NUMERICAL_EPSILON
    K_inv = np.linalg.inv(K)

    opti = casadi.Opti()
    var_y = opti.variable(len(X))
    diff = var_y[0::2] - var_y[1::2]            # y_winner - y_loser
    LL = -casadi.sum1(casadi.log(1 + casadi.exp(-diff)))   # sum log sigmoid
    opti.minimize(-LL)
    opti.subject_to(opti.bounded(Y_LB, var_y, Y_UB))
    norm_square = var_y.T @ K_inv @ var_y
    opti.subject_to(norm_square <= norm_bound ** 2)
    opti.solver('ipopt', dict(print_time=False), dict(print_level=0, max_iter=1000))
    sol = opti.solve()
    y = np.asarray(sol.value(var_y)).ravel()
    print(f"  LL {sol.value(LL):.2f}, norm {np.sqrt(sol.value(norm_square)):.3f} (bound {norm_bound}), "
          f"pairwise accuracy {np.mean(y[0::2] > y[1::2]):.3f}")
    return X, K, y


def pairs_digest(pairs):
    """Identifies the exact pair set; Model_comparison_visualization.py checks it."""
    h = hashlib.sha256()
    for name in sorted(pairs):
        h.update(name.encode())
        h.update(np.ascontiguousarray(pairs[name], dtype=np.float64).tobytes())
    return h.hexdigest()


def main():
    if not os.path.exists(PAIRS_PATH):
        raise SystemExit(f"{PAIRS_PATH} not found: run Model_comparison_visualization.py (bdt_env) first.")
    pairs = np.load(PAIRS_PATH)
    z_popbo = {}
    for problem in problem_setups:
        print(problem["name"])
        pair_samples = pairs[problem["name"]]
        config = build_popbo_config(problem)    # POP-BO default kernel, lengthscale, norm bound
        X, K, y = fit_popbo_mle(pair_samples, config["kernel"], config["norm_bound"])

        x_mesh, _, grid_points = make_grid_2d(problem["bounds"], grid_size=100)
        mean = config["kernel"].K(grid_points, X) @ np.linalg.solve(K, y)
        z_popbo[problem["name"]] = mean.reshape(x_mesh.shape)

    z_popbo["pairs_sha256"] = np.array(pairs_digest({k: pairs[k] for k in pairs.files}))
    np.savez_compressed(POPBO_SURFACES_PATH, **z_popbo)
    print(f"Saved POP-BO surfaces to: {POPBO_SURFACES_PATH}")


if __name__ == "__main__":
    main()
