import GPy
import os
from optimization_test_functions import dejong5, holder, levy_nD, michalewicz_utility, rosen, braninmodif, schwefel, \
    hart6_not_scaled, hart3_slice
import numpy as np
from scipy.stats import qmc
from src import PreferentialBO_HallucinationBeliever


def order_pairs_winner_first(pair_samples, utility_func):
    """Reorder each pair so index 0 is winner and index 1 is loser."""
    n_pairs, _, dim = pair_samples.shape
    flat = pair_samples.reshape(-1, dim)
    util_vals = np.asarray(utility_func(flat), dtype=float).reshape(n_pairs, 2)
    left_wins = util_vals[:, 0] >= util_vals[:, 1]

    ordered = pair_samples.copy()
    swap_mask = ~left_wins
    ordered[swap_mask, 0, :] = pair_samples[swap_mask, 1, :]
    ordered[swap_mask, 1, :] = pair_samples[swap_mask, 0, :]
    return ordered


def make_grid_2d(bounds, grid_size=60):
    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    x = np.linspace(x_min, x_max, grid_size)
    y = np.linspace(y_min, y_max, grid_size)
    x_mesh, y_mesh = np.meshgrid(x, y)
    grid_points = np.column_stack([x_mesh.ravel(), y_mesh.ravel()])
    return x_mesh, y_mesh, grid_points


z_skewGP = {}
SKEW_GP_SURFACES_PATH = os.path.join(os.path.dirname(__file__), "z_skewGP_surfaces.npz")

np.random.seed(1)

problem_setups = [
    # for initial comparisons
    {"name": "Hartmann", "dim": 2, "bounds": [*[(0, 1)] * 2], "utility_func": hart3_slice},
    {"name": "Levy_2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": levy_nD, 'optimum': [[1, 1]]},
    {"name": "Rosenbrock", "dim": 2, "bounds": [*[(-5, 10)] * 2], "utility_func": rosen, 'optimum': [[1, 1]]},
    {"name": "Michalewicz", "dim": 2, "bounds": [*[(0, np.pi)] * 2], "utility_func": michalewicz_utility,
     'optimum': [[2.2, 1.57]]},
    {"name": "schwefel", "dim": 2, "bounds": [*[(-500, 500)] * 2], "utility_func": schwefel,
     'optimum': [[420.9687, 420.9687]]},
    {"name": "Branin", "dim": 2, "bounds": [(-5, 10), (0, 15)], "utility_func": braninmodif,
     'optimum': [[-np.pi, 12.275], [np.pi, 2.275], [9.42478, 2.475]]},
    {"name": "Holder", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": holder,
     'optimum': [[8.05502, 9.66459], [8.05502, -9.66459], [-8.05502, 9.66459], [-8.05502, -9.66459]]},
    {"name": "DeJong", "dim": 2, "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "utility_func": dejong5,
     'optimum': [-32, -32]},

]

for problem in problem_setups:
    print(problem)
    n_pairs = 256
    sampler = qmc.Sobol(d=problem['dim'], scramble=True, seed=1)
    samples = sampler.random(n=2 * n_pairs)
    lower_bounds, upper_bounds = zip(*problem['bounds'])
    scaled_samples = qmc.scale(samples, lower_bounds, upper_bounds)
    np.random.shuffle(scaled_samples)
    pair_samples_3d = scaled_samples.reshape(n_pairs, 2, problem['dim'])
    pair_samples_3d = order_pairs_winner_first(pair_samples_3d, problem['utility_func'])
    pair_samples_skew = pair_samples_3d.reshape(n_pairs, 2 * problem['dim'])

    kernel_lengthscale_bounds = np.array([[0.001] * problem["dim"], [10] * problem["dim"]])
    kernel = GPy.kern.RBF(input_dim=problem["dim"], ARD=True)

    optimizer = PreferentialBO_HallucinationBeliever(
        # Left d (=2) columns and right d columns express winners and losers, respectively.
        X=pair_samples_skew,
        x_bounds=np.array(list(zip(*problem['bounds']))),
        kernel=kernel,
        kernel_bounds=kernel_lengthscale_bounds,
        noise_std=0.05,
        GPmodel="Gibbs",
    )
    # marginal likelihood maximization using Laplace approximation
    optimizer.GPmodel.model_selection()

    # Store 3D learned-utility surfaces in 2D domains.
    if problem['dim'] == 2:
        x_mesh, y_mesh, grid_points = make_grid_2d(problem['bounds'], grid_size=100)

        z_true = np.asarray(problem['utility_func'](grid_points), dtype=float).reshape(x_mesh.shape)
        # Evaluate tree by finding leaf for each grid point.
        optimizer.GPmodel.inference()          # draws v_sample and sets v_mean
        mean = optimizer.GPmodel.mean(grid_points)

        mean = np.asarray(mean).reshape(x_mesh.shape)

        z_skewGP[problem['name']] = mean


# Save learned skewGP surfaces so they can be re-used in Model_comparison_visualization.py.
if z_skewGP:
    np.savez_compressed(SKEW_GP_SURFACES_PATH, **z_skewGP)
    print(f"Saved skewGP surfaces to: {SKEW_GP_SURFACES_PATH}")
else:
    print("No 2D skewGP surfaces were generated; nothing was saved.")
