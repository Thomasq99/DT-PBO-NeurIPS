import hashlib
import os
from PC_BDT import BayesianPairwiseTree
from botorch.fit import fit_gpytorch_mll
from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood
from botorch.models.transforms.input import Normalize
from optimization_test_functions import dejong5, holder, levy_nD, michalewicz_utility, rosen, braninmodif, schwefel, \
    hart6_not_scaled, hart3, hart3_slice
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import qmc

def build_pairwise_gp_data(pair_samples, utility_func):
    """Convert pair samples (n_pairs, 2, d) to PairwiseGP train tensors."""
    n_pairs, _, dim = pair_samples.shape
    train_x_np = pair_samples.reshape(-1, dim)

    # Determine winner/loser within each pair using the latent utility.
    util_vals = np.asarray(utility_func(train_x_np), dtype=float).reshape(n_pairs, 2)
    pair_ids = np.arange(n_pairs, dtype=np.int64)
    left_idx = 2 * pair_ids
    right_idx = left_idx + 1
    left_wins = util_vals[:, 0] >= util_vals[:, 1]

    winner_idx = np.where(left_wins, left_idx, right_idx)
    loser_idx = np.where(left_wins, right_idx, left_idx)
    train_comp_np = np.column_stack([winner_idx, loser_idx])

    train_X = torch.tensor(train_x_np, dtype=torch.double)
    train_comp = torch.tensor(train_comp_np, dtype=torch.long)
    return train_X, train_comp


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


def predict_pairwise_gp_utility(model, grid_points):
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(grid_points, dtype=torch.double)
        mean = model.posterior(x_t).mean.squeeze(-1).detach().cpu().numpy()
    return mean


def compute_tree_surface_from_leaves(x_mesh, y_mesh, tree, grid_points):
    """Evaluate DT on a grid by determining which leaf each point belongs to.
    
    Guarantees all leaves are represented by explicitly sampling from each leaf region.
    """
    grid_shape = x_mesh.shape
    z_tree = np.full(grid_shape, np.nan)
    x_flat = x_mesh.ravel()
    y_flat = y_mesh.ravel()

    # First pass: assign grid points to leaves
    for i in range(len(grid_points)):
        pred, _ = tree.predict_utility(grid_points[i].reshape(1, -1))
        idx = np.unravel_index(i, grid_shape)
        z_tree[idx] = float(pred[0]) if not np.isnan(pred[0]) else np.nan

    # Second pass: ensure every leaf is represented by sampling within its bounds
    try:
        leaf_bounds_map = tree.get_all_leaf_bounds()
        for leaf in tree.leaf_nodes:
            if leaf.leaf_id is None or leaf.prediction is None:
                continue
            
            bounds = leaf_bounds_map.get(leaf.leaf_id)
            if bounds is None or len(bounds) < 2:
                continue

            x_b, y_b = bounds[0], bounds[1]
            
            # Skip if bounds are sets (categorical)
            if isinstance(x_b, set) or isinstance(y_b, set):
                continue
            
            # Sample a few points within this leaf region and mark them
            x_test = np.linspace(x_b[0], x_b[1], 3)
            y_test = np.linspace(y_b[0], y_b[1], 3)
            for x_t in x_test:
                for y_t in y_test:
                    # Find closest grid point to this test point
                    dist = (x_flat - x_t) ** 2 + (y_flat - y_t) ** 2
                    closest_idx = int(np.argmin(dist))
                    grid_idx = np.unravel_index(closest_idx, grid_shape)
                    z_tree[grid_idx] = float(leaf.prediction)
    except Exception as e:
        print(f"Warning: could not enforce leaf coverage: {e}")

    return z_tree


def plot_combined_surfaces(surface_rows):
    """Create one figure: rows=problems, cols=[true utility, DT, GP, skewGP(, POP-BO)]."""
    if not surface_rows:
        print("No 2D problems available for plotting.")
        return

    col_titles = ["True Utility", "DT", "GP", "skewGP"]
    z_keys = ["z_true", "z_tree", "z_gp", "z_skewGP"]
    # POP-BO column once model_representation_popbo.py has produced its surfaces.
    if all(row.get("z_POPBO") is not None for row in surface_rows):
        col_titles.append("POP-BO")
        z_keys.append("z_POPBO")

    n_rows = len(surface_rows)
    n_cols = len(col_titles)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 4.5 * n_rows),
        subplot_kw={"projection": "3d"},
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = np.array([axes])

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=20)

    for row_idx, row in enumerate(surface_rows):
        x_mesh = row["x_mesh"]
        y_mesh = row["y_mesh"]
        problem_name = row["problem_name"]

        z_values = [row[key] for key in z_keys]
        for col_idx, z_val in enumerate(z_values):
            ax = axes[row_idx, col_idx]
            surf = ax.plot_surface(
                x_mesh,
                y_mesh,
                z_val,
                cmap="viridis",
                alpha=1,
                linewidth=0,
                antialiased=True,
            )
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("utility")
            ax.view_init(elev=28, azim=-55)

            if col_idx == 0:
                ax.text2D(-0.22, 0.5, problem_name, transform=ax.transAxes, fontsize=20, va="center", rotation=90)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_comparison_surfaces.png")
    plt.savefig(out_path, dpi=200)
    print(f"Saved combined surface plot to {out_path}")
    plt.show()

surface_rows = []

np.random.seed(1)
torch.manual_seed(1)

problem_setups = [
    # for initial comparisons
    {"name": "Hartmann", "dim": 2, "bounds": [*[(0, 1)] * 2], "utility_func": hart3_slice},
    {"name": "Rosenbrock", "dim": 2, "bounds": [*[(-5, 10)] * 2], "utility_func": rosen, 'optimum': [[1, 1]]},
    {"name": "Branin", "dim": 2, "bounds": [(-5, 10), (0, 15)], "utility_func": braninmodif,
     'optimum': [[-np.pi, 12.275], [np.pi, 2.275], [9.42478, 2.475]]},
    {"name": "schwefel", "dim": 2, "bounds": [*[(-500, 500)] * 2], "utility_func": schwefel,
     'optimum': [[420.9687, 420.9687]]},
    {"name": "Levy_2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": levy_nD, 'optimum':[[1, 1]]},
    {"name": "Michalewicz", "dim": 2, "bounds": [*[(0, np.pi)] * 2], "utility_func": michalewicz_utility, 'optimum':[[2.2, 1.57]]},
    {"name": "Holder", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": holder, 'optimum':[[8.05502, 9.66459], [8.05502, -9.66459], [-8.05502, 9.66459], [-8.05502, -9.66459]]},
    {"name": "DeJong", "dim": 2, "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "utility_func": dejong5, 'optimum':[-32, -32]},
]
skew_path = os.path.join(os.path.dirname(__file__), "z_skewGP_surfaces.npz")
loaded = np.load(skew_path)
z_skewGP = {k: loaded[k] for k in loaded.files}
popbo_path = os.path.join(os.path.dirname(__file__), "z_POPBO_surfaces.npz")
z_POPBO = {}
if os.path.exists(popbo_path):
    loaded = np.load(popbo_path)
    z_POPBO = {k: loaded[k] for k in loaded.files}
    popbo_pairs_sha256 = str(z_POPBO.pop("pairs_sha256"))
else:
    print(f"{popbo_path} not found: plotting without the POP-BO column.")
# The exact pairs per problem, for model_representation_popbo.py (popbo_cmp env).
pairs_path = os.path.join(os.path.dirname(__file__), "surface_pairs.npz")
surface_pairs = {}

for problem in problem_setups:
    print(problem)
    # generate 200 random pairwise comparisons
    n_pairs = 256
    sampler = qmc.Sobol(d=problem['dim'], scramble=True, seed=1)
    samples = sampler.random(n=2 * n_pairs)
    lower_bounds, upper_bounds = zip(*problem['bounds'])
    scaled_samples = qmc.scale(samples, lower_bounds, upper_bounds)
    np.random.shuffle(scaled_samples)
    pair_samples = scaled_samples.reshape(n_pairs, 2, problem['dim'])

    # Both models consume preference pairs where pair[i, 0] is preferred to pair[i, 1].
    pair_samples = order_pairs_winner_first(pair_samples, problem['utility_func'])
    surface_pairs[problem['name']] = pair_samples

    train_X, train_comp = build_pairwise_gp_data(pair_samples, problem['utility_func'])

    # train each model
    # tree
    tree = BayesianPairwiseTree(bounds=problem['bounds'])
    tree.fit(pair_samples, verbose=False)
    # GP
    model = PairwiseGP(
        train_X,
        train_comp,
        input_transform=Normalize(d=train_X.shape[-1]),
    )
    pairwise_mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(pairwise_mll)

    # Store 3D learned-utility surfaces in 2D domains.
    if problem['dim'] == 2:
        x_mesh, y_mesh, grid_points = make_grid_2d(problem['bounds'], grid_size=100)

        z_true = np.asarray(problem['utility_func'](grid_points), dtype=float).reshape(x_mesh.shape)
        # Evaluate tree by finding leaf for each grid point.
        z_tree = compute_tree_surface_from_leaves(x_mesh, y_mesh, tree, grid_points)
        gp_mean = predict_pairwise_gp_utility(model, grid_points)

        z_gp = np.asarray(gp_mean).reshape(x_mesh.shape)
        z_skewGP_surface = z_skewGP.get(problem['name'])

        surface_rows.append(
            {
                "problem_name": problem['name'],
                "x_mesh": x_mesh,
                "y_mesh": y_mesh,
                "z_true": z_true,
                "z_tree": z_tree,
                "z_gp": z_gp,
                "z_skewGP": z_skewGP_surface,
                "z_POPBO": z_POPBO.get(problem['name']),
            }
        )

# The DT/GP fits draw from np.random, so later problems' pairs depend on them. Only
# show POP-BO surfaces fitted on exactly these pairs (same digest as model_representation_popbo.py).
h = hashlib.sha256()
for name in sorted(surface_pairs):
    h.update(name.encode())
    h.update(np.ascontiguousarray(surface_pairs[name], dtype=np.float64).tobytes())
if z_POPBO and h.hexdigest() != popbo_pairs_sha256:
    print("POP-BO surfaces were fitted on different pairs: rerun model_representation_popbo.py; "
          "plotting without the POP-BO column.")
    for row in surface_rows:
        row["z_POPBO"] = None
np.savez_compressed(pairs_path, **surface_pairs)
print(f"Saved surface pairs to {pairs_path}")
plot_combined_surfaces(surface_rows)
