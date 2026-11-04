import numpy as np
from optimization_test_functions import dejong5, holder, levy_nD, michalewicz_utility, rosen, hart6_not_scaled, braninmodif, schwefel


def sample_unit_directions(n_samples, dim):
    v = np.random.normal(size=(n_samples, dim))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def normalize_inputs(x, bounds):
    bounds = np.array(bounds)
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    return (x - lower) / (upper - lower)


def denormalize_inputs(z, bounds):
    bounds = np.array(bounds)
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    return z * (upper - lower) + lower


def estimate_output_normalization(func, bounds, n_samples=5000):
    dim = len(bounds)
    z = np.random.rand(n_samples, dim)
    x = denormalize_inputs(z, bounds)
    y = func(x)

    mu = np.mean(y)
    sigma = np.std(y) + 1e-12  # avoid division by zero

    return mu, sigma


def ruggedness_metric(
    func,
    bounds,
    n_samples=2000,
    deltas=(0.005, 0.01, 0.02),
    seed=None,
):
    if seed is not None:
        np.random.seed(seed)

    dim = len(bounds)

    # --- Step 1: estimate output normalization ---
    mu, sigma = estimate_output_normalization(func, bounds)

    def f_norm(x):
        return (func(x) - mu) / sigma

    # --- Step 2: sample base points and directions ---
    z = np.random.rand(n_samples, dim)
    v = sample_unit_directions(n_samples, dim)

    ruggedness_values = []

    for delta in deltas:
        z_plus = z + delta * v
        z_minus = z - delta * v

        # keep only valid points inside [0,1]^d
        mask = np.all((z_plus >= 0) & (z_plus <= 1) &
                      (z_minus >= 0) & (z_minus <= 1), axis=1)

        if np.sum(mask) == 0:
            continue

        z0 = z[mask]
        z_p = z_plus[mask]
        z_m = z_minus[mask]

        x0 = denormalize_inputs(z0, bounds)
        x_p = denormalize_inputs(z_p, bounds)
        x_m = denormalize_inputs(z_m, bounds)

        f0 = f_norm(x0)
        fp = f_norm(x_p)
        fm = f_norm(x_m)

        second_diff = np.abs(fp - 2 * f0 + fm) / (delta ** 2)

        ruggedness_values.append(np.mean(second_diff))

    return np.mean(ruggedness_values)

def ruggedness_with_percentile(
    func,
    bounds,
    n_samples=2000,
    deltas=(0.005, 0.01, 0.02),
    seed=None,
):
    if seed is not None:
        np.random.seed(seed)

    dim = len(bounds)
    mu, sigma = estimate_output_normalization(func, bounds)

    def f_norm(x):
        return (func(x) - mu) / sigma

    z = np.random.rand(n_samples, dim)
    v = sample_unit_directions(n_samples, dim)

    all_values = []

    for delta in deltas:
        z_plus = z + delta * v
        z_minus = z - delta * v

        mask = np.all((z_plus >= 0) & (z_plus <= 1) &
                      (z_minus >= 0) & (z_minus <= 1), axis=1)

        if np.sum(mask) == 0:
            continue

        x0 = denormalize_inputs(z[mask], bounds)
        x_p = denormalize_inputs(z_plus[mask], bounds)
        x_m = denormalize_inputs(z_minus[mask], bounds)

        f0 = f_norm(x0)
        fp = f_norm(x_p)
        fm = f_norm(x_m)

        second_diff = np.abs(fp - 2 * f0 + fm) / (delta ** 2)
        all_values.append(second_diff)

    all_values = np.concatenate(all_values)

    return {
        "mean": np.mean(all_values),
        "p95": np.percentile(all_values, 95),
    }

if __name__ == "__main__":
    benchmarks = [
        {"name": "Levy_2D", "bounds": [(-10, 10), (-10, 10)], "func": levy_nD},
        {"name": "Rosenbrock5D", "bounds": [(-5, 10)] * 5, "func": rosen},
        {"name": "Michalewicz", "bounds": [(0, np.pi)] * 5, "func": michalewicz_utility},
        {"name": "hart6", "bounds": [(0, 1)] * 6, "func": hart6_not_scaled},
        {"name": "schwefel", "bounds": [(-500, 500)] * 5, "func": schwefel},
        {"name": "Branin", "bounds": [(-5, 10), (0, 15)], "func": braninmodif},
        {"name": "Holder", "bounds": [(-10, 10), (-10, 10)], "func": holder},
        {"name": "DeJong", "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "func": dejong5},
    ]

    for b in benchmarks:
        score = ruggedness_with_percentile(b["func"], b["bounds"], seed=42)
        print(f"{b['name']}: mean={score['mean']:.4f}, p95={score['p95']:.4f}")

