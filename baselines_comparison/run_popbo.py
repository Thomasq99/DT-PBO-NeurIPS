"""Run POP-BO (Xu et al., ICML 2024) under the DT-PBO experimental protocol.

Run with the popbo_cmp env:
    ~/miniconda3/envs/popbo_cmp/bin/python run_popbo.py --problems Branin2D --jobs 4

Protocol notes (see README.md):
- POP-BO's likelihood hardcodes the chained-duel structure (comparison t is always
  new point x_t vs previous point x_{t-1}), so the 20 LHS initial comparisons used by
  DT/GP cannot be fed into its model. Instead POP-BO receives budget parity: it runs
  its native chain for N_INITIAL + NUM_ITERATIONS comparisons and trajectory index i
  is aligned to "after N_INITIAL + i + 1 comparisons", exactly like the DT/GP CSVs.
- Hyperparameters follow the defaults POP-BO's own get_config() applies to functions
  without hand-tuned values: Matern52 ARD kernel, variance 1, lengthscale = half the
  average bound width, norm_bound = 6, beta(t) = sqrt(t+1), standardized objective.
"""
import argparse
import ctypes
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# One BLAS/OpenMP thread per Ipopt solve; throughput comes from parallel seeds
# (--jobs). Must be set before casadi loads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import (
    NUM_ITERATIONS, N_INITIAL, N_REPETITIONS,
    SYNTHETIC_BENCHMARKS, get_problem, eval_utility,
    comparison_outcome, noise_from_ratio, sobol_points,
    save_regret_csv, save_time_csv,
)

POPBO_DIR = os.environ.get("POPBO_SOURCE_DIR", os.path.expanduser("~/POP-BO/popbo"))
sys.path.insert(0, POPBO_DIR)
from popbo import POPBO  # noqa: E402  (module popbo.py, needs only numpy+casadi)
from popbo_kernels import AdditionalKernelARD
from popbo_likelihoods import LIKELIHOODS, popbo_class


class Matern52ARD:
    """Duck-typed stand-in for GPy.kern.Matern52 exposing exactly the attributes
    POPBO uses: .name, .lengthscale, .variance and .K()."""
    name = "Mat52"

    def __init__(self, lengthscale, variance=1.0):
        self.lengthscale = np.atleast_1d(np.asarray(lengthscale, dtype=float))
        self.variance = np.atleast_1d(np.asarray(variance, dtype=float))

    def K(self, X, X2=None):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        X2 = X if X2 is None else np.atleast_2d(np.asarray(X2, dtype=float))
        diff = (X[:, None, :] - X2[None, :, :]) / self.lengthscale
        r2 = np.sum(diff ** 2, axis=-1)
        r = np.sqrt(np.maximum(r2, 1e-300))
        sqrt5_r = np.sqrt(5.0) * r
        return self.variance[0] * (1.0 + sqrt5_r + 5.0 * r2 / 3.0) * np.exp(-sqrt5_r)


# POP-BO's own hand-tuned hyperparameters, copied from the per-function dicts in
# their util.get_config(), for the benchmarks that are the *same function on the
# same domain* as ours. Selected with --hparams native to check whether our generic
# defaults handicap POP-BO.
NATIVE_HPARAMS = {
    # their 'Branin': lengthscale [10,10], norm_bound 10, beta_0 10. Same function,
    # same box ([-5,10]x[0,15]) as our Branin2D.
    "Branin2D": {"lengthscale": [10.0, 10.0], "norm_bound": 10, "beta_0": 10.0},
    # their 'Holder_table': lengthscale [2,2]; norm_bound/beta_0 fall back to their
    # defaults (6 / 1.0). Same function and box ([-10,10]^2) as our Holder2D.
    "Holder2D": {"lengthscale": [2.0, 2.0], "norm_bound": 6, "beta_0": 1.0},
    # APPROXIMATE: their tuned entry is for 'Levy13' (lengthscale [2,2]) on the same
    # [-10,10]^2 box. Levy13 is not our Levy function, so treat this as indicative
    # of the scale they consider appropriate, not as an exact replication.
    "Levy2D": {"lengthscale": [2.0, 2.0], "norm_bound": 6, "beta_0": 1.0},
}


def build_popbo_config(problem, grid_seed=0, hparams="default", kernel="matern52"):
    """Mirror POP-BO's util.get_config() defaults for a function without hand-tuned
    hyperparameters, on top of a DT-PBO benchmark definition.

    hparams='native' substitutes POP-BO's own published per-function values where
    the benchmark is the same function on the same domain (see NATIVE_HPARAMS).
    """
    dim = problem["dim"]
    eps = 1e-6
    bounds = [[float(lo) + eps, float(hi) - eps] for lo, hi in problem["bounds"]]
    utility = problem["utility_func"]

    # x_grid is used by POPBO only to draw NLP restart inits (and for the optional
    # grid query mode). Their code uses a 20-per-dim mesh; that is infeasible in
    # 5D/6D, so we use a Sobol sample of comparable size.
    if dim <= 2:
        n_grid = 20 ** dim
    else:
        n_grid = 1024
    x_grid = sobol_points(bounds, n_grid, seed=grid_seed)

    # Standardized (zero-mean, unit-std over the grid) maximization objective,
    # exactly like get_config() does for their test functions.
    y_grid = np.array([eval_utility(utility, x) for x in x_grid])
    y_mean, y_std = float(np.mean(y_grid)), float(np.std(y_grid))

    def obj(x):
        return (eval_utility(utility, x) - y_mean) / y_std

    avg_width = float(np.mean([hi - lo for lo, hi in bounds]))
    lengthscale = [avg_width / 2.0] * dim   # their fallback when untuned
    norm_bound, beta_0 = 6, 1.0             # their defaults

    if hparams == "native":
        tuned = NATIVE_HPARAMS.get(problem["name"])
        if tuned is None:
            raise KeyError(
                f"No published POP-BO hyperparameters for {problem['name']}; "
                f"available: {sorted(NATIVE_HPARAMS)}")
        lengthscale = list(tuned["lengthscale"])
        norm_bound, beta_0 = tuned["norm_bound"], tuned["beta_0"]

    config = {
        "beta_func": lambda t: beta_0 * np.sqrt(t + 1),
        "norm_bound": norm_bound,
        "var_dim": dim,
        "bounds": bounds,
        "discretize_num_list": [20] * dim,
        "x_grid": x_grid,
        "kernel": (Matern52ARD(lengthscale=lengthscale, variance=1.0) if kernel == "matern52"
                   else AdditionalKernelARD(kernel, lengthscale=lengthscale, variance=1.0)),
        "obj": obj,
        "opt_val": float((np.max(y_grid) - y_mean) / y_std),
        "noise_var": 0.0,
    }
    return config


def _rss_gb():
    """Resident set size of this process in GB (no psutil dependency)."""
    with open("/proc/self/statm") as fh:
        pages = int(fh.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)


def run_one_trial(rep_seed, problem_name, noise_level, n_initial, num_iterations,
                  hparams="default", kernel="matern52", likelihood="logistic",
                  release_memory=False):
    """One POP-BO chain of n_initial + num_iterations comparisons.

    Returns (trajectory, time_history):
    - trajectory[i] = min over queried points of -utility, after n_initial + i + 1
      comparisons (same convention/alignment as the DT/GP CSVs). With n_initial=0
      this is simply "after i+1 comparisons", POP-BO's native no-init protocol.
    - time_history: length num_iterations + 1, cumulative seconds; entry 0 covers the
      first n_initial + 1 comparisons (the initialization-equivalent budget), or 0
      when n_initial=0.
    """
    # POPBO prints per query; keep worker stdout quiet, report on stderr.
    sys.stdout = open(os.devnull, "w")

    problem = get_problem(problem_name)
    utility = problem["utility_func"]
    np.random.seed(rep_seed)

    config = build_popbo_config(problem, grid_seed=rep_seed, hparams=hparams, kernel=kernel)
    optimizer = popbo_class(likelihood)(config, do_presolve=True, solver="ipopt", y_lb=-3, y_ub=3)

    lows = np.array([b[0] for b in config["bounds"]])
    highs = np.array([b[1] for b in config["bounds"]])
    x_prime = list(np.random.uniform(lows, highs))
    queried = [list(x_prime)]
    best_val = -eval_utility(utility, x_prime)

    total_comparisons = n_initial + num_iterations
    trajectory = np.zeros(num_iterations)
    step_times = np.zeros(total_comparisons)

    t_start = time.time()
    for t in range(total_comparisons):
        x = optimizer.query_new_point(x_prime)
        x = list(np.clip(np.asarray(x, dtype=float).ravel(), lows, highs))
        one = comparison_outcome(utility, x, x_prime, noise_level)  # 1 -> new point wins
        optimizer.add_new_data(x_prime, x, one)
        queried.append(x)
        best_val = min(best_val, -eval_utility(utility, x))
        x_prime = x
        if release_memory:
            # Each comparison builds new CasADi/Ipopt problems; collect them and hand the
            # freed heap back to the OS. Does not touch the optimization state.
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        step_times[t] = time.time() - t_start
        if t >= n_initial:
            trajectory[t - n_initial] = best_val
        if (t + 1) % 10 == 0 or t + 1 == total_comparisons:
            print(f"[seed {rep_seed}] {problem_name}: comparison {t + 1}/{total_comparisons} "
                  f"elapsed={step_times[t]:.0f}s rss={_rss_gb():.2f}GB", file=sys.stderr, flush=True)

    # With no initialization phase there is no pre-acquisition time to report.
    first = step_times[n_initial - 1] if n_initial > 0 else 0.0
    time_history = np.concatenate([[first], step_times[n_initial:]])
    return list(trajectory), list(time_history)


def run_one_experiment(problem_name, noise_level, seeds, n_initial, num_iterations,
                       out_dir, jobs, hparams="default", kernel="matern52", likelihood="logistic",
                       release_memory=False):
    # Only the non-default hyperparameter setting is tagged, so existing default-run
    # filenames stay unchanged.
    tag = "" if hparams == "default" else f"_hp={hparams}"
    if kernel != "matern52":
        tag += f"_kernel={kernel}"
    if likelihood != "logistic":
        tag += f"_lik={likelihood}"
    regret_csv = os.path.join(out_dir, "regret", f"results_POPBO{tag}_{problem_name}_noise={noise_level}.csv")
    time_csv = os.path.join(out_dir, "time", f"time_POPBO{tag}_{problem_name}_noise={noise_level}.csv")
    if os.path.exists(regret_csv):
        print(f"{regret_csv} exists, skipping ...", flush=True)
        return

    # Per-seed checkpoints: runs take hours, so each finished seed is persisted
    # immediately and reused on a rerun.
    part_dir = os.path.join(out_dir, "partial", f"{problem_name}{tag}_noise={noise_level}")
    os.makedirs(part_dir, exist_ok=True)
    # Refuse to reuse checkpoints from a different budget or kernel.
    config_path = os.path.join(part_dir, "config.json")
    run_config = dict(problem=problem_name, noise_level=noise_level, n_initial=n_initial,
                      num_iterations=num_iterations, hparams=hparams, kernel=kernel)
    if likelihood != "logistic":  # keeps existing Bradley-Terry checkpoints valid
        run_config["likelihood"] = likelihood
    if os.path.exists(config_path):
        with open(config_path) as f:
            if json.load(f) != run_config:
                raise ValueError(f"Checkpoint configuration mismatch: {config_path}")
    else:
        with open(config_path, "w") as f:
            json.dump(run_config, f, indent=2)

    def part_path(seed):
        return os.path.join(part_dir, f"seed={seed}.npz")

    todo = [s for s in seeds if not os.path.exists(part_path(s))]
    done = len(seeds) - len(todo)
    print(f"Running POP-BO on {problem_name} (noise={noise_level}, {len(todo)} seeds to run, "
          f"{done} already checkpointed, {jobs} workers)", flush=True)

    if todo:
        args_list = [(s, problem_name, noise_level, n_initial, num_iterations, hparams, kernel,
                      likelihood, release_memory) for s in todo]
        if jobs > 1:
            from concurrent.futures import as_completed
            # max_tasks_per_child=1: POP-BO's CasADi graphs are not fully released
            # between seeds, so a reused worker would carry the previous seed's
            # footprint into the next one. A fresh process per seed keeps peak RSS
            # at the single-seed level (~9GB) instead of accumulating.
            with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as pool:
                futures = {pool.submit(run_one_trial, *a): a[0] for a in args_list}
                for fut in as_completed(futures):
                    seed = futures[fut]
                    traj, times = fut.result()
                    np.savez(part_path(seed), trajectory=traj, time_history=times)
                    done += 1
                    print(f"  [{problem_name}] seed {seed} done ({done}/{len(seeds)})", flush=True)
        else:
            for a in args_list:
                traj, times = run_one_trial(*a)
                np.savez(part_path(a[0]), trajectory=traj, time_history=times)
                done += 1
                print(f"  [{problem_name}] seed {a[0]} done ({done}/{len(seeds)})", flush=True)

    trajectories, times = [], []
    for s in sorted(seeds):
        with np.load(part_path(s)) as data:
            trajectories.append(list(data["trajectory"]))
            times.append(list(data["time_history"]))
    save_regret_csv(trajectories, num_iterations, regret_csv)
    save_time_csv(times, num_iterations, time_csv)
    print(f"Saved {regret_csv}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", nargs="+", default=[p["name"] for p in SYNTHETIC_BENCHMARKS])
    parser.add_argument("--seeds", type=int, default=N_REPETITIONS)
    parser.add_argument("--iters", type=int, default=NUM_ITERATIONS)
    parser.add_argument("--n-initial", type=int, default=N_INITIAL)
    parser.add_argument("--noise-ratio", type=float, default=0.0,
                        help="Noise as a fraction of the median utility gap (same mapping as the DT/GP driver).")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--hparams", choices=["default", "native"], default="default",
                        help="'native' uses POP-BO's own published per-function "
                             "hyperparameters (only for benchmarks in NATIVE_HPARAMS).")
    parser.add_argument("--kernel", choices=["rbf", "matern52", "matern32", "matern12"],
                        default="matern52")
    parser.add_argument("--likelihood", choices=LIKELIHOODS, default="logistic",
                        help="POP-BO's native Bradley-Terry (logistic) or a Thurstone (probit) "
                             "variant, see popbo_likelihoods.py.")
    parser.add_argument("--release-memory", action="store_true",
                        help="gc.collect() + malloc_trim after every comparison (lower RSS; "
                             "results are unchanged).")
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "experimental_results", "POPBO_results"))
    args = parser.parse_args()

    for problem_name in args.problems:
        problem = get_problem(problem_name)
        noise_level = noise_from_ratio(problem, args.noise_ratio)
        run_one_experiment(problem_name, noise_level, list(range(args.seeds)),
                           args.n_initial, args.iters, os.path.abspath(args.out_dir),
                           args.jobs, hparams=args.hparams, kernel=args.kernel,
                           likelihood=args.likelihood, release_memory=args.release_memory)


if __name__ == "__main__":
    main()
