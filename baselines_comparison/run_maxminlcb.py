"""Run MaxMinLCB (Pásztor et al., 2024) under the DT-PBO experimental protocol.

Run with the maxminlcb_cmp env:
    ~/miniconda3/envs/maxminlcb_cmp/bin/python run_maxminlcb.py --problems Branin2D

Protocol notes (see README.md):
- MaxMinLCB requires a finite arm set. The arm set is the 2*N_INITIAL LHS points of
  the shared protocol (so the exact same initial comparisons as DT/GP can be
  prefilled into its estimator) plus a scrambled Sobol fill up to --num-arms, with
  features normalized to [0,1]^d for the kernel.
- Estimator hyperparameters follow the repo's shipped configs (delta=0.1,
  lambda_=0.25, nll_regularization_penalty=5.0, beta=1.0, rkhs_norm_ub=2.0, LBFGS),
  with an RBF kernel on normalized features (--length-scale, default 0.1).
- Acquisition is max_min_lcb without the candidate-set filter, the variant every
  shipped config uses; pass --use-candidate-set for the filtered variant.
- Preference feedback comes from the shared protocol oracle (deterministic winner,
  optionally with Gaussian utility noise), NOT from their sigmoid/Bernoulli
  environment, so all methods face the same decision-maker.
- Following their runner, the estimator is not updated when the acquisition picks
  arm1 == arm2, but the step still consumes one comparison of budget.
- The released repo snapshot is inconsistent: besides two missing modules, the
  duelling paths of LGPUCB.update()/estimate() index 1-D kernel outputs as 2-D and
  crash. We therefore keep their learning code untouched (LGPUCB._update_alpha for
  the regularized MLE fit, max_min_lcb for acquisition) and reproduce the mechanical
  gram-matrix/posterior bookkeeping of update()/estimate() here with correct shapes,
  using their exact formulas (duelling kernel k(x1,y1)+k(x2,y2)-k(x1,y2)-k(x2,y1),
  sigmoid posterior mean, Cholesky/triangular-solve posterior variance).
"""
import argparse
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

# Keep each worker to one thread; throughput comes from parallel seeds (--jobs).
# Must be set before jax/numpy load.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import (
    NUM_ITERATIONS, N_INITIAL, N_REPETITIONS,
    SYNTHETIC_BENCHMARKS, get_problem, eval_utility,
    generate_initial_pairs, comparison_outcome, noise_from_ratio, sobol_points,
    save_regret_csv, save_time_csv,
)

MAXMINLCB_DIR = os.path.expanduser("~/MaxMinLCB")
sys.path.insert(0, MAXMINLCB_DIR)

# The repo is missing src/environments/Domain/ContinuousDomain.py (imported by
# BaseEstimator for a type annotation only) — stub it before importing their code.
_stub = types.ModuleType("src.environments.Domain.ContinuousDomain")


class _ContinuousDomainStub:
    pass


_stub.ContinuousDomain = _ContinuousDomainStub
sys.modules["src.environments.Domain.ContinuousDomain"] = _stub

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from src.bandits.LGPUCB import LGPUCB  # noqa: E402
from src.duellingBandits.acquisition_functions import max_min_lcb  # noqa: E402
from src.environments.Domain.DiscreteDomain import DiscreteDomain  # noqa: E402
from src.utils.kernels import RBFKernel  # noqa: E402


def build_arms(problem, initial_pairs, num_arms, seed):
    """Arm set = the 2*N_INITIAL initial LHS points + Sobol fill, plus normalized
    features for the kernel."""
    dim = problem["dim"]
    init_points = initial_pairs.reshape(-1, dim)
    n_fill = num_arms - len(init_points)
    if n_fill < 0:
        raise ValueError(f"--num-arms must be at least {len(init_points)}")
    fill = sobol_points(problem["bounds"], n_fill, seed=100000 + seed)
    arms_raw = np.vstack([init_points, fill])
    lows = np.array([b[0] for b in problem["bounds"]], dtype=float)
    highs = np.array([b[1] for b in problem["bounds"]], dtype=float)
    arms_norm = (arms_raw - lows) / (highs - lows)
    return arms_raw, arms_norm


def run_one_trial(rep_seed, problem_name, noise_level, n_initial, num_iterations,
                  num_arms, length_scale, use_candidate_set):
    problem = get_problem(problem_name)
    utility = problem["utility_func"]
    np.random.seed(rep_seed)  # protocol RNG: LHS shuffle + oracle noise (same as DT/GP)

    initial_pairs = generate_initial_pairs(problem["bounds"], n_initial, seed=rep_seed)
    arms_raw, arms_norm = build_arms(problem, initial_pairs, num_arms, rep_seed)
    n_arms = len(arms_raw)

    horizon = n_initial + num_iterations
    domain = DiscreteDomain.create(
        num_elements=n_arms, features=jnp.asarray(arms_norm, dtype=jnp.float32)
    )
    base_kernel = RBFKernel(variance=0.1, length_scale=length_scale)
    estimator = LGPUCB.create(
        domain=domain,
        rkhs_norm_ub=2.0,
        horizon=horizon,
        solver={"name": "LBFGS", "args": {}},
        duelling=True,
    )
    rng = jax.random.PRNGKey(rep_seed)
    rng, _rng = jax.random.split(rng)
    params = estimator.default_params.replace(
        kernel=base_kernel, lambda_=0.25, beta=1.0, delta=0.1,
        nll_regularization_penalty=5.0,
    )
    params = estimator.reset(_rng, params)

    # Arm-level kernel matrix; every duelling-kernel quantity is a gather from it.
    K_arms = base_kernel.cross_covariance(domain.feature_matrix, domain.feature_matrix)
    K_diag = jnp.diag(K_arms)
    # Duelling self-covariance k((x,y),(x,y)) = k(x,x)+k(y,y)-2k(x,y), their self_gram.
    self_gram = K_diag[:, None] + K_diag[None, :] - 2.0 * K_arms
    rho2 = estimator.kappa * 0.25  # kappa * lambda_, as in their estimate()

    fit_alpha = jax.jit(lambda key, p: estimator._update_alpha(key, p)[0])

    @jax.jit
    def estimate(params, arm_idx):
        """LGPUCB.estimate() for the duelling case, shapes fixed, formulas verbatim."""
        a, b = arm_idx[:, 0], arm_idx[:, 1]
        used = ~jnp.isnan(params.rewards)  # (horizon,)
        Ka, Kb = K_arms[a], K_arms[b]  # (horizon, n_arms)
        # cross_variance[t, x, y] = k((a_t,b_t),(x,y)), zeroed for unused slots
        # (their code reaches the same via NaN features + nan_to_num).
        cross = Ka[:, :, None] + Kb[:, None, :] - Ka[:, None, :] - Kb[:, :, None]
        cross = jnp.where(used[:, None, None], cross, 0.0)
        posterior_mean = jax.nn.sigmoid(
            jnp.nansum(cross * params.alpha[:, None, None], axis=0)
        )  # (n_arms, n_arms)

        K_filled_0 = jnp.where(jnp.isnan(params.gram_matrix), 0.0, params.gram_matrix)
        L = jnp.linalg.cholesky(K_filled_0 + rho2 * jnp.eye(horizon))
        L = L - jnp.where(jnp.isnan(params.rewards), jnp.sqrt(rho2), 0.0)
        v = jax.scipy.linalg.solve_triangular(
            L, cross.reshape(horizon, -1), lower=True
        )  # (horizon, n_arms**2); unused slots become NaN and are dropped by nansum
        posterior_var = self_gram - jnp.nansum(v ** 2, axis=0).reshape(n_arms, n_arms)
        return posterior_mean, posterior_var

    @jax.jit
    def select_pair(key, posterior_mean, posterior_var, beta):
        arm1, arm2, _ = max_min_lcb(
            key, posterior_mean, posterior_var, beta,
            acquisition_info={}, use_candidate_set=use_candidate_set,
        )
        return arm1, arm2

    arm_idx = np.zeros((horizon, 2), dtype=np.int32)
    K_arms_np = np.asarray(K_arms)

    def update(key, params, ia, ib, feedback):
        """LGPUCB.update() with correct shapes: set arms/rewards, write the duelling
        gram row/column from K_arms, then run their _update_alpha unchanged."""
        ctr = int(params.ctr)
        arm_idx[ctr] = (ia, ib)
        a, b = arm_idx[:, 0], arm_idx[:, 1]
        row = (K_arms_np[a, ia] + K_arms_np[b, ib]
               - K_arms_np[a, ib] - K_arms_np[b, ia])  # (horizon,)
        gram = params.gram_matrix.at[ctr, :].set(row)
        gram = gram.at[:, ctr].set(row)
        params = params.replace(
            arms=params.arms.at[ctr].set(jnp.array([ia, ib], dtype=params.arms.dtype)),
            rewards=params.rewards.at[ctr].set(feedback),
            gram_matrix=gram,
            ctr=ctr + 1,
        )
        return fit_alpha(key, params)

    t_start = time.time()

    # Prefill the exact same initial comparisons DT/GP receive.
    best_val = np.inf
    for pair_idx in range(n_initial):
        ia, ib = 2 * pair_idx, 2 * pair_idx + 1
        feedback = comparison_outcome(utility, arms_raw[ia], arms_raw[ib], noise_level)
        rng, _rng = jax.random.split(rng)
        params = update(_rng, params, ia, ib, float(feedback))
        best_val = min(best_val, -eval_utility(utility, arms_raw[ia]),
                       -eval_utility(utility, arms_raw[ib]))
    time_history = [time.time() - t_start]

    beta = 1.0  # fixed by config, as in every shipped config (beta: 1.0)
    trajectory = np.zeros(num_iterations)
    for i in range(num_iterations):
        rng, key_select, key_update = jax.random.split(rng, 3)
        posterior_mean, posterior_var = estimate(params, jnp.asarray(arm_idx))
        arm1, arm2 = select_pair(key_select, posterior_mean, posterior_var, beta)
        ia, ib = int(arm1), int(arm2)
        feedback = comparison_outcome(utility, arms_raw[ia], arms_raw[ib], noise_level)
        if ia != ib:  # their runner skips the estimator update on self-duels
            params = update(key_update, params, ia, ib, float(feedback))
        best_val = min(best_val, -eval_utility(utility, arms_raw[ia]),
                       -eval_utility(utility, arms_raw[ib]))
        trajectory[i] = best_val
        time_history.append(time.time() - t_start)
        if (i + 1) % 25 == 0:
            print(f"[seed {rep_seed}] {problem_name}: query {i + 1}/{num_iterations}",
                  file=sys.stderr)

    return list(trajectory), time_history


def run_one_experiment(problem_name, noise_level, seeds, n_initial, num_iterations,
                       num_arms, length_scale, use_candidate_set, out_dir, jobs):
    regret_csv = os.path.join(
        out_dir, "regret",
        f"results_MaxMinLCB_{problem_name}_arms={num_arms}_noise={noise_level}.csv")
    time_csv = os.path.join(
        out_dir, "time",
        f"time_MaxMinLCB_{problem_name}_arms={num_arms}_noise={noise_level}.csv")
    if os.path.exists(regret_csv):
        print(f"{regret_csv} exists, skipping ...")
        return

    print(f"Running MaxMinLCB on {problem_name} "
          f"(noise={noise_level}, {len(seeds)} seeds, {num_arms} arms, {jobs} workers)")
    args_list = [(s, problem_name, noise_level, n_initial, num_iterations,
                  num_arms, length_scale, use_candidate_set) for s in seeds]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(run_one_trial, *zip(*args_list)))
    else:
        results = [run_one_trial(*a) for a in args_list]

    save_regret_csv([r[0] for r in results], num_iterations, regret_csv)
    save_time_csv([r[1] for r in results], num_iterations, time_csv)
    print(f"Saved {regret_csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", nargs="+", default=[p["name"] for p in SYNTHETIC_BENCHMARKS])
    parser.add_argument("--seeds", type=int, default=N_REPETITIONS)
    parser.add_argument("--iters", type=int, default=NUM_ITERATIONS)
    parser.add_argument("--n-initial", type=int, default=N_INITIAL)
    parser.add_argument("--noise-ratio", type=float, default=0.0)
    parser.add_argument("--num-arms", type=int, default=None,
                        help="Finite arm-set size (default: 100 for dim<=3, else 200).")
    parser.add_argument("--length-scale", type=float, default=0.1,
                        help="RBF length scale on [0,1]-normalized features.")
    parser.add_argument("--use-candidate-set", action="store_true",
                        help="Use the candidate-set-filtered max_min_lcb variant.")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "experimental_results", "MaxMinLCB_results"))
    args = parser.parse_args()

    for problem_name in args.problems:
        problem = get_problem(problem_name)
        num_arms = args.num_arms or (100 if problem["dim"] <= 3 else 200)
        noise_level = noise_from_ratio(problem, args.noise_ratio)
        run_one_experiment(problem_name, noise_level, list(range(args.seeds)),
                           args.n_initial, args.iters, num_arms, args.length_scale,
                           args.use_candidate_set, os.path.abspath(args.out_dir), args.jobs)


if __name__ == "__main__":
    main()
