"""Replicate Table 1 of the MaxMinLCB paper (Pasztor et al., NeurIPS 2024) with our adapter.

Their Table 1 reports cumulative *dueling* regret R^D(T) at T=2000, mean +/- standard
error over 20 seeds, on a uniform mesh of 100 arms, with utilities scaled to [-3,3]
and stochastic sigmoid (Bradley-Terry) feedback (their Section 6, Appendix D).

This is the native configuration that our main comparison deliberately departs from
(the main comparison uses noiseless feedback and best-queried-point simple regret so
that all methods face one oracle). Reproducing their published numbers here validates
that our adapter's *estimator + acquisition* are correct, so any weakness in the main
comparison is attributable to the regime (short horizon, higher dimension, discrete
arms), not to a broken implementation.

Conventions matched to the paper:
- 100-arm uniform meshgrid over each function's domain (their initialization).
- utilities affinely scaled to [-3,3] over the mesh.
- stochastic feedback y ~ Bernoulli(sigmoid(u(arm1) - u(arm2))).
- no initial data; the very first query is a uniform random pair (their acquisition
  is undefined at ctr=0 -- posterior variance is degenerate -- so a random first
  query is implied by their setup; documented here).
- estimator hyperparameters from their shipped configs: rkhs_norm_ub=2, lambda_=0.25,
  nll_regularization_penalty=5, beta=1, delta=0.1, RBF variance=0.1, length_scale=1.0
  on [0,1]-normalized features. Acquisition = max_min_lcb without the candidate set
  (the variant every shipped config runs, and the domain restriction they say they
  drop in experiments).
- metric = cumulative dueling regret R^D(T) = sum_t 0.5*[(P(x*>x_t)-0.5)+(P(x*>x'_t)-0.5)],
  P(x*>x) = sigmoid(scaled(x*) - scaled(x)).

    ~/miniconda3/envs/maxminlcb_cmp/bin/python replicate_maxminlcb_table1.py --seeds 20 --jobs 6
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))  # repo root, for optimization_test_functions
from optimization_test_functions import (  # noqa: E402
    braninmodif, ackley, holder, michalewicz_utility, rosen,
)

MAXMINLCB_DIR = os.path.expanduser("~/MaxMinLCB")
sys.path.insert(0, MAXMINLCB_DIR)
import types  # noqa: E402
_stub = types.ModuleType("src.environments.Domain.ContinuousDomain")
_stub.ContinuousDomain = type("ContinuousDomain", (), {})
sys.modules["src.environments.Domain.ContinuousDomain"] = _stub

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from src.bandits.LGPUCB import LGPUCB  # noqa: E402
from src.duellingBandits.acquisition_functions import max_min_lcb  # noqa: E402
from src.environments.Domain.DiscreteDomain import DiscreteDomain  # noqa: E402
from src.utils.kernels import RBFKernel  # noqa: E402

# (function, 2-D domain) matched to their Appendix D. Matyas/Eggholder are omitted
# only because they are not in our optimization_test_functions module; the five here
# span their smooth (Branin, Rosenbrock) and rugged (Ackley, Holder, Michalewicz)
# groups, which is enough to validate the adapter.
FUNCTIONS = {
    "Branin":       (braninmodif,          [(-5.0, 10.0), (0.0, 15.0)]),
    "Ackley":       (ackley,               [(-5.0, 5.0), (-5.0, 5.0)]),
    "Hoelder":      (holder,               [(-10.0, 10.0), (-10.0, 10.0)]),
    "Michalewicz":  (michalewicz_utility,  [(0.0, np.pi), (0.0, np.pi)]),
    "Rosenbrock":   (rosen,                [(-5.0, 10.0), (-5.0, 10.0)]),
}

# Paper Table 1, MaxMinLCB column (mean +/- standard error, T=2000, 20 seeds).
PAPER = {
    "Branin": (104, 13), "Ackley": (56, 2), "Hoelder": (141, 26),
    "Michalewicz": (138, 14), "Rosenbrock": (27, 4),
}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def build_mesh(func, bounds, num_arms):
    """Return (features, scaled_utility) for a uniform mesh of arms.

    Features are the RAW meshgrid coordinates, matching their pipeline
    (domain_feature_generator.meshgrid produces raw coordinates and the shipped
    configs pair those with RBF length_scale=1.0, i.e. ~0.07-0.1 of each domain's
    width). Normalizing the features and then using length_scale=1.0 would make the
    kernel span the whole domain and destroy arm-to-arm resolution.
    """
    dim = len(bounds)
    side = int(round(num_arms ** (1.0 / dim)))
    axes = [np.linspace(lo, hi, side) for lo, hi in bounds]
    grid = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=-1)
    raw = np.asarray(func(grid)).ravel()
    scaled = 6.0 * (raw - raw.min()) / (raw.max() - raw.min()) - 3.0  # -> [-3, 3]
    return grid.astype(np.float32), scaled


def run_one_trial(rep_seed, func_name, iters, num_arms, length_scale, checkpoints,
                  use_candidate_set=False, lam=0.25, variance=0.1, rkhs_norm_ub=2.0):
    func, bounds = FUNCTIONS[func_name]
    rng_np = np.random.default_rng(rep_seed)
    feats, scaled = build_mesh(func, bounds, num_arms)
    n_arms = len(scaled)
    x_star = int(np.argmax(scaled))
    horizon = iters

    domain = DiscreteDomain.create(num_elements=n_arms, features=jnp.asarray(feats))
    base_kernel = RBFKernel(variance=variance, length_scale=length_scale)
    estimator = LGPUCB.create(domain=domain, rkhs_norm_ub=rkhs_norm_ub, horizon=horizon,
                              solver={"name": "LBFGS", "args": {}}, duelling=True)
    rng = jax.random.PRNGKey(rep_seed)
    rng, _rng = jax.random.split(rng)
    params = estimator.default_params.replace(
        kernel=base_kernel, lambda_=lam, beta=1.0, delta=0.1,
        nll_regularization_penalty=5.0)
    params = estimator.reset(_rng, params)

    K_arms = base_kernel.cross_covariance(domain.feature_matrix, domain.feature_matrix)
    K_diag = jnp.diag(K_arms)
    self_gram = K_diag[:, None] + K_diag[None, :] - 2.0 * K_arms
    rho2 = estimator.kappa * lam
    K_arms_np = np.asarray(K_arms)
    fit_alpha = jax.jit(lambda key, p: estimator._update_alpha(key, p)[0])

    @jax.jit
    def estimate(params, arm_idx):
        a, b = arm_idx[:, 0], arm_idx[:, 1]
        used = ~jnp.isnan(params.rewards)
        Ka, Kb = K_arms[a], K_arms[b]
        cross = Ka[:, :, None] + Kb[:, None, :] - Ka[:, None, :] - Kb[:, :, None]
        cross = jnp.where(used[:, None, None], cross, 0.0)
        posterior_mean = jax.nn.sigmoid(jnp.nansum(cross * params.alpha[:, None, None], axis=0))
        K_filled_0 = jnp.where(jnp.isnan(params.gram_matrix), 0.0, params.gram_matrix)
        L = jnp.linalg.cholesky(K_filled_0 + rho2 * jnp.eye(horizon))
        L = L - jnp.where(jnp.isnan(params.rewards), jnp.sqrt(rho2), 0.0)
        v = jax.scipy.linalg.solve_triangular(L, cross.reshape(horizon, -1), lower=True)
        posterior_var = self_gram - jnp.nansum(v ** 2, axis=0).reshape(n_arms, n_arms)
        return posterior_mean, posterior_var

    @jax.jit
    def select_pair(key, posterior_mean, posterior_var, beta):
        arm1, arm2, _ = max_min_lcb(key, posterior_mean, posterior_var, beta,
                                    acquisition_info={}, use_candidate_set=use_candidate_set)
        return arm1, arm2

    arm_idx = np.zeros((horizon, 2), dtype=np.int32)

    def update(key, params, ia, ib, feedback):
        ctr = int(params.ctr)
        arm_idx[ctr] = (ia, ib)
        a, b = arm_idx[:, 0], arm_idx[:, 1]
        row = K_arms_np[a, ia] + K_arms_np[b, ib] - K_arms_np[a, ib] - K_arms_np[b, ia]
        gram = params.gram_matrix.at[ctr, :].set(row).at[:, ctr].set(row)
        params = params.replace(
            arms=params.arms.at[ctr].set(jnp.array([ia, ib], dtype=params.arms.dtype)),
            rewards=params.rewards.at[ctr].set(feedback), gram_matrix=gram, ctr=ctr + 1)
        return fit_alpha(key, params)

    def duel_regret(ia, ib):  # per-step dueling regret vs the best arm
        return 0.5 * ((_sigmoid(scaled[x_star] - scaled[ia]) - 0.5)
                      + (_sigmoid(scaled[x_star] - scaled[ib]) - 0.5))

    cum = 0.0
    curve = {}
    beta = 1.0
    for t in range(iters):
        if t == 0:  # random first query (acquisition degenerate at ctr=0)
            ia, ib = rng_np.choice(n_arms, size=2, replace=False)
            ia, ib = int(ia), int(ib)
        else:
            rng, key_sel = jax.random.split(rng)
            pm, pv = estimate(params, jnp.asarray(arm_idx))
            a1, a2 = select_pair(key_sel, pm, pv, beta)
            ia, ib = int(a1), int(a2)
        p = _sigmoid(scaled[ia] - scaled[ib])
        y = float(rng_np.binomial(1, p))
        if ia != ib:
            rng, key_up = jax.random.split(rng)
            params = update(key_up, params, ia, ib, y)
        cum += float(duel_regret(ia, ib))
        if (t + 1) in checkpoints:
            curve[t + 1] = cum
    curve[iters] = cum
    return curve


def _worker(args):
    try:
        return run_one_trial(*args)
    except Exception as exc:
        print(f"seed {args[0]} {args[1]} failed: {exc}", file=sys.stderr, flush=True)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--functions", nargs="+", default=list(FUNCTIONS))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--num-arms", type=int, default=100)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=0.25)
    parser.add_argument("--variance", type=float, default=0.1)
    parser.add_argument("--rkhs-norm-ub", type=float, default=2.0)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--use-candidate-set", action="store_true",
                        help="Restrict the follower to plausible maximizers M_t (Algorithm 1).")
    parser.add_argument("--checkpoints", default="200,500,1000,2000")
    args = parser.parse_args()
    checkpoints = sorted({int(c) for c in args.checkpoints.split(",")})

    rows = []
    for fname in args.functions:
        t0 = time.time()
        jobs = [(s, fname, args.iters, args.num_arms, args.length_scale, checkpoints,
                 args.use_candidate_set, args.lam, args.variance, args.rkhs_norm_ub)
                for s in range(args.seeds)]
        if args.jobs > 1:
            with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
                res = [r for r in pool.map(_worker, jobs) if r is not None]
        else:
            res = [r for r in (_worker(j) for j in jobs) if r is not None]
        finals = np.array([r[args.iters] for r in res])
        se = finals.std() / np.sqrt(len(finals))
        pm, ps = PAPER.get(fname, (np.nan, np.nan))
        rows.append((fname, pm, ps, finals.mean(), se, len(finals), res))
        print(f"  {fname}: ours R^D({args.iters})={finals.mean():.0f}+/-{se:.0f} "
              f"paper={pm}+/-{ps}  n={len(finals)}  ({time.time()-t0:.0f}s)",
              file=sys.stderr, flush=True)

    print(f"\n# MaxMinLCB Table 1 replication (native config, T={args.iters}, "
          f"{args.seeds} seeds, {args.num_arms} arms)\n")
    print("Cumulative dueling regret R^D(T), mean +/- standard error.\n")
    print("| Function | paper Table 1 | ours (native repro) |")
    print("|---|---|---|")
    for fname, pm, ps, m, se, n, _ in rows:
        paper = f"{pm} ± {ps}" if not np.isnan(pm) else "--"
        print(f"| {fname} | {paper} | {m:.0f} ± {se:.0f} |")
    # regret curve (checkpoints) to show sublinear growth / early plateau
    print("\nCumulative dueling regret at checkpoints (mean over seeds):\n")
    print("| Function | " + " | ".join(f"T={c}" for c in checkpoints) + " |")
    print("|" + "---|" * (len(checkpoints) + 1))
    for fname, pm, ps, m, se, n, res in rows:
        cells = [f"{np.mean([r[c] for r in res]):.0f}" for c in checkpoints]
        print(f"| {fname} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
