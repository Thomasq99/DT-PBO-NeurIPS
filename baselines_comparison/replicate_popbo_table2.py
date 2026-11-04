"""Replicate Table 2 of the POP-BO paper (Xu et al., ICML 2024) with our adapter.

Their Table 2 reports "suboptimality for the final reported solution after 30 steps,
mean +/- std over 30 runs with random starting points". Two conventions there differ
from our main comparison and must both be matched:

1. UNITS. Section 6.2: the test functions "are divided by the standard deviation of
   samples over a grid". Their regret is therefore in standard-deviation units,
   whereas our CSVs store raw utility. regret_std = regret_raw / grid_std.
2. METRIC. Appendix P: "we report the point that maximizes the minimum norm maximum
   likelihood estimator f^MLE" -- i.e. POPBO.best_x_estim_method='max_mle', a
   *recommendation* the algorithm makes from its own model. Our main comparison
   instead uses best-true-utility-among-evaluated-points, which is an oracle
   quantity and is a lower bound on any recommendation-based regret.

This script reports both, so the paper's numbers can be checked directly.

    ~/miniconda3/envs/popbo_cmp/bin/python replicate_popbo_table2.py --jobs 30
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import get_problem, comparison_outcome
from run_popbo import build_popbo_config, POPBO, NATIVE_HPARAMS

# Paper Table 2, POP-BO column (mean +/- std over 30 runs, 30 steps).
PAPER = {
    ("Branin2D", "Branin"): (0.31, 0.29),
    ("Holder2D", "Holder Table"): (1.22, 1.01),
    # Their Levy13 is NOT our Levy function, only the same box. Indicative only.
    ("Levy2D", "Levy13 (different fn!)"): (0.35, 0.31),
}


def run_one_trial(rep_seed, problem_name, budget, hparams):
    """One POP-BO run in the paper's own configuration.

    Returns (native_regret, oracle_regret), both in standard-deviation units:
      native  = opt - obj(argmax of the min-norm MLE)   <- the paper's Table 2 metric
      oracle  = opt - max obj over all evaluated points <- our main-comparison metric
    """
    sys.stdout = open(os.devnull, "w")  # POPBO prints per query
    problem = get_problem(problem_name)
    np.random.seed(rep_seed)

    config = build_popbo_config(problem, grid_seed=rep_seed, hparams=hparams)
    obj, opt_val = config["obj"], config["opt_val"]
    optimizer = POPBO(config, do_presolve=True, solver="ipopt", y_lb=-3, y_ub=3)
    optimizer.best_x_estim_method = "max_mle"  # the paper's reporting rule (default)

    lows = np.array([b[0] for b in config["bounds"]])
    highs = np.array([b[1] for b in config["bounds"]])
    x_prime = list(np.random.uniform(lows, highs))
    best_obj = obj(x_prime)

    for _ in range(budget):
        x = optimizer.query_new_point(x_prime)
        x = list(np.clip(np.asarray(x, dtype=float).ravel(), lows, highs))
        one = comparison_outcome(problem["utility_func"], x, x_prime, 0.0)
        optimizer.add_new_data(x_prime, x, one)
        best_obj = max(best_obj, obj(x))
        x_prime = x

    # add_new_data() records the recommendation *before* appending the new duel, so
    # after `budget` comparisons the list is one short; this call records the final one.
    optimizer.updated_estim_best_x()
    native = float(opt_val - optimizer.estimated_best_x_val_list[-1])
    oracle = float(opt_val - best_obj)
    return native, oracle


def _worker(args):
    try:
        return run_one_trial(*args)
    except Exception as exc:
        print(f"seed {args[0]} failed: {exc}", file=sys.stderr, flush=True)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=30)
    args = parser.parse_args()

    rows = []
    for (token, label), (pm, ps) in PAPER.items():
        for hparams in ["default", "native"]:
            if hparams == "native" and token not in NATIVE_HPARAMS:
                continue
            jobs = [(s, token, args.budget, hparams) for s in range(args.seeds)]
            with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
                res = [r for r in pool.map(_worker, jobs) if r is not None]
            nat = np.array([r[0] for r in res])
            ora = np.array([r[1] for r in res])
            rows.append((label, hparams, nat.mean(), nat.std(), ora.mean(), ora.std(),
                         pm, ps, len(res)))
            print(f"  done {label} [{hparams}]  n={len(res)}", file=sys.stderr, flush=True)

    print("# POP-BO paper Table 2 replication (30 comparisons, no init, "
          f"{args.seeds} seeds)\n")
    print("All values in standard-deviation units (regret / grid std), as in the paper.\n")
    print("| Function | hyperparams | paper Table 2 | ours (paper's MLE metric) | "
          "ours (oracle best-so-far) |")
    print("|---|---|---|---|---|")
    for label, hp, nm, ns, om, os_, pm, ps, n in rows:
        print(f"| {label} | {hp} | {pm:.2f} ± {ps:.2f} | {nm:.2f} ± {ns:.2f} | "
              f"{om:.2f} ± {os_:.2f} |")
    print("\nThe oracle column is a lower bound on the MLE column by construction: the")
    print("recommended point is one of the evaluated points, so it can only be worse")
    print("than the best evaluated point.")


if __name__ == "__main__":
    main()
