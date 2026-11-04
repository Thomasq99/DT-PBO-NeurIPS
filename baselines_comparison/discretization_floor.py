"""Quantify how much of MaxMinLCB's regret is due to its finite arm set.

MaxMinLCB requires a discrete arm set, so it cannot beat the best arm available to
it. This reports, per benchmark, the regret of the best arm in the set (the
"discretization floor") next to MaxMinLCB's achieved final regret. A method sitting
at its floor has converged and is limited by discretization, not by the algorithm.

Run:  ~/miniconda3/envs/maxminlcb_cmp/bin/python discretization_floor.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import (
    N_INITIAL, N_REPETITIONS, get_problem,
    generate_initial_pairs, eval_utility_batch,
)
from run_maxminlcb import build_arms

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "experimental_results", "MaxMinLCB_results", "regret")

FUNCTIONS = [
    ("Branin2D", "Branin 2D", -0.397887, 100),
    ("Levy2D", "Levy 2D", 0.0, 100),
    ("Holder2D", "Holder 2D", 19.2085, 100),
    ("DeJong2D", "De Jong N.5 2D", -0.9980, 100),
    ("Rosenbrock5D", "Rosenbrock 5D", 0.0, 200),
    ("Michalewicz5D", "Michalewicz 5D", 4.687658, 200),
    ("Schwefel5D", "Schwefel 5D", 5.6876582, 200),
    ("hart6D", "Hartmann 6D", 3.32237, 200),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=int, default=None,
                        help="Override the arm count (e.g. 400 for the fair sweep).")
    args = parser.parse_args()

    rows = []
    for token, display, optimum, default_arms in FUNCTIONS:
        num_arms = args.arms or default_arms
        problem = get_problem(token)
        floors = []
        for seed in range(N_REPETITIONS):
            np.random.seed(seed)
            pairs = generate_initial_pairs(problem["bounds"], N_INITIAL, seed=seed)
            arms_raw, _ = build_arms(problem, pairs, num_arms, seed)
            best_in_set = np.max(eval_utility_batch(problem["utility_func"], arms_raw))
            floors.append(abs(optimum - best_in_set))
        floor_mean = float(np.mean(floors))

        path = os.path.join(BASE, f"results_MaxMinLCB_{token}_arms={num_arms}_noise=0.0.csv")
        if os.path.exists(path):
            df = -1.0 * pd.read_csv(path)
            achieved = float(np.abs(optimum - df).iloc[:, -1].mean())
        else:
            achieved = float("nan")
        gap = achieved - floor_mean
        pct = 100.0 * floor_mean / achieved if achieved else float("nan")
        rows.append((display, num_arms, floor_mean, achieved, gap, pct))

    print("| Function | Arms | Discretization floor | MaxMinLCB final regret | "
          "Algorithmic gap | Floor as % of regret |")
    print("|---|---|---|---|---|---|")
    for display, arms, floor, achieved, gap, pct in rows:
        print(f"| {display} | {arms} | {floor:.3g} | {achieved:.3g} | {gap:.3g} | {pct:.0f}% |")


if __name__ == "__main__":
    main()
