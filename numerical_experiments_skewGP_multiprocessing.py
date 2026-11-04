# NOTE that this python file needs a different virtual environment than the others.
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import multiprocessing as mp
import pandas as pd
import time
import numpy as np
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from scipy.stats import qmc
from src.preferential_bayesian_opt import PreferentialBO_HallucinationBeliever # install via pip install git+https://github.com/CyberAgentAILab/preferentialBO.git
import GPy
from optimization_test_functions import dejong5, holder, levy_nD, michalewicz_utility, rosen, hart6_not_scaled, braninmodif, schwefel
from utils import estimate_median_gap


def generate_initial_comparisons(bounds, n_comparisons_initial, seed):
    n_dims = len(bounds)
    sampler = qmc.LatinHypercube(d=n_dims, seed=seed)
    samples = sampler.random(n=2 * n_comparisons_initial)
    lower_bounds, upper_bounds = zip(*bounds)
    scaled_samples = qmc.scale(samples, lower_bounds, upper_bounds)
    np.random.shuffle(scaled_samples)
    return scaled_samples.reshape(n_comparisons_initial, 2, n_dims)


def get_comparison_outcome(pair, utility_func, noise_level):
    pA, pB = np.asarray(pair[0]), np.asarray(pair[1])
    uA_noisy = utility_func(pA) + np.random.normal(0, noise_level)
    uB_noisy = utility_func(pB) + np.random.normal(0, noise_level)
    return (pA, pB) if uA_noisy > uB_noisy else (pB, pA)


def run_one_trial(trial_id, problem, variables, constants):
    print(f"[Seed {trial_id}]; problem {problem['name']} with variables: {variables}")
    np.random.seed(trial_id)

    kernel_name  = variables.get('KERNEL', 'RBF')
    noise_level  = variables.get('NOISE_LEVEL', 0.0)
    n_initial    = constants['N_INITIAL']
    num_iterations = constants['NUM_ITERATIONS']
    model        = constants['MODEL']

    if kernel_name == 'RBF':
        kernel = GPy.kern.RBF(input_dim=problem["dim"], ARD=True)
    elif kernel_name == 'Matern(32)':
        kernel = GPy.kern.Matern32(input_dim=problem["dim"], ARD=True)
    elif kernel_name == 'Matern(52)':
        kernel = GPy.kern.Matern52(input_dim=problem["dim"], ARD=True)
    elif kernel_name == 'Matern(12)':
        kernel = GPy.kern.Exponential(input_dim=problem["dim"], ARD=True)
    else:
        raise ValueError(f"{kernel_name} not implemented as kernel")

    kernel_lengthscale_bounds = np.array([[1] * problem["dim"], [10] * problem["dim"]])
    utility_function = problem["utility_func"]
    bounds = problem["bounds"]

    comparisons = generate_initial_comparisons(bounds=bounds, n_comparisons_initial=n_initial, seed=trial_id)
    comparisons_skew = np.array([])
    for comparison in comparisons:
        winner_loser = np.hstack(get_comparison_outcome(comparison, utility_function, noise_level))
        comparisons_skew = np.vstack((comparisons_skew, winner_loser)) if comparisons_skew.size else winner_loser

    all_initial_points = comparisons.reshape(-1, comparisons.shape[-1])
    current_max = max(float(np.atleast_1d(utility_function(pt))[0]) for pt in all_initial_points)
    start_time = time.time()

    optimizer = PreferentialBO_HallucinationBeliever(
        # Left d (=2) columns and right d columns express winners and losers, respectively.
        X=comparisons_skew,
        x_bounds=np.array(list(zip(*bounds))),
        kernel=kernel,
        kernel_bounds=kernel_lengthscale_bounds,
        noise_std=0.05,
        GPmodel=model["model_name"],
    )
    # marginal likelihood maximization using Laplace approximation
    optimizer.GPmodel.model_selection()

    iterations_vals = []
    cum_time_lst = [time.time() - start_time]
    ten_it_time = time.time()

    for i in range(num_iterations):
        x1, x2 = optimizer.next_input(first_acq=model["first_acq"], second_acq=model["second_acq"])
        y_x1, y_x2 = utility_function(x1)[0], utility_function(x2)[0]
        y_x1_noisy = y_x1 + np.random.normal(0, noise_level) if noise_level > 0 else y_x1
        y_x2_noisy = y_x2 + np.random.normal(0, noise_level) if noise_level > 0 else y_x2
        if y_x1_noisy > y_x2_noisy:
            optimizer.update(X_win=x1, X_loo=x2)
        else:
            optimizer.update(X_win=x2, X_loo=x1)
        true_winner = max(y_x1, y_x2)

        if (i + 1) % 10 == 0:
            optimizer.GPmodel.model_selection()
            print(f"finished iteration {i-8}-{i+1} in {time.time() - ten_it_time:.1f}s")
            ten_it_time = time.time()

        if true_winner > current_max:
            current_max = true_winner

        iterations_vals.append(-1 * current_max)
        cum_time_lst.append(time.time() - start_time)

    print(f"Time taken for trial {trial_id}: {time.time() - start_time:.2f} seconds")
    return iterations_vals, cum_time_lst


def _run_one_trial_worker(trial_id, problem, variables, constants):
    start_time = time.time()
    try:
        iterations_vals, cum_time_lst = run_one_trial(
            trial_id=trial_id,
            problem=problem,
            variables=variables,
            constants=constants,
        )
        return {
            "seed": trial_id,
            "regret": iterations_vals,
            "time_history": cum_time_lst,
            "wall_time": time.time() - start_time,
            "error": None,
        }
    except Exception as exc:
        return {
            "seed": trial_id,
            "regret": None,
            "time_history": None,
            "wall_time": time.time() - start_time,
            "error": str(exc),
        }


def _get_mp_context():
    available_methods = mp.get_all_start_methods()
    method = "fork" if "fork" in available_methods else "spawn"
    return mp.get_context(method)


def run_one_experiment(problem, constants, variables, results_dir, save_time=True):
    problem_name = problem['name']
    kernel       = variables.get('KERNEL', 'RBF')
    noise        = variables.get('NOISE_LEVEL', 0.0)
    requested_workers = variables.get('N_JOBS')
    default_workers = min(constants['N_REPETITIONS'], max(1, os.cpu_count() or 1))
    max_workers = default_workers if requested_workers is None else max(1, int(requested_workers))
    max_workers = min(max_workers, constants['N_REPETITIONS'])

    csv_regret = f"{results_dir}/regret/results_skewGP_HB_EI_{problem_name}_kernel={kernel}_noise={noise}.csv"
    csv_time   = f"{results_dir}/time/time_skewGP_HB_EI_{problem_name}_kernel={kernel}_noise={noise}.csv"

    if os.path.exists(csv_regret):
        print(f"Experiment already ran, skipping {problem_name}, {variables}")
        return

    print(f"\n{'='*80}\nSTARTING PROBLEM: {problem_name}\n{'='*80}")
    successful_trials = []
    current_seed = 0
    total_repetitions = constants['N_REPETITIONS']
    mp_context = _get_mp_context()

    print(f"Running {problem_name} with {max_workers} worker(s).")

    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
        futures = {}

        while len(futures) < max_workers and len(successful_trials) + len(futures) < total_repetitions:
            print(
                f"\nSubmitting trial {len(successful_trials) + len(futures) + 1}/{total_repetitions} "
                f"for {problem_name} (seed={current_seed})..."
            )
            future = executor.submit(
                _run_one_trial_worker,
                current_seed,
                problem,
                variables,
                constants,
            )
            futures[future] = current_seed
            current_seed += 1

        while futures and len(successful_trials) < total_repetitions:
            done, _ = wait(list(futures.keys()), return_when=FIRST_COMPLETED)
            for future in done:
                seed = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "seed": seed,
                        "regret": None,
                        "time_history": None,
                        "wall_time": np.nan,
                        "error": str(exc),
                    }

                if result["error"] is None:
                    successful_trials.append(
                        (result["seed"], result["regret"], result["time_history"])
                    )
                    print(
                        f"Trial {len(successful_trials)}/{total_repetitions} completed "
                        f"in {result['wall_time']:.2f}s (seed={seed})."
                    )
                else:
                    print(f"Trial seed={seed} failed: {result['error']}. Trying next seed...")

                while len(futures) < max_workers and len(successful_trials) + len(futures) < total_repetitions:
                    print(
                        f"\nSubmitting trial {len(successful_trials) + len(futures) + 1}/{total_repetitions} "
                        f"for {problem_name} (seed={current_seed})..."
                    )
                    future = executor.submit(
                        _run_one_trial_worker,
                        current_seed,
                        problem,
                        variables,
                        constants,
                    )
                    futures[future] = current_seed
                    current_seed += 1

    successful_trials.sort(key=lambda item: item[0])
    all_results = [result for _, result, _ in successful_trials]
    all_times = [time_history for _, _, time_history in successful_trials]

    trials_df = pd.DataFrame(all_results, columns=np.arange(constants["NUM_ITERATIONS"]))
    trials_df.to_csv(csv_regret, index=False)

    if save_time:
        time_df = pd.DataFrame(all_times, columns=np.arange(constants["NUM_ITERATIONS"] + 1))
        time_df.to_csv(csv_time, index=False)


if __name__ == "__main__":
    CONSTANTS = {
        'NUM_ITERATIONS': 200,
        'N_INITIAL': 20,
        'N_REPETITIONS': 20,
        'MODEL': {"model_name": "Gibbs", "first_acq": "current_best", "second_acq": "EI"},
    }

    synthetic_benchmarks = [
        {"name": "Levy2D",        "dim": 2, "bounds": [(-10, 10), (-10, 10)],                 "utility_func": levy_nD},
        {"name": "Rosenbrock5D",  "dim": 5, "bounds": [*[(-5, 10)] * 5],                      "utility_func": rosen},
        {"name": "Michalewicz5D", "dim": 5, "bounds": [*[(0, np.pi)] * 5],                    "utility_func": michalewicz_utility},
        {"name": "hart6D",        "dim": 6, "bounds": [*[(0, 1)] * 6],                        "utility_func": hart6_not_scaled},
        {"name": "Schwefel5D",    "dim": 5, "bounds": [*[(-500, 500)] * 5],                   "utility_func": schwefel},
        {"name": "Branin2D",      "dim": 2, "bounds": [(-5, 10), (0, 15)],                    "utility_func": braninmodif},
        {"name": "Holder2D",      "dim": 2, "bounds": [(-10, 10), (-10, 10)],                 "utility_func": holder},
        {"name": "DeJong2D",      "dim": 2, "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "utility_func": dejong5},
    ]

    results_dir = "./experimental_results/skewGP_results"
    os.makedirs(os.path.join(results_dir, "regret"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "time"),   exist_ok=True)

    # Regular experiments — synthetic benchmarks
    for problem in synthetic_benchmarks:
        for noise_ratio in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
            m = estimate_median_gap(problem["utility_func"], dim=problem["dim"], bounds=problem["bounds"])
            noise = round(noise_ratio * m / np.sqrt(2), 2)
            for kernel in ['RBF', 'Matern(12)', 'Matern(32)', 'Matern(52)']:
                run_one_experiment(problem=problem,
                                   constants=CONSTANTS,
                                   variables={'KERNEL': 'RBF' if noise_ratio != 0.0 else kernel, 'NOISE_LEVEL': noise},
                                   results_dir=results_dir,
                                   save_time=True if kernel == 'RBF' else False)


    # Varying dimensions — Levy only (only function with skewGP dimension results)
    varying_dimensions = [
        {"name": f"Levy{dim}D", "dim": dim, "bounds": [*[(-10, 10)] * dim], "utility_func": levy_nD}
        for dim in range(3, 16)]
    varying_dimensions += [
        {"name": f"Schwefel{dim}D", "dim": dim, "bounds": [*[(-500, 500)] * dim], "utility_func": schwefel} for
        dim in range(2, 16, 1)]
    varying_dimensions += [
        {"name": f"Rosenbrock{dim}D", "dim": dim, "bounds": [*[(-5, 10)] * dim], "utility_func": rosen} for
        dim in range(2, 16, 1)]
    varying_dimensions += [
        {"name": f"Michalewicz{dim}D", "dim": dim, "bounds": [*[(0, np.pi)] * dim], "utility_func": michalewicz_utility}
        for
        dim in range(2, 16, 1)]

    for problem in varying_dimensions:
        run_one_experiment(problem=problem,
                           constants=CONSTANTS,
                           variables={'KERNEL': 'RBF', 'NOISE_LEVEL': 0.0},
                           results_dir=results_dir,
                           save_time=False)
