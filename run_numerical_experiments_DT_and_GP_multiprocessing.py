import os
import multiprocessing as mp
import pandas as pd
import time
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from bayesian_optimization_gp import PreferenceBOOptimizer
from bayesian_optimization_loop import OptimizationLoopWrapper
from optimization_test_functions import dejong5, holder, levy_nD, michalewicz_utility, rosen, hart6_not_scaled, braninmodif, schwefel
from PC_BDT import BayesianPairwiseTree
from utils import numpy_to_torch_utility, estimate_median_gap

def run_one_trial_GP(rep_seed, problem, variables, constants):
    print(f"[Seed {rep_seed}]; problem {problem} with variables: {variables}")
    noise = variables.get('NOISE_LEVEL', 0.0)
    kernel = variables.get('KERNEL', 'RBF')
    NUM_ITERATIONS = constants['NUM_ITERATIONS']
    N_INITIAL = constants['N_INITIAL']
    DTYPE = constants['DTYPE']
    np.random.seed(rep_seed)
    torch.manual_seed(rep_seed)

    gp_utility_func = numpy_to_torch_utility(problem["utility_func"])
    torch_bounds = torch.tensor(list(zip(*problem["bounds"])), dtype=DTYPE)
    gp_optimizer = PreferenceBOOptimizer(
        utility_func=gp_utility_func,
        dim=problem["dim"],
        bounds=torch_bounds,
        noise=noise,
        q=2, n_comp_initial=N_INITIAL,
        algos=["EUBO"],
        kernel = kernel,
        seed=rep_seed,
    )
    gp_results, gp_time = gp_optimizer.run_optimization(num_batches=NUM_ITERATIONS)
    gp_trajectory = -np.array(gp_results["EUBO"][0])
    return gp_trajectory[1:], gp_time


def _configure_gp_worker():
    torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Torch only allows configuring interop threads before parallel work starts.
            pass


def _run_one_trial_GP_worker(rep_seed, problem, variables, constants):
    _configure_gp_worker()
    start_time = time.time()
    try:
        gp_trajectory, gp_time = run_one_trial_GP(
            rep_seed=rep_seed,
            problem=problem,
            constants=constants,
            variables=variables,
        )
        return {
            "seed": rep_seed,
            "trajectory": gp_trajectory,
            "time_history": gp_time,
            "wall_time": time.time() - start_time,
            "error": None,
        }
    except Exception as exc:
        return {
            "seed": rep_seed,
            "trajectory": None,
            "time_history": None,
            "wall_time": time.time() - start_time,
            "error": str(exc),
        }


def _get_mp_context():
    available_methods = mp.get_all_start_methods()
    method = "fork" if "fork" in available_methods else "spawn"
    return mp.get_context(method)


def run_one_experiment_GP(problem, constants, variables, results_dir, save_time=True):
    problem_name = problem['name']
    kernel = variables.get('KERNEL', 'RBF')
    noise = variables.get('NOISE_LEVEL', 0.0)
    requested_workers = variables.get('N_JOBS')
    default_workers = min(constants['N_REPETITIONS'], max(1, os.cpu_count() or 1))
    max_workers = default_workers if requested_workers is None else max(1, int(requested_workers))
    max_workers = min(max_workers, constants['N_REPETITIONS'])
    csv_filename = f"{results_dir}/regret/results_GP_EUBO_{problem_name}_kernel={kernel}_noise={noise}.csv"
    csv_filename_time = f"{results_dir}/time/time_GP_EUBO_{problem_name}_kernel={kernel}_noise={noise}.csv"
    
    if os.path.exists(csv_filename):
        print("Experiment already ran, skipping ...")
    else:
        print(f"Running GP experiment {problem_name} with {max_workers} worker(s).")
        successful_trials = []
        current_seed = 0
        total_repetitions = constants['N_REPETITIONS']
        mp_context = _get_mp_context()

        with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
            futures = {}

            while len(futures) < max_workers and len(successful_trials) + len(futures) < total_repetitions:
                print(
                    f"\nSubmitting trial {len(successful_trials) + len(futures) + 1}/{total_repetitions} "
                    f"for {problem_name} (seed={current_seed})..."
                )
                future = executor.submit(
                    _run_one_trial_GP_worker,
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
                            "trajectory": None,
                            "time_history": None,
                            "wall_time": np.nan,
                            "error": str(exc),
                        }
                    if result["error"] is None:
                        successful_trials.append(
                            (result["seed"], result["trajectory"], result["time_history"])
                        )
                        print(
                            f"Trial {len(successful_trials)}/{total_repetitions} completed "
                            f"in {result['wall_time']:.2f} seconds (seed={seed})."
                        )
                    else:
                        print(
                            f"Trial with seed={seed} failed immediately after initial point sampling: "
                            f"{result['error']}. Trying next seed..."
                        )

                    while len(futures) < max_workers and len(successful_trials) + len(futures) < total_repetitions:
                        print(
                            f"\nSubmitting trial {len(successful_trials) + len(futures) + 1}/{total_repetitions} "
                            f"for {problem_name} (seed={current_seed})..."
                        )
                        future = executor.submit(
                            _run_one_trial_GP_worker,
                            current_seed,
                            problem,
                            variables,
                            constants,
                        )
                        futures[future] = current_seed
                        current_seed += 1

        successful_trials.sort(key=lambda item: item[0])
        GP_results = [trajectory for _, trajectory, _ in successful_trials]
        GP_time = [time_history for _, _, time_history in successful_trials]

        # Convert the list of lists into a DataFrame
        trials_df = pd.DataFrame(GP_results, columns=np.arange(constants["NUM_ITERATIONS"]))
        # Save the DataFrame to a CSV file
        trials_df.to_csv(csv_filename, index=False)
        if save_time:
            time_df = pd.DataFrame(GP_time, columns=np.arange(constants["NUM_ITERATIONS"] + 1))
            time_df.to_csv(csv_filename_time, index=False)


def run_one_trial_DT(rep_seed, problem, variables, constants):
    print(f"[Seed {rep_seed}]; problem {problem} with variables: {variables}")
    NUM_ITERATIONS = constants['NUM_ITERATIONS']
    N_INITIAL = constants['N_INITIAL']
    noise_prior_ratio = variables.get('NOISE_PRIOR_RATIO', 1/4)
    noise_level = variables.get('NOISE_LEVEL', 0.0)
    acquisition_function = variables.get('ACQUISITION_FUNCTION', 'EUBO')
    likelihood = variables.get('LIKELIHOOD', 'probit')
    np.random.seed(rep_seed)
    torch.manual_seed(rep_seed)

    dt_utility_func = problem["utility_func"]

    base_tree = BayesianPairwiseTree(bounds=problem["bounds"],
                                     noise_prior_ratio=noise_prior_ratio,
                                     likelihood=likelihood)

    optimizer = OptimizationLoopWrapper(
        tree=base_tree,
        utility_func=dt_utility_func,
        noise_level=noise_level,
        n_comparisons_initial=N_INITIAL,
        acquisition_function=acquisition_function,
        seed=rep_seed,
    )
    optimizer.run_optimization(
        n_iterations=NUM_ITERATIONS,
        acquisition_params={},
        verbose=False
    )

    # Extract DT trajectory
    dt_trajectory = np.zeros(NUM_ITERATIONS)
    full_history = optimizer.comparison_history
    time_history = optimizer.time_history

    # start tracking performance AFTER the first AF asked a question
    for i in range(NUM_ITERATIONS):
        current_slice = full_history[:N_INITIAL + i + 1]
        if not current_slice: continue
        points = np.unique(np.array([p for c in current_slice for p in c]), axis=0)
        dt_trajectory[i] = np.min(-dt_utility_func(points))

    return list(dt_trajectory), list(time_history)


def run_one_experiment_DT(problem, constants, variables, results_dir_DT, save_time=True):
    problem_name = problem['name']
    ratio = variables.get('NOISE_PRIOR_RATIO', 1/4)
    noise_level = variables.get('NOISE_LEVEL', 0.0)
    af = variables.get('ACQUISITION_FUNCTION', 'EUBO')
    likelihood = variables.get('LIKELIHOOD', 'probit')
    csv_filename = f"{results_dir_DT}/regret/results_DT_{af}_{likelihood}_{problem_name}_ratio={ratio}_noise={noise_level}.csv"
    csv_filename_time = f"{results_dir_DT}/time/time_DT_{af}_{likelihood}_{problem_name}_ratio={ratio}_noise={noise_level}.csv"

    if os.path.exists(csv_filename):
        print("Experiment already ran, skipping ...")
    else:
        print("Running experiment", problem)
        DT_results = []
        DT_time = []
        for j in range(constants['N_REPETITIONS']):
            print(f"\nRunning trial {j + 1}/{constants['N_REPETITIONS']} for {problem_name}...")
            start_time = time.time()
            DT_results_trial_j, DT_time_trial_j = run_one_trial_DT(rep_seed=j, problem=problem, variables=variables,
                                                                   constants=constants)
            time_taken = time.time() - start_time
            DT_results.append(DT_results_trial_j)
            DT_time.append(DT_time_trial_j)
            print(f"Trial {j + 1} completed in {time_taken:.2f} seconds.")

        # Convert the list of lists into a DataFrame
        trials_df = pd.DataFrame(DT_results, columns=np.arange(constants["NUM_ITERATIONS"]))
        # Save the DataFrame to a CSV file
        trials_df.to_csv(csv_filename, index=False)

        if save_time:
            time_df = pd.DataFrame(DT_time, columns=np.arange(constants["NUM_ITERATIONS"] + 1))
            time_df.to_csv(csv_filename_time, index=False)


if __name__ == "__main__":
    CONSTANTS = {
        'NUM_ITERATIONS': 200,
        'N_INITIAL': 20,
        'N_REPETITIONS': 20,
        'DTYPE': torch.double,
    }
    # eight synthetic benchmark functions with specified dimensions
    synthetic_benchmarks = [
        {"name": "Levy2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": levy_nD},
        {"name": "Rosenbrock5D", "dim":5, "bounds": [*[(-5, 10)] * 5], "utility_func": rosen},
        {"name": "Michalewicz5D", "dim": 5, "bounds": [*[(0, np.pi)] * 5], "utility_func": michalewicz_utility},
        {"name": "hart6D", "dim": 6, "bounds": [*[(0, 1)] * 6], "utility_func": hart6_not_scaled},
        {"name": "Schwefel5D", "dim": 5, "bounds": [*[(-500, 500)] * 5], "utility_func": schwefel},
        {"name": "Branin2D", "dim": 2, "bounds": [(-5, 10), (0, 15)], "utility_func": braninmodif},
        {"name": "Holder2D", "dim": 2, "bounds": [(-10, 10), (-10, 10)], "utility_func": holder},
        {"name": "DeJong2D", "dim": 2, "bounds": [(-65.536, 65.536), (-65.536, 65.536)], "utility_func": dejong5},
    ]

    results_dir_likelihood_ablation = f"./experimental_results/likelihood_ablation_study"
    os.makedirs(os.path.join(results_dir_likelihood_ablation, "regret"), exist_ok=True)
    os.makedirs(os.path.join(results_dir_likelihood_ablation, "time"), exist_ok=True)

    results_dir_af_ablation = f"./experimental_results/acquisition_ablation_study"
    os.makedirs(os.path.join(results_dir_af_ablation, "regret"), exist_ok=True)
    os.makedirs(os.path.join(results_dir_af_ablation, "time"), exist_ok=True)

    # Acquisition function ablation study
    for problem in synthetic_benchmarks:
        for af in ['EUBO', 'pairwise_expected_improvement', 'pairwise_thompson_sampling', 'MPES', 'random']:
            for noise_ratio in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
                m = estimate_median_gap(problem["utility_func"], dim=problem["dim"], bounds=problem["bounds"])
                noise = round(noise_ratio * m / np.sqrt(2), 2)

                run_one_experiment_DT(problem=problem,
                                      constants=CONSTANTS,
                                      variables={'NOISE_PRIOR_RATIO': 1 / 4, 'NOISE_LEVEL': noise, 'ACQUISITION_FUNCTION': af},
                                      results_dir_DT=results_dir_af_ablation,
                                      save_time=True if noise_ratio == 0.0 else False)

    # Likelihood ablation study
    for problem in synthetic_benchmarks:
        for likelihood in ['probit', 'logistic']:
            run_one_experiment_DT(problem=problem,
                                    constants=CONSTANTS,
                                    variables={'NOISE_PRIOR_RATIO': 1 / 4, 'NOISE_LEVEL': 0.0, 'ACQUISITION_FUNCTION': 'EUBO', 'LIKELIHOOD': likelihood},
                                    results_dir_DT=results_dir_likelihood_ablation,
                                    save_time= False)


    results_dir_DT = f"./experimental_results/DT_results"
    results_dir_GP = f"./experimental_results/GP_results"
    for d in [results_dir_DT, results_dir_GP]:
        os.makedirs(os.path.join(d, "regret"), exist_ok=True)
        os.makedirs(os.path.join(d, "time"), exist_ok=True)

        # regular experiments synthetic benchmarks including varying noise
        for problem in synthetic_benchmarks:
            for noise_ratio in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
                m = estimate_median_gap(problem["utility_func"], dim=problem["dim"], bounds=problem["bounds"])
                noise = round(noise_ratio * m / np.sqrt(2), 2)

                run_one_experiment_DT(problem=problem,
                                      constants=CONSTANTS,
                                      variables={'NOISE_PRIOR_RATIO': 1 / 4, 'NOISE_LEVEL': noise},
                                      results_dir_DT=results_dir_DT,
                                      save_time=True if noise_ratio == 0.0 else False)

                # varying kernels for GP (only vary noise for RBF)
                for kernel in ['RBF', 'Matern(12)', 'Matern(32)', 'Matern(52)']:
                    run_one_experiment_GP(problem=problem,
                                          constants=CONSTANTS,
                                          variables={'KERNEL': 'RBF' if noise_ratio != 0.0 else kernel,
                                                     'NOISE_LEVEL': noise},
                                          results_dir=results_dir_GP,
                                          # other kernels were run on a different machine so we did not save time
                                          save_time=True if kernel == 'RBF' else False)

    # Varying dimensions
    varying_dimensions = [{"name": f"Levy{dim}D", "dim": dim, "bounds": [*[(-10, 10)] * dim], "utility_func": levy_nD} for
                       dim in range(3, 16, 1)]
    varying_dimensions += [{"name": f"Schwefel{dim}D", "dim": dim, "bounds": [*[(-500, 500)] * dim], "utility_func": schwefel} for
                       dim in range(2, 16, 1) if dim != 5]
    varying_dimensions += [{"name": f"Rosenbrock{dim}D", "dim": dim, "bounds": [*[(-5, 10)] * dim], "utility_func": rosen} for
                       dim in range(2, 16, 1) if dim != 5]
    varying_dimensions += [{"name": f"Michalewicz{dim}D", "dim": dim, "bounds": [*[(0, np.pi)] * dim], "utility_func": michalewicz_utility} for
        dim in range(2, 16, 1) if dim != 5]

    for problem in varying_dimensions:
            run_one_experiment_DT(problem=problem,
                                  constants=CONSTANTS,
                                  variables={'NOISE_PRIOR_RATIO': 1/4, 'NOISE_LEVEL': 0.0},
                                  results_dir_DT=results_dir_DT)

            run_one_experiment_GP(problem=problem,
                                  constants=CONSTANTS,
                                  variables={'KERNEL':'RBF', 'NOISE_LEVEL': 0.0},
                                  results_dir=results_dir_GP,
                                  save_time=False)


    # varying ratio for ablation study
    for problem in synthetic_benchmarks:
        for ratio in np.logspace(-1, 1, num=13):
            run_one_experiment_DT(problem=problem,
                                  constants=CONSTANTS,
                                  variables={'NOISE_PRIOR_RATIO': ratio, 'NOISE_LEVEL': 0.0},
                                  results_dir_DT=results_dir_DT,
                                  save_time=True)
