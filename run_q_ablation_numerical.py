"""Best-of-q preference queries (q > 2) on the synthetic benchmarks.

The numerical experiments in the paper ask *pairwise* queries: the oracle sees
two points and prefers one. The natural generalization is a best-of-q query --
the oracle sees ``q`` points and names its favourite -- which is the setting
qEUBO was introduced for (Astudillo et al., 2023).

The point this script makes is that the preference model needs no modification.
A best-of-q answer "point w is the best of {w, l_1, ..., l_{q-1}}" is exactly the
conjunction of ``q - 1`` pairwise statements ``w > l_i``, so
``BayesianPairwiseTree`` consumes best-of-q feedback unchanged; only the
acquisition generalizes. For pairs the leaf-level acquisition has the closed form
used by ``OptimizationLoopWrapper.calculate_EUBO_score``,

    qEUBO(A, B) = E[max(f_A, f_B)] = mu_B + (mu_A - mu_B) Phi(z) + s phi(z),

with ``s = sd(f_A - f_B)`` and ``z = (mu_A - mu_B) / s``. For ``q > 2`` there is
no closed form, so ``E[max_i f_i]`` is estimated by Monte Carlo from the tree's
joint leaf posterior (``calculate_EUBO_scores_mc``): one sample matrix is drawn
per iteration and shared across all candidate leaf tuples (common random
numbers), which makes the *ranking* of candidates far more stable than the
individual estimates.

Protocol. Every ``q`` is paired: at a given repetition they see the same seed,
hence the same Latin-hypercube design of ``n_initial`` *pairwise* seed
comparisons and the same oracle draws on them, so only the acquired queries
differ. Each arm then spends a fixed budget of ``n_iterations`` best-of-q queries
and reports the best utility found after every query. Because the arms differ in
what a query costs, the result is read on two axes:

  * per query -- the oracle's effort. One best-of-q question counts once,
    whatever ``q`` is, so a larger ``q`` is expected to look better.
  * per implied pairwise comparison -- the information the model actually
    receives, ``n_initial + k * (q - 1)`` after ``k`` queries. This is the
    cost-matched view, and the honest one for asking whether best-of-q feedback
    is *efficient* rather than merely *bigger*.

At ``q = 2`` the run reduces to the published pairwise experiment exactly (same
analytic acquisition, same trajectory bookkeeping), so that column reproduces
``results_DT_EUBO_{problem}_ratio={ratio}_noise={noise}.csv`` rather than
re-implementing it -- ``--verify-q2`` checks this against the committed file.

Usage (from the repository root):

    python run_q_ablation_numerical.py --problem Michalewicz5D --n-jobs 8
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import wilcoxon

from bayesian_optimization_loop import OptimizationLoopWrapper
from optimization_test_functions import (braninmodif, dejong5, hart6_not_scaled, holder, levy_nD,
                                         michalewicz_utility, rosen, schwefel)
from PC_BDT import BayesianPairwiseTree

# The eight synthetic benchmarks of the paper, with the optima used to turn a
# best-found utility into a regret (the values of experimental_results/plot_convergence.py).
SYNTHETIC_BENCHMARKS = {
    "Levy2D": {"dim": 2, "bounds": [(-10, 10)] * 2, "utility_func": levy_nD, "optimum": 0.0},
    "Rosenbrock5D": {"dim": 5, "bounds": [(-5, 10)] * 5, "utility_func": rosen, "optimum": 0.0},
    "Michalewicz5D": {"dim": 5, "bounds": [(0, np.pi)] * 5, "utility_func": michalewicz_utility,
                      "optimum": 4.687658},
    "hart6D": {"dim": 6, "bounds": [(0, 1)] * 6, "utility_func": hart6_not_scaled, "optimum": 3.32237},
    "Schwefel5D": {"dim": 5, "bounds": [(-500, 500)] * 5, "utility_func": schwefel, "optimum": 5.6876582},
    "Branin2D": {"dim": 2, "bounds": [(-5, 10), (0, 15)], "utility_func": braninmodif, "optimum": -0.397887},
    "Holder2D": {"dim": 2, "bounds": [(-10, 10)] * 2, "utility_func": holder, "optimum": 19.2085},
    "DeJong2D": {"dim": 2, "bounds": [(-65.536, 65.536)] * 2, "utility_func": dejong5, "optimum": -0.9980},
}

Q_GRID = (2, 3, 4)
DEFAULT_MC_SAMPLES = 512

# Identity is carried two ways so it never rests on hue alone: colour and marker
# both encode q. The hues are the first three of the Okabe-Ito categorical order
# (colourblind-safe, distinct in print).
Q_COLORS = ('#0072B2', '#D55E00', '#009E73')
Q_MARKERS = ('o', 's', '^')


def run_one_trial_q(rep_seed, problem, q, constants, variables):
    """Run one best-of-q trajectory on a synthetic benchmark.

    Mirrors ``run_one_trial_DT`` of the experiment driver -- same tree, same
    Latin-hypercube seed design, same best-so-far bookkeeping -- with the query
    size passed through ``acquisition_params``. Trajectory entry ``k - 1`` is the
    best utility (in the driver's ``min(-utility)`` convention) among all points
    seen after ``k`` answered queries, i.e. after ``n_initial + k * (q - 1)``
    comparisons; at ``q = 2`` this is the driver's slice ``[:N_INITIAL + i + 1]``.
    """
    n_iterations = constants['NUM_ITERATIONS']
    n_initial = constants['N_INITIAL']
    noise_prior_ratio = variables.get('NOISE_PRIOR_RATIO', 1 / 4)
    noise_level = variables.get('NOISE_LEVEL', 0.0)
    max_depth = variables.get('MAX_DEPTH', 50)
    mc_samples = variables.get('MC_SAMPLES', DEFAULT_MC_SAMPLES)
    np.random.seed(rep_seed)

    utility_func = problem["utility_func"]
    base_tree = BayesianPairwiseTree(bounds=problem["bounds"],
                                     noise_prior_ratio=noise_prior_ratio,
                                     max_depth=max_depth)
    optimizer = OptimizationLoopWrapper(
        tree=base_tree,
        utility_func=utility_func,
        noise_level=noise_level,
        n_comparisons_initial=n_initial,
        seed=rep_seed,
    )
    optimizer.run_optimization(
        n_iterations=n_iterations,
        acquisition_params={'q': q},
        verbose=False
    )

    trajectory = np.zeros(n_iterations)
    full_history = optimizer.comparison_history
    for k in range(1, n_iterations + 1):
        current_slice = full_history[:n_initial + k * (q - 1)]
        if not current_slice: continue
        points = np.unique(np.array([p for c in current_slice for p in c]), axis=0)
        trajectory[k - 1] = np.min(-utility_func(points))

    return list(trajectory), list(optimizer.time_history)


def _trial_task(payload):
    """Process-pool entry point for one trajectory."""
    q, rep_seed, problem, constants, variables = payload
    return q, rep_seed, run_one_trial_q(rep_seed, problem, q, constants, variables)


def run_q_sweep(problem, constants, variables, qs=Q_GRID, n_jobs=1, verbose=True):
    """Run every ``q`` on ``N_REPETITIONS`` paired repetitions.

    Repetition ``j`` of every ``q`` uses seed ``j``, hence the same seed design
    and the same oracle draws on it -- the pairing the Wilcoxon tests and the CI
    bands rely on.
    """
    n_repetitions = constants['N_REPETITIONS']
    payloads = [(int(q), j, problem, constants, variables) for q in qs for j in range(n_repetitions)]
    results = {int(q): [None] * n_repetitions for q in qs}
    times = {int(q): [None] * n_repetitions for q in qs}

    start_time = time.time()
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for finished, (q, rep_seed, (trajectory, time_history)) in enumerate(
                    executor.map(_trial_task, payloads), start=1):
                results[q][rep_seed], times[q][rep_seed] = trajectory, time_history
                if verbose:
                    print(f"  {finished}/{len(payloads)} trials done "
                          f"(q={q}, seed={rep_seed}, best={-min(trajectory):.4f})", flush=True)
    else:
        for finished, payload in enumerate(payloads, start=1):
            q, rep_seed, (trajectory, time_history) = _trial_task(payload)
            results[q][rep_seed], times[q][rep_seed] = trajectory, time_history
            if verbose:
                print(f"  {finished}/{len(payloads)} trials done "
                      f"(q={q}, seed={rep_seed}, best={-min(trajectory):.4f})", flush=True)
    if verbose:
        print(f"  sweep finished in {time.time() - start_time:.1f}s")
    return results, times


def regret_curves(trajectories, optimum):
    """Turn a cell's stored ``min(-utility)`` trials into a (n_reps, n_iters) regret array."""
    return np.abs(optimum - (-1.0 * np.asarray(trajectories, dtype=float)))


def queries_for_comparisons(budget, n_initial, q):
    """How many best-of-q queries fit in a budget of implied pairwise comparisons."""
    return int((budget - n_initial) // (q - 1))


def _mean_ci(values):
    """Mean and half-width of the 95% CI of the mean over repetitions."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan
    stderr = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return float(values.mean()), float(1.96 * stderr)


def summarize_sweep_q(results, problem, constants, qs=Q_GRID, query_checkpoints=(50, 100, 200),
                      reference_q=2):
    """Build the per-q summary: query-matched and comparison-matched regret, plus paired tests.

    Each ``q`` is tested against ``reference_q`` by a paired Wilcoxon signed-rank
    test, both on the final regret and on the regret at the shared comparison
    budget (the cost-matched comparison).
    """
    n_initial = constants['N_INITIAL']
    n_iterations = constants['NUM_ITERATIONS']
    optimum = problem['optimum']
    # The comparison budget every q can afford: the smallest arm's total.
    shared_budget = n_initial + n_iterations * (min(qs) - 1)

    regret = {int(q): regret_curves(results[int(q)], optimum) for q in qs}
    reference_final = regret[reference_q][:, -1]
    reference_matched = regret[reference_q][:, queries_for_comparisons(shared_budget, n_initial, reference_q) - 1]

    rows = []
    for q in sorted(int(q) for q in qs):
        curves = regret[q]
        matched_k = queries_for_comparisons(shared_budget, n_initial, q)
        row = {
            'q': q,
            'n_reps': curves.shape[0],
            'implied_per_query': q - 1,
            'comparisons_at_end': n_initial + n_iterations * (q - 1),
            'shared_comparison_budget': shared_budget,
            'queries_at_shared_budget': matched_k,
        }
        for checkpoint in query_checkpoints:
            if 0 < checkpoint <= curves.shape[1]:
                row[f'regret_at_{checkpoint}q'], row[f'regret_at_{checkpoint}q_ci'] = _mean_ci(curves[:, checkpoint - 1])
        row['regret_final'], row['regret_final_ci'] = _mean_ci(curves[:, -1])
        row['regret_matched'], row['regret_matched_ci'] = _mean_ci(curves[:, matched_k - 1])
        row['regret_auc'], row['regret_auc_ci'] = _mean_ci(curves.mean(axis=1))

        if q != reference_q:
            for name, values, reference in (('final', curves[:, -1], reference_final),
                                            ('matched', curves[:, matched_k - 1], reference_matched)):
                paired = np.isfinite(values) & np.isfinite(reference)
                row[f'regret_{name}_delta_vs_q{reference_q}'] = float(np.mean(values[paired] - reference[paired]))
                row[f'regret_{name}_p_vs_q{reference_q}'] = (
                    float(wilcoxon(values[paired], reference[paired]).pvalue)
                    if paired.any() and np.any(values[paired] != reference[paired]) else 1.0)
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_to_long_frame_q(results, problem, constants, qs=Q_GRID):
    """Flatten every trajectory into a tidy per-query frame."""
    n_initial = constants['N_INITIAL']
    optimum = problem['optimum']
    records = []
    for q in sorted(int(q) for q in qs):
        curves = regret_curves(results[q], optimum)
        for rep in range(curves.shape[0]):
            for query in range(curves.shape[1]):
                records.append({
                    'q': q,
                    'rep': rep,
                    'query': query + 1,
                    'implied_comparisons': n_initial + (query + 1) * (q - 1),
                    'points_evaluated': 2 * n_initial + (query + 1) * q,
                    'regret': curves[rep, query],
                })
    return pd.DataFrame(records)


def _apply_paper_style(font_size=20):
    plt.rcParams.update({
        'font.size': font_size,
        'axes.titlesize': font_size,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'legend.fontsize': font_size - 2,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.6,
    })


def plot_q_curves(results, problem, problem_name, constants, qs=Q_GRID, filename=None,
                  plot_dir='experimental_results', font_size=20, ylim=None):
    """Two panels -- regret per query and per implied comparison -- one curve per q.

    The left panel puts the oracle's effort on the x-axis (one best-of-q query
    counts once); the right re-plots the same traces against the comparisons the
    model actually received, the cost-matched view. Colour and marker both encode
    q, and the right panel is cut at the shared comparison budget so the arms are
    compared over a budget all of them reach.
    """
    _apply_paper_style(font_size)
    # Shared y-axis: the panels show the same traces on two x-axes, so the
    # comparison between them is only honest on one scale.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    n_initial, n_iterations = constants['N_INITIAL'], constants['NUM_ITERATIONS']
    shared_budget = n_initial + n_iterations * (min(qs) - 1)
    optimum = problem['optimum']

    for panel, ax in enumerate(axes):
        for q_idx, q in enumerate(sorted(int(q) for q in qs)):
            curves = regret_curves(results[q], optimum)
            mean = curves.mean(axis=0)
            half_width = 1.96 * curves.std(axis=0, ddof=1) / np.sqrt(curves.shape[0])
            queries = np.arange(1, len(mean) + 1)
            x = queries if panel == 0 else n_initial + queries * (q - 1)
            keep = slice(None) if panel == 0 else x <= shared_budget
            color = Q_COLORS[q_idx % len(Q_COLORS)]
            ax.plot(x[keep], mean[keep], color=color, linewidth=2, marker=Q_MARKERS[q_idx % len(Q_MARKERS)],
                    markersize=8, markevery=(q_idx * 8, 25), label=f'$q={q}$')
            ax.fill_between(x[keep], np.clip(mean[keep] - half_width[keep], 0, None),
                            mean[keep] + half_width[keep], color=color, alpha=0.12, linewidth=0)
        if panel == 0:
            ax.set_ylabel('Regret')
        ax.set_xlabel('Best-of-$q$ queries' if panel == 0 else 'Implied pairwise comparisons')
        ax.set_xlim(left=0)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(alpha=0.4)
        ax.set_axisbelow(True)

    axes[0].set_title('per query (oracle effort)')
    axes[1].set_title('per comparison (cost matched)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False,
               handlelength=2.4, columnspacing=1.4)
    fig.text(0.01, 0.01, f'{problem_name}; shaded: 95% CI of the mean over paired repetitions',
             fontsize=font_size - 8, color='#555555')
    plt.tight_layout(rect=[0, 0.03, 1, 0.87])
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    filename = filename or f'q_ablation_{problem_name}.pdf'
    fig.savefig(Path(plot_dir) / filename)
    plt.close(fig)


def summary_to_latex_q(summary, problem_name, query_checkpoints=(50, 100, 200), reference_q=2):
    """Rebuttal-ready LaTeX table: query-matched and comparison-matched regret per q."""
    shared_budget = int(summary['shared_comparison_budget'].iloc[0])
    checkpoints = [c for c in query_checkpoints if f'regret_at_{c}q' in summary.columns]
    lines = [
        rf'% Best-of-q queries on {problem_name}. A best-of-q answer is fed back as q-1 pairwise',
        r'% comparisons; the preference model is unchanged, only the acquisition generalizes.',
        rf'% +- is the 95% CI of the mean over paired repetitions; deltas are tested vs q={reference_q}',
        r'% by a paired Wilcoxon signed-rank test.',
        r'\begin{tabular}{c' + 'c' * (len(checkpoints) + 2) + '}',
        r'\toprule',
        r'& \multicolumn{' + str(len(checkpoints)) + r'}{c}{regret after $n$ queries} & '
        r'\multicolumn{2}{c}{cost matched} \\',
        rf'\cmidrule(lr){{2-{len(checkpoints) + 1}}} \cmidrule(lr){{{len(checkpoints) + 2}-{len(checkpoints) + 3}}}',
        '$q$ & ' + ' & '.join(rf'$n{{=}}{c}$' for c in checkpoints) +
        rf' & queries & regret @ {shared_budget} cmp \\',
        r'\midrule',
    ]
    for _, row in summary.iterrows():
        cells = [str(int(row['q']))]
        cells += [f"{row[f'regret_at_{c}q']:.3f}" for c in checkpoints]
        cells.append(str(int(row['queries_at_shared_budget'])))
        cells.append(rf"{row['regret_matched']:.3f} $\pm$ {row['regret_matched_ci']:.3f}")
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def print_summary_q(summary, problem_name, query_checkpoints=(50, 100, 200), reference_q=2):
    """Print the sweep result: regret per q on both axes, and the paired tests."""
    shared_budget = int(summary['shared_comparison_budget'].iloc[0])
    print('\n' + '=' * 100)
    print(f'best-of-q sweep on {problem_name}  '
          f'(a best-of-q answer enters the model as q-1 pairwise comparisons)')
    print('=' * 100)
    header = (f"{'q':>2} | {'cmp/query':>9} | {'cmp at end':>10} | "
              f"{'final regret (mean +- 95% CI)':>31} | {'regret @ %d cmp' % shared_budget:>22}")
    print(header)
    print('-' * len(header))
    for _, row in summary.iterrows():
        print(f"{int(row['q']):>2} | {int(row['implied_per_query']):>9} | "
              f"{int(row['comparisons_at_end']):>10} | "
              f"{row['regret_final']:>14.3f} +- {row['regret_final_ci']:<14.3f} | "
              f"{row['regret_matched']:>10.3f} ({int(row['queries_at_shared_budget']):>3} queries)")

    print('\nregret after a fixed number of answered queries')
    for _, row in summary.iterrows():
        checkpoints = '  '.join(f"@{c}: {row[f'regret_at_{c}q']:.3f}"
                                for c in query_checkpoints if f'regret_at_{c}q' in row)
        print(f"  q={int(row['q'])} | {checkpoints}")

    print(f'\npaired Wilcoxon vs q={reference_q}')
    for _, row in summary.iterrows():
        if int(row['q']) == reference_q:
            continue
        parts = []
        for name, label in (('final', 'final'), ('matched', f'@{shared_budget}cmp')):
            delta = row.get(f'regret_{name}_delta_vs_q{reference_q}', np.nan)
            pvalue = row.get(f'regret_{name}_p_vs_q{reference_q}', np.nan)
            parts.append(f'{label}: delta={delta:+.3f}, p={pvalue:.4g}')
        print(f"  q={int(row['q'])} | " + ' | '.join(parts))
    print('=' * 100 + '\n')


def verify_q2_against_published(results, problem_name, constants, variables, results_dir_DT):
    """Check that the q=2 arm reproduces the committed pairwise run of the driver."""
    ratio = variables.get('NOISE_PRIOR_RATIO', 1 / 4)
    noise_level = variables.get('NOISE_LEVEL', 0.0)
    published = Path(results_dir_DT) / 'regret' / \
        f'results_DT_EUBO_{problem_name}_ratio={ratio}_noise={noise_level}.csv'
    if not published.exists():
        print(f'[verify] no committed q=2 file at {published}; skipping')
        return None
    reference = pd.read_csv(published).to_numpy()
    ours = np.asarray(results[2], dtype=float)[:reference.shape[0], :reference.shape[1]]
    if ours.shape != reference.shape:
        print(f'[verify] shape mismatch {ours.shape} vs {reference.shape}; skipping')
        return None
    max_abs_diff = float(np.nanmax(np.abs(ours - reference)))
    print(f'[verify] q=2 vs committed {published.name}: max |diff| = {max_abs_diff:.3e} '
          f'({"MATCH" if max_abs_diff < 1e-9 else "MISMATCH"})')
    return max_abs_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--problem', default='Michalewicz5D', choices=sorted(SYNTHETIC_BENCHMARKS),
                        help='synthetic benchmark to run the q ablation on')
    parser.add_argument('--qs', type=int, nargs='+', default=list(Q_GRID), help='query sizes to sweep')
    parser.add_argument('--n-repetitions', type=int, default=20, help='paired repetitions per q')
    parser.add_argument('--n-iterations', type=int, default=200, help='best-of-q queries per repetition')
    parser.add_argument('--n-initial', type=int, default=20, help='initial pairwise comparisons (shared seed design)')
    parser.add_argument('--noise-level', type=float, default=0.0, help='oracle noise standard deviation')
    parser.add_argument('--noise-prior-ratio', type=float, default=1 / 4, help='tree noise/prior ratio')
    parser.add_argument('--max-depth', type=int, default=50, help='tree max depth')
    parser.add_argument('--mc-samples', type=int, default=DEFAULT_MC_SAMPLES,
                        help='Monte-Carlo samples for the E[max] acquisition (q > 2)')
    parser.add_argument('--n-jobs', type=int, default=1, help='processes for the sweep')
    parser.add_argument('--results-dir', default='./experimental_results/DT_results',
                        help='directory holding the regret CSVs of the paper')
    parser.add_argument('--plot-dir', default='./experimental_results', help='directory for the figure and table')
    parser.add_argument('--verify-q2', action='store_true',
                        help='check the q=2 arm against the committed pairwise run')
    args = parser.parse_args()

    problem = dict(SYNTHETIC_BENCHMARKS[args.problem], name=args.problem)
    constants = {'NUM_ITERATIONS': args.n_iterations, 'N_INITIAL': args.n_initial,
                 'N_REPETITIONS': args.n_repetitions}
    variables = {'NOISE_PRIOR_RATIO': args.noise_prior_ratio, 'NOISE_LEVEL': args.noise_level,
                 'MAX_DEPTH': args.max_depth, 'MC_SAMPLES': args.mc_samples}
    qs = tuple(args.qs)

    print(f'{args.problem} ({problem["dim"]}D): q in {list(qs)} over {args.n_repetitions} paired repetitions, '
          f'{args.n_iterations} queries each, noise={args.noise_level}')
    results, times = run_q_sweep(problem, constants, variables, qs=qs, n_jobs=args.n_jobs)

    query_checkpoints = tuple(c for c in (50, 100, 200) if c <= args.n_iterations)
    summary = summarize_sweep_q(results, problem, constants, qs=qs, query_checkpoints=query_checkpoints)
    print_summary_q(summary, args.problem, query_checkpoints=query_checkpoints)

    if args.verify_q2 and 2 in qs:
        verify_q2_against_published(results, args.problem, constants, variables, args.results_dir)

    results_dir, plot_dir = Path(args.results_dir), Path(args.plot_dir)
    (results_dir / 'regret').mkdir(parents=True, exist_ok=True)
    (results_dir / 'time').mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Per-q trajectories go in the layout of the paper's other runs, with a q tag
    # so the existing plotting scripts (which match exact filenames) ignore them.
    for q in sorted(int(q) for q in qs):
        stem = (f'{args.problem}_ratio={args.noise_prior_ratio}_noise={args.noise_level}_q={q}')
        pd.DataFrame(results[q], columns=np.arange(args.n_iterations)).to_csv(
            results_dir / 'regret' / f'results_DT_EUBO_{stem}.csv', index=False)
        pd.DataFrame(times[q], columns=np.arange(args.n_iterations + 1)).to_csv(
            results_dir / 'time' / f'time_DT_EUBO_{stem}.csv', index=False)

    tag = f'q_ablation_{args.problem}'
    summary.to_csv(plot_dir / f'{tag}_summary.csv', index=False)
    sweep_to_long_frame_q(results, problem, constants, qs=qs).to_csv(
        plot_dir / f'{tag}_runs.csv', index=False)
    (plot_dir / f'{tag}_table.tex').write_text(summary_to_latex_q(summary, args.problem,
                                                                 query_checkpoints=query_checkpoints))
    plot_q_curves(results, problem, args.problem, constants, qs=qs, plot_dir=args.plot_dir)
    print(f'wrote {results_dir}/regret/results_DT_EUBO_..._q={{{",".join(str(q) for q in qs)}}}.csv, '
          f'{plot_dir}/{tag}_{{summary,runs}}.csv, {plot_dir}/{tag}_table.tex, {plot_dir}/{tag}.pdf')


if __name__ == '__main__':
    main()
