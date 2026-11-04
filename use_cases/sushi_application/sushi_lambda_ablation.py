"""Intermediate-lambda sweep for the tree-aware acquisition function on SUSHI-A.

The within-leaf ("top-leaf pair") prioritization used in the paper is the
``lam -> inf`` limit of the tree-aware acquisition function

    alpha_DT(A, B) = qEUBO(A, B) + lam * I_struct(A, B),

where ``I_struct`` is the expected change in the within-leaf consistency score
(see ``AcquisitionFunctionWrapper.structural_gain``). A between-leaf comparison
cannot enter any leaf's comparison set, so it has ``I_struct = 0`` and the
``lam -> inf`` limit selects a within-leaf pair whenever one carries positive
structural gain, breaking ties on qEUBO -- which, because every pair inside a
leaf has identical predicted utilities, is exactly the pair in the top leaf.

This script turns that limit into a sweep. It runs the SUSHI-A active-learning
protocol of Figures 3 and 7 for ``lam`` in {0, 0.1, 1, 10, inf} with paired runs
(each arm sees the same user, the same comparison shuffle, and the same initial
design) and reports rho-regret and top-1 rank error. The published heuristic
(``prioritize='within'``) is run as a sixth reference arm, and on the heuristic's
own trajectory the script records how often the ``lam -> inf`` rule would have
picked the same pair -- the empirical check of the limit claim.

Usage (from the repository root):

    python -m use_cases.sushi_application.sushi_lambda_ablation --n-runs 20

The SUSHI files are not redistributed with the repository; ``--data-dir`` points
at the directory holding ``sushi3.idata`` and ``sushi3a.5000.10.order``.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import rankdata, wilcoxon

from PC_BDT import BayesianPairwiseTree
from use_cases.sushi_application.sushi_pref_no_user import (
    AcquisitionFunctionWrapper,
    calculate_true_best_regret,
    select_initial_pairwise_comparisons,
)
from use_cases.sushi_application.sushi_utils import (
    convert_rankings_to_pairwise,
    read_item_features,
    regret_calculation,
    translate_indices,
)

LAMBDA_GRID = (0.0, 0.1, 1.0, 10.0, np.inf)

# Validated categorical palette (all CVD checks pass in this order); every series
# additionally carries its own marker so identity never rests on hue alone.
SERIES_COLORS = ('#0072B2', '#D55E00', '#009E73', '#7A5195', '#CC79A7')
SERIES_MARKERS = ('o', 's', '^', 'D', 'v')
HEURISTIC_COLOR = '#3d3d3d'
HEURISTIC_LABEL = 'heuristic (published)'

# Item-feature bounds: style, major group, minor group, oiliness, frequently
# eaten, normalized price, commonness. Bounds only shape leaf-region reporting,
# not fitting or acquisition, so they do not affect the metrics below.
ITEM_BOUNDS = [(0, 1), (0, 1), (0, 11), (0, 4), (0, 3), (0, 4.5), (0, 1)]
N_ITEMS = 10
RHO_TOP_K = 3


def lambda_label(lam):
    """Legend/table label for one lambda arm."""
    return r'$\lambda=\infty$' if np.isinf(lam) else rf'$\lambda={lam:g}$'


def lambda_key(lam):
    """Plain-text key for one lambda arm (CSV/JSON friendly)."""
    return 'inf' if np.isinf(lam) else f'{lam:g}'


def load_sushi(data_dir, a_or_b='a'):
    """Read the sushi item features and the per-user ranking matrix."""
    data_dir = Path(data_dir)
    item_features = read_item_features(data_dir / 'sushi3.idata')
    order_file = data_dir / f'sushi3{a_or_b}.5000.10.order'
    rankings = np.genfromtxt(order_file, delimiter=' ', skip_header=1, dtype=int)
    if rankings.ndim != 2:
        raise ValueError(f'Could not read rankings from {order_file}; is the file present and non-empty?')
    return item_features, np.delete(rankings, [0, 1], axis=1)


def run_single_trajectory(item_features, argsort, categorical_indices, lam=None, prioritize='none',
                          probe=None, n_initial=4, n_holdout=1, seed=None, best_tie_mode='strict',
                          max_depth=15, initialization_strategy='coverage', pair_selector=None):
    """Run one active-learning trajectory for a single user under one acquisition rule.

    Mirrors the protocol of ``sushi_pref_no_user``: the user's ranking is expanded
    into pairwise comparisons, shuffled, ``n_holdout`` pairs are withheld from the
    candidate set, ``n_initial`` coverage-selected pairs seed the tree, and one
    comparison is acquired per iteration until the pool is exhausted.

    Args:
        lam: strength of the I_struct term; ``None`` runs plain qEUBO on the
            candidate subset chosen by ``prioritize``.
        prioritize: candidate restriction ('none', 'within', 'between'); must be
            'none' when ``lam`` is given.
        probe: optional ``score_candidates`` kwargs for a second rule that is
            evaluated on the same tree state but never acted on, used to measure
            how often two rules agree along one trajectory.
        seed: seed applied before the shuffle and the initial design, so arms
            sharing a seed see identical data.
        pair_selector: optional callable(wrapper, scored) returning a candidate
            index, for controlled leaf/pair-selection ablations. It receives no
            preference outcomes or true rankings.

    Returns:
        dict of per-iteration metric traces and selection diagnostics.
    """
    if seed is not None:
        np.random.seed(seed)

    item_features = np.asarray(item_features, dtype=float)
    argsort = np.asarray(argsort, dtype=int)
    if len(argsort) != N_ITEMS:
        raise ValueError(f'Expected {N_ITEMS} ranked items, got {len(argsort)}.')
    all_possible_pairs = list(itertools.combinations(argsort, 2))

    pairwise_comparisons = convert_rankings_to_pairwise(argsort)
    np.random.shuffle(pairwise_comparisons)
    test_pairs = pairwise_comparisons[:n_holdout]
    pool_pairs = pairwise_comparisons[n_holdout:]

    initial_indices = select_initial_pairwise_comparisons(pool_pairs, argsort, n_initial,
                                                          strategy=initialization_strategy)
    base_tree = BayesianPairwiseTree(bounds=ITEM_BOUNDS, categorical_feature_indices=list(categorical_indices),
                                     min_split_score=0, min_samples_split=1, max_depth=max_depth)
    tree_with_af = AcquisitionFunctionWrapper(tree=base_tree, initial_comparisons=item_features[initial_indices])

    excluded_set = {tuple(sorted(p)) for p in initial_indices}
    excluded_set |= {tuple(sorted((int(w), int(l)))) for w, l in test_pairs}

    trace = {key: [] for key in ('rho_regret', 'top1_error', 'within_leaf_pick', 'structural_gain_pick',
                                 'n_within_leaf_candidates', 'within_leaf_positive_gain_frac',
                                 'probe_agreement', 'selected_pair')}

    for _ in range(len(pool_pairs) - n_initial):
        tree_with_af.fit(tree_with_af.comparison_history, verbose=False)

        # Metrics: item 0 of ``argsort`` is the user's true favourite.
        prediction = tree_with_af.predict_utility(item_features[argsort])[0]
        ranking_prediction = rankdata(-prediction, method='min')
        trace['rho_regret'].append(regret_calculation(ranking_prediction, RHO_TOP_K))
        trace['top1_error'].append(calculate_true_best_regret(prediction, tie_mode=best_tie_mode))

        candidate_indices = [p for p in all_possible_pairs if tuple(sorted(p)) not in excluded_set]
        if not candidate_indices:
            break
        candidate_features = [(item_features[p[0]], item_features[p[1]]) for p in candidate_indices]
        candidate_index_by_id = {id(pair): idx for idx, pair in enumerate(candidate_features)}

        scored = tree_with_af.score_candidates(strategy='eubo', candidate_pairs=candidate_features,
                                               prioritize=prioritize, lam=lam)
        if scored is None:
            break
        best_idx = (int(np.argmax(scored['scores'])) if pair_selector is None
                    else int(pair_selector(tree_with_af, scored)))
        selected_pair = scored['pairs'][best_idx]
        selected_indices = tuple(sorted(candidate_indices[candidate_index_by_id[id(selected_pair)]]))

        diagnostics = scored
        if probe is not None:
            probed = tree_with_af.score_candidates(strategy='eubo', candidate_pairs=candidate_features, **probe)
            if probed is None:
                trace['probe_agreement'].append(np.nan)
            else:
                probe_pair = probed['pairs'][int(np.argmax(probed['scores']))]
                probe_indices = tuple(sorted(candidate_indices[candidate_index_by_id[id(probe_pair)]]))
                trace['probe_agreement'].append(float(probe_indices == selected_indices))
            # The probe carries structural gains whenever the acted-on rule does not.
            if lam is None and probed is not None:
                diagnostics = probed

        gains = np.asarray(diagnostics['structural_gains'], dtype=float)
        within_leaf = np.asarray(diagnostics['within_leaf'], dtype=bool)
        selected_in_diagnostics = int(np.flatnonzero([pair is selected_pair for pair in diagnostics['pairs']])[0])
        trace['within_leaf_pick'].append(float(within_leaf[selected_in_diagnostics]))
        trace['structural_gain_pick'].append(float(gains[selected_in_diagnostics]))
        trace['n_within_leaf_candidates'].append(int(within_leaf.sum()))
        trace['within_leaf_positive_gain_frac'].append(
            float(np.mean(gains[within_leaf] > 1e-9)) if within_leaf.any() else np.nan)
        trace['selected_pair'].append(selected_indices)

        # Ground truth for the selected comparison, then feed it back to the tree.
        if np.any(np.all(pool_pairs == [selected_indices[0], selected_indices[1]], axis=1)):
            winner_idx, loser_idx = selected_indices
        elif np.any(np.all(pool_pairs == [selected_indices[1], selected_indices[0]], axis=1)):
            loser_idx, winner_idx = selected_indices
        else:
            raise ValueError(f'Selected comparison {selected_indices} is not in the training pool.')
        tree_with_af.add_comparison(np.vstack((item_features[winner_idx], item_features[loser_idx]))[np.newaxis])
        excluded_set.add(selected_indices)

    return trace


def run_lambda_sweep(item_features_df, rankings, a_or_b='a', categorical_indices=(2,), lambdas=LAMBDA_GRID,
                     n_runs=20, n_initial=4, n_holdout=1, base_seed=0, include_heuristic=True,
                     best_tie_mode='strict', verbose=True):
    """Run every lambda arm (plus the published heuristic) on ``n_runs`` paired users."""
    item_features = item_features_df.to_numpy()
    arms = [(lambda_label(lam), lambda_key(lam), dict(lam=lam, prioritize='none')) for lam in lambdas]
    if include_heuristic:
        # The heuristic acts on prioritize='within'; the probe asks what lam=inf would have done.
        arms.append((HEURISTIC_LABEL, 'heuristic',
                     dict(lam=None, prioritize='within', probe=dict(lam=np.inf, prioritize='none'))))
    # Symmetric check: on the lam=inf trajectory, ask what the heuristic would have done.
    for label, key, kwargs in arms:
        if key == 'inf':
            kwargs['probe'] = dict(lam=None, prioritize='within')

    results = {key: {'label': label, 'runs': []} for label, key, _ in arms}
    for run_idx in range(n_runs):
        argsort = translate_indices(rankings[run_idx], a_or_b)
        for label, key, kwargs in arms:
            trace = run_single_trajectory(item_features, argsort, categorical_indices,
                                          n_initial=n_initial, n_holdout=n_holdout,
                                          seed=base_seed + run_idx, best_tie_mode=best_tie_mode, **kwargs)
            results[key]['runs'].append(trace)
        if verbose:
            print(f'  run {run_idx + 1}/{n_runs} done ' +
                  ' | '.join(f'{key}: rho_auc={np.mean(results[key]["runs"][-1]["rho_regret"]):.3f}'
                             for key in results))
    return results


def _stack_metric(runs, metric):
    """Stack per-run traces into a (n_runs, n_iterations) array, padding short runs with NaN."""
    traces = [np.asarray(run[metric], dtype=float) for run in runs]
    max_len = max(len(t) for t in traces)
    padded = np.full((len(traces), max_len), np.nan)
    for row, trace in enumerate(traces):
        padded[row, :len(trace)] = trace
    return padded


def _mean_ci(values):
    """Mean and half-width of the 95% CI of the mean over runs."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan
    stderr = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return float(values.mean()), float(1.96 * stderr)


def summarize_sweep(results, n_initial=4, checkpoint_budgets=(10, 20, 30), reference_key='inf'):
    """Build the per-arm summary table (AUC, checkpoint regrets, selection diagnostics, paired tests)."""
    rows = []
    reference_auc = {metric: _stack_metric(results[reference_key]['runs'], metric).mean(axis=1)
                     for metric in ('rho_regret', 'top1_error')} if reference_key in results else {}
    for key, arm in results.items():
        rho = _stack_metric(arm['runs'], 'rho_regret')
        top1 = _stack_metric(arm['runs'], 'top1_error')
        row = {'arm': key, 'label': arm['label'], 'n_runs': rho.shape[0]}
        for metric, values in (('rho_regret', rho), ('top1_error', top1)):
            auc = np.nanmean(values, axis=1)
            row[f'{metric}_auc'], row[f'{metric}_auc_ci'] = _mean_ci(auc)
            for budget in checkpoint_budgets:
                idx = budget - n_initial
                if 0 <= idx < values.shape[1]:
                    row[f'{metric}_at_{budget}'], row[f'{metric}_at_{budget}_ci'] = _mean_ci(values[:, idx])
            if metric in reference_auc and key != reference_key:
                differences = auc - reference_auc[metric]
                row[f'{metric}_auc_delta_vs_{reference_key}'] = float(np.mean(differences))
                row[f'{metric}_auc_p_vs_{reference_key}'] = (
                    float(wilcoxon(auc, reference_auc[metric]).pvalue) if np.any(differences != 0) else 1.0)
        for diagnostic in ('within_leaf_pick', 'structural_gain_pick', 'n_within_leaf_candidates',
                           'within_leaf_positive_gain_frac', 'probe_agreement'):
            per_run = [np.nanmean(run[diagnostic]) if len(run[diagnostic]) else np.nan for run in arm['runs']]
            if not np.all(np.isnan(per_run)):
                row[diagnostic], _ = _mean_ci(per_run)
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_to_long_frame(results, n_initial=4):
    """Flatten every trajectory into a tidy per-iteration frame."""
    records = []
    for key, arm in results.items():
        for run_idx, run in enumerate(arm['runs']):
            for iteration, (rho, top1) in enumerate(zip(run['rho_regret'], run['top1_error'])):
                records.append({
                    'arm': key,
                    'label': arm['label'],
                    'run': run_idx,
                    'budget': n_initial + iteration,
                    'rho_regret': rho,
                    'top1_error': top1,
                    'within_leaf_pick': run['within_leaf_pick'][iteration] if iteration < len(run['within_leaf_pick']) else np.nan,
                    'structural_gain_pick': run['structural_gain_pick'][iteration] if iteration < len(run['structural_gain_pick']) else np.nan,
                    'probe_agreement': run['probe_agreement'][iteration] if iteration < len(run['probe_agreement']) else np.nan,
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


def plot_lambda_curves(results, lambdas=LAMBDA_GRID, n_initial=4, filename='sushi_lambda_sweep.pdf',
                       plot_dir='plots', font_size=20):
    """Two panels -- rho-regret and top-1 rank error against comparison budget, one curve per lambda."""
    _apply_paper_style(font_size)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    panels = (('rho_regret', r'$\rho$-regret'), ('top1_error', 'Top-1 rank error'))

    for ax, (metric, ylabel) in zip(axes, panels):
        for series_idx, lam in enumerate(lambdas):
            arm = results[lambda_key(lam)]
            values = _stack_metric(arm['runs'], metric)
            mean = np.nanmean(values, axis=0)
            half_width = 1.96 * np.nanstd(values, axis=0, ddof=1) / np.sqrt(values.shape[0])
            budgets = np.arange(len(mean)) + n_initial
            color = SERIES_COLORS[series_idx % len(SERIES_COLORS)]
            ax.plot(budgets, mean, color=color, linewidth=2,
                    marker=SERIES_MARKERS[series_idx % len(SERIES_MARKERS)], markersize=7,
                    markevery=(series_idx, 6), label=arm['label'])
            ax.fill_between(budgets, np.clip(mean - half_width, 0, None), mean + half_width,
                            color=color, alpha=0.15, linewidth=0)
        if 'heuristic' in results:
            values = _stack_metric(results['heuristic']['runs'], metric)
            mean = np.nanmean(values, axis=0)
            ax.plot(np.arange(len(mean)) + n_initial, mean, color=HEURISTIC_COLOR, linewidth=2,
                    linestyle=(0, (4, 3)), label=HEURISTIC_LABEL)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Comparisons')
        ax.grid(alpha=0.4)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False,
               handlelength=1.8, columnspacing=1.1)
    fig.text(0.01, 0.01, 'shaded: 95% CI of the mean over paired runs', fontsize=font_size - 8, color='#555555')
    plt.tight_layout(rect=[0, 0.03, 1, 0.90])
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(plot_dir) / filename)
    plt.close(fig)


def plot_lambda_sensitivity(summary, lambdas=LAMBDA_GRID, filename='sushi_lambda_sensitivity.pdf',
                            plot_dir='plots', font_size=20):
    """Two panels -- metric AUC against lambda, with the published heuristic as a reference line."""
    _apply_paper_style(font_size)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    indexed = summary.set_index('arm')
    positions = np.arange(len(lambdas))
    tick_labels = [r'$\infty$' if np.isinf(lam) else f'{lam:g}' for lam in lambdas]
    panels = (('rho_regret_auc', r'mean $\rho$-regret'), ('top1_error_auc', 'mean top-1 rank error'))

    for ax, (column, ylabel) in zip(axes, panels):
        means = np.array([indexed.loc[lambda_key(lam), column] for lam in lambdas])
        half_widths = np.array([indexed.loc[lambda_key(lam), f'{column}_ci'] for lam in lambdas])
        ax.errorbar(positions, means, yerr=half_widths, color=SERIES_COLORS[0], linewidth=2,
                    marker='o', markersize=8, capsize=4, elinewidth=1.5)
        if 'heuristic' in indexed.index:
            ax.axhline(indexed.loc['heuristic', column], color=HEURISTIC_COLOR, linewidth=2,
                       linestyle=(0, (4, 3)), label=HEURISTIC_LABEL)
            ax.legend(loc='upper right', frameon=False, fontsize=font_size - 4, handlelength=1.8)
        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel(r'structural weight $\lambda$')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.4, axis='y')
        ax.set_axisbelow(True)

    fig.text(0.01, 0.01, 'error bars: 95% CI of the mean over paired runs', fontsize=font_size - 8, color='#555555')
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(plot_dir) / filename)
    plt.close(fig)


def summary_to_latex(summary, lambdas=LAMBDA_GRID, checkpoint_budgets=(10, 20, 30), reference_key='inf'):
    """Rebuttal-ready LaTeX table: budget-averaged and checkpoint metrics per lambda."""
    indexed = summary.set_index('arm')
    keys = [lambda_key(lam) for lam in lambdas] + (['heuristic'] if 'heuristic' in indexed.index else [])
    n_metric_columns = len(checkpoint_budgets) + 1
    budget_header = ' & '.join(rf'$n{{=}}{b}$' for b in checkpoint_budgets)
    lines = [
        r'% alpha_DT = qEUBO + lambda * I_struct on SUSHI-A; mean over the whole budget range,',
        r'% then at fixed comparison budgets n; +- is the 95% CI of the mean over paired runs.',
        r'\begin{tabular}{l' + 'c' * (2 * n_metric_columns) + '}',
        r'\toprule',
        r'& \multicolumn{' + str(n_metric_columns) + r'}{c}{$\rho$-regret} & '
        r'\multicolumn{' + str(n_metric_columns) + r'}{c}{Top-1 rank error} \\',
        rf'\cmidrule(lr){{2-{n_metric_columns + 1}}} \cmidrule(lr){{{n_metric_columns + 2}-{2 * n_metric_columns + 1}}}',
        rf'$\lambda$ & mean & {budget_header} & mean & {budget_header} \\',
        r'\midrule',
    ]
    for key in keys:
        row = indexed.loc[key]
        label = HEURISTIC_LABEL if key == 'heuristic' else row['label']
        cells = [label]
        for metric in ('rho_regret', 'top1_error'):
            cells.append(rf"{row[f'{metric}_auc']:.3f} $\pm$ {row[f'{metric}_auc_ci']:.3f}")
            cells += [f"{row[f'{metric}_at_{budget}']:.3f}" for budget in checkpoint_budgets]
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines)


def print_summary(summary, results, reference_key='inf', checkpoint_budgets=(10, 20, 30)):
    """Print the sweep result and the lam -> inf equivalence diagnostics."""
    print('\n' + '=' * 108)
    print('lambda sweep on SUSHI-A  (alpha_DT = qEUBO + lambda * I_struct)')
    print('=' * 108)
    header = (f"{'arm':>22} | {'rho-regret (mean +- 95% CI)':>28} | {'top-1 error (mean +- 95% CI)':>28} | "
              f"{'within-leaf picks':>17}")
    print(header)
    print('-' * len(header))
    for _, row in summary.iterrows():
        label = row['arm'] if row['arm'] == 'heuristic' else f"lambda={row['arm']}"
        print(f"{label:>22} | {row['rho_regret_auc']:>12.3f} +- {row['rho_regret_auc_ci']:<13.3f} | "
              f"{row['top1_error_auc']:>12.3f} +- {row['top1_error_auc_ci']:<13.3f} | "
              f"{row.get('within_leaf_pick', np.nan):>16.1%}")

    print('\nregret at fixed comparison budgets')
    for metric, name in (('rho_regret', 'rho-regret'), ('top1_error', 'top-1 error')):
        print(f"  {name}:")
        for _, row in summary.iterrows():
            label = row['arm'] if row['arm'] == 'heuristic' else f"lambda={row['arm']}"
            budgets = '  '.join(f"@{b}: {row[f'{metric}_at_{b}']:.3f}" for b in checkpoint_budgets
                                if f'{metric}_at_{b}' in row)
            print(f"    {label:>20} | {budgets}")

    print(f'\npaired Wilcoxon on the per-run mean, each arm vs lambda={reference_key}')
    for _, row in summary.iterrows():
        if row['arm'] == reference_key:
            continue
        label = row['arm'] if row['arm'] == 'heuristic' else f"lambda={row['arm']}"
        parts = []
        for metric, name in (('rho_regret', 'rho'), ('top1_error', 'top1')):
            delta = row.get(f'{metric}_auc_delta_vs_{reference_key}', np.nan)
            pvalue = row.get(f'{metric}_auc_p_vs_{reference_key}', np.nan)
            parts.append(f'{name}: delta={delta:+.3f}, p={pvalue:.3f}')
        print(f"  {label:>20} | " + ' | '.join(parts))

    print('\nlambda -> infinity equivalence diagnostics')
    for key in (reference_key, 'heuristic'):
        if key not in results:
            continue
        agreement = np.concatenate([np.asarray(run['probe_agreement'], dtype=float)
                                    for run in results[key]['runs']]) if results[key]['runs'] else np.array([])
        agreement = agreement[~np.isnan(agreement)]
        positive = np.concatenate([np.asarray(run['within_leaf_positive_gain_frac'], dtype=float)
                                  for run in results[key]['runs']])
        positive = positive[~np.isnan(positive)]
        counts = np.concatenate([np.asarray(run['n_within_leaf_candidates'], dtype=float)
                                for run in results[key]['runs']])
        probe_name = 'heuristic' if key == reference_key else f'lambda={reference_key}'
        if agreement.size:
            print(f"  on the {key} trajectory, the {probe_name} rule picks the same pair in "
                  f"{agreement.mean():.1%} of {agreement.size} decisions")
        if positive.size:
            print(f"    within-leaf candidates with I_struct > 0: {positive.mean():.1%} "
                  f"(iterations with >=1 within-leaf candidate: {int((counts > 0).sum())}/{counts.size})")
    print('=' * 108 + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='use_cases/sushi_application',
                        help='directory containing sushi3.idata and sushi3a.5000.10.order')
    parser.add_argument('--a-or-b', default='a', choices=['a', 'b'], help='sushi dataset variant')
    parser.add_argument('--n-runs', type=int, default=20, help='number of paired runs (users) per arm')
    parser.add_argument('--n-initial', type=int, default=4, help='initial comparisons before acquisition starts')
    parser.add_argument('--n-holdout', type=int, default=1, help='pairs withheld from the candidate pool')
    parser.add_argument('--base-seed', type=int, default=0, help='seed of the first run; arms share seeds')
    parser.add_argument('--lambdas', type=float, nargs='+', default=None,
                        help=f'lambda grid (use inf for the limit); default {LAMBDA_GRID}')
    parser.add_argument('--no-heuristic', action='store_true', help='skip the published-heuristic reference arm')
    parser.add_argument('--out-dir', default='use_cases/sushi_application/results', help='directory for CSV/LaTeX output')
    parser.add_argument('--plot-dir', default='plots', help='directory for figures')
    parser.add_argument('--tag', default='sushi_lambda_ablation', help='basename for the output files')
    args = parser.parse_args()

    lambdas = tuple(args.lambdas) if args.lambdas else LAMBDA_GRID
    item_features, rankings = load_sushi(args.data_dir, args.a_or_b)
    print(f'sushi-{args.a_or_b}: {item_features.shape[0]} items, {rankings.shape[0]} users; '
          f'sweeping lambda in {[lambda_key(l) for l in lambdas]} over {args.n_runs} paired runs')

    results = run_lambda_sweep(item_features, rankings, a_or_b=args.a_or_b, lambdas=lambdas,
                               n_runs=args.n_runs, n_initial=args.n_initial, n_holdout=args.n_holdout,
                               base_seed=args.base_seed, include_heuristic=not args.no_heuristic)

    n_iterations = len(results[lambda_key(lambdas[0])]['runs'][0]['rho_regret'])
    checkpoint_budgets = tuple(b for b in (10, 20, 30) if args.n_initial <= b < args.n_initial + n_iterations)
    summary = summarize_sweep(results, n_initial=args.n_initial, checkpoint_budgets=checkpoint_budgets)
    print_summary(summary, results, checkpoint_budgets=checkpoint_budgets)

    out_dir, plot_dir = Path(args.out_dir), Path(args.plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / f'{args.tag}_summary.csv', index=False)
    long_frame = sweep_to_long_frame(results, n_initial=args.n_initial)
    long_frame.to_csv(out_dir / f'{args.tag}_runs.csv', index=False)
    (out_dir / f'{args.tag}_table.tex').write_text(
        summary_to_latex(summary, lambdas=lambdas, checkpoint_budgets=checkpoint_budgets))

    np.savez(plot_dir / f'{args.tag}.npz',
             config=json.dumps({**vars(args), 'lambdas': [lambda_key(l) for l in lambdas]}),
             arms=np.array(list(results), dtype=object),
             rho_regret=np.array([_stack_metric(results[key]['runs'], 'rho_regret') for key in results], dtype=object),
             top1_error=np.array([_stack_metric(results[key]['runs'], 'top1_error') for key in results], dtype=object))

    plot_lambda_curves(results, lambdas=lambdas, n_initial=args.n_initial, filename=f'{args.tag}_curves.pdf',
                       plot_dir=args.plot_dir)
    plot_lambda_sensitivity(summary, lambdas=lambdas, filename=f'{args.tag}_sensitivity.pdf',
                            plot_dir=args.plot_dir)
    print(f'wrote {out_dir}/{args.tag}_{{summary,runs}}.csv, {out_dir}/{args.tag}_table.tex, '
          f'{plot_dir}/{args.tag}_{{curves,sensitivity}}.pdf')


if __name__ == '__main__':
    main()
