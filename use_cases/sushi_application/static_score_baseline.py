"""Static score-ranking (Borda) baseline for the no-user sushi experiment.

Static adaptation of Liu & Shih (2016): fitted to a single subject without
covariates, their score-scale decision tree cannot split (the tree is its
root node) and its leaf model is exactly the 2-1-0 score ranking of the
observed pairwise comparisons (PCs) -- which, on complete data, coincides
with the Bradley-Terry ranking (Liu & Shih, Proposition 1). The baseline is
therefore: rank the 10 sushi by their accumulated 2-1-0 scores over the PCs
observed so far, with new PCs sampled uniformly at random (no active
selection, no item features).

The protocol mirrors ``sushi_pref_no_user(acquisition_strategy='random')``
minus the tree: per user the 45 PCs are shuffled, one pair is held out as a
test pair, ``n_initial`` PCs are selected with the same 'coverage' strategy,
and one uniformly random PC is added per iteration; both metrics
(rho-regret with competition ranking, top-1 rank error with tie_mode
'strict') are recorded before each addition, using the same helper
functions as the tree/GP runs.

Because the PCs are noise-free projections of each user's total order and
the score ranking ignores item identity/features, relabelling items by
their true rank makes every user's simulation an i.i.d. draw of the same
process. The loop below therefore runs in true-rank "position space"
(item i = the user's i-th favourite); it does not need the raw sushi data
files.

Run from the repository root:
    python use_cases/sushi_application/static_score_baseline.py
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from use_cases.sushi_application.sushi_utils import convert_rankings_to_pairwise, regret_calculation
from use_cases.sushi_application.sushi_pref_no_user import (
    select_initial_pairwise_comparisons,
    calculate_true_best_regret,
    plot_regret_side_by_side,
    summarize_ragged_regret_runs,
)

N_ITEMS = 10
WIN_POINTS = 2  # Liu & Shih's 2-1-0 scoring; the sushi rankings contain no ties
STATIC_LABEL = 'Score-scale (random)'


def score_metrics(scores, best_tie_mode='strict'):
    ranking_prediction = rankdata(-scores, method='min')
    regret_rho = regret_calculation(ranking_prediction, 3)
    regret_best = calculate_true_best_regret(scores, tie_mode=best_tie_mode)
    return regret_rho, regret_best


def static_score_ranking_no_user(num_users=5000, n_initial=4, test_frac=0.0, best_tie_mode='strict'):
    regret_rho_per_user = []
    regret_best_per_user = []
    items = np.arange(N_ITEMS)  # position space: item i = the user's i-th favourite
    for _ in range(num_users):
        pairwise_comparisons = convert_rankings_to_pairwise(items)
        np.random.shuffle(pairwise_comparisons)

        n_test = max(1, int(round(test_frac * len(pairwise_comparisons))))
        pool_pairs = pairwise_comparisons[n_test:]
        initial_pairs = select_initial_pairwise_comparisons(pool_pairs, items, n_initial, strategy='coverage')

        scores = np.zeros(N_ITEMS)
        for winner, _ in initial_pairs:
            scores[winner] += WIN_POINTS
        seen = {tuple(sorted((int(w), int(l)))) for w, l in initial_pairs}
        remaining = [(int(w), int(l)) for w, l in pool_pairs if tuple(sorted((int(w), int(l)))) not in seen]

        regret_rho_list = []
        regret_best_list = []
        num_comparisons_to_run = len(pool_pairs) - n_initial
        for _ in range(num_comparisons_to_run):
            regret_rho, regret_best = score_metrics(scores, best_tie_mode)
            regret_rho_list.append(regret_rho)
            regret_best_list.append(regret_best)

            winner, _ = remaining.pop(np.random.randint(len(remaining)))
            scores[winner] += WIN_POINTS

        regret_rho_per_user.append(regret_rho_list)
        regret_best_per_user.append(regret_best_list)
    return regret_rho_per_user, regret_best_per_user


def test_static_score_ranking():
    # All 45 PCs recover the exact ranking -> zero regret on both metrics.
    all_pcs = convert_rankings_to_pairwise(np.arange(N_ITEMS))
    scores = np.zeros(N_ITEMS)
    for winner, _ in all_pcs:
        scores[winner] += WIN_POINTS
    assert np.array_equal(rankdata(-scores, method='min'), np.arange(1, N_ITEMS + 1))
    regret_rho, regret_best = score_metrics(scores)
    assert regret_rho == 0.0 and regret_best == 0
    # No PCs -> everything tied: rho-regret 7 (all-ones ranking), strict top-1 error 9.
    regret_rho, regret_best = score_metrics(np.zeros(N_ITEMS))
    assert regret_rho == 7.0 and regret_best == N_ITEMS - 1
    print("Static score ranking self-tests passed!")


def summarize_at_budgets(regret_sets, labels, start_iter, budgets=(9, 15, 20, 43)):
    rho_sets, top1_sets = regret_sets
    print(f"\n{'method':<16}" + "".join(f"  rho@{b:<4} top1@{b:<4} best@{b:<3}" for b in budgets))
    for method_idx, label in enumerate(labels):
        row = f"{label:<16}"
        for budget in budgets:
            idx = budget - start_iter
            rho_vals = [run[idx] for run in rho_sets[method_idx] if len(run) > idx]
            top1_vals = [run[idx] for run in top1_sets[method_idx] if len(run) > idx]
            found = np.mean([v == 0 for v in top1_vals])
            row += f"  {np.mean(rho_vals):8.3f} {np.mean(top1_vals):9.3f} {found:8.1%}"
        print(row)
    print("(best@n = fraction of users whose true favourite is uniquely top-ranked at budget n)")


if __name__ == "__main__":
    os.chdir(REPO_ROOT)  # plot_regret_side_by_side writes to the repo-root 'plots/' folder
    np.random.seed(42)
    test_static_score_ranking()

    num_users = 5000
    n_initial = 4
    regret_rho_static, regret_best_static = static_score_ranking_no_user(num_users=num_users, n_initial=n_initial)

    results_dir = Path('use_cases/sushi_application/results')
    pd.DataFrame(regret_rho_static).to_csv(results_dir / 'sushi_no_user_static_score_rho.csv', header=False, index=False)
    pd.DataFrame(regret_best_static).to_csv(results_dir / 'sushi_no_user_static_score_top1.csv', header=False, index=False)

    # Merge with the saved DT/GP/random traces and replot the combined figure.
    npz_path = Path('plots/sushi_no_user_combined.npz')
    if npz_path.exists():
        saved = np.load(npz_path, allow_pickle=True)
        regret_sets = [list(panel) for panel in saved['regret_sets'].tolist()]
        labels = list(saved['labels'].tolist()) + [STATIC_LABEL]
        regret_sets[0].append(regret_rho_static)
        regret_sets[1].append(regret_best_static)
        plot_regret_side_by_side(
            regret_sets=regret_sets,
            labels=labels,
            titles=list(saved['titles'].tolist()),
            start_iter=int(saved['start_iter']),
            filename='sushi_no_user_combined_with_static.pdf',
            font_size=18,  # four legend entries no longer fit on one row at the default 23
        )
        print("Saved plots/sushi_no_user_combined_with_static.pdf")
        summarize_at_budgets(regret_sets, labels, start_iter=int(saved['start_iter']))
    else:
        print(f"{npz_path} not found; run sushi_pref_no_user.py first to plot the combined figure.")
        summarize_at_budgets([[regret_rho_static], [regret_best_static]], [STATIC_LABEL], start_iter=n_initial)
