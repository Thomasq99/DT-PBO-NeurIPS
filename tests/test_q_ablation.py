"""Tests for the best-of-q (q > 2) preference-query ablation on SUSHI-A.

The claims under test are the ones the q sweep rests on:
  * a best-of-q answer decomposes into exactly ``q - 1`` pairwise wins, and the
    oracle answer is the subset item the user ranks highest;
  * the Monte-Carlo ``E[max_i f_i]`` estimator reduces to the analytic pairwise
    qEUBO at ``q = 2``, both against the closed form and against the tree's own
    analytic implementation;
  * sampling the sum-zero-constrained leaf posterior is numerically sound;
  * at ``q = 2`` the sweep reproduces the published pairwise acquisition
    ``AcquisitionFunctionWrapper.suggest(strategy='eubo', prioritize='none')``
    query for query;
  * the query budget and the asked-subset bookkeeping hold.

Run from the repository root (no test framework required):

    python tests/test_q_ablation.py

The trajectory-level tests need the SUSHI files, which are not redistributed with
the repository; they are skipped unless ``sushi3.idata`` and the order file are
readable under ``SUSHI_DATA_DIR`` (default: ``use_cases/sushi_application``).
"""

import itertools
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PC_BDT import BayesianPairwiseTree
from use_cases.sushi_application.sushi_pref_no_user import AcquisitionFunctionWrapper
from use_cases.sushi_application.sushi_q_ablation import (
    ITEM_BOUNDS,
    _initial_asked_set,
    analytic_pair_eubo,
    best_of_q_to_pairs,
    comparison_features,
    enumerate_subsets,
    load_sushi,
    mc_expected_max,
    oracle_best,
    prepare_run,
    rank_positions,
    run_single_trajectory_q,
    sample_leaf_utilities,
    score_subsets_tree,
)
from use_cases.sushi_application.sushi_utils import translate_indices

SUSHI_DATA_DIR = os.environ.get('SUSHI_DATA_DIR', 'use_cases/sushi_application')


class SkipTest(Exception):
    """Raised when a test's data prerequisites are missing."""


def _one_dimensional_wrapper():
    """A two-leaf tree fitted on a single cross-split comparison.

    Items live on one numerical feature in [0, 3]; the only comparison is
    ``2 beats 0``, which splits the root at 1.0.
    """
    comparisons = np.array([[[2.0], [0.0]]])
    tree = BayesianPairwiseTree(bounds=[(0, 3)], categorical_feature_indices=[],
                                min_split_score=0, min_samples_split=1, max_depth=5)
    wrapper = AcquisitionFunctionWrapper(tree=tree, initial_comparisons=comparisons)
    wrapper.fit(comparisons, verbose=False)
    return wrapper


def _sushi_data():
    try:
        return load_sushi(SUSHI_DATA_DIR, 'a')
    except (OSError, ValueError):
        raise SkipTest(f'SUSHI data not available in {SUSHI_DATA_DIR}')


def _sushi_wrapper(item_features, argsort, n_comparisons=4):
    """Fit a sushi tree on a few of one user's true comparisons."""
    comparisons = np.stack([item_features[argsort[:n_comparisons]],
                            item_features[argsort[1:n_comparisons + 1]]], axis=1)
    tree = BayesianPairwiseTree(bounds=ITEM_BOUNDS, categorical_feature_indices=[2],
                                min_split_score=0, min_samples_split=1, max_depth=15)
    wrapper = AcquisitionFunctionWrapper(tree=tree, initial_comparisons=comparisons)
    wrapper.fit(comparisons, verbose=False)
    return wrapper


def _closed_form_expected_max(mu_A, mu_B, var_A, var_B, cov_AB):
    """E[max(X, Y)] for a bivariate normal."""
    theta = np.sqrt(max(var_A + var_B - 2 * cov_AB, 0.0))
    if theta <= 0:
        return max(mu_A, mu_B)
    delta = (mu_A - mu_B) / theta
    return mu_A * norm.cdf(delta) + mu_B * norm.cdf(-delta) + theta * norm.pdf(delta)


def test_mc_matches_closed_form_expected_max():
    """The MC estimator reproduces the bivariate closed form on a two-leaf tree."""
    wrapper = _one_dimensional_wrapper()
    mu = np.asarray(wrapper.tree.mu_leafs, dtype=float).reshape(-1)
    covariance = np.asarray(wrapper.tree.covariance_matrix, dtype=float)
    assert mu.size == 2, f'expected a two-leaf tree, got {mu.size} leaves'

    expected = _closed_form_expected_max(mu[0], mu[1], covariance[0, 0], covariance[1, 1], covariance[0, 1])
    n_samples = 500_000
    samples = sample_leaf_utilities(mu, covariance, n_samples, np.random.default_rng(0))
    estimate = mc_expected_max(samples, np.array([[0, 1]]))[0]

    # 3 standard errors of the MC mean of max(X, Y).
    tolerance = 3 * samples[:, [0, 1]].max(axis=1).std(ddof=1) / np.sqrt(n_samples)
    assert abs(estimate - expected) < tolerance, (
        f'MC E[max]={estimate:.6f} vs closed form {expected:.6f} (tol {tolerance:.6f})')


def test_mc_matches_analytic_eubo_at_q2_on_sushi():
    """At q=2 the MC estimator agrees with the tree's analytic qEUBO on every pair."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    argsort = translate_indices(rankings[0], 'a')
    wrapper = _sushi_wrapper(item_features, argsort)

    candidates = enumerate_subsets(argsort, 2)
    analytic = analytic_pair_eubo(wrapper, item_features, candidates)
    assert analytic is not None, 'analytic scorer returned None on a fitted tree'

    monte_carlo = score_subsets_tree(wrapper, item_features, analytic['subsets'],
                                     np.random.default_rng(1), strategy='eubo_mc', mc_samples=200_000)
    assert monte_carlo is not None
    assert monte_carlo['subsets'] == list(analytic['subsets']), 'MC scorer reordered the candidates'

    max_deviation = np.abs(np.asarray(monte_carlo['scores']) - np.asarray(analytic['scores'])).max()
    assert max_deviation < 0.05, f'max |MC - analytic| = {max_deviation:.4f} over {len(candidates)} pairs'

    mc_best = monte_carlo['subsets'][int(np.argmax(monte_carlo['scores']))]
    analytic_best = analytic['subsets'][int(np.argmax(analytic['scores']))]
    assert mc_best == analytic_best, f'argmax differs: MC {mc_best} vs analytic {analytic_best}'


def test_oracle_best_of_q_and_decomposition():
    """The oracle returns the highest-ranked subset item; feedback is q-1 wins."""
    argsort = np.array([7, 2, 9, 0, 4, 1, 8, 3, 6, 5])
    rank_of = rank_positions(argsort)
    features = np.arange(10 * 3, dtype=float).reshape(10, 3)

    for q in (2, 3, 4, 6):
        for subset in itertools.islice(itertools.combinations(argsort, q), 25):
            winner = oracle_best(subset, rank_of)
            best_by_position = min(subset, key=lambda item: list(argsort).index(item))
            assert winner == best_by_position, f'oracle picked {winner}, expected {best_by_position}'

            implied = best_of_q_to_pairs(winner, subset)
            assert len(implied) == q - 1, f'q={q} yielded {len(implied)} comparisons'
            assert all(w == winner for w, _ in implied), 'winner is not constant across implied pairs'
            assert {loser for _, loser in implied} == {int(i) for i in subset} - {winner}
            assert len({loser for _, loser in implied}) == q - 1, 'duplicate losers'
            # Every implied comparison must agree with the user's true ranking.
            assert all(rank_of[w] < rank_of[l] for w, l in implied)

            stacked = comparison_features(features, implied)
            assert stacked.shape == (q - 1, 2, 3), f'unexpected feature shape {stacked.shape}'
            assert np.array_equal(stacked[0, 0], features[winner])


def test_leaf_sampler_handles_singular_covariance():
    """Sampling the sum-zero-constrained posterior is finite and unbiased."""
    wrapper = _one_dimensional_wrapper()
    mu = np.asarray(wrapper.tree.mu_leafs, dtype=float).reshape(-1)
    covariance = np.asarray(wrapper.tree.covariance_matrix, dtype=float)

    # The sum-zero conditioning makes the posterior rank deficient, so a Cholesky
    # factor must not exist -- this is why the sampler uses an eigendecomposition.
    eigenvalues = np.linalg.eigvalsh(0.5 * (covariance + covariance.T))
    assert eigenvalues.min() < 1e-8, f'expected a (near) singular covariance, got {eigenvalues}'

    n_samples = 40_000
    samples = sample_leaf_utilities(mu, covariance, n_samples, np.random.default_rng(3))
    assert samples.shape == (n_samples, mu.size)
    assert np.isfinite(samples).all(), 'sampler produced non-finite values'

    standard_errors = np.sqrt(np.clip(np.diag(covariance), 1e-12, None) / n_samples)
    assert np.all(np.abs(samples.mean(axis=0) - mu) < 4 * standard_errors), 'sample mean is off'
    empirical = np.cov(samples, rowvar=False)
    assert np.abs(empirical - covariance).max() < 0.05 * max(np.abs(covariance).max(), 1.0)


def _reference_pairwise_trajectory(item_features, argsort, categorical_indices, n_queries,
                                   n_initial, n_holdout, seed):
    """Published pairwise loop: acquisition is ``suggest(strategy='eubo')`` verbatim."""
    initial_indices, test_pairs, _ = prepare_run(argsort, n_initial=n_initial, n_holdout=n_holdout, seed=seed)
    tree = BayesianPairwiseTree(bounds=ITEM_BOUNDS, categorical_feature_indices=list(categorical_indices),
                                min_split_score=0, min_samples_split=1, max_depth=15)
    wrapper = AcquisitionFunctionWrapper(
        tree=tree, initial_comparisons=comparison_features(item_features, initial_indices))

    rank_of = rank_positions(argsort)
    all_pairs = enumerate_subsets(argsort, 2)
    asked = _initial_asked_set(2, initial_indices, test_pairs)

    selected = []
    for _ in range(n_queries):
        wrapper.fit(wrapper.comparison_history, verbose=False)
        candidates = [pair for pair in all_pairs if frozenset(pair) not in asked]
        if not candidates:
            break
        candidate_features = [(item_features[a], item_features[b]) for a, b in candidates]
        index_by_id = {id(pair): idx for idx, pair in enumerate(candidate_features)}
        chosen = wrapper.suggest(strategy='eubo', candidate_pairs=candidate_features,
                                 prioritize='none', verbose=False)
        assert chosen is not None, 'published suggest() returned no pair'
        subset = candidates[index_by_id[id(chosen)]]
        winner = oracle_best(subset, rank_of)
        wrapper.add_comparison(comparison_features(item_features, best_of_q_to_pairs(winner, subset)))
        asked.add(frozenset(subset))
        selected.append(tuple(sorted(subset)))
    return selected


def test_q2_selection_matches_published_suggest():
    """The q=2 arm asks exactly the queries the published pairwise acquisition asks."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    n_queries = 20

    for seed in (0, 1, 2):
        argsort = translate_indices(rankings[seed], 'a')
        reference = _reference_pairwise_trajectory(item_features, argsort, (2,), n_queries=n_queries,
                                                   n_initial=4, n_holdout=1, seed=seed)
        trace = run_single_trajectory_q(item_features, argsort, (2,), q=2, arm='tree_qeubo',
                                        n_queries=n_queries, n_initial=4, n_holdout=1, seed=seed)
        assert trace['selected_subset'] == reference, (
            f'seed {seed}: q=2 arm diverged from the published path\n'
            f'  ablation: {trace["selected_subset"]}\n  published: {reference}')
        assert trace['fit_failures'] == 0, f'seed {seed}: unexpected refit failures'


def test_budget_and_bookkeeping_invariants():
    """Budgets, asked-subset uniqueness, and history growth hold for q > 2."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    argsort = translate_indices(rankings[0], 'a')
    n_queries, n_initial, q = 6, 4, 3

    trace = run_single_trajectory_q(item_features, argsort, (2,), q=q, arm='tree_qeubo',
                                    n_queries=n_queries, n_initial=n_initial, n_holdout=1,
                                    seed=0, mc_samples=256)
    assert len(trace['rho_regret']) == n_queries
    assert len(trace['top1_error']) == n_queries
    assert len(trace['selected_subset']) == n_queries

    subsets = trace['selected_subset']
    assert all(len(subset) == q for subset in subsets), 'a query had the wrong cardinality'
    assert len({frozenset(subset) for subset in subsets}) == n_queries, 'a subset was asked twice'

    rank_of = rank_positions(argsort)
    for subset in subsets:
        winner = oracle_best(subset, rank_of)
        assert all(rank_of[winner] < rank_of[loser] for _, loser in best_of_q_to_pairs(winner, subset))

    repeat = run_single_trajectory_q(item_features, argsort, (2,), q=q, arm='tree_qeubo',
                                     n_queries=n_queries, n_initial=n_initial, n_holdout=1,
                                     seed=0, mc_samples=256)
    assert repeat['selected_subset'] == subsets, 'same seed produced a different trajectory'

    random_trace = run_single_trajectory_q(item_features, argsort, (2,), q=q, arm='tree_random',
                                           n_queries=n_queries, n_initial=n_initial, n_holdout=1, seed=0)
    assert len({frozenset(subset) for subset in random_trace['selected_subset']}) == n_queries


def test_history_growth_is_q_minus_one_per_query():
    """Each answered best-of-q query adds exactly q-1 rows to the training set."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    argsort = translate_indices(rankings[1], 'a')
    n_initial, n_queries = 4, 5

    for q in (2, 3, 4):
        initial_indices, test_pairs, _ = prepare_run(argsort, n_initial=n_initial, n_holdout=1, seed=1)
        tree = BayesianPairwiseTree(bounds=ITEM_BOUNDS, categorical_feature_indices=[2],
                                    min_split_score=0, min_samples_split=1, max_depth=15)
        wrapper = AcquisitionFunctionWrapper(
            tree=tree, initial_comparisons=comparison_features(item_features, initial_indices))
        rank_of = rank_positions(argsort)
        asked = _initial_asked_set(q, initial_indices, test_pairs)
        candidates = [s for s in enumerate_subsets(argsort, q) if frozenset(s) not in asked]

        assert wrapper.comparison_history.shape == (n_initial, 2, item_features.shape[1])
        for step, subset in enumerate(candidates[:n_queries], start=1):
            winner = oracle_best(subset, rank_of)
            wrapper.add_comparison(comparison_features(item_features, best_of_q_to_pairs(winner, subset)))
            expected_rows = n_initial + step * (q - 1)
            assert wrapper.comparison_history.shape[0] == expected_rows, (
                f'q={q}, step {step}: history has {wrapper.comparison_history.shape[0]} rows, '
                f'expected {expected_rows}')


def test_gp_candidate_tensor_shape():
    """The GP arm's candidate tensor is (n_candidates, q, d) in candidate order."""
    torch.manual_seed(0)
    item_features_torch = torch.rand(10, 7, dtype=torch.double)
    candidates = [tuple(subset) for subset in itertools.combinations(range(10), 3)]
    candidate_tensor = item_features_torch[torch.as_tensor(np.asarray(candidates, dtype=np.int64))]

    assert candidate_tensor.shape == (120, 3, 7), f'unexpected shape {tuple(candidate_tensor.shape)}'
    assert torch.equal(candidate_tensor[0], item_features_torch[list(candidates[0])])
    assert torch.equal(candidate_tensor[-1], item_features_torch[list(candidates[-1])])
    assert torch.isfinite(candidate_tensor).all()


def main():
    tests = [value for name, value in sorted(globals().items())
             if name.startswith('test_') and callable(value)]
    passed, skipped, failed = 0, 0, 0
    for test in tests:
        try:
            test()
        except SkipTest as exc:
            print(f'SKIP {test.__name__}: {exc}')
            skipped += 1
        except AssertionError as exc:
            print(f'FAIL {test.__name__}: {exc}')
            failed += 1
        except Exception as exc:  # noqa: BLE001 - report unexpected errors like failures
            print(f'ERROR {test.__name__}: {type(exc).__name__}: {exc}')
            failed += 1
        else:
            print(f'PASS {test.__name__}')
            passed += 1
    print(f'\n{passed} passed, {skipped} skipped, {failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
