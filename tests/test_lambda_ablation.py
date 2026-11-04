"""Tests for the tree-aware acquisition function alpha_DT = qEUBO + lambda * I_struct.

The claims under test are the ones the lambda sweep rests on:
  * I_struct vanishes for between-leaf pairs and equals the expected change in the
    within-leaf consistency score for within-leaf pairs;
  * lambda = 0 reproduces plain qEUBO over all candidate pairs;
  * lambda -> infinity reproduces the published within-leaf ("top-leaf pair")
    prioritization heuristic.

Run from the repository root (no test framework required):

    python tests/test_lambda_ablation.py

The trajectory-level tests need the SUSHI files, which are not redistributed with
the repository; they are skipped unless ``sushi3.idata`` and the order file are
readable under ``SUSHI_DATA_DIR`` (default: ``use_cases/sushi_application``).
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PC_BDT import BayesianPairwiseTree
from use_cases.sushi_application.sushi_lambda_ablation import ITEM_BOUNDS, load_sushi, run_single_trajectory
from use_cases.sushi_application.sushi_pref_no_user import AcquisitionFunctionWrapper
from use_cases.sushi_application.sushi_utils import translate_indices

SUSHI_DATA_DIR = os.environ.get('SUSHI_DATA_DIR', 'use_cases/sushi_application')


class SkipTest(Exception):
    """Raised when a test's data prerequisites are missing."""


def _one_dimensional_wrapper():
    """A two-leaf tree fitted on a single cross-split comparison.

    Items live on one numerical feature in [0, 3]; the only comparison is
    ``2 beats 0``, which splits the root at 1.0 and leaves both leaves empty of
    within-leaf comparisons.
    """
    comparisons = np.array([[[2.0], [0.0]]])
    tree = BayesianPairwiseTree(bounds=[(0, 3)], categorical_feature_indices=[],
                                min_split_score=0, min_samples_split=1, max_depth=5)
    wrapper = AcquisitionFunctionWrapper(tree=tree, initial_comparisons=comparisons)
    wrapper.fit(comparisons, verbose=False)
    return wrapper


def _sushi_wrapper(item_features, argsort, n_comparisons=4):
    """Fit a sushi tree on a few of one user's true comparisons."""
    comparisons = np.stack([item_features[argsort[:n_comparisons]],
                            item_features[argsort[1:n_comparisons + 1]]], axis=1)
    tree = BayesianPairwiseTree(bounds=ITEM_BOUNDS, categorical_feature_indices=[2],
                                min_split_score=0, min_samples_split=1, max_depth=15)
    wrapper = AcquisitionFunctionWrapper(tree=tree, initial_comparisons=comparisons)
    wrapper.fit(comparisons, verbose=False)
    return wrapper


def _sushi_data():
    try:
        return load_sushi(SUSHI_DATA_DIR, 'a')
    except (OSError, ValueError):
        raise SkipTest(f'SUSHI data not available in {SUSHI_DATA_DIR}')


def test_between_leaf_structural_gain_is_zero():
    wrapper = _one_dimensional_wrapper()
    assert wrapper.get_leaf_node([0.0]).leaf_id != wrapper.get_leaf_node([2.0]).leaf_id
    assert wrapper.structural_gain([0.0], [2.0]) == 0.0
    assert wrapper.structural_gain([2.0], [0.0]) == 0.0


def test_within_leaf_structural_gain_of_empty_leaf_is_one():
    """An empty leaf has consistency score 0; any comparison inside it scores 1."""
    wrapper = _one_dimensional_wrapper()
    assert wrapper.get_leaf_node([0.0]).leaf_id == wrapper.get_leaf_node([0.5]).leaf_id
    assert np.isclose(wrapper.structural_gain([0.0], [0.5]), 1.0)


def test_structural_gain_matches_manual_expectation_on_sushi():
    """I_struct equals the p-weighted change in the leaf's best consistency score."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    argsort = translate_indices(rankings[0], 'a')
    wrapper = _sushi_wrapper(item_features, argsort)

    checked_within_leaf_pair = False
    for i, j in ((a, b) for a in argsort for b in argsort if a < b):
        x_A, x_B = item_features[i], item_features[j]
        leaf_A, leaf_B = wrapper.get_leaf_node(x_A), wrapper.get_leaf_node(x_B)
        if leaf_A.leaf_id != leaf_B.leaf_id:
            assert wrapper.structural_gain(x_A, x_B) == 0.0
            continue
        leaf_comparisons = leaf_A._node_comparisons
        if leaf_comparisons is None or len(leaf_comparisons) == 0:
            leaf_comparisons = np.empty((0, 2, item_features.shape[1]))
        best_score = wrapper.tree._find_best_item_feature_score
        base = best_score(leaf_comparisons)
        a_wins = best_score(np.vstack((leaf_comparisons, np.stack((x_A, x_B))[np.newaxis])))
        b_wins = best_score(np.vstack((leaf_comparisons, np.stack((x_B, x_A))[np.newaxis])))
        assert np.isclose(wrapper.structural_gain(x_A, x_B), 0.5 * (a_wins - base) + 0.5 * (b_wins - base))
        checked_within_leaf_pair = True
    assert checked_within_leaf_pair, 'expected at least one within-leaf pair in the fitted tree'


def test_infinite_lambda_prefers_a_within_leaf_pair_when_one_gains_structure():
    """The lexicographic limit never spends a comparison between leaves if a leaf can be split."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    argsort = translate_indices(rankings[0], 'a')
    wrapper = _sushi_wrapper(item_features, argsort)

    candidate_pairs = [(item_features[i], item_features[j]) for i in argsort for j in argsort if i < j]
    scored = wrapper.score_candidates(candidate_pairs=candidate_pairs, lam=np.inf)
    gains, within_leaf = scored['structural_gains'], scored['within_leaf']
    assert np.all(gains[~within_leaf] == 0.0)
    assert np.any(gains > 0), 'expected at least one structurally informative pair'
    assert within_leaf[int(np.argmax(scored['scores']))]


def test_lambda_limits_reproduce_the_published_rules():
    """lambda = 0 is plain qEUBO; lambda -> infinity is the within-leaf heuristic."""
    item_features_df, rankings = _sushi_data()
    item_features = item_features_df.to_numpy()
    for lam, prioritize in ((0.0, 'none'), (np.inf, 'within')):
        for run_idx in range(3):
            argsort = translate_indices(rankings[run_idx], 'a')
            by_lambda = run_single_trajectory(item_features, argsort, (2,), lam=lam, prioritize='none', seed=run_idx)
            by_rule = run_single_trajectory(item_features, argsort, (2,), lam=None, prioritize=prioritize, seed=run_idx)
            assert by_lambda['selected_pair'] == by_rule['selected_pair'], f'lam={lam} diverges from {prioritize}'
            assert by_lambda['rho_regret'] == by_rule['rho_regret']
            assert by_lambda['top1_error'] == by_rule['top1_error']


def test_lam_rejects_a_candidate_restriction():
    wrapper = _one_dimensional_wrapper()
    try:
        wrapper.score_candidates(candidate_pairs=[([0.0], [2.0])], prioritize='within', lam=1.0)
    except ValueError:
        return
    raise AssertionError('expected ValueError when lam is combined with prioritize != "none"')


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith('test_')]
    failed, skipped = 0, 0
    for test in tests:
        try:
            test()
        except SkipTest as exc:
            skipped += 1
            print(f'SKIP {test.__name__}: {exc}')
        except AssertionError as exc:
            failed += 1
            print(f'FAIL {test.__name__}: {exc}')
        else:
            print(f'PASS {test.__name__}')
    print(f'\n{len(tests) - failed - skipped} passed, {failed} failed, {skipped} skipped')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
