"""Selection invariants for the leaf-policy experiment (no SUSHI files needed)."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from use_cases.sushi_application.sushi_leaf_policy_ablation import LeafPairSelector


class LeafPolicyTests(unittest.TestCase):
    def setUp(self):
        self.items = np.array([[0, 0, group, oil, 0, 0, 0]
                               for group in range(4) for oil in (0, 1, 4)], dtype=float)
        leaves = [SimpleNamespace(leaf_id=i, prediction=4-i) for i in range(4)]
        self.wrapper = SimpleNamespace(get_leaf_node=lambda x: leaves[int(x[2])],
                                       comparison_history=np.array([self.items[:2]]))
        self.pairs = [(self.items[3*i], self.items[3*i+1]) for i in range(4)]

    def select(self, scope, pairs, seed=1, scores=None):
        selector = LeafPairSelector(self.items, scope, 'uniform', seed)
        scored = dict(pairs=pairs, scores=np.arange(len(pairs)) if scores is None else scores)
        index = selector(self.wrapper, scored)
        return pairs[index], selector.records[-1]

    def test_scope_restricts_leaves_and_broader_scope_is_exercised(self):
        for scope, allowed in [('top1', {0}), ('top3', {0, 1, 2}), ('all', {0, 1, 2, 3})]:
            seen = {int(self.select(scope, self.pairs, seed)[0][0][2]) for seed in range(80)}
            self.assertEqual(seen, allowed)

    def test_exhausted_top_leaf_falls_back_between_not_lower_within(self):
        cross = (self.items[0], self.items[3])
        pair, record = self.select('top1', self.pairs[1:] + [cross], scores=[50, 50, 50, 0])
        self.assertIs(pair, cross)
        self.assertEqual(record['selection_mode'], 'between_fallback')

    def test_depleted_between_pool_completes_budget(self):
        _, record = self.select('top1', self.pairs[1:])
        self.assertEqual(record['selection_mode'], 'pool_fallback')

    def test_closest_and_farthest_choose_correct_pairs(self):
        pairs = [(self.items[0], self.items[1]), (self.items[0], self.items[2])]
        for sampler, expected in [('closest', 0), ('farthest', 1)]:
            selector = LeafPairSelector(self.items, 'top1', sampler, 0)
            self.assertEqual(selector(self.wrapper, dict(pairs=pairs, scores=[0, 0])), expected)

    def test_nominal_category_distance_does_not_depend_on_code_gap(self):
        a = self.items[0].copy()
        b, c = a.copy(), a.copy()
        b[2], c[2] = 1, 11
        self.assertEqual(LeafPairSelector.distance((a, b)), LeafPairSelector.distance((a, c)))

    def test_pair_order_and_orientation_do_not_reveal_true_ranking(self):
        pairs = [(self.items[0], self.items[1]), (self.items[0], self.items[2])]
        reversed_pairs = [(b, a) for a, b in reversed(pairs)]
        for seed in range(10):
            a, _ = self.select('top1', pairs, seed, [0, 0])
            b, _ = self.select('top1', reversed_pairs, seed, [0, 0])
            self.assertEqual(LeafPairSelector.pair_key(a), LeafPairSelector.pair_key(b))


if __name__ == '__main__':
    unittest.main()
