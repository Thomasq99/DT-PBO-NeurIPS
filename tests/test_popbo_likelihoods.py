"""The probit POP-BO variant replaces exactly the Bradley-Terry log-likelihood."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baselines_comparison'))
import run_popbo  # noqa: F401  (puts the upstream POP-BO source on sys.path)
from popbo_likelihoods import ProbitKernelPOPBO, popbo_class
from popbo_kernels import KernelPOPBO
import casadi as ca
import numpy as np
from scipy.stats import norm


class ProbitLikelihoodTests(unittest.TestCase):
    def test_matches_scipy_logcdf(self):
        rng = np.random.default_rng(0)
        y = rng.uniform(-3, 3, size=12)
        one = rng.integers(0, 2, size=11)
        var_y = ca.MX.sym('y', 12)
        model = object.__new__(ProbitKernelPOPBO)
        fn = ca.Function('ll', [var_y], [model.symb_log_likelihood(var_y, one)])
        signs = 2 * one - 1
        expected = norm.logcdf(signs * (y[1:] - y[:-1])).sum()
        self.assertAlmostEqual(float(fn(y)), expected, places=10)

    def test_extreme_box_values_stay_finite(self):
        model = object.__new__(ProbitKernelPOPBO)
        var_y = ca.MX.sym('y', 2)
        fn = ca.Function('ll', [var_y], [model.symb_log_likelihood(var_y, [1])])
        self.assertTrue(np.isfinite(float(fn([3.0, -3.0]))))
        self.assertTrue(np.isfinite(float(fn([-3.0, 3.0]))))

    def test_class_selection(self):
        self.assertIs(popbo_class('logistic'), KernelPOPBO)
        self.assertIs(popbo_class('probit'), ProbitKernelPOPBO)
        self.assertFalse(hasattr(KernelPOPBO, 'symb_log_likelihood'))


if __name__ == '__main__':
    unittest.main()
