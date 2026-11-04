"""Kernel formulas and consistency of POP-BO's numerical/symbolic paths."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baselines_comparison'))
from run_popbo import build_popbo_config, get_problem, Matern52ARD
from popbo_kernels import AdditionalKernelARD, KernelPOPBO, RADIAL_EPSILON
import casadi as ca
import numpy as np


class KernelTests(unittest.TestCase):
    def test_formulas_and_positive_semidefinite_covariance(self):
        points = np.array([[0., 0.], [1., 2.], [1., 2.], [-2., 1.]])
        for kind in ('rbf', 'matern32', 'matern12'):
            kernel = AdditionalKernelARD(kind, [1., 2.], 1.7)
            squared = np.sum(((points[:, None]-points[None, :])/[1., 2.])**2, axis=-1)
            r = np.sqrt(squared + RADIAL_EPSILON**2)
            expected = {'rbf': np.exp(-squared/2),
                        'matern32': (1+np.sqrt(3)*r)*np.exp(-np.sqrt(3)*r),
                        'matern12': np.exp(-r)}[kind] * 1.7
            np.testing.assert_allclose(kernel.K(points), expected, atol=1e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(kernel.K(points)).min(), -1e-12)

    def test_symbolic_values_and_derivatives_including_coincident_points(self):
        for dim in (1, 2, 6):
            rng = np.random.default_rng(42)
            points = rng.normal(size=(4, dim))
            lengthscale = np.arange(1, dim+1, dtype=float)
            for kind in ('rbf', 'matern32', 'matern12'):
                kernel = AdditionalKernelARD(kind, lengthscale)
                model = object.__new__(KernelPOPBO)
                model.kernel = kernel
                model.config = dict(kernel=kernel, var_dim=dim)
                x, ell = ca.MX.sym('x', dim), ca.MX.sym('ell', dim)
                kt = model.get_symb_kt(points, x)
                covariance = model.get_symb_K(points, ell)
                fn = ca.Function('kernel_check', [x, ell],
                                 [kt, covariance, ca.jacobian(kt, x),
                                  ca.hessian(ca.sum1(kt), x)[0]])
                for target in (points[0], rng.normal(size=dim)):
                    actual, matrix, jac, hessian = fn(target, lengthscale)
                    np.testing.assert_allclose(np.asarray(actual), kernel.K(points, [target]), atol=1e-12)
                    np.testing.assert_allclose(np.asarray(matrix), kernel.K(points), atol=1e-12)
                    self.assertTrue(np.isfinite(jac).all())
                    self.assertTrue(np.isfinite(hessian).all())

    def test_existing_matern52_default_preserved(self):
        config = build_popbo_config(get_problem('Branin2D'))
        self.assertIsInstance(config['kernel'], Matern52ARD)
        self.assertEqual(config['kernel'].name, 'Mat52')


if __name__ == '__main__':
    unittest.main()
