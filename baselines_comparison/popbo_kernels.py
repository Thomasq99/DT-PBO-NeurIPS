"""Additional numerical and CasADi kernels for the upstream POP-BO solver.

The upstream solver already supports RBF and Matérn-5/2. For Matérn-3/2
and Matérn-1/2 both symbolic kernel paths must also be overridden; changing
only the numerical Gram matrix would leave acquisition optimization wrong.

For the two new Matérn kernels, r = sqrt(squared_distance + 1e-16) is used
consistently in numerical and symbolic code. This smooths the coincidence
singularity for Ipopt (especially the nondifferentiable Matérn-1/2 kernel).
The radial smoothing scale is 1e-8 in lengthscale-normalized coordinates.
"""
import casadi as ca
import numpy as np
from popbo import POPBO

RADIAL_EPSILON = 1e-8


class AdditionalKernelARD:
    def __init__(self, kind, lengthscale, variance=1.0):
        self.kind = kind
        self.name = {'rbf': 'rbf', 'matern32': 'Mat32', 'matern12': 'Mat12'}[kind]
        self.lengthscale = np.atleast_1d(np.asarray(lengthscale, dtype=float))
        self.variance = np.atleast_1d(np.asarray(variance, dtype=float))
        if np.any(self.lengthscale <= 0) or np.any(self.variance <= 0):
            raise ValueError('Kernel lengthscales and variance must be positive')

    def radial(self, squared_distance, symbolic=False):
        exp, sqrt = (ca.exp, ca.sqrt) if symbolic else (np.exp, np.sqrt)
        if self.kind == 'rbf':
            return self.variance[0] * exp(-0.5 * squared_distance)
        r = sqrt(squared_distance + RADIAL_EPSILON**2)
        if self.kind == 'matern32':
            z = np.sqrt(3.0) * r
            return self.variance[0] * (1 + z) * exp(-z)
        return self.variance[0] * exp(-r)

    def K(self, X, X2=None):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        X2 = X if X2 is None else np.atleast_2d(np.asarray(X2, dtype=float))
        difference = (X[:, None, :] - X2[None, :, :]) / self.lengthscale
        return self.radial(np.sum(difference**2, axis=-1))


class KernelMixin:
    """Preserve upstream optimization; extend only its symbolic kernel hooks.

    A mixin so the same hooks can sit on top of the upstream POPBO class or the
    probit-likelihood variant in popbo_likelihoods.py."""

    def get_symb_K(self, input_x_var, len_scale_var):
        if self.kernel.name not in ('Mat32', 'Mat12'):
            return super().get_symb_K(input_x_var, len_scale_var)
        points = np.atleast_2d(np.asarray(input_x_var, dtype=float))
        scale = ca.reshape(len_scale_var, points.shape[1], 1)
        return ca.vertcat(*[
            ca.horzcat(*[self.kernel.radial(ca.sumsqr(ca.DM(x-y) / scale), symbolic=True)
                         for y in points]) for x in points])

    def get_symb_kt(self, param_input_x, var_x):
        if self.kernel.name not in ('Mat32', 'Mat12'):
            return super().get_symb_kt(param_input_x, var_x)
        points = np.atleast_2d(np.asarray(param_input_x, dtype=float))
        scale = ca.DM(self.kernel.lengthscale)
        return ca.vertcat(*[
            self.kernel.radial(ca.sumsqr((var_x-ca.DM(x)) / scale), symbolic=True)
            for x in points])


class KernelPOPBO(KernelMixin, POPBO):
    pass
