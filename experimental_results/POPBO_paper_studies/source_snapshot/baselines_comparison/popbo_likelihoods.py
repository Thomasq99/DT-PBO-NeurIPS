"""Thurstone (probit) likelihood variant of the upstream POP-BO solver.

Upstream POP-BO hardcodes the Bradley-Terry (logistic) log-likelihood

    sum_k  one_k * y_{k+1} + (1 - one_k) * y_k - log(exp(y_{k+1}) + exp(y_k))
         = sum_k  log sigmoid(s_k * (y_{k+1} - y_k)),     s_k = 2 * one_k - 1,

as an inline CasADi expression in six methods (MLE update, length-scale update,
acquisition, lower/upper confidence bounds, maximum advantage). To swap it
without forking that code, the upstream module source is read, each of those six
blocks is replaced by a call to ``self.symb_log_likelihood`` (the substitution
count is checked), and the result is compiled into a separate class. The
original ``popbo.POPBO`` and the external ~/POP-BO checkout are unchanged.

The probit form matches DT-PBO's (PC_BDT.log_posterior_probit with sigma = 1):

    sum_k  log Phi(s_k * (y_{k+1} - y_k)).

All latent values are boxed to [y_lb, y_ub] = [-3, 3] by POP-BO, so the argument
of Phi lies in [-6, 6] and log(0.5 * (1 + erf(z / sqrt(2)))) stays finite
(Phi(-6) ~ 1e-9) without an erfc, which CasADi does not provide.
"""
import inspect
import re

import casadi
import numpy as np
import popbo as upstream_popbo

from popbo_kernels import KernelMixin

LIKELIHOODS = ("logistic", "probit")

_LL_BLOCK = re.compile(
    r"LL = sum\(var_y\[k\+1\] \* one_arr\[k\] for k in range\(self\.num_data\)\).*?"
    r"# loglikelihood of the historical y",
    re.DOTALL,
)
_N_LL_BLOCKS = 6


def _compile_probit_base():
    source = inspect.getsource(upstream_popbo)
    patched, n = _LL_BLOCK.subn("LL = self.symb_log_likelihood(var_y, one_arr)", source)
    if n != _N_LL_BLOCKS:
        raise RuntimeError(
            f"Expected {_N_LL_BLOCKS} Bradley-Terry log-likelihood blocks in "
            f"{upstream_popbo.__file__}, found {n}; the upstream source changed.")
    namespace = {"__name__": "popbo_probit"}
    exec(compile(patched, f"{upstream_popbo.__file__} [probit]", "exec"), namespace)
    return namespace["POPBO"]


class ProbitPOPBO(_compile_probit_base()):
    def symb_log_likelihood(self, var_y, one_arr):
        if len(one_arr) == 0:
            return 0
        diff = casadi.vertcat(*[var_y[k + 1] - var_y[k] for k in range(len(one_arr))])
        signs = casadi.DM(2.0 * np.asarray(one_arr, dtype=float) - 1.0)
        z = signs * diff
        return casadi.sum1(casadi.log(0.5 * (1 + casadi.erf(z / np.sqrt(2.0)))))


class ProbitKernelPOPBO(KernelMixin, ProbitPOPBO):
    pass


def popbo_class(likelihood):
    from popbo_kernels import KernelPOPBO
    if likelihood == "logistic":
        return KernelPOPBO
    if likelihood == "probit":
        return ProbitKernelPOPBO
    raise ValueError(f"Unknown likelihood {likelihood!r}; options: {LIKELIHOODS}")
