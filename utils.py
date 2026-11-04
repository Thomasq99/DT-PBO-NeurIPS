from __future__ import annotations
import numpy as np
import torch
from typing import Callable
from botorch.acquisition import AnalyticAcquisitionFunction
from botorch.exceptions.errors import UnsupportedError
from botorch.models.deterministic import DeterministicModel
from botorch.models.model import Model
from botorch.utils import draw_sobol_samples
from botorch.utils.transforms import (
    match_batch_shape,
    t_batch_mode_transform,
)
from torch import Tensor

from PC_BDT import BayesianPairwiseTree

SIGMA_JITTER = 1e-8

def min_max_scale(data, feature_range=(0, 1)):
    """Scales data to a given feature range (default [0, 1])."""
    data = np.asarray(data)
    if data.size == 0 or np.all(np.isnan(data)):  # Handle empty or all-NaN arrays
        return data  # Or return np.full_like(data, np.nan) if preferred

    # Calculate min and max ignoring NaNs
    data_min = np.nanmin(data)
    data_max = np.nanmax(data)

    if data_min == data_max:
        # Handle case where all values are the same (or only one non-NaN value)
        # Scale to the lower bound of the feature range, or average, or 0.
        # Here, scaling to feature_range[0] if all same.
        return np.full_like(data, feature_range[0], dtype=np.float64)

    # Perform scaling
    scaled_data = (data - data_min) / (data_max - data_min)
    scaled_data = scaled_data * (feature_range[1] - feature_range[0]) + feature_range[0]
    return scaled_data


def numpy_to_torch_utility(numpy_func: Callable) -> Callable:
    """
    Wrapper to convert a NumPy-based utility function to a PyTorch-based one.
    """

    def torch_func(X: torch.Tensor) -> torch.Tensor:
        if X.ndim == 1:
            X = X.unsqueeze(0)
        X_np = X.detach().cpu().numpy()
        y_np = numpy_func(X_np)
        return torch.from_numpy(np.asarray(y_np)).to(X)

    return torch_func


def generate_X_grid(bounds: torch.Tensor, num_points: int) -> torch.Tensor:
    """
    Generate X_grid of shape (num_points, d) in the given bounds.

    Args:
        bounds: Tensor of shape (2, d), with [lower; upper]
        num_points: number of points to generate

    Returns:
        X_grid: Tensor of shape (num_points, d)
    """
    d = bounds.shape[1]
    # Use Sobol (space-filling design, like LHS but better structure)
    X_grid = draw_sobol_samples(bounds=bounds, n=num_points, q=1).squeeze(1)  # shape: (num_points, d)
    return X_grid


def numpy_to_torch_utility(numpy_func):
    """Wraps a numpy utility function to accept and return torch tensors."""

    def torch_func(X_torch):
        X_numpy = X_torch.detach().cpu().numpy()
        utility_numpy = numpy_func(X_numpy)
        utility_numpy_array = np.atleast_1d(utility_numpy)
        return torch.from_numpy(utility_numpy_array).to(X_torch)

    return torch_func


def torch_to_numpy_utility(torch_func):
    """Wraps a torch utility function to accept and return numpy arrays."""

    def numpy_func(X_numpy):
        X_torch = torch.from_numpy(X_numpy).to(torch.double)
        utility_torch = torch_func(X_torch)
        return utility_torch.detach().cpu().numpy()

    return numpy_func

def generate_data_nD(n_samples, n_dims, bounds, utility_function):
    """Generates N-dimensional data points and their utility."""
    # Ensure bounds is a list/tuple of pairs, one for each dimension
    if len(bounds) != n_dims:
        raise ValueError("Length of bounds must match n_dims")

    X = np.random.uniform(low=[b[0] for b in bounds],
                          high=[b[1] for b in bounds],
                          size=(n_samples, n_dims))
    y = utility_function(X)
    return X, y


def generate_comparisons(y_values, n_comparisons, noise=0.0, replace=True):
    """Generates n_comparisons comparison indices based on utility values y_values."""
    n_samples = len(y_values)
    if n_samples < 2:
        return np.empty((0, 2), dtype=int)

    indices = np.arange(n_samples)
    pairs = np.array(np.meshgrid(indices, indices)).T.reshape(-1, 2)
    # Remove pairs comparing an item to itself
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]

    if not replace and n_comparisons > len(pairs):
        print(
            f"Warning: Requested {n_comparisons} comparisons without replacement, but only {len(pairs)} unique pairs "
            f"exist. Using {len(pairs)} pairs.")
        n_comparisons = len(pairs)

    chosen_indices = np.random.choice(len(pairs), n_comparisons, replace=replace)
    chosen_pairs = pairs[chosen_indices]

    # Determine winner/loser based on noisy utility difference
    winner_indices = []
    loser_indices = []
    for idx1, idx2 in chosen_pairs:
        u1 = y_values[idx1]
        u2 = y_values[idx2]
        diff = (u1 + np.random.normal(0, noise)) - (u2 + np.random.normal(0, noise))  # Add independent noise to each utility (consistent with DT)
        if diff > 0:  # item 1 is better (higher utility)
            winner_indices.append(idx1)
            loser_indices.append(idx2)
        else:  # item 2 is better or equal
            winner_indices.append(idx2)
            loser_indices.append(idx1)

    return np.array(list(zip(winner_indices, loser_indices)), dtype=int)


def estimate_median_gap(utility_func, dim, bounds, n_samples=10000, seed=42):
    rng = np.random.default_rng(seed)
    lows = np.array([b[0] for b in bounds])
    highs = np.array([b[1] for b in bounds])

    # Sample two independent sets of points
    X_a = rng.uniform(lows, highs, size=(n_samples, dim))
    X_b = rng.uniform(lows, highs, size=(n_samples, dim))

    # Evaluate utility
    f_a = utility_func(X_a)
    f_b = utility_func(X_b)

    # Compute absolute differences
    gaps = np.abs(f_a - f_b)
    return np.median(gaps)


def conditional_mvn_batch(
        mu_batch: torch.Tensor,  # shape: [batch_size, q]
        cov_batch: torch.Tensor,  # shape: [batch_size, q, q]
        mu_grid: torch.Tensor,  # shape: [m]
        cov_grid: torch.Tensor,  # shape: [m, m]
        cross_cov: torch.Tensor  # shape: [batch_size, q, m]
):
    """
    Apply MVN conditioning per batch, where the constraint is sum(grid_f) = 0.
    Returns:
        mu_c: [batch_size, q]
        cov_c: [batch_size, q, q]
    """
    # 1 vector: shape [m]
    one = torch.ones(mu_grid.shape[0], dtype=mu_grid.dtype, device=mu_grid.device)  # [m]

    # scalar denominator: [1]
    V = one @ cov_grid @ one
    V_inv = 1.0 / V.clamp(min=1e-8)

    # [batch, q]
    delta_mu = (cross_cov @ one) * (V_inv * (one @ mu_grid))  # broadcast scalar * [batch, q]
    mu_c = mu_batch - delta_mu

    # [batch, q, m] @ [m, 1] @ [1, m] @ [m, q]
    # = [batch, q, q]
    outer = torch.einsum("bqi,bpj->bqp", cross_cov, cross_cov)  # [b, q, q]
    cov_c = cov_batch - outer * V_inv

    return mu_c, cov_c


class AnalyticExpectedUtilityOfBestOption(AnalyticAcquisitionFunction):
    r"""Analytic Preferential Expected Utility of Best Options, i.e., Analytical EUBO"""

    def __init__(
        self,
        pref_model: Model,
        outcome_model: DeterministicModel | None = None,
        previous_winner: Tensor | None = None,
        conditional: bool = False,
        bounds: Tensor | None = None,
    ) -> None:
        r"""Analytic implementation of Expected Utility of the Best Option under the
        Laplace model (assumes a PairwiseGP is used as the preference model) as
        proposed in [Lin2022preference]_.

        Args:
            pref_model: The preference model that maps the outcomes (i.e., Y) to
                scalar-valued utility.
            outcome_model: A deterministic model that maps parameters (i.e., X) to
                outcomes (i.e., Y). The outcome model f defines the search space of
                Y = f(X). If model is None, we are directly calculating EUBO on
                the parameter space. When used with `OneSamplePosteriorDrawModel`,
                we are obtaining EUBO-zeta as described in [Lin2022preference]_.
            previous_winner: Tensor representing the previous winner in the Y space.
        """
        super().__init__(model=pref_model)
        # ensure the model is in eval mode
        self.add_module("outcome_model", outcome_model)
        self.register_buffer("previous_winner", previous_winner)

        tkwargs = {
            "dtype": pref_model.datapoints.dtype,
            "device": pref_model.datapoints.device,
        }
        std_norm = torch.distributions.normal.Normal(
            torch.zeros(1, **tkwargs),
            torch.ones(1, **tkwargs),
        )
        self.std_norm = std_norm
        self.conditional = conditional
        self.bounds = bounds

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        r"""Evaluate analytical EUBO on the candidate set X.

        Args:
            X: A `batch_shape x q x d`-dim Tensor, where `q = 2` if `previous_winner`
                is not `None`, and `q = 1` otherwise.

        Returns:
            The acquisition value for each batch as a tensor of shape `batch_shape`.
        """
        if not (
            ((X.shape[-2] == 2) and (self.previous_winner is None))
            or ((X.shape[-2] == 1) and (self.previous_winner is not None))
        ):
            raise UnsupportedError(
                f"{self.__class__.__name__} only support q=2 or q=1"
                "with a previous winner specified"
            )

        Y = X if self.outcome_model is None else self.outcome_model(X)

        if self.previous_winner is not None:
            Y = torch.cat([Y, match_batch_shape(self.previous_winner, Y)], dim=-2)

        pref_posterior = self.model.posterior(Y)
        pref_mean = pref_posterior.mean.squeeze(-1)
        pref_cov = pref_posterior.covariance_matrix

        if self.conditional:
            # Grid points for conditioning, such that the entire parameter space is covered
            # the condition needs to be over the sum of the entire parameter space being 0
            X_grid = generate_X_grid(self.bounds, 250)
            posterior_grid = self.model.posterior(X_grid)
            mu_grid = posterior_grid.mean.squeeze(-1)  #
            cov_grid = posterior_grid.mvn.covariance_matrix

            # Cross-covariance between X and X_grid
            cov_xg = self.model.covar_module(X, X_grid).evaluate()  # [batch_size, 2, 100]
            pref_mean, pref_cov = conditional_mvn_batch(pref_mean, pref_cov, mu_grid, cov_grid, cov_xg)
        # Calculate the acquisition value
        delta = pref_mean[..., 0] - pref_mean[..., 1]

        w = torch.tensor([1.0, -1.0], dtype=pref_cov.dtype, device=pref_cov.device)
        var = w @ pref_cov @ w
        sigma = torch.sqrt(var.clamp(min=SIGMA_JITTER))

        u = delta / sigma

        ucdf = self.std_norm.cdf(u)
        updf = torch.exp(self.std_norm.log_prob(u))
        acqf_val = sigma * (updf + u * ucdf)
        if self.previous_winner is None:
            acqf_val = acqf_val + pref_mean[..., 1]
        return acqf_val


class BayesianTreeWrapper:
    """
    A base class for wrappers, inspired by gym.Wrapper.
    It forwards all calls to the underlying tree object.
    """
    def __init__(self, tree):
        self.tree = tree

    def __getattr__(self, name):
        """
        Forwards any attribute access (e.g., wrapper.sigma) or method call
        (e.g., wrapper.fit()) to the wrapped tree object if it's not
        found on the wrapper itself.
        """
        return getattr(self.tree, name)
