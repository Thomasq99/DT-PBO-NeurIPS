from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def validate_comparisons(comparisons: np.ndarray) -> np.ndarray:
    comparisons = np.asarray(comparisons, dtype=float)
    if comparisons.ndim != 3 or comparisons.shape[1] != 2:
        raise ValueError("comparisons must have shape (n_comparisons, 2, d)")
    if comparisons.shape[0] == 0:
        raise ValueError("at least one comparison is required")
    if not np.isfinite(comparisons).all():
        raise ValueError("comparisons must contain only finite values")
    return comparisons


def comparisons_to_index_data(comparisons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert coordinate winner/loser pairs to unique points and indices."""
    comparisons = validate_comparisons(comparisons)
    points, inverse = np.unique(
        comparisons.reshape(-1, comparisons.shape[-1]),
        axis=0,
        return_inverse=True,
    )
    return points, inverse.reshape(-1, 2)


def fit_dt(
    comparisons: np.ndarray,
    bounds: Sequence[Sequence[float]],
    *,
    noise_prior_ratio: float = 0.25,
    min_samples_split: int = 1,
    max_depth: int = 50,
    min_split_score: float = 1.0,
    categorical_feature_indices: Sequence[int] = (),
    max_categories_for_split: int = 12,
    allow_uneven_splits: bool = True,
):
    from PC_BDT import BayesianPairwiseTree

    comparisons = validate_comparisons(comparisons)
    tree = BayesianPairwiseTree(
        bounds=[tuple(map(float, item)) for item in bounds],
        noise_prior_ratio=noise_prior_ratio,
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        min_split_score=min_split_score,
        categorical_feature_indices=list(categorical_feature_indices),
        max_categories_for_split=max_categories_for_split,
        allow_uneven_splits=allow_uneven_splits,
    )
    tree.fit(comparisons, verbose=False)
    return tree


def predict_dt(tree: Any, points: np.ndarray) -> np.ndarray:
    predictions, _ = tree.predict_utility(np.asarray(points, dtype=float))
    return np.asarray(predictions, dtype=float).reshape(-1)


def fit_gp(
    comparisons: np.ndarray,
    bounds: Sequence[Sequence[float]],
    *,
    kernel: str = "RBF",
    seed: int = 0,
):
    """Fit the same BoTorch PairwiseGP + Laplace model as the GP-qEUBO runner."""
    import gpytorch
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models.pairwise_gp import (
        PairwiseGP,
        PairwiseLaplaceMarginalLogLikelihood,
    )
    from botorch.models.transforms.input import Normalize

    comparisons = validate_comparisons(comparisons)
    points, comparison_indices = comparisons_to_index_data(comparisons)
    torch.manual_seed(int(seed))
    train_x = torch.as_tensor(points, dtype=torch.double)
    train_comp = torch.as_tensor(comparison_indices, dtype=torch.long)
    torch_bounds = torch.as_tensor(np.asarray(bounds, dtype=float).T, dtype=torch.double)
    model = PairwiseGP(
        train_x,
        train_comp,
        input_transform=Normalize(d=train_x.shape[-1], bounds=torch_bounds),
    )
    if kernel != "RBF":
        if not (kernel.startswith("Matern(") and kernel.endswith(")")):
            raise ValueError(f"Unknown GP kernel {kernel!r}")
        fraction = kernel.removeprefix("Matern(").removesuffix(")")
        if len(fraction) != 2 or not fraction.isdigit():
            raise ValueError(f"Expected kernel such as Matern(32), got {kernel!r}")
        nu = int(fraction[0]) / int(fraction[1])
        model.covar_module.base_kernel = gpytorch.kernels.MaternKernel(
            nu=nu,
            ard_num_dims=train_x.shape[-1],
        )
    mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model


def predict_gp(model: Any, points: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Predict pointwise means without constructing a 50k-by-50k covariance."""
    import torch

    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must have shape (n_points, d)")
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(points), max(1, int(batch_size))):
            batch = torch.as_tensor(
                points[start : start + batch_size],
                dtype=torch.double,
            )
            posterior = model.posterior(batch.unsqueeze(-2))
            chunks.append(posterior.mean.detach().cpu().numpy().reshape(-1))
    if chunks:
        return np.concatenate(chunks)
    return np.empty(0, dtype=float)


def predict_gp_mean_std(
    model: Any,
    points: np.ndarray,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise posterior mean and standard deviation in one batched pass.

    The posterior standard deviation is required because the epistemic
    uncertainty is part of the explanation target for BO surrogates
    (Chakraborty et al., 2026, include the GP posterior std alongside the
    mean in the dataset their rule explanations are built from).
    """
    import torch

    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must have shape (n_points, d)")
    mean_chunks, std_chunks = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(points), max(1, int(batch_size))):
            batch = torch.as_tensor(
                points[start : start + batch_size],
                dtype=torch.double,
            )
            posterior = model.posterior(batch.unsqueeze(-2))
            mean_chunks.append(posterior.mean.detach().cpu().numpy().reshape(-1))
            std_chunks.append(
                np.sqrt(
                    np.clip(
                        posterior.variance.detach().cpu().numpy().reshape(-1),
                        0.0,
                        None,
                    )
                )
            )
    if mean_chunks:
        return np.concatenate(mean_chunks), np.concatenate(std_chunks)
    return np.empty(0, dtype=float), np.empty(0, dtype=float)
