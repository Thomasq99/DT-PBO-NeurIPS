import numpy as np
from scipy import stats


def pairwise_expected_improvement(
    pair,
    mean,
    covariance,
    best_f,
    n_samples=10_000,
    seed=None):
    pair_mean = mean[list(pair)]
    pair_covariance = covariance[np.ix_(pair, pair)]
    rng = np.random.default_rng(seed)

    samples = rng.multivariate_normal(
        mean=pair_mean,
        cov=pair_covariance,
        size=n_samples,
    )

    pair_best = np.max(samples, axis=1)
    improvement = np.maximum(pair_best - best_f, 0.0)

    return improvement.mean()



def pairwise_thompson_sampling(
    mean,
    covariance,
    seed=None,
    allow_same_leaf=False,
):
    """
    Select two leaves using double Thompson sampling.

    Parameters
    ----------
    mean : array_like, shape (n,)
        Posterior mean utility of each leaf.
    covariance : array_like, shape (n, n)
        Joint posterior covariance between leaves.
    seed : int or None
        Seed for reproducibility.
    allow_same_leaf : bool, default=False
        Whether both selected indices may be identical.

    Returns
    -------
    i, j : int
        Indices of the selected leaves.
    """
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)

    n = mean.size

    if covariance.shape != (n, n):
        raise ValueError(
            f"covariance must have shape {(n, n)}, "
            f"got {covariance.shape}"
        )

    if n < 2 and not allow_same_leaf:
        raise ValueError("At least two leaves are required.")

    rng = np.random.default_rng(seed)

    sample_1 = rng.multivariate_normal(mean, covariance)
    i = int(np.argmax(sample_1))

    if allow_same_leaf:
        sample_2 = rng.multivariate_normal(mean, covariance)
        j = int(np.argmax(sample_2))
    else:
        # Keep drawing until a different opponent is selected.
        while True:
            sample_2 = rng.multivariate_normal(mean, covariance)
            j = int(np.argmax(sample_2))

            if j != i:
                break

    return i, j



def pairwise_mpes(
    mean,
    covariance,
    leaf_i,
    leaf_j,
    n_samples=10000,
    temperature=1.0,
    seed=None,
):
    """
    Multinomial Predictive Entropy Search (MPES) score for one pair of leaves.

    Parameters
    ----------
    mean : (n,) ndarray
        Posterior mean of all leaves.

    covariance : (n, n) ndarray
        Posterior covariance between leaves.

    leaf_i, leaf_j : int
        Candidate leaves to compare.

    n_samples : int
        Number of Monte Carlo samples.

    temperature : float
        Softmax temperature.

    seed : int or None
        Random seed.

    Returns
    -------
    float
        Estimated mutual information (MPES score).
    """
    rng = np.random.default_rng(seed)

    # Sample latent utilities for ALL leaves
    samples = rng.multivariate_normal(
        mean,
        covariance,
        size=n_samples,
    )

    # Which leaf is globally optimal?
    x_star = np.argmax(samples, axis=1)

    n_leaves = len(mean)

    # Estimate P(X*)
    p_xstar = np.bincount(
        x_star,
        minlength=n_leaves,
    ).astype(float)
    p_xstar /= n_samples

    # Pairwise choice probabilities
    logits = samples[:, [leaf_i, leaf_j]] / temperature
    logits -= logits.max(axis=1, keepdims=True)

    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    # Estimate P(X*, Y)
    joint = np.zeros((n_leaves, 2))

    np.add.at(joint, x_star, probs)

    joint /= n_samples

    # P(Y)
    p_y = joint.sum(axis=0)

    # Mutual information
    score = 0.0

    for k in range(n_leaves):
        for y in range(2):
            if joint[k, y] > 0:
                score += (
                    joint[k, y]
                    * np.log(
                        joint[k, y]
                        / (p_xstar[k] * p_y[y])
                    )
                )

    return score


def calculate_EUBO_score(pair, means, covariance):
    mean_diff = means[pair[0]] - means[pair[1]]
    std = np.sqrt(covariance[pair[0], pair[0]] + covariance[pair[1], pair[1]] - 2*covariance[pair[0], pair[1]])
    if not np.isfinite(std) or std <= 0:
        return max(means[pair[0]], means[pair[1]])
    return mean_diff * stats.norm.cdf(mean_diff/std) + std * stats.norm.pdf(mean_diff/std) + means[pair[1]]


def calculate_EUBO_scores_mc(leaf_tuples, means, covariance, mc_samples=512):
        """Monte-Carlo ``E[max_i f_i]`` for leaf q-tuples (no closed form for q > 2).

        The leaf posterior is conditioned on the utilities summing to zero, so
        the covariance is rank deficient and has no Cholesky factor; sampling
        goes through an eigendecomposition with the spectrum clipped at zero.
        One sample matrix is shared by all tuples (common random numbers), which
        stabilizes their ranking.
        """
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        samples = means + np.random.standard_normal((mc_samples, len(means))) @ factor.T
        return samples[:, np.asarray(leaf_tuples, dtype=int)].max(axis=2).mean(axis=0)



