import numpy as np


def levy_nD(x):
    """Levy function for N dimensions."""
    x = np.asarray(x)
    d = x.shape[-1]  # Get dimension from last axis
    w = 1 + (x - 1) / 4

    term1 = np.sin(np.pi * w[..., 0]) ** 2
    term3 = (w[..., d - 1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[..., d - 1]) ** 2)

    term2_sum = 0
    if d > 1:
        indices = np.arange(d - 1)
        term2_sum = np.sum((w[..., indices] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[..., indices] + 1) ** 2), axis=-1)

    return -(term1 + term2_sum + term3)


def braninmodif(x, a=1, b=5.1 / (4 * np.pi ** 2), c=5 / np.pi, r=6, s=10, t=1 / (8 * np.pi)):
    x = np.asarray(x)
    x1 = x[..., 0]
    x2 = x[..., 1]

    term1 = a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2
    term2 = s * (1 - t) * np.cos(x1)

    return -(term1 + term2 + s)


def hart3(xx):
    alpha = np.array([1.0, 1.2, 3.0, 3.2])[:, None]  # shape (4, 1)
    A = np.array([
        [3.0, 10.0, 30.0],
        [0.1, 10.0, 35.0],
        [3.0, 10.0, 30.0],
        [0.1, 10.0, 35.0],
    ])  # shape (4, 3)
    P = 1e-4 * np.array([
        [3689, 1170, 2673],
        [4699, 4387, 7470],
        [1091, 8732, 5547],
        [381, 5743, 8828],
    ])  # shape (4, 3)

    xx = np.atleast_2d(xx)  # shape (n_samples, 3)
    diff = xx[None, :, :] - P[:, None, :]   # shape (4, n_samples, 3)
    inner = np.sum(A[:, None, :] * diff**2, axis=2)  # shape (4, n_samples)
    outer = np.sum(alpha * np.exp(-inner), axis=0)   # shape (n_samples,)

    return outer


def hart3_slice(xy, z=0.7):
    xy = np.atleast_2d(xy)  # shape (n_samples, 2)

    # Add z as third column
    z_col = np.full((xy.shape[0], 1), z)
    xyz = np.hstack([xy, z_col])  # shape (n_samples, 3)

    return hart3(xyz)


def hart6(xx):
    alpha = np.array([1.0, 1.2, 3.0, 3.2])[:, None]  # shape (4,1)
    A = np.array([
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14]
    ])  # shape (4,6)
    P = 1e-4 * np.array([
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381]
    ])  # shape (4,6)

    xx = np.atleast_2d(xx)  # shape (n_samples, 6)
    diff = xx[None, :, :] - P[:, None, :]  # shape (4, n_samples, 6)
    inner = np.sum(A[:, None, :] * diff ** 2, axis=2)  # shape (4, n_samples)
    outer = np.sum(alpha * np.exp(-inner), axis=0)  # shape (n_samples,)

    return (2.58 + outer) / 1.94


def hart6_not_scaled(xx):
    alpha = np.array([1.0, 1.2, 3.0, 3.2])[:, None]  # shape (4,1)
    A = np.array([
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14]
    ])  # shape (4,6)
    P = 1e-4 * np.array([
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381]
    ])  # shape (4,6)

    xx = np.atleast_2d(xx)  # shape (n_samples, 6)
    diff = xx[None, :, :] - P[:, None, :]  # shape (4, n_samples, 6)
    inner = np.sum(A[:, None, :] * diff ** 2, axis=2)  # shape (4, n_samples)
    outer = np.sum(alpha * np.exp(-inner), axis=0)  # shape (n_samples,)

    return outer


def michalewicz_utility(X, m=10):
    X = np.atleast_2d(X)
    n_dims = X.shape[1]
    i = np.arange(1, n_dims + 1)

    # The formula is a sum over dimensions
    sum_term = np.sum(np.sin(X) * (np.sin(i * X ** 2 / np.pi)) ** (2 * m), axis=1)

    return sum_term


def schwefel(x):
    x = np.atleast_2d(x)
    d = x.shape[-1]
    return -1*(418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1))


def rosen(xx):
    xx = np.atleast_2d(xx)  # Ensure input is 2D
    return -np.sum(100 * (xx[:, 1:] - xx[:, :-1] ** 2) ** 2 + (xx[:, :-1] - 1) ** 2, axis=1)


def dejong5(xx):
    xx = np.atleast_2d(xx)
    if xx.shape[1] != 2:
        raise ValueError("Input must have 2 columns for x1 and x2.")

    x1 = xx[:, 0]
    x2 = xx[:, 1]

    a = np.array([-32, -16, 0, 16, 32])
    a1_coords = np.tile(a, 5)
    a2_coords = np.repeat(a, 5)

    ii = np.arange(1, 26)
    term2 = (x1[:, np.newaxis] - a1_coords)**6
    term3 = (x2[:, np.newaxis] - a2_coords)**6

    denominators = ii + term2 + term3
    terms = 1 / denominators

    total_sum = np.sum(terms, axis=1)

    y = -1 / (0.002 + total_sum)

    return y


def holder(xx):
    xx = np.atleast_2d(xx)
    if xx.shape[1] != 2:
        raise ValueError("Input must have 2 columns for x1 and x2.")

    x1 = xx[:, 0]
    x2 = xx[:, 1]

    fact1 = np.sin(x1) * np.cos(x2)
    fact2 = np.exp(np.abs(1 - np.sqrt(x1**2 + x2**2) / np.pi))

    y = np.abs(fact1 * fact2)

    return y


def ackley(xx, a=20, b=0.2, c=2*np.pi):
    xx = np.atleast_2d(xx)
    d = xx.shape[-1]

    sum1 = np.sum(xx**2, axis=-1)
    sum2 = np.sum(np.cos(c * xx), axis=-1)

    term1 = -a * np.exp(-b * np.sqrt(sum1 / d))
    term2 = -np.exp(sum2 / d)

    y = term1 + term2 + a + np.exp(1)

    return -y
