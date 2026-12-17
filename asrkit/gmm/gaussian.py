"""Gaussian densities. A density scores a point; it is not a probability and can exceed 1."""
from __future__ import annotations

import numpy as np

SQRT_2PI = np.sqrt(2.0 * np.pi)
LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)       # ~0.92


def z_score(x, mu, sigma):
    """How many sigma-widths x is from the centre: ``z = (x - mu) / sigma``."""
    return (np.asarray(x, dtype=float) - mu) / sigma


def gaussian_pdf(x, mu, sigma):
    """``N(x; mu, sigma) = exp(-z^2/2) / (sqrt(2 pi) sigma)``.

    The peak height is ``0.4 / sigma``, so the density can exceed 1 (sigma = 0.1 -> ~4).
    """
    z = z_score(x, mu, sigma)
    return np.exp(-0.5 * z ** 2) / (SQRT_2PI * sigma)


def gaussian_logpdf(x, mu, sigma):
    """``log N = -log(sqrt(2 pi) sigma) - z^2 / 2``."""
    z = z_score(x, mu, sigma)
    return -LOG_SQRT_2PI - np.log(sigma) - 0.5 * z ** 2


def peak_height(sigma):
    """Height at the centre: ``1 / (sqrt(2 pi) sigma)`` ~ ``0.4 / sigma``."""
    return 1.0 / (SQRT_2PI * np.asarray(sigma, dtype=float))


def diag_gaussian_logpdf(X, mean, var):
    """Diagonal-covariance D-dim Gaussian: a product of D one-dimensional Gaussians.

    ``X`` is ``(T, D)``; ``mean``/``var`` are ``(D,)`` -> ``(T,)`` log-densities.
    A 39-D bump therefore has 39 means and 39 variances.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    mean, var = np.asarray(mean, dtype=float), np.asarray(var, dtype=float)
    return -0.5 * np.sum(np.log(2.0 * np.pi * var) + (X - mean) ** 2 / var, axis=1)
