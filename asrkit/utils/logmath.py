"""Numerically safe log-domain arithmetic.

Long products of probabilities underflow (``0.01 ** 300 == 0.0``), so the HMM algorithms work with
log-probabilities: products become sums, sums become ``logsumexp``, and ``max`` stays ``max``.
"""
from __future__ import annotations

import numpy as np

NEG_INF = -np.inf


def safe_log(x):
    """``log(x)`` with ``log(0) = -inf`` and no warnings."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(x)


def logsumexp(a, axis=None, keepdims=False):
    """Stable ``log(sum(exp(a)))``.

    Subtracts the largest term before exponentiating so nothing underflows.
    If every term is ``-inf`` the result is ``-inf`` (not NaN).
    """
    a = np.asarray(a, dtype=float)
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max_safe = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - a_max_safe), axis=axis, keepdims=True)) + a_max_safe
    if keepdims:
        return out
    if axis is None:
        return float(out.reshape(()))
    return np.squeeze(out, axis=axis)


def log_normalize(log_p, axis=-1):
    """Normalise log-weights so that ``exp`` of them sums to 1 along ``axis``."""
    log_p = np.asarray(log_p, dtype=float)
    return log_p - logsumexp(log_p, axis=axis, keepdims=True)


def normalize_rows(M, axis=-1):
    """Divide by the sum along ``axis`` (rows that sum to 0 are left as 0)."""
    M = np.asarray(M, dtype=float)
    s = M.sum(axis=axis, keepdims=True)
    return np.divide(M, s, out=np.zeros_like(M), where=s > 0)


def best_path_share(log_total, log_best):
    """Share of the total probability that the single best path carries: ``exp(log_best - log_total)``.

    ``log_total`` is the log of the sum over all paths (forward score) and ``log_best`` the log of the
    largest single path (Viterbi score), so the result lies in ``[0, 1]``: ``1`` means one path explains
    everything, small values mean the probability is spread over many paths.
    """
    log_total = float(log_total)
    log_best = float(log_best)
    if np.isneginf(log_total):
        return 0.0
    if log_best > log_total + 1e-9:
        raise ValueError("log_best cannot exceed log_total: the best path is one term of the total")
    return float(np.exp(min(log_best - log_total, 0.0)))
