"""Elementwise and normalisation primitives (forward only, plain NumPy)."""
from __future__ import annotations

import numpy as np

from ..utils.logmath import log_normalize

__all__ = ["sigmoid", "softmax", "log_softmax", "relu", "elu", "swish", "glu", "layer_norm", "batch_norm_infer",
           "linear"]


def sigmoid(x):
    """Logistic function, stable for large ``|x|``."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def log_softmax(x, axis: int = -1):
    """``log softmax`` along ``axis``."""
    return log_normalize(x, axis=axis)


def softmax(x, axis: int = -1):
    """Softmax along ``axis`` (rows sum to 1)."""
    return np.exp(log_normalize(x, axis=axis))


def relu(x):
    """``max(x, 0)``."""
    return np.maximum(np.asarray(x, dtype=float), 0.0)


def elu(x, alpha: float = 1.0):
    """Exponential linear unit: ``x`` for ``x > 0``, ``alpha * (exp(x) - 1)`` otherwise."""
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0.0)))


def swish(x):
    """``x * sigmoid(x)`` (a smooth ReLU, also called SiLU)."""
    x = np.asarray(x, dtype=float)
    return x * sigmoid(x)


def glu(x, axis: int = -1):
    """Gated linear unit: split ``axis`` in two halves; one half decides how much of the other passes."""
    x = np.asarray(x, dtype=float)
    if x.shape[axis] % 2:
        raise ValueError("glu needs an even size along the split axis")
    a, b = np.split(x, 2, axis=axis)
    return a * sigmoid(b)


def layer_norm(x, gamma=None, beta=None, eps: float = 1e-5):
    """Normalise the last axis to zero mean and unit variance, then scale and shift."""
    x = np.asarray(x, dtype=float)
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def batch_norm_infer(x, mean, var, gamma=None, beta=None, eps: float = 1e-5):
    """Inference-mode batch normalisation with stored statistics (per channel on the last axis).

    It looks at one frame at a time, so it is causal.
    """
    y = (np.asarray(x, dtype=float) - mean) / np.sqrt(var + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def linear(x, w, b=None):
    """``x @ w + b`` with ``w`` of shape ``(in, out)``."""
    y = np.asarray(x, dtype=float) @ w
    return y if b is None else y + b
