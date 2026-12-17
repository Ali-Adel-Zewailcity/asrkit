"""Feature normalisation: per-utterance / global mean-variance, sliding-window CMVN, range scaling."""
from __future__ import annotations

import numpy as np


def mean_variance_normalize(feat, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    """Zero mean / unit variance (``axis=0`` -> each channel over time, i.e. per-utterance CMVN)."""
    feat = np.asarray(feat, dtype=float)
    return (feat - feat.mean(axis=axis, keepdims=True)) / (feat.std(axis=axis, keepdims=True) + eps)


def global_stats(list_of_feats):
    """Mean and standard deviation over a whole training set -> ``(mean, std)``."""
    allf = np.concatenate(list_of_feats, axis=0)
    return allf.mean(axis=0), allf.std(axis=0)


def apply_global_stats(feat, mean, std, eps: float = 1e-8) -> np.ndarray:
    return (np.asarray(feat) - mean) / (std + eps)


def sliding_cmvn(feat, window: int = 300, center: bool = True, normalize_variance: bool = True,
                 eps: float = 1e-8) -> np.ndarray:
    """Mean (and variance) normalisation over a moving window of frames.

    Suitable for streaming: with ``center=False`` each frame only uses past frames.
    """
    feat = np.asarray(feat, dtype=float)
    T = len(feat)
    csum = np.concatenate([np.zeros((1, feat.shape[1])), np.cumsum(feat, axis=0)])
    csq = np.concatenate([np.zeros((1, feat.shape[1])), np.cumsum(feat ** 2, axis=0)])
    t = np.arange(T)
    if center:
        lo, hi = np.maximum(0, t - window // 2), np.minimum(T, t + window // 2 + 1)
    else:
        lo, hi = np.maximum(0, t - window + 1), t + 1
    n = (hi - lo)[:, None]
    mean = (csum[hi] - csum[lo]) / n
    out = feat - mean
    if normalize_variance:
        var = (csq[hi] - csq[lo]) / n - mean ** 2
        out = out / (np.sqrt(np.maximum(var, 0.0)) + eps)
    return out


def rescale_to_unit_range(feat) -> np.ndarray:
    """Linear rescaling of the whole array to ``[-1, 1]``."""
    feat = np.asarray(feat, dtype=float)
    lo, hi = feat.min(), feat.max()
    return np.zeros_like(feat) if hi == lo else 2 * (feat - lo) / (hi - lo) - 1
