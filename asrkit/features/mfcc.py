"""Mel-frequency cepstral coefficients: DCT of log-mel plus delta features."""
from __future__ import annotations

import numpy as np


def dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Orthonormal DCT-II basis, shape ``(n_out, n_in)``."""
    n = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    C = np.sqrt(2.0 / n_in) * np.cos(np.pi * k * (n + 0.5) / n_in)
    C[0] /= np.sqrt(2.0)
    return C


def mfcc_from_log_mel(log_mel, n_mfcc: int = 13) -> np.ndarray:
    """DCT of each log-mel frame, keeping the first ``n_mfcc`` coefficients
    (enough for the envelope, too few for the pitch ripple)."""
    log_mel = np.asarray(log_mel, dtype=float)
    return log_mel @ dct_matrix(log_mel.shape[1], n_mfcc).T


def delta(feat, width: int = 2) -> np.ndarray:
    """Regression delta: ``sum_n n (c[t+n] - c[t-n]) / (2 sum_n n^2)`` with edge padding."""
    feat = np.asarray(feat, dtype=float)
    T = len(feat)
    pad = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    num = sum(n * (pad[width + n:width + n + T] - pad[width - n:width - n + T])
              for n in range(1, width + 1))
    return num / (2 * sum(n * n for n in range(1, width + 1)))


def add_deltas(mfcc, width: int = 2) -> np.ndarray:
    """``[c, delta, delta-delta]`` -> 39 numbers per frame for 13 MFCCs."""
    d1 = delta(mfcc, width)
    return np.concatenate([mfcc, d1, delta(d1, width)], axis=1)
