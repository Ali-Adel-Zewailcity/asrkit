"""Frame-context utilities: splicing neighbours, stacking, subsampling."""
from __future__ import annotations

import numpy as np


def splice(feat, left: int = 4, right: int = 4) -> np.ndarray:
    """Concatenate each frame with ``left`` past and ``right`` future frames (edges replicated).

    ``(T, D) -> (T, D * (left + 1 + right))``; the input of frame-classification networks.
    """
    feat = np.asarray(feat)
    T = len(feat)
    padded = np.pad(feat, ((left, right), (0, 0)), mode="edge")
    return np.concatenate([padded[i:i + T] for i in range(left + right + 1)], axis=1)


def stack_frames(feat, stack: int = 3, stride: int | None = None) -> np.ndarray:
    """Stack ``stack`` consecutive frames and advance by ``stride`` (default ``stack``).

    ``(T, D) -> (ceil(T / stride), D * stack)``; lowers the frame rate (e.g. 100 -> 33 frames/s).
    The end is padded by repeating the last frame.
    """
    feat = np.asarray(feat)
    stride = stride or stack
    T = len(feat)
    n_out = -(-T // stride)
    need = (n_out - 1) * stride + stack
    padded = np.pad(feat, ((0, max(0, need - T)), (0, 0)), mode="edge")
    return np.stack([padded[i * stride:i * stride + stack].reshape(-1) for i in range(n_out)])


def subsample(feat, factor: int) -> np.ndarray:
    """Keep every ``factor``-th frame."""
    return np.asarray(feat)[::factor]
