"""Frame-rate reduction in front of an encoder, and the limit CTC puts on it."""
from __future__ import annotations

from math import ceil
from typing import NamedTuple, Sequence

import numpy as np

from ..sequence.ctc import ctc_min_frames
from .conv import conv1d, conv_output_length
from .ops import relu

__all__ = ["subsampled_length", "frame_rate_hz", "frames_in_window", "CTCBudget", "ctc_budget",
           "max_ctc_subsampling", "frame_stack_subsample", "init_conv_subsampling", "conv_subsample"]


def subsampled_length(n_frames: int, layers: Sequence[tuple]) -> int:
    """Frames left after a stack of ``(kernel, stride, padding_per_side)`` convolutions."""
    n = n_frames
    for k, s, p in layers:
        n = conv_output_length(n, k, s, p)
    return n


def frame_rate_hz(frame_shift_s: float, factor: int = 1) -> float:
    """Encoder frames per second after subsampling by ``factor``."""
    if frame_shift_s <= 0 or factor < 1:
        raise ValueError("frame_shift_s must be > 0 and factor >= 1")
    return 1.0 / (frame_shift_s * factor)


def frames_in_window(window_s: float, frame_shift_s: float, factor: int = 1) -> int:
    """Encoder frames that cover a fixed window (e.g. a padded 30 s clip)."""
    return int(round(window_s / (frame_shift_s * factor)))


class CTCBudget(NamedTuple):
    frames: int          # frames after subsampling
    needed: int          # U + R
    ok: bool             # an alignment exists


def ctc_budget(n_frames: int, factor: int, n_labels: int, n_repeats: int = 0) -> CTCBudget:
    """Does CTC still fit after subsampling by ``factor``?  Needs ``ceil(T / factor) >= U + R``.

    If it does not, ``P(y | X) = 0`` and the loss is infinite.  Fixes: less subsampling, or fewer
    labels (e.g. subword tokens instead of characters).
    """
    if factor < 1:
        raise ValueError("factor must be >= 1")
    T = ceil(n_frames / factor)
    need = n_labels + n_repeats
    return CTCBudget(T, need, T >= need)


def max_ctc_subsampling(n_frames: int, labels: Sequence[int]) -> int:
    """Largest integer factor with ``ceil(T / factor) >= U + R`` for these labels (0 if even factor 1 fails)."""
    need = ctc_min_frames(labels)
    if n_frames < need:
        return 0
    if need <= 1:
        return max(n_frames, 1)
    return ceil(n_frames / (need - 1)) - 1


def frame_stack_subsample(x, factor: int) -> np.ndarray:
    """Stack ``factor`` consecutive frames into one: ``(T, D) -> (ceil(T / factor), D * factor)`` (end zero-padded)."""
    x = np.asarray(x, dtype=float)
    if factor < 1:
        raise ValueError("factor must be >= 1")
    T, D = x.shape
    n = ceil(T / factor)
    xp = np.pad(x, ((0, n * factor - T), (0, 0)))
    return xp.reshape(n, factor * D)


def init_conv_subsampling(rng, in_dim: int, channels: int, n_layers: int = 2, kernel: int = 3) -> list:
    """Random weights for ``n_layers`` strided convolutions (``in_dim -> channels -> ... -> channels``)."""
    rng = np.random.default_rng(rng)
    params, d = [], in_dim
    for _ in range(n_layers):
        params.append({"w": rng.normal(0, 1 / np.sqrt(kernel * d), (kernel, d, channels)), "b": np.zeros(channels)})
        d = channels
    return params


def conv_subsample(x, params: list, stride: int = 2) -> np.ndarray:
    """Strided convolutions with ReLU: every layer divides the frame count by ``stride`` (``ceil``).

    Fewer, wider frames make every later layer cheaper (attention is quadratic in the frame count).
    """
    y = np.asarray(x, dtype=float)
    for p in params:
        y = relu(conv1d(y, p["w"], p["b"], stride=stride, padding="same"))
    return y
