"""1-D convolutions over time, and receptive-field arithmetic."""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = ["conv_output_length", "conv1d", "conv_transpose1d", "depthwise_conv1d", "receptive_field",
           "receptive_field_seconds", "kernel_span_s"]

Padding = Union[str, int, tuple]


def conv_output_length(n: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Output length of a convolution: ``floor((n + 2 p - d (k - 1) - 1) / s) + 1`` (``p`` per side)."""
    if kernel < 1 or stride < 1 or dilation < 1 or padding < 0:
        raise ValueError("kernel, stride and dilation must be >= 1 and padding >= 0")
    out = (n + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    return max(out, 0)


def _pads(padding: Padding, kernel: int) -> tuple:
    if padding == "valid":
        return 0, 0
    if padding == "same":
        left = (kernel - 1) // 2
        return left, kernel - 1 - left
    if padding == "causal":
        return kernel - 1, 0
    if isinstance(padding, int):
        return padding, padding
    if isinstance(padding, tuple) and len(padding) == 2:
        return padding
    raise ValueError("padding must be 'valid', 'same', 'causal', an int or a (left, right) tuple")


def conv1d(x, w, b=None, stride: int = 1, padding: Padding = "same"):
    """Convolution over time. ``x`` ``(T, C_in)``, ``w`` ``(K, C_in, C_out)`` -> ``(T_out, C_out)``.

    ``padding="same"`` keeps ``ceil(T / stride)`` frames, ``"causal"`` pads only on the left so frame ``t``
    never sees the future, ``"valid"`` pads nothing.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if x.ndim != 2 or w.ndim != 3 or w.shape[1] != x.shape[1]:
        raise ValueError("x must be (T, C_in) and w (K, C_in, C_out) with matching C_in")
    K = w.shape[0]
    left, right = _pads(padding, K)
    xp = np.pad(x, ((left, right), (0, 0)))
    if len(xp) < K:
        return np.zeros((0, w.shape[2]))
    win = sliding_window_view(xp, K, axis=0)[::stride]          # (T_out, C_in, K)
    y = np.einsum("tck,kco->to", win, w)
    return y if b is None else y + b


def conv_transpose1d(x, w, b=None, stride: int = 1, trim: tuple = (0, 0)):
    """Transposed convolution (upsampling by ``stride``). ``x`` ``(T, C_in)``, ``w`` ``(K, C_in, C_out)``.

    Every input frame writes a copy of the kernel, scaled by that frame, ``stride`` samples after the
    previous one, and overlapping copies add.  The full output has ``(T - 1) * stride + K`` frames;
    ``trim = (left, right)`` removes that many frames from the two ends.  With ``K = 2 * stride`` and
    ``trim`` summing to ``K - stride`` the output has exactly ``T * stride`` frames.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if x.ndim != 2 or w.ndim != 3 or w.shape[1] != x.shape[1]:
        raise ValueError("x must be (T, C_in) and w (K, C_in, C_out) with matching C_in")
    if stride < 1 or min(trim) < 0:
        raise ValueError("stride must be >= 1 and trim must be non-negative")
    T, K = len(x), w.shape[0]
    n_full = (T - 1) * stride + K if T else 0
    y = np.zeros((n_full, w.shape[2]))
    for k in range(K):
        y[k:k + (T - 1) * stride + 1:stride] += x @ w[k]
    left, right = trim
    if left + right > n_full:
        raise ValueError("trim removes more frames than the output has")
    y = y[left:n_full - right]
    return y if b is None else y + b


def depthwise_conv1d(x, w, b=None, padding: Padding = "same"):
    """One filter per channel. ``x`` ``(T, C)``, ``w`` ``(K, C)`` -> ``(T, C)`` (stride 1)."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if x.ndim != 2 or w.ndim != 2 or w.shape[1] != x.shape[1]:
        raise ValueError("x must be (T, C) and w (K, C) with matching C")
    K = w.shape[0]
    left, right = _pads(padding, K)
    xp = np.pad(x, ((left, right), (0, 0)))
    if len(xp) < K:
        return np.zeros((0, x.shape[1]))
    win = sliding_window_view(xp, K, axis=0)                     # (T_out, C, K)
    y = np.einsum("tck,kc->tc", win, w)
    return y if b is None else y + b


def receptive_field(layers: Sequence[tuple]) -> tuple:
    """Receptive field of a stack of ``(kernel, stride)`` layers -> ``(frames, jump)``.

    ``frames`` is how many input frames one output frame depends on; ``jump`` is the input-frame
    distance between two neighbouring output frames (the total stride).
    """
    rf, jump = 1, 1
    for k, s in layers:
        if k < 1 or s < 1:
            raise ValueError("kernel and stride must be >= 1")
        rf += (k - 1) * jump
        jump *= s
    return rf, jump


def receptive_field_seconds(layers: Sequence[tuple], frame_shift_s: float) -> float:
    """Receptive field in seconds for input frames ``frame_shift_s`` apart."""
    return receptive_field(layers)[0] * frame_shift_s


def kernel_span_s(kernel: int, frame_shift_s: float) -> float:
    """Time covered by one convolution kernel on frames ``frame_shift_s`` apart (``kernel * frame_shift_s``)."""
    if kernel < 1 or frame_shift_s <= 0:
        raise ValueError("kernel must be >= 1 and frame_shift_s > 0")
    return kernel * frame_shift_s
