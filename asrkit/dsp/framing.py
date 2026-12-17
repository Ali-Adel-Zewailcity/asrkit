"""Framing: cut a signal into short overlapping windows."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def samples_from_ms(ms: float, fs: float) -> int:
    """25 ms at 16 kHz -> 400 samples; 10 ms -> 160 samples."""
    return int(round(ms * fs / 1000.0))


def num_frames(n_samples: int, frame_len: int, hop: int) -> int:
    """``T = 1 + floor((N - L) / H)``; 0 if the signal is shorter than a frame.

    Example: 32,000 samples, L=400, H=160 -> 198 frames.
    """
    if n_samples < frame_len:
        return 0
    return 1 + (n_samples - frame_len) // hop


def frame_signal(x, frame_len: int, hop: int, pad_end: bool = False) -> np.ndarray:
    """Slice ``x`` into a ``(T, frame_len)`` array of overlapping frames.

    ``pad_end=True`` zero-pads so that no trailing samples are dropped.
    """
    x = np.asarray(x)
    if pad_end:
        n = len(x)
        T = max(1, int(np.ceil(max(n - frame_len, 0) / hop)) + 1)
        x = np.pad(x, (0, (T - 1) * hop + frame_len - n))
    T = num_frames(len(x), frame_len, hop)
    if T == 0:
        return np.zeros((0, frame_len), dtype=x.dtype)
    return sliding_window_view(x, frame_len)[::hop][:T].copy()


def frame_times(n_frames: int, hop: int, fs: float, frame_len: int | None = None,
                center: bool = False) -> np.ndarray:
    """Time (s) of each frame's start, or of its centre if ``center=True``."""
    t = np.arange(n_frames) * hop / fs
    if center and frame_len is not None:
        t = t + frame_len / (2 * fs)
    return t
