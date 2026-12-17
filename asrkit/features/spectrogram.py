"""Short-time Fourier transform and spectrograms."""
from __future__ import annotations

import numpy as np

from ..dsp.framing import frame_signal
from ..dsp.windows import get_window
from .fourier import dft_frames

DB_EPS = 1e-10


def stft(x, frame_len: int = 400, hop: int = 160, n_fft: int = 512, window: str = "hamming",
         pad_end: bool = False, method: str = "numpy") -> np.ndarray:
    """``X[m, k] = sum_n w[n] x[mH + n] exp(-j 2 pi k n / N)``.

    Returns a complex ``(T, n_fft/2 + 1)`` matrix: one row per frame, one column per bin.
    """
    if n_fft < frame_len:
        raise ValueError("n_fft must be >= frame_len")
    frames = frame_signal(x, frame_len, hop, pad_end=pad_end)
    return dft_frames(frames * get_window(window, frame_len), n_fft, method)


def magnitude_spectrogram(X) -> np.ndarray:
    return np.abs(X)


def power_spectrogram(X) -> np.ndarray:
    """``|X|^2`` - what the mel filterbank integrates."""
    return np.abs(X) ** 2


def spectrogram_db(X, eps: float = DB_EPS) -> np.ndarray:
    """``S[m, k] = 20 log10 |X[m, k]|`` - quiet parts stay visible."""
    return 20.0 * np.log10(np.maximum(np.abs(X), eps))
