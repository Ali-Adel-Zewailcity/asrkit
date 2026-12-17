"""Window functions: rectangular, Hamming, Hann."""
from __future__ import annotations

import numpy as np


def rectangular(L: int) -> np.ndarray:
    """Keep the samples as they are: 1 inside the frame (causes leakage)."""
    return np.ones(L)


def hamming(L: int, periodic: bool = True) -> np.ndarray:
    """``0.54 - 0.46 cos(2 pi n / L)`` (periodic form, as in librosa).

    ``periodic=False`` divides by ``L - 1`` instead (symmetric form).
    """
    n = np.arange(L)
    den = L if periodic else max(L - 1, 1)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / den)


def hann(L: int, periodic: bool = True) -> np.ndarray:
    """``0.5 - 0.5 cos(2 pi n / L)``."""
    n = np.arange(L)
    den = L if periodic else max(L - 1, 1)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / den)


WINDOWS = {"rectangular": rectangular, "rect": rectangular, "boxcar": rectangular,
           "hamming": hamming, "hann": hann, "hanning": hann}


def get_window(name: str, L: int, periodic: bool = True) -> np.ndarray:
    key = name.lower()
    if key not in WINDOWS:
        raise ValueError(f"unknown window {name!r}; choose from {sorted(set(WINDOWS))}")
    fn = WINDOWS[key]
    return fn(L) if fn is rectangular else fn(L, periodic)


def apply_window(frames, window) -> np.ndarray:
    """Multiply every frame by the window: ``y[n] = w[n] s[n]`` (broadcasts over frames)."""
    return np.asarray(frames, dtype=float) * np.asarray(window, dtype=float)
