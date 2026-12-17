"""Mel scale, mel filterbank and log compression."""
from __future__ import annotations

import numpy as np

from ..config import LOG_EPS
from .fourier import bin_frequencies


def hz_to_mel(f):
    """``mel(f) = 1127 ln(1 + f / 700)``: 1000 Hz ~ 1000 mel, 8000 Hz ~ 2840 mel."""
    return 1127.0 * np.log1p(np.asarray(f, dtype=float) / 700.0)


def mel_to_hz(m):
    """Inverse: ``f = 700 (exp(mel / 1127) - 1)``."""
    return 700.0 * np.expm1(np.asarray(m, dtype=float) / 1127.0)


def mel_filterbank(n_mels: int, n_fft: int, fs: float, fmin: float = 0.0, fmax: float | None = None,
                   fix_empty: bool = True) -> np.ndarray:
    """Triangular filterbank as a ``(n_bins, n_mels)`` matrix ``H``.

    1. M + 2 points equally spaced in mel between fmin and fmax, converted back to Hz.
    2. Filter m is a triangle from point m to m+2 with weight 1 at point m+1.
    3. Channel energies for all frames at once: ``E = P @ H``.

    With many channels the lowest filters can be narrower than one FFT bin and
    capture nothing; ``fix_empty`` gives such a filter weight 1 at its nearest bin.
    """
    fmax = fs / 2 if fmax is None else fmax
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    f = bin_frequencies(n_fft, fs)
    H = np.zeros((len(f), n_mels))
    for m in range(n_mels):
        left, centre, right = pts[m], pts[m + 1], pts[m + 2]
        up = (f - left) / (centre - left)
        down = (right - f) / (right - centre)
        H[:, m] = np.maximum(0.0, np.minimum(up, down))
        if fix_empty and H[:, m].max() == 0.0:
            H[int(np.argmin(np.abs(f - centre))), m] = 1.0
    return H


def apply_filterbank(power_spec, H) -> np.ndarray:
    """``(T x bins) @ (bins x M) -> T x M`` channel energies ``E_m[t]``."""
    return np.asarray(power_spec) @ H


def log_compress(E, eps: float = LOG_EPS, mode: str = "ln") -> np.ndarray:
    """Compress the energy axis: ``ln(E + eps)``, or ``10 log10(E + eps)`` for ``mode="db"``."""
    E = np.asarray(E, dtype=float)
    if mode == "ln":
        return np.log(E + eps)
    if mode == "db":
        return 10.0 * np.log10(E + eps)
    raise ValueError("mode must be 'ln' or 'db'")
