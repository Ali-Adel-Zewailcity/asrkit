"""Digitisation: sampling-rate conversion, Nyquist/aliasing, quantisation."""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy import signal as sps


# ---------------------------------------------------------------- sampling --
def nyquist_frequency(fs: float) -> float:
    """Highest frequency a sampling rate can hold: ``fs / 2``."""
    return fs / 2.0


def minimum_sampling_rate(f_max: float) -> float:
    """Nyquist rule: ``fs`` must *exceed* ``2 f_max``."""
    return 2.0 * f_max


def can_represent(freq: float, fs: float) -> bool:
    return freq < fs / 2.0


def alias_frequency(freq, fs):
    """Where a component above Nyquist folds to: ``|f - k fs|`` with the nearest k.

    Example: fs = 11 Hz, a 9 Hz wave shows up as ``|9 - 11| = 2`` Hz.
    """
    k = np.round(np.asarray(freq, dtype=float) / fs)
    return np.abs(freq - k * fs)


def sample_function(fn, duration: float, fs: float) -> np.ndarray:
    """Measure a continuous-time function ``fn(t)`` at regular intervals."""
    t = np.arange(int(round(duration * fs))) / fs
    return fn(t)


def resample(x, fs_in: int, fs_out: int, axis: int = 0) -> np.ndarray:
    """Band-limited rational resampling (anti-alias filter included) along ``axis``."""
    x = np.asarray(x, dtype=float)
    fs_in, fs_out = int(round(fs_in)), int(round(fs_out))
    if fs_in == fs_out:
        return x.copy()
    g = gcd(fs_in, fs_out)
    return sps.resample_poly(x, fs_out // g, fs_in // g, axis=axis)


def decimate_naive(x, factor: int) -> np.ndarray:
    """Keep every ``factor``-th sample with NO anti-alias filter (shows aliasing)."""
    return np.asarray(x, dtype=float)[::factor]


# ------------------------------------------------------------ quantisation --
def n_levels(bits: int) -> int:
    """``n`` bits represent ``2**n`` distinct amplitude levels."""
    return 2 ** int(bits)


def quantize(x, bits: int) -> np.ndarray:
    """Round each sample (in [-1, 1]) to the nearest of ``2**bits`` levels.

    Returns floats in [-1, 1) so the result can be fed straight back to a model.
    """
    half = 2 ** (int(bits) - 1)
    q = np.clip(np.round(np.asarray(x, dtype=float) * half), -half, half - 1)
    return q / half


def to_int_samples(x, bits: int = 16) -> np.ndarray:
    """The integer codes a ``bits``-bit recorder would store."""
    half = 2 ** (int(bits) - 1)
    q = np.clip(np.round(np.asarray(x, dtype=float) * half), -half, half - 1)
    return q.astype(np.int32 if bits > 16 else np.int16)


def signal_to_noise_db(clean, noisy) -> float:
    clean = np.asarray(clean, dtype=float)
    noise = clean - np.asarray(noisy, dtype=float)
    den = np.sum(noise ** 2)
    return float("inf") if den == 0 else float(10 * np.log10(np.sum(clean ** 2) / den))


def quantization_snr_db(x, bits: int) -> float:
    """SNR caused by rounding to ``bits`` bits (16-bit: noise is inaudible)."""
    return signal_to_noise_db(x, quantize(x, bits))
