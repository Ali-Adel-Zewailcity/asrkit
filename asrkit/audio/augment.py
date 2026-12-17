"""Waveform-level data augmentation for robust training."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as sps


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def apply_gain(x, gain_db: float, clip: bool = False) -> np.ndarray:
    """Scale by ``gain_db`` decibels."""
    y = np.asarray(x, dtype=float) * 10 ** (gain_db / 20.0)
    return np.clip(y, -1.0, 1.0) if clip else y


def add_noise(x, noise, snr_db: float, rng=None) -> np.ndarray:
    """Mix ``noise`` into ``x`` at a given signal-to-noise ratio (dB).

    The noise is tiled/cropped to the length of ``x`` (random start offset when it is longer).
    """
    x = np.asarray(x, dtype=float)
    noise = np.asarray(noise, dtype=float)
    if noise.size == 0:
        raise ValueError("noise must not be empty")
    r = _rng(rng)
    if len(noise) < len(x):
        noise = np.tile(noise, int(np.ceil(len(x) / len(noise))))
    start = int(r.integers(0, len(noise) - len(x) + 1))
    noise = noise[start:start + len(x)]
    p_sig, p_noise = np.mean(x ** 2), np.mean(noise ** 2)
    if p_sig == 0 or p_noise == 0:
        return x.copy()
    scale = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10.0)))
    return x + scale * noise


def add_white_noise(x, snr_db: float, rng=None) -> np.ndarray:
    """Add Gaussian white noise at the given SNR."""
    r = _rng(rng)
    return add_noise(x, r.standard_normal(len(x)), snr_db, r)


def speed_perturb(x, factor: float) -> np.ndarray:
    """Change speed (and pitch) by resampling: ``factor > 1`` is faster/shorter, ``< 1`` slower/longer."""
    frac = Fraction(factor).limit_denominator(100)
    return sps.resample_poly(np.asarray(x, dtype=float), frac.denominator, frac.numerator)


def time_shift(x, shift: int) -> np.ndarray:
    """Shift by ``shift`` samples (positive = later), filling with zeros; length is preserved."""
    x = np.asarray(x)
    out = np.zeros_like(x)
    if shift >= 0:
        out[shift:] = x[:len(x) - shift] if shift < len(x) else out[shift:]
    else:
        out[:shift] = x[-shift:]
    return out


def apply_rir(x, rir, keep_level: bool = True) -> np.ndarray:
    """Convolve with a room impulse response (reverberation); output has the length of ``x``."""
    x = np.asarray(x, dtype=float)
    rir = np.asarray(rir, dtype=float)
    peak = np.argmax(np.abs(rir))
    y = sps.fftconvolve(x, rir)[peak:peak + len(x)]
    if keep_level:
        py = np.sqrt(np.mean(y ** 2))
        if py > 0:
            y = y * np.sqrt(np.mean(x ** 2)) / py
    return y
