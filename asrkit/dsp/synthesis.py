"""Source-filter synthesis, useful for generating test signals.

*Source*: a periodic pulse train (voiced) or noise (voiceless).
*Filter*: a cascade of resonators, one per formant.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps


def impulse_train(f0: float, duration: float, fs: float, f0_end: float | None = None) -> np.ndarray:
    """Periodic pulses at F0 (optionally gliding linearly to ``f0_end``)."""
    n = int(round(duration * fs))
    f0_t = np.linspace(f0, f0 if f0_end is None else f0_end, n)
    phase = np.cumsum(f0_t) / fs
    pulses = np.diff(np.floor(phase), prepend=0.0) > 0
    return pulses.astype(float)


def resonator(x, freq: float, bandwidth: float, fs: float) -> np.ndarray:
    """Second-order resonance at ``freq`` Hz (a single formant), unit DC gain."""
    r = np.exp(-np.pi * bandwidth / fs)
    theta = 2 * np.pi * freq / fs
    a = [1.0, -2 * r * np.cos(theta), r ** 2]
    b = [1.0 - 2 * r * np.cos(theta) + r ** 2]
    return sps.lfilter(b, a, x)


def synth_vowel(f0: float, formants, duration: float, fs: float, bandwidths=None,
                f0_end: float | None = None, tilt: float = 0.95) -> np.ndarray:
    """Buzz at F0 filtered through formant resonances, e.g. /a/ ~ (750, 1200, 2600)."""
    formants = list(formants)
    if bandwidths is None:
        bandwidths = [60 + 30 * i for i in range(len(formants))]
    x = impulse_train(f0, duration, fs, f0_end)
    x = sps.lfilter([1.0], [1.0, -tilt], x)          # glottal spectral tilt
    for f, bw in zip(formants, bandwidths):
        x = resonator(x, f, bw, fs)
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def fricative_noise(duration: float, fs: float, band=(4000.0, 7500.0), seed: int = 0) -> np.ndarray:
    """Voiceless /s/-like noise: band-limited turbulence, no F0 at all."""
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    sos = sps.butter(4, band, btype="bandpass", fs=fs, output="sos")
    x = sps.sosfilt(sos, rng.standard_normal(n))
    return x / np.max(np.abs(x))


def silence(duration: float, fs: float) -> np.ndarray:
    return np.zeros(int(round(duration * fs)))


def concat_segments(*segments) -> np.ndarray:
    return np.concatenate([np.asarray(s, dtype=float) for s in segments])
