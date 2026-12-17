"""Waveform basics: tones, period/frequency, RMS, intensity and decibel conversions."""
from __future__ import annotations

import numpy as np


def time_axis(n_samples: int, fs: float) -> np.ndarray:
    """Time in seconds of each sample: ``n / fs``."""
    return np.arange(n_samples) / fs


def sine_wave(freq: float, duration: float, fs: float, amplitude: float = 1.0,
              phase: float = 0.0) -> np.ndarray:
    """A pure tone ``y = A sin(2 pi f t + phase)``."""
    t = time_axis(int(round(duration * fs)), fs)
    return amplitude * np.sin(2 * np.pi * freq * t + phase)


def additive_synthesis(freqs, amps, duration: float, fs: float) -> np.ndarray:
    """Sum of sines: any waveform can be written as a sum of sine waves."""
    out = np.zeros(int(round(duration * fs)))
    for f, a in zip(freqs, amps):
        out += sine_wave(f, duration, fs, a)
    return out


def period_from_frequency(freq):
    """``T = 1 / f`` (seconds). A 440 Hz tone repeats every ~2.27 ms."""
    return 1.0 / np.asarray(freq, dtype=float)


def frequency_from_period(period):
    """``f = 1 / T`` (Hz)."""
    return 1.0 / np.asarray(period, dtype=float)


def harmonics(f0: float, fs: float) -> np.ndarray:
    """Integer multiples of F0 below the Nyquist frequency."""
    k = np.arange(1, int((fs / 2) // f0) + 1)
    return k * f0


def peak_amplitude(x) -> float:
    return float(np.max(np.abs(x)))


def rms(x) -> float:
    """Root-mean-square amplitude: the standard frame-level intensity measure."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def intensity(x) -> float:
    """Mean power, proportional to amplitude squared (``I ~ A^2``)."""
    x = np.asarray(x, dtype=float)
    return float(np.mean(x ** 2)) if x.size else 0.0


def power_to_db(p, ref: float = 1.0, eps: float = 1e-20):
    """``10 log10(p / ref)``. A 1000x power ratio is 30 dB."""
    p = np.maximum(np.asarray(p, dtype=float), eps)
    return 10.0 * np.log10(p / ref)


def amplitude_to_db(a, ref: float = 1.0, eps: float = 1e-10):
    """``20 log10(|a| / ref)`` (amplitude squared = power, hence 20)."""
    a = np.maximum(np.abs(np.asarray(a, dtype=float)), eps)
    return 20.0 * np.log10(a / ref)


def intensity_db(x, ref: float = 1.0) -> float:
    """Intensity of a signal in dB relative to ``ref`` (power reference)."""
    return float(power_to_db(intensity(x), ref=ref))


def scale_volume(x, gain: float) -> np.ndarray:
    """The volume knob: same shape, different size."""
    return gain * np.asarray(x, dtype=float)
