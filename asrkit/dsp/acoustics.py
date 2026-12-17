"""Acoustic measurements: RMS/intensity contours, F0 (pitch) tracking, voicing, LPC formants.

F0 and intensity are *measured* from the signal; pitch and loudness are what a listener perceives.
They correlate strongly but are not identical.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .framing import frame_signal, frame_times, samples_from_ms
from .waveform import amplitude_to_db


# ------------------------------------------------------------------ energy --
def rms_contour(x, fs: float, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    """Frame-by-frame RMS amplitude (intensity contour)."""
    frames = frame_signal(x, samples_from_ms(frame_ms, fs), samples_from_ms(hop_ms, fs))
    return np.sqrt(np.mean(frames ** 2, axis=1)) if len(frames) else np.zeros(0)


def intensity_contour_db(x, fs: float, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    return amplitude_to_db(rms_contour(x, fs, frame_ms, hop_ms))


# ------------------------------------------------------------------- pitch --
@dataclass
class PitchTrack:
    f0: np.ndarray        # Hz, NaN where unvoiced
    voiced: np.ndarray    # bool per frame
    strength: np.ndarray  # normalised autocorrelation peak (0..1)
    times: np.ndarray     # seconds


def estimate_f0_frame(frame, fs: float, fmin: float = 75.0, fmax: float = 400.0):
    """Autocorrelation F0 for one frame -> ``(f0_hz, strength)``.

    F0 = 1/T where T is the lag of the strongest autocorrelation peak.
    """
    frame = np.asarray(frame, dtype=float)
    frame = frame - frame.mean()
    n = len(frame)
    if np.sum(frame ** 2) < 1e-12:
        return float("nan"), 0.0
    spec = np.fft.rfft(frame, 2 * n)
    r = np.fft.irfft(np.abs(spec) ** 2)[:n]
    r = r / r[0]
    lag_min = max(int(fs / fmax), 1)
    lag_max = min(int(fs / fmin), n - 2)
    if lag_max <= lag_min:
        return float("nan"), 0.0
    lag = lag_min + int(np.argmax(r[lag_min:lag_max + 1]))
    strength = float(r[lag])
    y0, y1, y2 = r[lag - 1], r[lag], r[lag + 1]
    den = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    return float(fs / (lag + shift)), strength


def pitch_contour(x, fs: float, frame_ms: float = 40.0, hop_ms: float = 10.0,
                  fmin: float = 75.0, fmax: float = 400.0,
                  voicing_threshold: float = 0.3, silence_ratio: float = 0.05) -> PitchTrack:
    """Frame-by-frame F0 track. F0 exists only where the vocal folds vibrate, so
    the track breaks (NaN) at voiceless sounds and silence - this is the
    voiced/unvoiced decision.
    """
    L, H = samples_from_ms(frame_ms, fs), samples_from_ms(hop_ms, fs)
    frames = frame_signal(x, L, H)
    T = len(frames)
    f0 = np.full(T, np.nan)
    strength = np.zeros(T)
    rms = np.sqrt(np.mean(frames ** 2, axis=1)) if T else np.zeros(0)
    floor = silence_ratio * (rms.max() if T else 0.0)
    for t in range(T):
        if rms[t] <= floor:
            continue
        f, s = estimate_f0_frame(frames[t], fs, fmin, fmax)
        strength[t] = s
        if s >= voicing_threshold and np.isfinite(f):
            f0[t] = f
    return PitchTrack(f0=f0, voiced=np.isfinite(f0), strength=strength,
                      times=frame_times(T, H, fs, L, center=True))


def mask_to_segments(mask) -> list[tuple[int, int]]:
    """Boolean mask -> list of ``(start, end_exclusive)`` runs of True."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(padded)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


# ---------------------------------------------------------------- formants --
def levinson_durbin(r, order: int):
    """Solve the LPC normal equations -> ``(a, error)`` with ``a[0] = 1``."""
    a = np.zeros(order + 1)
    a[0] = 1.0
    err = r[0]
    for i in range(1, order + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        k = -acc / err
        prev = a.copy()
        a[1:i] = prev[1:i] + k * prev[i - 1:0:-1]
        a[i] = k
        err *= (1.0 - k * k)
    return a, err


def lpc(frame, order: int) -> np.ndarray:
    """LPC polynomial of a (windowed) frame via the autocorrelation method."""
    frame = np.asarray(frame, dtype=float)
    r = np.correlate(frame, frame, mode="full")[len(frame) - 1:len(frame) + order]
    r[0] = r[0] * (1 + 1e-9) + 1e-12
    a, _ = levinson_durbin(r, order)
    return a


def estimate_formants(frame, fs: float, n_formants: int = 3, order: int | None = None,
                      fmin: float = 90.0, max_bandwidth: float = 400.0, preemph: float = 0.97):
    """LPC-based formant estimate (F1, F2, ...) in Hz for one *vowel* frame.

    A lightweight alternative to dedicated tools such as Praat.
    F1 tracks tongue height, F2 frontness / lip rounding.
    """
    frame = np.asarray(frame, dtype=float)
    frame = np.append(frame[0], frame[1:] - preemph * frame[:-1])
    frame = frame * np.hamming(len(frame))
    order = order or int(2 + fs / 1000)
    a = lpc(frame, order)
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]
    freqs = np.angle(roots) * fs / (2 * np.pi)
    bws = -fs / np.pi * np.log(np.abs(roots))
    keep = (freqs > fmin) & (freqs < fs / 2 - 50) & (bws < max_bandwidth)
    return np.sort(freqs[keep])[:n_formants]
