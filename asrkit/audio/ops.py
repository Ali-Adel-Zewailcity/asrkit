"""Waveform preprocessing: channel/level handling, silence trimming, voice activity detection, chunking."""
from __future__ import annotations

import numpy as np

from ..dsp.acoustics import mask_to_segments, rms_contour
from ..dsp.framing import frame_signal, samples_from_ms
from ..dsp.waveform import amplitude_to_db


def to_mono(x) -> np.ndarray:
    """Average ``(n, channels)`` audio down to ``(n,)``; 1-D input is returned unchanged."""
    x = np.asarray(x)
    return x.mean(axis=1) if x.ndim == 2 else x


def remove_dc(x) -> np.ndarray:
    """Subtract the mean (DC offset)."""
    x = np.asarray(x, dtype=float)
    return x - x.mean() if x.size else x


def pre_emphasis(x, coeff: float = 0.97) -> np.ndarray:
    """``y[n] = x[n] - coeff * x[n-1]`` (boosts high frequencies)."""
    x = np.asarray(x, dtype=float)
    return np.append(x[:1], x[1:] - coeff * x[:-1]) if x.size else x


def peak_normalize(x, peak: float = 1.0) -> np.ndarray:
    """Scale so that the largest absolute sample equals ``peak``."""
    x = np.asarray(x, dtype=float)
    m = np.max(np.abs(x)) if x.size else 0.0
    return x if m == 0 else x * (peak / m)


def rms_normalize(x, target_dbfs: float = -20.0) -> np.ndarray:
    """Scale to a target RMS level in dB relative to full scale (1.0)."""
    x = np.asarray(x, dtype=float)
    r = np.sqrt(np.mean(x ** 2)) if x.size else 0.0
    return x if r == 0 else x * (10 ** (target_dbfs / 20.0) / r)


def pad_or_trim(x, length: int, value: float = 0.0) -> np.ndarray:
    """Cut or right-pad a 1-D signal to exactly ``length`` samples."""
    x = np.asarray(x)
    if len(x) >= length:
        return x[:length]
    return np.pad(x, (0, length - len(x)), constant_values=value)


def energy_vad(x, fs: float, frame_ms: float = 25.0, hop_ms: float = 10.0, top_db: float = 35.0,
               threshold_db: float | None = None, floor_db: float = -80.0, min_speech_ms: float = 100.0,
               min_silence_ms: float = 150.0) -> np.ndarray:
    """Frame-level energy-based voice activity detection -> boolean mask (one entry per frame).

    A frame is speech when its RMS is within ``top_db`` of the loudest frame (or above the absolute
    ``threshold_db`` in dBFS if given) and above ``floor_db`` dBFS, so digital silence is never speech. Silence gaps shorter than ``min_silence_ms`` are bridged and
    speech runs shorter than ``min_speech_ms`` are dropped.
    """
    db = amplitude_to_db(rms_contour(x, fs, frame_ms, hop_ms))
    if db.size == 0:
        return np.zeros(0, dtype=bool)
    thr = max(threshold_db if threshold_db is not None else db.max() - top_db, floor_db)
    mask = db > thr
    min_sil = int(round(min_silence_ms / hop_ms))
    min_sp = int(round(min_speech_ms / hop_ms))
    segs = mask_to_segments(mask)
    for (_, e0), (s1, _) in zip(segs[:-1], segs[1:]):        # bridge short gaps
        if s1 - e0 < min_sil:
            mask[e0:s1] = True
    for s, e in mask_to_segments(mask):                       # drop short bursts
        if e - s < min_sp:
            mask[s:e] = False
    return mask


def speech_segments(x, fs: float, frame_ms: float = 25.0, hop_ms: float = 10.0, **vad_kwargs):
    """Speech regions as ``[(start_sample, end_sample), ...]`` (end exclusive)."""
    mask = energy_vad(x, fs, frame_ms, hop_ms, **vad_kwargs)
    L, H = samples_from_ms(frame_ms, fs), samples_from_ms(hop_ms, fs)
    n = len(x)
    return [(s * H, min((e - 1) * H + L, n)) for s, e in mask_to_segments(mask)]


def trim_silence(x, fs: float, top_db: float = 35.0, **vad_kwargs):
    """Strip leading/trailing silence -> ``(trimmed, (start_sample, end_sample))``."""
    segs = speech_segments(x, fs, top_db=top_db, **vad_kwargs)
    if not segs:
        return np.asarray(x)[:0], (0, 0)
    start, end = segs[0][0], segs[-1][1]
    return np.asarray(x)[start:end], (start, end)


def chunk_audio(x, fs: float, chunk_s: float, overlap_s: float = 0.0, pad_last: bool = True):
    """Split into fixed-length chunks -> ``(chunks (n_chunks, chunk_len), start_samples)``.

    With ``pad_last`` the final chunk is zero-padded; otherwise trailing samples are dropped.
    """
    L = int(round(chunk_s * fs))
    H = L - int(round(overlap_s * fs))
    if H <= 0:
        raise ValueError("overlap must be smaller than the chunk length")
    chunks = frame_signal(np.asarray(x), L, H, pad_end=pad_last)
    return chunks, np.arange(len(chunks)) * H
