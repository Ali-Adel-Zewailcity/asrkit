"""Feature-level augmentation (SpecAugment-style time and frequency masking)."""
from __future__ import annotations

import numpy as np


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _fill_value(feat, fill):
    return float(feat.mean()) if fill == "mean" else float(fill)


def frequency_mask(feat, max_width: int = 27, n_masks: int = 2, fill="mean", rng=None) -> np.ndarray:
    """Zero out (or mean-fill) up to ``n_masks`` random bands of up to ``max_width`` channels."""
    feat = np.array(feat, dtype=float, copy=True)
    r, F = _rng(rng), feat.shape[1]
    value = _fill_value(feat, fill)
    for _ in range(n_masks):
        w = int(r.integers(0, min(max_width, F) + 1))
        if w == 0:
            continue
        f0 = int(r.integers(0, F - w + 1))
        feat[:, f0:f0 + w] = value
    return feat


def time_mask(feat, max_width: int = 100, n_masks: int = 2, max_ratio: float = 0.2, fill="mean",
              rng=None) -> np.ndarray:
    """Mask up to ``n_masks`` random spans of frames; each span is at most ``max_ratio`` of the utterance."""
    feat = np.array(feat, dtype=float, copy=True)
    r, T = _rng(rng), feat.shape[0]
    value = _fill_value(feat, fill)
    cap = max(0, min(max_width, int(T * max_ratio)))
    for _ in range(n_masks):
        w = int(r.integers(0, cap + 1))
        if w == 0:
            continue
        t0 = int(r.integers(0, T - w + 1))
        feat[t0:t0 + w] = value
    return feat


def spec_augment(feat, freq_masks: int = 2, freq_width: int = 27, time_masks: int = 2, time_width: int = 100,
                 time_max_ratio: float = 0.2, fill="mean", rng=None) -> np.ndarray:
    """Apply frequency then time masking to a ``(T, F)`` feature matrix (returns a copy)."""
    r = _rng(rng)
    out = frequency_mask(feat, freq_width, freq_masks, fill, r)
    return time_mask(out, time_width, time_masks, time_max_ratio, fill, r)
