"""Robustness sweeps: degrade a recording, re-run an ASR system, recompute WER.

The ASR system is any callable ``transcribe(samples, sample_rate) -> str``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..dsp.sampling import quantize, resample
from ..evaluation.wer import wer


def downsample(x, fs: int, new_fs: int, back_to_fs: bool = True):
    """Band-limit to ``new_fs`` (16k -> 8k -> 4k). With ``back_to_fs`` the signal is brought
    back to ``fs`` so a 16 kHz ASR still accepts it - the high frequencies stay gone."""
    low = resample(x, fs, new_fs)
    return (resample(low, new_fs, fs), fs) if back_to_fs else (low, new_fs)


def requantize(x, bits: int) -> np.ndarray:
    """Re-quantise to fewer bits (16 -> 8 -> 4)."""
    return quantize(x, bits)


@dataclass
class DegradationResult:
    kind: str            # "sampling_rate" or "bit_depth"
    setting: int         # Hz or bits
    wer: float
    hypothesis: str


def degradation_sweep(x, fs: int, reference: str, transcribe: Callable[[np.ndarray, int], str],
                      sample_rates: Sequence[int] = (16000, 8000, 4000),
                      bit_depths: Sequence[int] = (16, 8, 4)) -> list[DegradationResult]:
    """Run the ASR on every degraded version and recompute WER."""
    out = []
    for sr in sample_rates:
        y, f = downsample(x, fs, sr)
        hyp = transcribe(y, f)
        out.append(DegradationResult("sampling_rate", sr, wer(reference, hyp), hyp))
    for b in bit_depths:
        hyp = transcribe(requantize(x, b), fs)
        out.append(DegradationResult("bit_depth", b, wer(reference, hyp), hyp))
    return out
