"""Bit-rate arithmetic for raw audio and for codecs built from codebook indices.

A *bit* is one 0 or one 1.  Raw audio costs ``sample_rate * bits_per_sample * channels`` bits per second.  A
codec that sends one index per codebook per latent frame costs ``frame_rate * n_codebooks * log2(codebook
size)`` bits per second, because an index into a codebook of ``K`` entries needs ``log2 K`` bits.
"""
from __future__ import annotations

from math import log2
from typing import Iterable, Sequence

__all__ = ["raw_bit_rate", "bits_per_code", "codec_frame_rate", "codec_bit_rate", "compression_ratio",
           "n_codebooks_for_bit_rate", "bit_rate_table"]


def raw_bit_rate(sample_rate: float, bits_per_sample: int = 16, channels: int = 1) -> float:
    """Bits per second of uncompressed PCM audio: ``sample_rate * bits_per_sample * channels``."""
    if sample_rate <= 0 or bits_per_sample < 1 or channels < 1:
        raise ValueError("sample_rate must be > 0 and bits_per_sample, channels >= 1")
    return float(sample_rate) * bits_per_sample * channels


def bits_per_code(codebook_size: int) -> float:
    """Bits needed to name one entry of a codebook with ``codebook_size`` entries: ``log2(codebook_size)``."""
    if codebook_size < 1:
        raise ValueError("codebook_size must be >= 1")
    return log2(codebook_size)


def codec_frame_rate(sample_rate: float, strides: Sequence[int]) -> float:
    """Latent frames per second: ``sample_rate / prod(strides)``."""
    if sample_rate <= 0 or not len(strides) or min(strides) < 1:
        raise ValueError("sample_rate must be > 0 and strides a non-empty sequence of integers >= 1")
    factor = 1
    for s in strides:
        factor *= int(s)
    return float(sample_rate) / factor


def codec_bit_rate(frame_rate: float, n_codebooks: int, codebook_size: int) -> float:
    """Bits per second of a codec: ``frame_rate * n_codebooks * log2(codebook_size)``."""
    if frame_rate <= 0 or n_codebooks < 0:
        raise ValueError("frame_rate must be > 0 and n_codebooks >= 0")
    return float(frame_rate) * n_codebooks * bits_per_code(codebook_size)


def compression_ratio(raw_bps: float, coded_bps: float) -> float:
    """How many times smaller the coded stream is: ``raw_bps / coded_bps``."""
    if raw_bps <= 0 or coded_bps <= 0:
        raise ValueError("bit rates must be > 0")
    return raw_bps / coded_bps


def n_codebooks_for_bit_rate(target_bps: float, frame_rate: float, codebook_size: int) -> int:
    """Largest number of codebooks whose bit rate does not exceed ``target_bps``.

    Raises ``ValueError`` when even a single codebook is above the target.
    """
    per_codebook = codec_bit_rate(frame_rate, 1, codebook_size)
    if per_codebook <= 0:
        raise ValueError("codebook_size must be >= 2 for a positive bit rate")
    n = int(target_bps // per_codebook + 1e-9)
    if n < 1:
        raise ValueError(f"one codebook already costs {per_codebook:g} bit/s, above the target {target_bps:g}")
    return n


def bit_rate_table(frame_rate: float, codebook_size: int, n_codebooks: Iterable[int]) -> dict:
    """``{n_codebooks: bits per second}`` for each entry of ``n_codebooks``."""
    return {int(n): codec_bit_rate(frame_rate, int(n), codebook_size) for n in n_codebooks}
