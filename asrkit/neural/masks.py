"""Attention masks (``True`` = may attend) and streaming-delay arithmetic."""
from __future__ import annotations

import numpy as np

__all__ = ["padding_mask", "causal_mask", "chunk_mask", "window_mask", "algorithmic_latency_s"]


def padding_mask(lengths, max_len: int | None = None) -> np.ndarray:
    """``(B, T)`` mask: ``True`` for real frames, ``False`` for padding."""
    lengths = np.asarray(lengths, dtype=int)
    T = int(lengths.max()) if max_len is None else max_len
    if lengths.size and ((lengths < 0).any() or lengths.max() > T):
        raise ValueError("lengths must be in [0, max_len]")
    return np.arange(T)[None, :] < lengths[:, None]


def causal_mask(T: int) -> np.ndarray:
    """``(T, T)``: frame ``i`` sees frames ``j <= i`` (the past and itself)."""
    return np.tril(np.ones((T, T), dtype=bool))


def window_mask(T: int, left: int | None = None, right: int = 0) -> np.ndarray:
    """``(T, T)``: frame ``i`` sees ``i - left .. i + right`` (``left=None``: the whole past)."""
    if right < 0 or (left is not None and left < 0):
        raise ValueError("left and right must be >= 0")
    d = np.arange(T)[None, :] - np.arange(T)[:, None]            # j - i
    ok = d <= right
    if left is not None:
        ok &= d >= -left
    return ok


def chunk_mask(T: int, chunk_size: int, left_chunks: int | None = None) -> np.ndarray:
    """``(T, T)`` chunked attention: a frame sees its whole chunk and a cached window of earlier chunks.

    ``left_chunks=None`` keeps all earlier chunks, ``0`` only the current one.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    c = np.arange(T) // chunk_size
    diff = c[:, None] - c[None, :]                               # chunk(i) - chunk(j)
    ok = diff >= 0
    if left_chunks is not None:
        if left_chunks < 0:
            raise ValueError("left_chunks must be >= 0")
        ok &= diff <= left_chunks
    return ok


def algorithmic_latency_s(chunk_size: int, frame_shift_s: float, lookahead_frames: int = 0, kind: str = "worst") -> float:
    """Delay added by chunking before a frame can be emitted (model compute time not included).

    A frame at position ``p`` of a chunk waits for the ``chunk_size - 1 - p`` frames after it, plus
    ``lookahead_frames``.  ``kind="worst"`` is the first frame of the chunk, ``"mean"`` the average.
    ``chunk_size=1, lookahead=0`` is a fully causal encoder (delay 0).
    """
    if chunk_size < 1 or lookahead_frames < 0 or frame_shift_s <= 0:
        raise ValueError("chunk_size >= 1, lookahead_frames >= 0 and frame_shift_s > 0 are required")
    if kind == "worst":
        frames = chunk_size - 1 + lookahead_frames
    elif kind == "mean":
        frames = (chunk_size - 1) / 2 + lookahead_frames
    else:
        raise ValueError("kind must be 'worst' or 'mean'")
    return frames * frame_shift_s
