"""Combining error rates over several test sets."""
from __future__ import annotations

from typing import Mapping

__all__ = ["macro_average", "weighted_average", "relative_gap"]


def macro_average(scores: Mapping[str, float]) -> float:
    """Unweighted mean over test sets (each set counts once, whatever its size)."""
    if not scores:
        raise ValueError("no scores given")
    return sum(scores.values()) / len(scores)


def weighted_average(scores: Mapping[str, float], sizes: Mapping[str, float]) -> float:
    """Mean weighted by test-set size (``sizes`` e.g. word counts); equals the pooled corpus rate for WER."""
    if not scores:
        raise ValueError("no scores given")
    missing = set(scores) - set(sizes)
    if missing:
        raise ValueError(f"missing sizes for: {sorted(missing)}")
    total = sum(sizes[k] for k in scores)
    if total <= 0:
        raise ValueError("total size must be > 0")
    return sum(scores[k] * sizes[k] for k in scores) / total


def relative_gap(a: float, b: float) -> float:
    """``(a - b) / b``: how much worse (positive) or better ``a`` is than the reference ``b``."""
    if b == 0:
        raise ValueError("reference score is 0")
    return (a - b) / b
