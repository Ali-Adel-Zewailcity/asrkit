"""Hallucination and repetition measures for recogniser output, and how they spread across speakers.

A sequence decoder that is asked to write something will write what such audio usually says, even when
the audio is silent or pauses a lot.  These helpers flag text that the reference does not support.
They are word-level approximations (a human judge is the gold standard).
"""
from __future__ import annotations

import zlib
from typing import Mapping, Sequence

from .wer import edit_distance_alignment

__all__ = ["inserted_runs", "is_hallucination", "hallucination_rate", "compression_ratio",
           "longest_repeat_run", "rate_by_group", "max_group_disparity"]


def inserted_runs(reference: str, hypothesis: str) -> list[list]:
    """Runs of consecutive hypothesis words with no counterpart in the reference (alignment insertions)."""
    counts = edit_distance_alignment(reference.split(), hypothesis.split())
    runs, cur = [], []
    for op, _, hyp_tok in counts.ops:
        if op == "ins":
            cur.append(hyp_tok)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def is_hallucination(reference: str, hypothesis: str, min_run: int = 3) -> bool:
    """``True`` if the hypothesis contains an unsupported run of at least ``min_run`` words.

    On a silent segment (empty reference) any hypothesis of ``min_run`` words or more counts.
    """
    if min_run < 1:
        raise ValueError("min_run must be >= 1")
    return any(len(r) >= min_run for r in inserted_runs(reference, hypothesis))


def hallucination_rate(references: Sequence[str], hypotheses: Sequence[str], min_run: int = 3) -> float:
    """Fraction of segments flagged by :func:`is_hallucination`."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    if not references:
        raise ValueError("no segments given")
    return sum(is_hallucination(r, h, min_run) for r, h in zip(references, hypotheses)) / len(references)


def compression_ratio(text: str) -> float:
    """``len(utf-8 bytes) / len(zlib-compressed bytes)``: high for looping, repetitive text."""
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    return len(raw) / len(zlib.compress(raw))


def longest_repeat_run(tokens: Sequence, max_period: int = 8) -> int:
    """Longest stretch (in tokens) that repeats with a period of ``1..max_period`` tokens.

    ``a b a b a b`` has a run of 6 (period 2); a text without loops returns 1 (or 0 when empty).
    """
    n = len(tokens)
    if n == 0:
        return 0
    best = 1
    for p in range(1, max_period + 1):
        run = 0
        for i in range(p, n):
            if tokens[i] == tokens[i - p]:
                run += 1
                best = max(best, run + p)
            else:
                run = 0
    return best


def rate_by_group(flags: Sequence[bool], groups: Sequence) -> dict:
    """Rate of ``True`` flags per group label, e.g. hallucination rate per speaker group."""
    if len(flags) != len(groups):
        raise ValueError("flags and groups must have the same length")
    tot: dict = {}
    for f, g in zip(flags, groups):
        a = tot.setdefault(g, [0, 0])
        a[0] += bool(f)
        a[1] += 1
    return {g: a[0] / a[1] for g, a in tot.items()}


def max_group_disparity(rates: Mapping) -> float:
    """Largest minus smallest group rate: 0 means the failure is spread evenly."""
    if not rates:
        raise ValueError("no groups given")
    v = list(rates.values())
    return max(v) - min(v)
