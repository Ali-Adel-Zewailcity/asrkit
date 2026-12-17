"""Word and character error rates: ``WER = (S + D + I) / N``.

Substitutions, deletions and insertions come from a minimum edit-distance alignment.
WER has no upper bound (many insertions push it above 100%).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class ErrorCounts:
    substitutions: int
    deletions: int
    insertions: int
    n_ref: int
    ops: list = field(default_factory=list)      # [(op, ref_token, hyp_token), ...]

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.n_ref == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.n_ref


def edit_distance_alignment(ref: Sequence, hyp: Sequence) -> ErrorCounts:
    """Minimum edit-distance alignment with a back-trace -> S, D, I counts and the edit script."""
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), dtype=int)
    d[:, 0] = np.arange(R + 1)
    d[0, :] = np.arange(H + 1)
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j - 1] + cost, d[i - 1, j] + 1, d[i, j - 1] + 1)
    i, j, S, D, I, ops = R, H, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                ops.append(("ok", ref[i - 1], hyp[j - 1]))
            else:
                S += 1
                ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D += 1
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            I += 1
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ErrorCounts(S, D, I, R, ops[::-1])


def wer_counts(reference: str, hypothesis: str) -> ErrorCounts:
    return edit_distance_alignment(reference.split(), hypothesis.split())


def wer(reference: str, hypothesis: str) -> float:
    return wer_counts(reference, hypothesis).rate


def cer(reference: str, hypothesis: str) -> float:
    return edit_distance_alignment(list(reference), list(hypothesis)).rate


def corpus_wer(references, hypotheses) -> ErrorCounts:
    """Corpus-level error counts: errors and reference words are summed over all utterances
    (not an average of per-utterance rates). ``.rate`` is the corpus WER."""
    S = D = I = N = 0
    for r, h in zip(references, hypotheses):
        c = wer_counts(r, h)
        S, D, I, N = S + c.substitutions, D + c.deletions, I + c.insertions, N + c.n_ref
    return ErrorCounts(S, D, I, N)


def format_alignment(counts: ErrorCounts) -> str:
    """Two aligned lines (REF / HYP) with ``*`` marking deletions/insertions and errors upper-cased."""
    ref, hyp = [], []
    for op, r, h in counts.ops:
        r_s = "*" * len(h) if r is None else str(r)
        h_s = "*" * len(r) if h is None else str(h)
        if op != "ok":
            r_s, h_s = (r_s.upper(), h_s.upper()) if op == "sub" else (r_s, h_s)
        w = max(len(r_s), len(h_s))
        ref.append(r_s.ljust(w))
        hyp.append(h_s.ljust(w))
    return "REF: " + " ".join(ref) + "\nHYP: " + " ".join(hyp)


def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """Processing time divided by audio duration (< 1 means faster than real time)."""
    return processing_seconds / audio_seconds
