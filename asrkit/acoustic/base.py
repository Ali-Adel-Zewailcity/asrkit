"""The interface every acoustic model must satisfy.

An acoustic model turns a feature matrix ``X (T, D)`` into ``(T, S)`` log-scores, one per
HMM state: ``log b_j(x_t)``. GMMs implement this today; hybrid DNN-HMMs (posterior / prior)
and CTC models will implement the same contract later, so decoding code never changes.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class FrameScorer(Protocol):
    def log_likelihoods(self, X: np.ndarray) -> np.ndarray:
        """Return ``(T, S)`` log-scores for a ``(T, D)`` feature matrix."""
        ...


@runtime_checkable
class UtteranceScorer(Protocol):
    """Anything that can score a whole observation sequence (a word model)."""

    def score(self, obs) -> float:            # log P(X | word): sum over alignments (forward)
        ...

    def viterbi_score(self, obs) -> float:    # log P*: best single alignment
        ...
