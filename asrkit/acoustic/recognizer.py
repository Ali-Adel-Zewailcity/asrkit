"""Isolated-word recognition: score the audio with every word model and keep the best.

Two scores are supported: the *total* probability over all alignments (forward, the true
``P(X | word)``) and the *best single alignment* (Viterbi, a fast approximation). They can rank
words differently when one word spreads its probability over many alignments.
"""
from __future__ import annotations

from typing import Mapping

from .base import UtteranceScorer


class IsolatedWordRecognizer:
    def __init__(self, models: Mapping[str, UtteranceScorer]):
        self.models = dict(models)

    def scores(self, obs, method: str = "forward") -> dict[str, float]:
        if method not in ("forward", "viterbi"):
            raise ValueError("method must be 'forward' or 'viterbi'")
        pick = (lambda m: m.score(obs)) if method == "forward" else (lambda m: m.viterbi_score(obs))
        return {w: pick(m) for w, m in self.models.items()}

    def recognize(self, obs, method: str = "forward"):
        """-> ``(best_word, {word: log_score})``."""
        sc = self.scores(obs, method)
        return max(sc, key=sc.get), sc
