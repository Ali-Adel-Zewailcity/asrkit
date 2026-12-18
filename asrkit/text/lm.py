"""A small n-gram language model, trained on token sequences only (no audio).

Used at decoding time to add knowledge of spelling and word order to an acoustic model that scores
each frame (or each token) from the audio alone (shallow fusion, n-best rescoring).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Protocol, Sequence, runtime_checkable

__all__ = ["LanguageModel", "NgramLM"]


@runtime_checkable
class LanguageModel(Protocol):
    """What the decoders need from a language model."""

    def log_prob(self, history: Sequence[int], token: int) -> float:
        """``log P(token | history)`` (natural log)."""

    def end_log_prob(self, history: Sequence[int]) -> float:
        """``log P(end of sequence | history)``."""


class NgramLM:
    """Interpolated absolute-discounting n-gram model over integer token ids ``0 .. vocab_size - 1``.

    ``P(w | h) = max(c(h, w) - d, 0) / c(h) + d * N1+(h) / c(h) * P(w | h')`` where ``h'`` drops the
    oldest token of ``h``; the unigram level is add-``k`` smoothed so every token (and the end symbol)
    has non-zero probability.  Probabilities over ``vocab_size + 1`` outcomes (tokens and the end
    symbol) sum to 1 for every history.
    """

    def __init__(self, vocab_size: int, order: int = 3, discount: float = 0.75, add_k: float = 0.1):
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if order < 1:
            raise ValueError("order must be >= 1")
        if not 0.0 < discount < 1.0:
            raise ValueError("discount must be in (0, 1)")
        if add_k <= 0:
            raise ValueError("add_k must be > 0")
        self.vocab_size, self.order, self.discount, self.add_k = vocab_size, order, discount, add_k
        self._bos = -1
        self._eos = vocab_size
        self._counts: list[dict] = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        self._fitted = False

    def fit(self, sequences: Iterable[Sequence[int]]) -> "NgramLM":
        """Count n-grams of every sequence (with start padding and an end symbol). Returns ``self``."""
        n_ctx = self.order - 1
        for seq in sequences:
            seq = [int(t) for t in seq]
            if any(t < 0 or t >= self.vocab_size for t in seq):
                raise ValueError("token ids must be in [0, vocab_size)")
            padded = [self._bos] * n_ctx + seq + [self._eos]
            for i in range(n_ctx, len(padded)):
                for k in range(self.order):                       # context length k
                    ctx = tuple(padded[i - k:i])
                    self._counts[k][ctx][padded[i]] += 1
        self._fitted = True
        return self

    def _prob(self, ctx: tuple, token: int) -> float:
        k = len(ctx)
        if k == 0:
            tab = self._counts[0].get((), {})
            total = sum(tab.values())
            return (tab.get(token, 0) + self.add_k) / (total + self.add_k * (self.vocab_size + 1))
        lower = self._prob(ctx[1:], token)
        tab = self._counts[k].get(ctx)
        if not tab:
            return lower
        total = sum(tab.values())
        d = self.discount
        return max(tab.get(token, 0) - d, 0.0) / total + d * len(tab) / total * lower

    def _context(self, history: Sequence[int]) -> tuple:
        n_ctx = self.order - 1
        h = [self._bos] * n_ctx + [int(t) for t in history]
        return tuple(h[len(h) - n_ctx:]) if n_ctx else ()

    def log_prob(self, history: Sequence[int], token: int) -> float:
        """``log P(token | history)``."""
        if not self._fitted:
            raise RuntimeError("call fit() first")
        if not 0 <= token < self.vocab_size:
            raise ValueError("token id outside the vocabulary")
        return math.log(self._prob(self._context(history), int(token)))

    def end_log_prob(self, history: Sequence[int]) -> float:
        """``log P(end | history)``."""
        if not self._fitted:
            raise RuntimeError("call fit() first")
        return math.log(self._prob(self._context(history), self._eos))

    def sequence_log_prob(self, sequence: Sequence[int], end: bool = True) -> float:
        """``log P(sequence)`` (with the end symbol unless ``end=False``)."""
        seq = [int(t) for t in sequence]
        total = sum(self.log_prob(seq[:i], t) for i, t in enumerate(seq))
        return total + (self.end_log_prob(seq) if end else 0.0)

    def perplexity(self, sequences: Iterable[Sequence[int]]) -> float:
        """Per-token perplexity (the end symbol counts as a token)."""
        nll, n = 0.0, 0
        for s in sequences:
            nll -= self.sequence_log_prob(s)
            n += len(s) + 1
        if n == 0:
            raise ValueError("no sequences given")
        return math.exp(nll / n)
