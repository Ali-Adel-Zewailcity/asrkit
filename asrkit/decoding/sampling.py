"""Sampling from a language model: temperature, top-k and nucleus (top-p) sampling.

Greedy and beam search find the most probable output, which for some models (e.g. speech-token language
models) means endless repetition or silence.  Sampling draws the next token at random from the model's
distribution instead, optionally restricted to its likeliest tokens.  The decoder is passed in as
``step_fn(tokens) -> log_probs`` exactly as for :mod:`asrkit.decoding.attention`.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..utils.logmath import log_normalize

__all__ = ["sample_from_log_probs", "sample_decode"]


def sample_from_log_probs(log_probs, rng=None, temperature: float = 1.0, top_k: int | None = None,
                          top_p: float = 1.0) -> int:
    """Draw one token id from ``log_probs`` ``(V,)``.

    ``temperature`` rescales the distribution (``< 1`` sharper, ``> 1`` flatter); ``top_k`` keeps only the
    ``k`` likeliest tokens; ``top_p`` keeps the smallest set of likeliest tokens whose probabilities add up
    to at least ``top_p``.  The filters are applied after the temperature, and the kept tokens are
    renormalised.  ``temperature=0`` returns the arg-max.
    """
    lp = np.asarray(log_probs, dtype=float)
    if lp.ndim != 1 or lp.size == 0:
        raise ValueError("log_probs must be a non-empty 1-D array")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if temperature == 0:
        return int(np.argmax(lp))
    rng = np.random.default_rng(rng)
    z = log_normalize(lp / temperature)
    order = np.argsort(-z, kind="stable")
    keep = np.ones(len(z), dtype=bool)
    if top_k is not None:
        keep[order[top_k:]] = False
    if top_p < 1.0:
        cum = np.cumsum(np.exp(z[order]))
        n_keep = int(np.searchsorted(cum, top_p - 1e-12) + 1)
        keep[order[n_keep:]] = False
    z = np.where(keep, z, -np.inf)
    p = np.exp(log_normalize(z))
    return int(rng.choice(len(p), p=p))


def sample_decode(step_fn: Callable, prompt: Sequence[int], eos: int, rng=None, max_len: int = 200,
                  temperature: float = 1.0, top_k: int | None = None, top_p: float = 1.0,
                  suppress: Sequence[int] = ()) -> list[int]:
    """Append sampled tokens until ``eos`` or ``max_len``; returns the new tokens without ``eos``.

    ``step_fn(tokens)`` gets every token so far (``prompt`` included) and returns the next-token
    log-probabilities.  ``suppress`` lists ids that may never be drawn.  Same seed, same output.
    """
    rng = np.random.default_rng(rng)
    toks = [int(t) for t in prompt]
    out: list[int] = []
    for _ in range(max_len):
        lp = np.array(step_fn(tuple(toks)), dtype=float)
        if len(suppress):
            lp[list(suppress)] = -np.inf
        k = sample_from_log_probs(lp, rng, temperature, top_k, top_p)
        if k == eos:
            break
        toks.append(k)
        out.append(k)
    return out
