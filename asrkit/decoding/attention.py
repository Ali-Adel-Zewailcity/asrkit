"""Decoding with an attention (sequence-to-sequence) decoder: greedy, beam search, language identification.

The decoder is passed in as one function, ``step_fn(tokens) -> log_probs`` (shape ``(V,)``): the
log-probabilities of the next token given every token so far, *including* the forced start prompt.
There is no alignment to sum over; the model attends freely and decides when to stop by emitting ``eos``.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = ["greedy_attention_decode", "beam_search_attention", "detect_language"]


def _masked(lp, suppress):
    lp = np.asarray(lp, dtype=float)
    if suppress:
        lp = lp.copy()
        lp[list(suppress)] = -np.inf
    return lp


def greedy_attention_decode(step_fn: Callable, prompt: Sequence[int], eos: int, max_len: int = 200,
                            suppress: Sequence[int] = ()) -> list[int]:
    """Append the most likely token until ``eos`` or ``max_len``; returns the new tokens without ``eos``."""
    toks = [int(t) for t in prompt]
    out: list[int] = []
    for _ in range(max_len):
        k = int(np.argmax(_masked(step_fn(tuple(toks)), suppress)))
        if k == eos:
            break
        toks.append(k)
        out.append(k)
    return out


def beam_search_attention(step_fn: Callable, prompt: Sequence[int], eos: int, beam_size: int = 4,
                          max_len: int = 200, length_penalty: float = 0.0, suppress: Sequence[int] = ()):
    """Beam search -> ``[(tokens, score), ...]`` best first (``eos`` excluded from ``tokens``).

    ``score = sum log P / len ** length_penalty``: ``0`` ranks by total log-probability (favours short
    outputs), ``1`` by the average per token.
    """
    if beam_size < 1:
        raise ValueError("beam_size must be >= 1")
    prompt = tuple(int(t) for t in prompt)
    live = [((), 0.0)]
    done = []

    def norm(lp, n):
        return lp / (max(n, 1) ** length_penalty)

    for _ in range(max_len):
        cand = []
        for toks, lp0 in live:
            lp = _masked(step_fn(prompt + toks), suppress)
            for k in np.argsort(lp)[::-1][: beam_size]:
                if np.isfinite(lp[k]):
                    cand.append((toks + (int(k),), lp0 + float(lp[k])))
        cand.sort(key=lambda c: -c[1])
        live = []
        for toks, lp0 in cand:
            if toks[-1] == eos:
                done.append((list(toks[:-1]), norm(lp0, len(toks) - 1)))
            else:
                live.append((toks, lp0))
            if len(live) == beam_size:
                break
        if not live or (len(done) >= beam_size and max(d[1] for d in done) >= max(norm(l[1], len(l[0])) for l in live)
                        and length_penalty == 0.0):
            break
    for toks, lp0 in live:
        done.append((list(toks), norm(lp0, len(toks))))
    return sorted(done, key=lambda d: -d[1])[:beam_size]


def detect_language(first_step_log_probs, language_ids: Sequence[int]) -> tuple:
    """Language identification with no separate model: leave the language token out of the prompt and
    compare the next-token probabilities of the language tokens -> ``(best_id, {id: normalised probability})``."""
    lp = np.asarray(first_step_log_probs, dtype=float)
    ids = [int(i) for i in language_ids]
    if not ids:
        raise ValueError("language_ids is empty")
    sel = lp[ids]
    p = np.exp(sel - sel.max())
    p /= p.sum()
    return ids[int(np.argmax(p))], dict(zip(ids, p.tolist()))
