"""Decoding a transducer: greedy and time-synchronous beam search.

The prediction network is passed in as functions so that any implementation can be used:

* ``predict_fn(state, token) -> (vector, new_state)`` (``state=None`` at the start);
* ``joint_fn(enc_t, vector) -> log_probs`` over the vocabulary including blank, shape ``(V,)``.

The blank steps to the next frame; a label stays on the same frame and is fed to the prediction network.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["transducer_greedy_decode", "transducer_beam_search"]


def transducer_greedy_decode(enc, predict_fn: Callable, joint_fn: Callable, blank: int = 0,
                             max_symbols_per_step: int = 5, start_token: int | None = None) -> list[int]:
    """Best symbol at every step; at most ``max_symbols_per_step`` labels per frame (guards endless loops)."""
    enc = np.asarray(enc, dtype=float)
    if max_symbols_per_step < 1:
        raise ValueError("max_symbols_per_step must be >= 1")
    vec, state = predict_fn(None, blank if start_token is None else start_token)
    out: list[int] = []
    for t in range(len(enc)):
        for _ in range(max_symbols_per_step):
            k = int(np.argmax(joint_fn(enc[t], vec)))
            if k == blank:
                break
            out.append(k)
            vec, state = predict_fn(state, k)
    return out


def transducer_beam_search(enc, predict_fn: Callable, joint_fn: Callable, beam_size: int = 4, blank: int = 0,
                           max_symbols_per_step: int = 3, prune_top_k: int | None = None,
                           start_token: int | None = None):
    """Time-synchronous beam search -> ``[(labels, log_prob), ...]`` best first.

    Per frame, hypotheses are expanded up to ``max_symbols_per_step`` times by non-blank labels; every
    hypothesis may leave the frame through a blank.  Alignments that give the same label sequence are
    merged by adding their probabilities, so the score of a hypothesis is the sum over the alignments
    the search kept (all of them when the beam is wide enough and ``max_symbols_per_step`` >= its length).
    """
    enc = np.asarray(enc, dtype=float)
    if beam_size < 1 or max_symbols_per_step < 1:
        raise ValueError("beam_size and max_symbols_per_step must be >= 1")
    start = blank if start_token is None else start_token
    cache: dict = {}

    def pred(key):
        if key not in cache:
            if not key:
                cache[key] = predict_fn(None, start)
            else:
                cache[key] = predict_fn(pred(key[:-1])[1], key[-1])
        return cache[key]

    def prune(d):
        return dict(sorted(d.items(), key=lambda kv: -kv[1])[:beam_size])

    hyps = {(): 0.0}
    for t in range(len(enc)):
        active, leaving = dict(hyps), {}
        for step in range(max_symbols_per_step + 1):
            if not active:
                break
            expanded: dict = {}
            for key, lp0 in active.items():
                lpj = np.asarray(joint_fn(enc[t], pred(key)[0]), dtype=float)
                leaving[key] = np.logaddexp(leaving.get(key, -np.inf), lp0 + lpj[blank])
                if step < max_symbols_per_step:
                    order = [int(c) for c in np.argsort(lpj)[::-1] if c != blank][: (prune_top_k or len(lpj))]
                    for c in order:
                        nk = key + (c,)
                        expanded[nk] = np.logaddexp(expanded.get(nk, -np.inf), lp0 + lpj[c])
            active = prune(expanded)
        hyps = prune(leaving)
    return sorted(([list(k), float(v)] for k, v in hyps.items()), key=lambda r: -r[1])
