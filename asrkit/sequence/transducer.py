"""Transducer (RNN-T) loss: the sum over alignments on a time-by-label grid.

The joint network scores, for every frame ``t`` and every number of labels already written ``u``, a
distribution over the vocabulary plus blank: ``log_probs[t, u, k]`` with shape ``(T, U + 1, V)``.
An alignment is a monotone path on the grid from ``(0, 0)`` to ``(T - 1, U)``: the blank steps one
frame to the right, a label steps one row up, and a final blank leaves the last frame.  Two copies of
the same letter therefore need no blank between them.  The cost is ``O(T U)`` grid cells.
"""
from __future__ import annotations

from math import comb
from typing import Sequence

import numpy as np

from ..utils.logmath import logsumexp, log_normalize

__all__ = [
    "transducer_forward",
    "transducer_backward",
    "transducer_log_likelihood",
    "transducer_loss",
    "transducer_loss_and_grad",
    "transducer_align",
    "count_transducer_alignments",
    "transducer_brute_force_log_prob",
    "sequence_cross_entropy",
]


def _check(log_probs, labels: Sequence[int], blank: int):
    lp = np.asarray(log_probs, dtype=float)
    if lp.ndim != 3:
        raise ValueError(f"log_probs must be (T, U + 1, V); got shape {lp.shape}")
    T, U1, V = lp.shape
    lab = np.asarray(list(labels), dtype=int)
    if T == 0:
        raise ValueError("log_probs has no frames")
    if U1 != len(lab) + 1:
        raise ValueError(f"log_probs has {U1} label rows but {len(lab)} labels need {len(lab) + 1}")
    if not 0 <= blank < V:
        raise ValueError(f"blank id {blank} is outside the vocabulary of size {V}")
    if lab.size and (lab.min() < 0 or lab.max() >= V or (lab == blank).any()):
        raise ValueError("labels must be non-blank ids inside the vocabulary")
    return lp, lab


def transducer_forward(log_probs, labels: Sequence[int], blank: int = 0) -> np.ndarray:
    """``log alpha`` of shape ``(T, U + 1)``: total score of all paths from ``(0, 0)`` to node ``(t, u)``.

    ``alpha[t, u]`` combines arriving by a blank from ``(t - 1, u)`` and by label ``y_u`` from ``(t, u - 1)``.
    """
    lp, lab = _check(log_probs, labels, blank)
    T, U1, _ = lp.shape
    alpha = np.full((T, U1), -np.inf)
    alpha[0, 0] = 0.0
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            terms = []
            if t > 0:
                terms.append(alpha[t - 1, u] + lp[t - 1, u, blank])
            if u > 0:
                terms.append(alpha[t, u - 1] + lp[t, u - 1, lab[u - 1]])
            alpha[t, u] = logsumexp(np.array(terms))
    return alpha


def transducer_backward(log_probs, labels: Sequence[int], blank: int = 0) -> np.ndarray:
    """``log beta`` of shape ``(T + 1, U + 1)``: total score of finishing from node ``(t, u)``.

    Row ``T`` is a virtual end row: ``beta[T, U] = 0`` and the rest is ``-inf``.
    """
    lp, lab = _check(log_probs, labels, blank)
    T, U1, _ = lp.shape
    beta = np.full((T + 1, U1), -np.inf)
    beta[T, U1 - 1] = 0.0
    for t in range(T - 1, -1, -1):
        for u in range(U1 - 1, -1, -1):
            terms = [beta[t + 1, u] + lp[t, u, blank]]
            if u < U1 - 1:
                terms.append(beta[t, u + 1] + lp[t, u, lab[u]])
            beta[t, u] = logsumexp(np.array(terms))
    return beta


def transducer_log_likelihood(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """``log P(y | X)``: sum over every grid path (the closing blank at ``(T - 1, U)`` is included)."""
    lp, lab = _check(log_probs, labels, blank)
    alpha = transducer_forward(lp, lab, blank)
    return float(alpha[-1, -1] + lp[-1, -1, blank])


def transducer_loss(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """Transducer loss ``-log P(y | X)``."""
    return -transducer_log_likelihood(log_probs, labels, blank)


def transducer_loss_and_grad(x, labels: Sequence[int], blank: int = 0, from_logits: bool = True):
    """Loss and gradient with respect to the joint output, shape ``(T, U + 1, V)``.

    With ``from_logits`` a softmax over the last axis is applied and the gradient is with respect to the
    logits; otherwise it is with respect to the log-probabilities (minus the arc occupancies).
    """
    x = np.asarray(x, dtype=float)
    lp = log_normalize(x, axis=-1) if from_logits else x
    lp, lab = _check(lp, labels, blank)
    T, U1, V = lp.shape
    alpha = transducer_forward(lp, lab, blank)
    beta = transducer_backward(lp, lab, blank)
    ll = float(beta[0, 0])
    if not np.isfinite(ll):
        return float("inf"), np.zeros_like(lp)
    arcs = np.zeros(lp.shape)                      # occupancy of every arc (t, u, symbol)
    for t in range(T):
        for u in range(U1):
            arcs[t, u, blank] += np.exp(alpha[t, u] + lp[t, u, blank] + beta[t + 1, u] - ll)
            if u < U1 - 1:
                arcs[t, u, lab[u]] += np.exp(alpha[t, u] + lp[t, u, lab[u]] + beta[t, u + 1] - ll)
    if not from_logits:
        return -ll, -arcs
    return -ll, np.exp(lp) * arcs.sum(axis=-1, keepdims=True) - arcs


def transducer_align(log_probs, labels: Sequence[int], blank: int = 0):
    """Best single grid path (Viterbi): ``(symbols, log_prob)``.

    ``symbols`` holds one id per step of the path, ``T + U`` steps in all: a blank (move one frame to the
    right) or the next label (move one row up), ending with the blank that leaves the last frame.  Dropping
    the blanks gives ``labels``; the frame of step ``k`` is the number of blanks before it.  This is the
    transducer counterpart of :func:`ctc_align`: the same recursion as the forward pass with ``max`` in
    place of the sum.
    """
    lp, lab = _check(log_probs, labels, blank)
    T, U1, _ = lp.shape
    U = U1 - 1
    delta = np.full((T, U1), -np.inf)
    from_blank = np.zeros((T, U1), dtype=bool)          # True: arrived by a blank from (t - 1, u)
    delta[0, 0] = 0.0
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            by_blank = delta[t - 1, u] + lp[t - 1, u, blank] if t > 0 else -np.inf
            by_label = delta[t, u - 1] + lp[t, u - 1, lab[u - 1]] if u > 0 else -np.inf
            from_blank[t, u] = by_blank >= by_label
            delta[t, u] = max(by_blank, by_label)
    best = float(delta[T - 1, U] + lp[T - 1, U, blank])
    symbols = [blank]
    t, u = T - 1, U
    while t > 0 or u > 0:
        if from_blank[t, u]:
            t -= 1
            symbols.append(blank)
        else:
            u -= 1
            symbols.append(int(lab[u]))
    return np.array(symbols[::-1], dtype=int), best


def count_transducer_alignments(n_frames: int, n_labels: int) -> int:
    """Number of grid paths for ``T`` frames and ``U`` labels: ``C(T - 1 + U, U)``."""
    if n_frames < 1 or n_labels < 0:
        raise ValueError("need n_frames >= 1 and n_labels >= 0")
    return comb(n_frames - 1 + n_labels, n_labels)


def transducer_brute_force_log_prob(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """``log P(y | X)`` by listing every grid path (reference for small problems)."""
    from itertools import combinations
    lp, lab = _check(log_probs, labels, blank)
    T, U1, _ = lp.shape
    U = U1 - 1
    scores = []
    for label_steps in combinations(range(T - 1 + U), U):   # which of the T-1+U moves are labels
        t = u = 0
        s = 0.0
        chosen = set(label_steps)
        for step in range(T - 1 + U):
            if step in chosen:
                s += lp[t, u, lab[u]]
                u += 1
            else:
                s += lp[t, u, blank]
                t += 1
        s += lp[t, u, blank]
        scores.append(s)
    return float(logsumexp(np.array(scores)))


def sequence_cross_entropy(logits, targets, lengths=None, label_smoothing: float = 0.0,
                           ignore_index: int | None = None) -> float:
    """Mean token cross-entropy of an attention decoder trained with teacher forcing.

    ``logits`` ``(B, L, V)`` (or ``(L, V)``), ``targets`` ``(B, L)`` ids.  There is no alignment to sum
    over: each position is an ordinary classification.  ``lengths`` masks padding; ``ignore_index``
    also masks targets with that id.  ``label_smoothing`` mixes the one-hot target with a uniform one.
    """
    z = np.asarray(logits, dtype=float)
    y = np.asarray(targets, dtype=int)
    if z.ndim == 2:
        z, y = z[None], y[None]
    if z.ndim != 3 or y.shape != z.shape[:2]:
        raise ValueError("logits must be (B, L, V) and targets (B, L)")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    B, L, V = z.shape
    mask = np.ones((B, L), dtype=bool)
    if lengths is not None:
        mask &= np.arange(L)[None, :] < np.asarray(lengths, dtype=int)[:, None]
    if ignore_index is not None:
        mask &= y != ignore_index
    safe_y = np.where(mask, y, 0)
    logp = log_normalize(z, axis=-1)
    nll = -np.take_along_axis(logp, safe_y[..., None], axis=-1)[..., 0]
    smooth = -logp.mean(axis=-1)
    tok = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    n = mask.sum()
    return float(tok[mask].sum() / n) if n else 0.0
