"""Connectionist temporal classification (CTC): alignments, lattice, loss and gradients.

A CTC *alignment* gives every frame one symbol (a label or the blank).  The collapse rule reads a
transcript off an alignment: merge consecutive repeats, then drop blanks.  The probability of a
transcript ``y`` is the sum over every alignment that collapses to it::

    P(y | X) = sum_{pi : B(pi) = y}  prod_t p_t(pi_t)

The sum is computed on a lattice with ``2U + 1`` states (blank, label, blank, ..., label, blank) by a
forward recursion in ``O(U T)``.  Everything here works in the log domain on ``(T, V)`` arrays of
per-frame log-probabilities (``V`` includes the blank).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np

from ..utils.logmath import logsumexp, log_normalize

__all__ = [
    "CTCTopology",
    "collapse",
    "ctc_min_frames",
    "ctc_is_feasible",
    "extend_labels",
    "ctc_topology",
    "ctc_forward",
    "ctc_backward",
    "ctc_log_likelihood",
    "ctc_loss",
    "ctc_posteriors",
    "ctc_loss_and_grad",
    "ctc_loss_batch",
    "ctc_align",
    "count_ctc_alignments",
    "enumerate_ctc_alignments",
    "ctc_brute_force_log_prob",
]


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def _check_labels(labels: Sequence[int], blank: int, n_symbols: int | None = None) -> np.ndarray:
    lab = np.asarray(list(labels), dtype=int)
    if lab.ndim != 1:
        raise ValueError("labels must be a 1-D sequence of integer ids")
    if lab.size and (lab == blank).any():
        raise ValueError("labels must not contain the blank id")
    if lab.size and lab.min() < 0:
        raise ValueError("labels must be non-negative ids")
    if n_symbols is not None and lab.size and lab.max() >= n_symbols:
        raise ValueError(f"label id {int(lab.max())} is outside the vocabulary of size {n_symbols}")
    return lab


def _check_log_probs(log_probs, blank: int) -> np.ndarray:
    lp = np.asarray(log_probs, dtype=float)
    if lp.ndim != 2:
        raise ValueError(f"log_probs must be (T, V); got shape {lp.shape}")
    if lp.shape[0] == 0:
        raise ValueError("log_probs has no frames")
    if not 0 <= blank < lp.shape[1]:
        raise ValueError(f"blank id {blank} is outside the vocabulary of size {lp.shape[1]}")
    return lp


def collapse(path: Sequence[int], blank: int = 0) -> list[int]:
    """CTC collapse ``B``: merge consecutive repeats first, then remove blanks.

    The order matters: ``a, blank, a`` collapses to ``a, a`` while ``a, a`` collapses to ``a``.
    """
    out: list[int] = []
    prev = None
    for s in path:
        if s != prev and s != blank:
            out.append(int(s))
        prev = s
    return out


def ctc_min_frames(labels: Sequence[int]) -> int:
    """Fewest frames that can hold ``labels``: ``U + R`` (``R`` = adjacent equal pairs, each needs a blank)."""
    lab = list(labels)
    return len(lab) + sum(1 for a, b in zip(lab[:-1], lab[1:]) if a == b)


def ctc_is_feasible(n_frames: int, labels: Sequence[int]) -> bool:
    """``True`` when at least one alignment exists, i.e. ``n_frames >= U + R``."""
    return n_frames >= ctc_min_frames(labels)


def extend_labels(labels: Sequence[int], blank: int = 0) -> np.ndarray:
    """Interleave blanks: ``[a, b] -> [blank, a, blank, b, blank]`` (length ``2U + 1``)."""
    lab = _check_labels(labels, blank)
    ext = np.full(2 * len(lab) + 1, blank, dtype=int)
    ext[1::2] = lab
    return ext


def _skip_mask(ext: np.ndarray, blank: int) -> np.ndarray:
    """``skip[s]`` is True when state ``s`` may be entered from ``s - 2`` (jumping over a blank)."""
    skip = np.zeros(len(ext), dtype=bool)
    if len(ext) > 2:
        skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    return skip


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, -np.inf)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


@dataclass
class CTCTopology:
    """CTC written as an HMM over the extended label sequence (every allowed arrow has weight 1).

    ``states[s]`` is the symbol id of state ``s``; ``log_pi``/``log_A`` are the start and transition
    log-weights; ``final_states`` are the last blank and the last label.  Emissions for a ``(T, V)``
    matrix are ``log_probs[:, states]``, so the generic HMM algorithms in :mod:`asrkit.hmm` apply.
    """

    states: np.ndarray
    log_pi: np.ndarray
    log_A: np.ndarray
    final_states: np.ndarray


def ctc_topology(labels: Sequence[int], blank: int = 0) -> CTCTopology:
    """Build the CTC HMM (``2U + 1`` states) for a transcript."""
    ext = extend_labels(labels, blank)
    S = len(ext)
    skip = _skip_mask(ext, blank)
    A = np.zeros((S, S))
    for s in range(S):
        A[s, s] = 1.0
        if s + 1 < S:
            A[s, s + 1] = 1.0
        if s + 2 < S and skip[s + 2]:
            A[s, s + 2] = 1.0
    pi = np.zeros(S)
    pi[0] = 1.0
    if S > 1:
        pi[1] = 1.0
    finals = np.array([S - 1] if S == 1 else [S - 2, S - 1])
    with np.errstate(divide="ignore"):
        return CTCTopology(ext, np.log(pi), np.log(A), finals)


# --------------------------------------------------------------------------------------------------
# forward / backward lattice
# --------------------------------------------------------------------------------------------------
def ctc_forward(log_probs, labels: Sequence[int], blank: int = 0) -> np.ndarray:
    """Forward lattice ``log alpha`` of shape ``(T, 2U + 1)``.

    ``alpha[t, s]`` is the log of the total score of all partial paths over frames ``0..t`` that end in
    state ``s`` (the emission of frame ``t`` is included).  A cell adds the cells that point into it
    (stay, move on, and the skip over a blank when the two neighbouring labels differ) and multiplies
    by its own emission.
    """
    lp = _check_log_probs(log_probs, blank)
    lab = _check_labels(labels, blank, lp.shape[1])
    ext = extend_labels(lab, blank)
    S, T = len(ext), lp.shape[0]
    emit = lp[:, ext]
    skip = _skip_mask(ext, blank)
    alpha = np.full((T, S), -np.inf)
    alpha[0, 0] = emit[0, 0]
    if S > 1:
        alpha[0, 1] = emit[0, 1]
    for t in range(1, T):
        prev = alpha[t - 1]
        c3 = np.where(skip, _shift(prev, 2), -np.inf)
        alpha[t] = logsumexp(np.stack([prev, _shift(prev, 1), c3]), axis=0) + emit[t]
    return alpha


def ctc_backward(log_probs, labels: Sequence[int], blank: int = 0) -> np.ndarray:
    """Backward lattice ``log beta`` of shape ``(T, 2U + 1)``.

    ``beta[t, s]`` is the log score of all ways to finish from state ``s`` at frame ``t`` (the emission
    of frame ``t`` is included, as in ``alpha``).
    """
    lp = _check_log_probs(log_probs, blank)
    lab = _check_labels(labels, blank, lp.shape[1])
    ext = extend_labels(lab, blank)
    S, T = len(ext), lp.shape[0]
    emit = lp[:, ext]
    skip = _skip_mask(ext, blank)
    beta = np.full((T, S), -np.inf)
    beta[-1, S - 1] = emit[-1, S - 1]
    if S > 1:
        beta[-1, S - 2] = emit[-1, S - 2]
    skip_next = np.concatenate([skip[2:], [False, False]]) if S > 2 else np.zeros(S, dtype=bool)
    for t in range(T - 2, -1, -1):
        nxt = beta[t + 1]
        n1 = np.concatenate([nxt[1:], [-np.inf]])
        n2 = np.where(skip_next, np.concatenate([nxt[2:], [-np.inf, -np.inf]]), -np.inf)
        beta[t] = logsumexp(np.stack([nxt, n1, n2]), axis=0) + emit[t]
    return beta


def ctc_log_likelihood(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """``log P(y | X)``: sum over every alignment that collapses to ``labels`` (``-inf`` if none fits)."""
    alpha = ctc_forward(log_probs, labels, blank)
    S = alpha.shape[1]
    return float(logsumexp(alpha[-1, max(S - 2, 0):]))


def ctc_loss(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """CTC loss ``-log P(y | X)``; ``inf`` when ``T < U + R`` (no alignment fits)."""
    return -ctc_log_likelihood(log_probs, labels, blank)


def ctc_posteriors(log_probs, labels: Sequence[int], blank: int = 0) -> np.ndarray:
    """Per-frame symbol posteriors ``gamma[t, k] = P(pi_t = k | X, y)`` of shape ``(T, V)``.

    Rows sum to 1.  Raises ``ValueError`` if no alignment exists.
    """
    lp = _check_log_probs(log_probs, blank)
    lab = _check_labels(labels, blank, lp.shape[1])
    alpha = ctc_forward(lp, lab, blank)
    beta = ctc_backward(lp, lab, blank)
    ext = extend_labels(lab, blank)
    ll = float(logsumexp(alpha[-1, max(len(ext) - 2, 0):]))
    if not np.isfinite(ll):
        raise ValueError(f"no CTC alignment: {lp.shape[0]} frames < {ctc_min_frames(lab)} needed")
    log_g = alpha + beta - lp[:, ext] - ll
    gamma = np.zeros(lp.shape)
    for s, k in enumerate(ext):
        gamma[:, k] += np.exp(log_g[:, s])
    return gamma


def ctc_loss_and_grad(x, labels: Sequence[int], blank: int = 0, from_logits: bool = True):
    """Loss and its gradient with respect to the network output.

    ``x`` is ``(T, V)`` logits (``from_logits=True``: a softmax is applied and the gradient is with
    respect to the logits, ``softmax - gamma``) or log-probabilities (``from_logits=False``: gradient
    with respect to each log-probability, ``-gamma``).  If no alignment exists the loss is ``inf`` and
    the gradient is all zeros.
    """
    x = _check_log_probs(x, blank)
    lp = log_normalize(x, axis=1) if from_logits else x
    lab = _check_labels(labels, blank, lp.shape[1])
    if not ctc_is_feasible(lp.shape[0], lab):
        return float("inf"), np.zeros_like(lp)
    gamma = ctc_posteriors(lp, lab, blank)
    loss = ctc_loss(lp, lab, blank)
    grad = np.exp(lp) - gamma if from_logits else -gamma
    return loss, grad


def ctc_loss_batch(log_probs, input_lengths, targets, target_lengths, blank: int = 0,
                   reduction: str = "mean", zero_infinity: bool = False):
    """CTC loss for a padded batch.

    ``log_probs`` ``(B, T_max, V)``; ``targets`` ``(B, U_max)`` padded with anything; lengths ``(B,)``.
    ``reduction``: ``"none"`` (per-sequence array), ``"sum"``, or ``"mean"`` (each loss divided by its
    target length, then averaged over the batch).  ``zero_infinity`` replaces ``inf`` (infeasible
    sequences) by 0 so that one bad utterance does not poison the batch.
    """
    lp = np.asarray(log_probs, dtype=float)
    if lp.ndim != 3:
        raise ValueError(f"log_probs must be (B, T, V); got {lp.shape}")
    B = lp.shape[0]
    il, tl = np.asarray(input_lengths, dtype=int), np.asarray(target_lengths, dtype=int)
    tg = np.asarray(targets)
    if not (len(il) == len(tl) == len(tg) == B):
        raise ValueError("input_lengths, targets and target_lengths must all have B entries")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")
    losses = np.empty(B)
    for b in range(B):
        losses[b] = ctc_loss(lp[b, : il[b]], tg[b, : tl[b]], blank)
    if zero_infinity:
        losses = np.where(np.isinf(losses), 0.0, losses)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return float(losses.sum())
    return float(np.mean(losses / np.maximum(tl, 1)))


def ctc_align(log_probs, labels: Sequence[int], blank: int = 0):
    """Best single alignment (Viterbi on the CTC lattice): ``(path, log_prob)``.

    ``path`` has one symbol id per frame and collapses to ``labels``.  Raises ``ValueError`` when
    ``T < U + R``.
    """
    lp = _check_log_probs(log_probs, blank)
    lab = _check_labels(labels, blank, lp.shape[1])
    if not ctc_is_feasible(lp.shape[0], lab):
        raise ValueError(f"no CTC alignment: {lp.shape[0]} frames < {ctc_min_frames(lab)} needed")
    ext = extend_labels(lab, blank)
    S, T = len(ext), lp.shape[0]
    emit = lp[:, ext]
    skip = _skip_mask(ext, blank)
    delta = np.full((T, S), -np.inf)
    back = np.zeros((T, S), dtype=int)
    delta[0, 0] = emit[0, 0]
    if S > 1:
        delta[0, 1] = emit[0, 1]
    for t in range(1, T):
        prev = delta[t - 1]
        cand = np.stack([prev, _shift(prev, 1), np.where(skip, _shift(prev, 2), -np.inf)])
        arg = cand.argmax(axis=0)
        delta[t] = cand[arg, np.arange(S)] + emit[t]
        back[t] = np.arange(S) - arg
    ends = [S - 1] if S == 1 else [S - 2, S - 1]
    s = max(ends, key=lambda j: delta[-1, j])
    best = float(delta[-1, s])
    path = np.empty(T, dtype=int)
    for t in range(T - 1, -1, -1):
        path[t] = ext[s]
        s = back[t, s]
    return path, best


# --------------------------------------------------------------------------------------------------
# reference implementations (small problems only)
# --------------------------------------------------------------------------------------------------
def count_ctc_alignments(n_frames: int, labels: Sequence[int], blank: int = 0) -> int:
    """Number of alignments of length ``n_frames`` that collapse to ``labels`` (exact integer, by DP)."""
    ext = extend_labels(labels, blank)
    S = len(ext)
    skip = _skip_mask(ext, blank)
    if n_frames < 1:
        return 0
    cnt = [0] * S
    cnt[0] = 1
    if S > 1:
        cnt[1] = 1
    for _ in range(1, n_frames):
        new = [0] * S
        for s in range(S):
            new[s] = cnt[s] + (cnt[s - 1] if s >= 1 else 0) + (cnt[s - 2] if s >= 2 and skip[s] else 0)
        cnt = new
    return cnt[-1] + (cnt[-2] if S > 1 else 0)


def enumerate_ctc_alignments(n_frames: int, labels: Sequence[int], blank: int = 0, max_paths: int = 2_000_000):
    """List every alignment of length ``n_frames`` that collapses to ``labels`` (brute force).

    Only symbols that occur in ``labels`` (plus the blank) can appear in such an alignment, so the
    search is ``(distinct labels + 1) ** n_frames``; ``ValueError`` is raised if that exceeds ``max_paths``.
    """
    lab = _check_labels(labels, blank)
    symbols = sorted(set(lab.tolist()) | {blank})
    if len(symbols) ** n_frames > max_paths:
        raise ValueError("too many candidate paths for brute force; use the lattice instead")
    target = lab.tolist()
    return [p for p in product(symbols, repeat=n_frames) if collapse(p, blank) == target]


def ctc_brute_force_log_prob(log_probs, labels: Sequence[int], blank: int = 0) -> float:
    """``log P(y | X)`` by listing every alignment (reference for :func:`ctc_log_likelihood`)."""
    lp = _check_log_probs(log_probs, blank)
    paths = enumerate_ctc_alignments(lp.shape[0], labels, blank)
    if not paths:
        return float("-inf")
    idx = np.arange(lp.shape[0])
    return float(logsumexp(np.array([lp[idx, list(p)].sum() for p in paths])))
