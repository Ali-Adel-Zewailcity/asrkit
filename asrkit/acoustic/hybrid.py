"""Hybrid neural-network / HMM acoustic scoring.

A frame classifier outputs the *posterior* ``P(state | x_t)``, but the HMM algorithms need the likelihood
``b_j(x_t) = p(x_t | state j)``.  Bayes' rule links them: ``p(x | s) = P(s | x) p(x) / P(s)``.  The factor
``p(x_t)`` is the same for every state in a frame, so it changes no alignment and no ranking of models
with the same frames; dividing the posterior by the state prior ``P(s)`` gives a *scaled likelihood* that
can be used in place of the GMM score.  The result is a ``(T, S)`` matrix of log-scores, exactly what
:func:`asrkit.hmm.forward` and :func:`asrkit.hmm.viterbi` consume.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..utils.logmath import log_normalize

__all__ = ["state_priors", "scaled_log_likelihoods", "HybridScorer"]


def state_priors(alignments: Sequence[Sequence[int]], n_states: int, smoothing: float = 1.0) -> np.ndarray:
    """Log state priors ``log P(s)`` from frame-level alignments (one state id per frame, per utterance).

    ``smoothing`` is added to every state count so that states never seen in the alignments keep a small
    non-zero prior instead of ``-inf``.  Returns shape ``(n_states,)``; ``exp`` of it sums to 1.
    """
    if n_states < 1:
        raise ValueError("n_states must be >= 1")
    if smoothing < 0:
        raise ValueError("smoothing must be >= 0")
    counts = np.full(n_states, float(smoothing))
    n_frames = 0
    for path in alignments:
        p = np.asarray(path, dtype=int)
        if p.size == 0:
            continue
        if p.min() < 0 or p.max() >= n_states:
            raise ValueError(f"alignment holds state ids outside [0, {n_states})")
        counts += np.bincount(p, minlength=n_states)
        n_frames += p.size
    if n_frames == 0 and smoothing == 0:
        raise ValueError("no frames and no smoothing: the priors are undefined")
    with np.errstate(divide="ignore"):
        return np.log(counts) - np.log(counts.sum())


def scaled_log_likelihoods(log_posteriors, log_priors, prior_scale: float = 1.0) -> np.ndarray:
    """``log P(s | x_t) - prior_scale * log P(s)`` for every frame: ``(T, S)`` scores for the HMM.

    ``log_posteriors`` is ``(T, S)``; ``log_priors`` is ``(S,)``.  ``prior_scale`` below 1 weakens the
    prior correction (a common tuning knob); ``1`` is the exact Bayes correction.
    """
    lp = np.asarray(log_posteriors, dtype=float)
    pr = np.asarray(log_priors, dtype=float)
    if lp.ndim != 2 or pr.shape != (lp.shape[1],):
        raise ValueError("log_posteriors must be (T, S) and log_priors (S,)")
    return lp - prior_scale * pr


class HybridScorer:
    """A :class:`~asrkit.acoustic.FrameScorer` built from a frame-classification network.

    ``posterior_fn(X)`` maps features ``(T, D)`` to ``(T, S)`` log-posteriors over HMM states (or logits when
    ``from_logits=True``).  ``log_priors`` is ``(S,)``, e.g. from :func:`state_priors`.  Plug the scorer
    into the HMM algorithms through ``log_likelihoods(X)``, exactly as a GMM would be.
    """

    def __init__(self, posterior_fn: Callable[[np.ndarray], np.ndarray], log_priors, prior_scale: float = 1.0,
                 from_logits: bool = False):
        self.posterior_fn = posterior_fn
        self.log_priors = np.asarray(log_priors, dtype=float)
        self.prior_scale = float(prior_scale)
        self.from_logits = bool(from_logits)

    def log_likelihoods(self, X) -> np.ndarray:
        """``(T, S)`` scaled log-likelihoods for a ``(T, D)`` feature matrix."""
        out = np.asarray(self.posterior_fn(np.asarray(X, dtype=float)), dtype=float)
        if out.ndim != 2:
            raise ValueError(f"posterior_fn must return (T, S); got shape {out.shape}")
        if self.from_logits:
            out = log_normalize(out, axis=-1)
        return scaled_log_likelihoods(out, self.log_priors, self.prior_scale)
