"""Discrete-observation HMM exposing the three classic problems:

1. Evaluation  ``P(X | lambda)``        -> forward
2. Decoding    ``argmax_Q P(Q, X)``     -> Viterbi
3. Learning    ``argmax_lambda P(X)``   -> Baum-Welch (EM)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .forward_backward import forward, forward_backward
from .model import HMM
from .topology import left_to_right_start, left_to_right_transitions
from .viterbi import ViterbiResult, viterbi


class DiscreteHMM:
    def __init__(self, hmm: HMM, final_states=None):
        self.hmm = hmm
        self.final_states = final_states     # e.g. N-1 for a word model

    # ---- problem 1 -------------------------------------------------------
    def score(self, obs: Sequence) -> float:
        """log P(X | lambda): the TOTAL over all alignments."""
        h = self.hmm
        return forward(h.log_pi, h.log_A, h.log_obs(obs), self.final_states).log_likelihood

    # ---- problem 2 -------------------------------------------------------
    def decode(self, obs: Sequence) -> ViterbiResult:
        h = self.hmm
        return viterbi(h.log_pi, h.log_A, h.log_obs(obs), self.final_states)

    def viterbi_score(self, obs: Sequence) -> float:
        """log P*: the BEST single alignment only."""
        return self.decode(obs).log_prob

    # ---- problem 3 -------------------------------------------------------
    def fit(self, sequences: Sequence[Sequence], n_iter: int = 20, tol: float = 1e-8,
            update_pi: bool = True) -> list[float]:
        """Baum-Welch. Zeros in pi/A/B stay zero (so left-to-right structure is preserved).

        Returns the total log-likelihood after each iteration (non-decreasing).
        """
        h = self.hmm
        N, V = h.n_states, h.n_symbols
        history: list[float] = []
        for _ in range(n_iter):
            pi_acc, xi_acc = np.zeros(N), np.zeros((N, N))
            emit_acc, gam_acc, total = np.zeros((N, V)), np.zeros(N), 0.0
            for obs in sequences:
                post = forward_backward(h.log_pi, h.log_A, h.log_obs(obs), self.final_states)
                idx = h.encode(obs)
                pi_acc += post.gamma[0]
                xi_acc += post.xi_sum
                for v in range(V):
                    emit_acc[:, v] += post.gamma[idx == v].sum(axis=0)
                gam_acc += post.gamma.sum(axis=0)
                total += post.log_likelihood
            history.append(total)
            if update_pi:
                h.pi = pi_acc / len(sequences)
            row = xi_acc.sum(axis=1, keepdims=True)
            h.A = np.where(row > 0, xi_acc / np.where(row > 0, row, 1), h.A)
            h.B = np.where(gam_acc[:, None] > 0, emit_acc / np.where(gam_acc[:, None] > 0, gam_acc[:, None], 1), h.B)
            if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
                break
        return history

    @classmethod
    def random_left_to_right(cls, n_states: int, n_symbols: int, seed: int = 0, symbols=None):
        """A left-to-right word model with random emissions (a starting point for training)."""
        rng = np.random.default_rng(seed)
        B = rng.random((n_states, n_symbols)) + 0.5
        B /= B.sum(axis=1, keepdims=True)
        hmm = HMM(left_to_right_start(n_states), left_to_right_transitions(n_states), B, symbols=symbols)
        return cls(hmm, final_states=n_states - 1)
