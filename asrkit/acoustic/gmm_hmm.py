"""GMM-HMM: a left-to-right HMM whose states each own a Gaussian mixture.

``b_j(x_t) = sum_m c_jm N(x_t; mu_jm, sigma_jm)``

Which state produced which frame is unknown at training time, so training alternates:

* **Viterbi training (hard)**: flat start -> fit the mixtures on each state's frames ->
  re-align with Viterbi -> repeat until the alignment stops changing.
* **Baum-Welch (soft)**: frames are shared between states by the posteriors gamma_t(j)
  from the forward-backward passes; the mixture M-step uses them as sample weights.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..gmm.gmm import DiagonalGMM
from ..hmm.forward_backward import forward, forward_backward
from ..hmm.topology import left_to_right_start, left_to_right_transitions, uniform_alignment
from ..hmm.viterbi import ViterbiResult, viterbi
from ..utils.logmath import safe_log


def _as2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


class GMMHMM:
    """A left-to-right word/phone model with GMM emissions."""

    def __init__(self, n_states: int, n_mix: int = 1, self_loop: float = 0.5,
                 var_floor: float = 1e-3, min_transition: float = 1e-3, seed: int = 0):
        self.n_states, self.n_mix = n_states, n_mix
        self.var_floor, self.min_transition, self.seed = var_floor, min_transition, seed
        self.pi = left_to_right_start(n_states)
        self.A = left_to_right_transitions(n_states, self_loop)
        self.gmms: list[DiagonalGMM | None] = [None] * n_states

    # ----------------------------------------------------------- scoring --
    @property
    def final_state(self) -> int:
        return self.n_states - 1

    def log_obs(self, X) -> np.ndarray:
        """``(T, N)`` matrix ``log b_j(x_t)``."""
        if any(g is None for g in self.gmms):
            raise RuntimeError("model is not trained: call fit() first")
        X = _as2d(X)
        return np.stack([g.log_prob(X) for g in self.gmms], axis=1)

    log_likelihoods = log_obs                   # FrameScorer interface

    def score(self, X) -> float:
        """log P(X | lambda), summed over all alignments; the word must end in its last state."""
        return forward(safe_log(self.pi), safe_log(self.A), self.log_obs(X), self.final_state).log_likelihood

    def decode(self, X) -> ViterbiResult:
        return viterbi(safe_log(self.pi), safe_log(self.A), self.log_obs(X), self.final_state)

    def viterbi_score(self, X) -> float:
        return self.decode(X).log_prob

    def align(self, X) -> np.ndarray:
        """Forced alignment of this word's states to the frames."""
        return self.decode(X).path

    # ---------------------------------------------------------- training --
    def fit(self, sequences: Sequence[np.ndarray], method: str = "viterbi", n_iter: int = 20,
            update_transitions: bool = True) -> list[dict]:
        seqs = [_as2d(x) for x in sequences]
        if method == "viterbi":
            return self._fit_viterbi(seqs, n_iter, update_transitions)
        if method in ("baum_welch", "em"):
            return self._fit_baum_welch(seqs, n_iter, update_transitions)
        raise ValueError("method must be 'viterbi' or 'baum_welch'")

    def _fit_gmms(self, seqs, alignments, warm: bool) -> None:
        for j in range(self.n_states):
            frames = np.concatenate([x[a == j] for x, a in zip(seqs, alignments)], axis=0)
            if len(frames) == 0:
                continue
            if warm and self.gmms[j] is not None:
                self.gmms[j].fit(frames, n_iter=5)
            else:
                g = DiagonalGMM.from_data(frames, self.n_mix, rng=self.seed + j, var_floor=self.var_floor)
                g.fit(frames, n_iter=20)
                self.gmms[j] = g

    def _update_transitions(self, alignments) -> None:
        N = self.n_states
        for j in range(N - 1):
            stay = sum(int(np.sum((a[:-1] == j) & (a[1:] == j))) for a in alignments)
            move = sum(int(np.sum((a[:-1] == j) & (a[1:] == j + 1))) for a in alignments)
            if stay + move > 0:
                p = float(np.clip(stay / (stay + move), self.min_transition, 1 - self.min_transition))
                self.A[j, j], self.A[j, j + 1] = p, 1.0 - p

    def _fit_viterbi(self, seqs, n_iter, update_transitions):
        alignments = [uniform_alignment(len(x), self.n_states) for x in seqs]      # flat start
        self._fit_gmms(seqs, alignments, warm=False)
        if update_transitions:
            self._update_transitions(alignments)
        history = []
        for it in range(1, n_iter + 1):
            results = [self.decode(x) for x in seqs]
            new = [r.path for r in results]
            changed = int(sum(np.sum(a != b) for a, b in zip(alignments, new)))
            history.append({"iteration": it, "log_prob": float(sum(r.log_prob for r in results)),
                            "n_changed": changed})
            if changed == 0:
                break
            alignments = new
            self._fit_gmms(seqs, alignments, warm=True)
            if update_transitions:
                self._update_transitions(alignments)
        self.alignments_ = alignments
        return history

    def _fit_baum_welch(self, seqs, n_iter, update_transitions, tol: float = 1e-6):
        flat = [uniform_alignment(len(x), self.n_states) for x in seqs]
        self._fit_gmms(seqs, flat, warm=False)                                      # initialise
        if update_transitions:
            self._update_transitions(flat)
        Xall = np.concatenate(seqs, axis=0)
        history = []
        for it in range(1, n_iter + 1):
            gammas, xi_total, ll_total = [], np.zeros((self.n_states, self.n_states)), 0.0
            for x in seqs:
                post = forward_backward(safe_log(self.pi), safe_log(self.A), self.log_obs(x), self.final_state)
                gammas.append(post.gamma)
                xi_total += post.xi_sum
                ll_total += post.log_likelihood
            history.append({"iteration": it, "log_likelihood": float(ll_total)})
            G = np.concatenate(gammas, axis=0)
            for j, g in enumerate(self.gmms):
                g.m_step(Xall, g.responsibilities(Xall), sample_weight=G[:, j])
            if update_transitions:
                rows = xi_total.sum(axis=1, keepdims=True)
                ok = (rows > 0).ravel()
                self.A[ok] = xi_total[ok] / rows[ok]
            if it > 1 and abs(history[-1]["log_likelihood"] - history[-2]["log_likelihood"]) < tol:
                break
        return history
