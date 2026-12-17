"""Decoding: the single best state sequence (Viterbi).

Viterbi is the forward algorithm with ``max`` instead of ``sum`` plus back-pointers. In log space ``max``
stays ``max``, so no logsumexp is needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forward_backward import final_mask


@dataclass
class ViterbiResult:
    log_delta: np.ndarray        # (T, N)
    psi: np.ndarray              # (T, N)  psi[t, j] = best predecessor of j at time t
    path: np.ndarray             # (T,)    best state sequence q*
    log_prob: float              # log P*

    @property
    def prob(self) -> float:
        return float(np.exp(self.log_prob))

    @property
    def delta(self) -> np.ndarray:
        return np.exp(self.log_delta)


def backtrace(psi, last_state: int) -> np.ndarray:
    """q*_t = psi_{t+1}(q*_{t+1}) for t = T-1, ..., 1 (psi is indexed by the *later* frame)."""
    T = psi.shape[0]
    path = np.empty(T, dtype=int)
    path[-1] = last_state
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path


def viterbi(log_pi, log_A, log_obs, final_states=None) -> ViterbiResult:
    """delta_t(j) = max_i [delta_{t-1}(i) a_ij] b_j(x_t);  psi_t(j) = argmax_i ...

    Used for decoding (which words) and for forced alignment (which frames belong to which phone).
    """
    log_obs = np.asarray(log_obs, dtype=float)
    T, N = log_obs.shape
    delta = np.full((T, N), -np.inf)
    psi = np.zeros((T, N), dtype=int)
    delta[0] = log_pi + log_obs[0]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(N)] + log_obs[t]
    last = np.where(final_mask(N, final_states), delta[-1], -np.inf)
    q_last = int(np.argmax(last))
    if not np.isfinite(last[q_last]):
        raise ValueError("no valid path: the model cannot explain this sequence")
    return ViterbiResult(delta, psi, backtrace(psi, q_last), float(last[q_last]))


def path_log_prob(path, log_pi, log_A, log_obs) -> float:
    """``log P(X, Q | lambda) = log pi_q1 b_q1(x1) + sum_t [log a_{q_{t-1} q_t} + log b_{q_t}(x_t)]``."""
    path = np.asarray(path, dtype=int)
    log_obs = np.asarray(log_obs)
    lp = log_pi[path[0]] + log_obs[0, path[0]]
    for t in range(1, len(path)):
        lp += log_A[path[t - 1], path[t]] + log_obs[t, path[t]]
    return float(lp)
