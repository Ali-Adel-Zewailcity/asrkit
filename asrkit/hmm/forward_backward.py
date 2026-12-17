"""Evaluation of ``P(X | lambda)`` with the forward algorithm, plus the backward pass and the
state/transition posteriors needed by Baum-Welch.

Everything is in the log domain. ``final_states`` restricts the end state (e.g. ``N - 1`` for a word
model that must finish in its last state); ``None`` sums over every end state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.logmath import logsumexp


def final_mask(n_states: int, final_states=None) -> np.ndarray:
    mask = np.zeros(n_states, dtype=bool)
    if final_states is None:
        mask[:] = True
    else:
        mask[np.atleast_1d(final_states)] = True
    return mask


@dataclass
class ForwardResult:
    log_alpha: np.ndarray        # (T, N)
    log_likelihood: float        # log P(X | lambda)

    @property
    def alpha(self) -> np.ndarray:
        return np.exp(self.log_alpha)

    @property
    def likelihood(self) -> float:
        return float(np.exp(self.log_likelihood))


def forward(log_pi, log_A, log_obs, final_states=None) -> ForwardResult:
    """alpha_1(j) = pi_j b_j(x_1);  alpha_t(j) = [sum_i alpha_{t-1}(i) a_ij] b_j(x_t).

    Many alignments share the same beginning, so each partial sum is computed once
    and reused: O(N^2 T) instead of listing every alignment.
    """
    log_obs = np.asarray(log_obs, dtype=float)
    T, N = log_obs.shape
    log_alpha = np.full((T, N), -np.inf)
    log_alpha[0] = log_pi + log_obs[0]
    for t in range(1, T):
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_obs[t]
    ll = logsumexp(log_alpha[-1][final_mask(N, final_states)])
    return ForwardResult(log_alpha, ll)


def backward(log_A, log_obs, final_states=None) -> np.ndarray:
    """beta_t(i) = sum_j a_ij b_j(x_{t+1}) beta_{t+1}(j), beta_T = 1 on the final states."""
    log_obs = np.asarray(log_obs, dtype=float)
    T, N = log_obs.shape
    log_beta = np.full((T, N), -np.inf)
    log_beta[-1, final_mask(N, final_states)] = 0.0
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_A + (log_obs[t + 1] + log_beta[t + 1])[None, :], axis=1)
    return log_beta


@dataclass
class Posteriors:
    gamma: np.ndarray            # (T, N)  P(q_t = j | X)
    xi_sum: np.ndarray           # (N, N)  expected number of i -> j transitions
    log_likelihood: float


def forward_backward(log_pi, log_A, log_obs, final_states=None) -> Posteriors:
    """Soft state shares ``gamma`` and expected transition counts ``xi`` (the E-step of Baum-Welch)."""
    log_obs = np.asarray(log_obs, dtype=float)
    fwd = forward(log_pi, log_A, log_obs, final_states)
    ll = fwd.log_likelihood
    if not np.isfinite(ll):
        raise ValueError("sequence has zero probability under this model")
    log_beta = backward(log_A, log_obs, final_states)
    gamma = np.exp(fwd.log_alpha + log_beta - ll)
    T, N = log_obs.shape
    xi_sum = np.zeros((N, N))
    for t in range(T - 1):
        xi_sum += np.exp(fwd.log_alpha[t][:, None] + log_A
                         + (log_obs[t + 1] + log_beta[t + 1])[None, :] - ll)
    return Posteriors(gamma, xi_sum, ll)
