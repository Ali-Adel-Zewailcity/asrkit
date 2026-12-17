"""Slow, obviously-correct reference implementations used to validate the fast algorithms
(exhaustive enumeration of alignments, probability-domain trellises)."""
from __future__ import annotations

import itertools
from math import comb

import numpy as np

from ..utils.logmath import logsumexp, safe_log
from .forward_backward import final_mask
from .viterbi import path_log_prob


def count_alignments(n_frames: int, n_states: int) -> int:
    """Left-to-right alignments: choose ``N-1`` switch points among ``T-1`` gaps.

    Grows astronomically: T=300, N=120 -> ~9e85.
    """
    return comb(n_frames - 1, n_states - 1)


def enumerate_alignments(n_frames: int, n_states: int):
    """Yield every left-to-right alignment (start in state 0, end in the last state)."""
    for switches in itertools.combinations(range(1, n_frames), n_states - 1):
        path, state, it = [], 0, set(switches)
        for t in range(n_frames):
            if t in it:
                state += 1
            path.append(state)
        yield np.array(path)


def enumerate_all_paths(n_frames: int, n_states: int):
    """Yield all ``N^T`` state sequences (for tiny problems)."""
    for p in itertools.product(range(n_states), repeat=n_frames):
        yield np.array(p)


def brute_force(log_pi, log_A, log_obs, final_states=None, paths: str = "all"):
    """List alignments one by one -> ``(total_log_prob, best_path, best_log_prob, n_nonzero)``.

    ``paths="all"`` enumerates every state sequence, ``"left_to_right"`` only the monotone ones.
    """
    log_obs = np.asarray(log_obs)
    T, N = log_obs.shape
    fm = final_mask(N, final_states)
    gen = enumerate_all_paths(T, N) if paths == "all" else enumerate_alignments(T, N)
    lps, best, best_lp = [], None, -np.inf
    for p in gen:
        if not fm[p[-1]]:
            continue
        lp = path_log_prob(p, log_pi, log_A, log_obs)
        if np.isfinite(lp):
            lps.append(lp)
            if lp > best_lp:
                best, best_lp = p, lp
    total = logsumexp(np.array(lps)) if lps else -np.inf
    return total, best, best_lp, len(lps)


def forward_linear(pi, A, obs_prob, final_states=None) -> np.ndarray:
    """Probability-domain forward trellis (fine for small problems, underflows on real data).

    ``obs_prob[t, j] = b_j(x_t)``. Returns ``alpha`` of shape (T, N).
    """
    obs_prob = np.asarray(obs_prob)
    T, N = obs_prob.shape
    alpha = np.zeros((T, N))
    alpha[0] = np.asarray(pi) * obs_prob[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * obs_prob[t]
    return alpha


def viterbi_linear(pi, A, obs_prob):
    """Probability-domain Viterbi trellis -> ``(delta, psi)``."""
    obs_prob = np.asarray(obs_prob)
    T, N = obs_prob.shape
    delta, psi = np.zeros((T, N)), np.zeros((T, N), dtype=int)
    delta[0] = np.asarray(pi) * obs_prob[0]
    for t in range(1, T):
        s = delta[t - 1][:, None] * A
        psi[t] = s.argmax(0)
        delta[t] = s.max(0) * obs_prob[t]
    return delta, psi
