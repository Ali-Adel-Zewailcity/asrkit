"""A hidden Markov model defined by ``lambda = (pi, A, B)``.

The algorithms in this package never look at ``B`` directly. They take a ``log_obs`` matrix of shape
``(T, N)`` where ``log_obs[t, j] = log b_j(x_t)``. That single interface lets the *same*
forward/Viterbi code run on

* discrete symbols (``B`` is a table),
* Gaussian mixtures (:mod:`asrkit.gmm`, :class:`asrkit.acoustic.GMMHMM`),
* neural-network scores (hybrid DNN-HMM).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..utils.logmath import safe_log


@dataclass
class HMM:
    pi: np.ndarray                          # (N,)  start probabilities
    A: np.ndarray                           # (N,N) a_ij = P(q_t=j | q_{t-1}=i)
    B: np.ndarray | None = None             # (N,V) b_j(v) = P(x_t=v | q_t=j)  (discrete)
    states: list[str] | None = None
    symbols: list[str] | None = None

    def __post_init__(self):
        self.pi = np.asarray(self.pi, dtype=float)
        self.A = np.asarray(self.A, dtype=float)
        if self.B is not None:
            self.B = np.asarray(self.B, dtype=float)
        self.validate()

    # ------------------------------------------------------------ checks --
    def validate(self, atol: float = 1e-8) -> None:
        N = len(self.pi)
        if self.A.shape != (N, N):
            raise ValueError(f"A must be {N}x{N}, got {self.A.shape}")
        if not np.isclose(self.pi.sum(), 1.0, atol=atol):
            raise ValueError("pi must sum to 1")
        if not np.allclose(self.A.sum(axis=1), 1.0, atol=atol):
            raise ValueError("each row of A must sum to 1")
        if self.B is not None:
            if self.B.shape[0] != N:
                raise ValueError("B must have one row per state")
            if not np.allclose(self.B.sum(axis=1), 1.0, atol=atol):
                raise ValueError("each row of B must sum to 1")

    # -------------------------------------------------------- properties --
    @property
    def n_states(self) -> int:
        return len(self.pi)

    @property
    def n_symbols(self) -> int:
        return 0 if self.B is None else self.B.shape[1]

    @property
    def log_pi(self) -> np.ndarray:
        return safe_log(self.pi)

    @property
    def log_A(self) -> np.ndarray:
        return safe_log(self.A)

    @property
    def log_B(self) -> np.ndarray:
        if self.B is None:
            raise ValueError("this HMM has no discrete emission table")
        return safe_log(self.B)

    def state_index(self, name) -> int:
        return self.states.index(name) if isinstance(name, str) else int(name)

    # ---------------------------------------------------- observations ----
    def encode(self, obs: Sequence) -> np.ndarray:
        """Map symbols (``'h'``, ``'v'``, ...) to integer column indices of ``B``."""
        if self.symbols is None:
            return np.asarray(obs, dtype=int)
        lookup = {s: i for i, s in enumerate(self.symbols)}
        return np.array([lookup[o] for o in obs], dtype=int)

    def log_obs(self, obs: Sequence) -> np.ndarray:
        """``(T, N)`` matrix of ``log b_j(x_t)`` for a discrete sequence."""
        return self.log_B[:, self.encode(obs)].T

    def sample(self, n_frames: int, rng=None):
        """Generate ``(states, observations)`` - play the cups-and-slips game."""
        rng = np.random.default_rng(rng)
        q = int(rng.choice(self.n_states, p=self.pi))
        qs, xs = [], []
        for _ in range(n_frames):
            qs.append(q)
            xs.append(int(rng.choice(self.n_symbols, p=self.B[q])))
            q = int(rng.choice(self.n_states, p=self.A[q]))
        syms = [self.symbols[i] for i in xs] if self.symbols else xs
        return np.array(qs), syms

    def joint_log_prob(self, path: Sequence[int], obs: Sequence) -> float:
        """``log P(X, Q | lambda)`` for one state sequence ``Q``."""
        from .viterbi import path_log_prob
        return path_log_prob(path, self.log_pi, self.log_A, self.log_obs(obs))
