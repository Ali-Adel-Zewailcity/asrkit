"""Left-to-right HMM topology and alignment utilities."""
from __future__ import annotations

import numpy as np


def left_to_right_transitions(n_states: int, self_loop: float = 0.5) -> np.ndarray:
    """Each state either stays (``self_loop``) or moves on; the last state stays forever."""
    A = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        A[i, i] = self_loop
        A[i, i + 1] = 1.0 - self_loop
    A[-1, -1] = 1.0
    return A


def left_to_right_start(n_states: int) -> np.ndarray:
    """A word cannot start in the middle: pi = (1, 0, ..., 0)."""
    pi = np.zeros(n_states)
    pi[0] = 1.0
    return pi


def uniform_alignment(n_frames: int, n_states: int) -> np.ndarray:
    """Flat start: split frames evenly among states (6 frames, 2 states -> 000111)."""
    if n_frames < n_states:
        raise ValueError("need at least one frame per state")
    return (np.arange(n_frames) * n_states) // n_frames


def alignment_to_segments(path) -> list[tuple[int, int, int]]:
    """Run-length encode a state path -> ``[(state, start, end_exclusive), ...]``."""
    path = np.asarray(path)
    segs, start = [], 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            segs.append((int(path[start]), start, t))
            start = t
    return segs
