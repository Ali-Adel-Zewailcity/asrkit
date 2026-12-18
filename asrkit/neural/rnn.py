"""LSTM and bidirectional LSTM (forward pass only)."""
from __future__ import annotations

import numpy as np

from .ops import sigmoid

__all__ = ["init_lstm_params", "lstm_forward", "bilstm_forward"]


def init_lstm_params(rng, input_dim: int, hidden: int) -> dict:
    """Random LSTM weights: ``w (D, 4H)``, ``u (H, 4H)``, ``b (4H,)``; gate order input, forget, cell, output."""
    rng = np.random.default_rng(rng)
    s = 1.0 / np.sqrt(hidden)
    b = np.zeros(4 * hidden)
    b[hidden:2 * hidden] = 1.0                                   # forget-gate bias
    return {"w": rng.uniform(-s, s, (input_dim, 4 * hidden)), "u": rng.uniform(-s, s, (hidden, 4 * hidden)), "b": b}


def lstm_step(x_t, h, c, p):
    """One LSTM step -> ``(h, c)``."""
    H = h.shape[-1]
    z = x_t @ p["w"] + h @ p["u"] + p["b"]
    i, f, g, o = (z[..., k * H:(k + 1) * H] for k in range(4))
    c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
    return sigmoid(o) * np.tanh(c), c


def lstm_forward(x, params: dict, h0=None, c0=None, reverse: bool = False):
    """Run an LSTM over ``x`` ``(T, D)`` -> ``(outputs (T, H), (h, c))``.

    Each step waits for the previous one, so frames cannot be computed in parallel.  ``reverse=True``
    runs from the last frame to the first (outputs stay in time order).
    """
    x = np.asarray(x, dtype=float)
    H = params["u"].shape[0]
    h = np.zeros(H) if h0 is None else np.asarray(h0, dtype=float)
    c = np.zeros(H) if c0 is None else np.asarray(c0, dtype=float)
    out = np.zeros((len(x), H))
    order = range(len(x) - 1, -1, -1) if reverse else range(len(x))
    for t in order:
        h, c = lstm_step(x[t], h, c, params)
        out[t] = h
    return out, (h, c)


def bilstm_forward(x, fwd_params: dict, bwd_params: dict) -> np.ndarray:
    """Forward and backward LSTM outputs concatenated: ``(T, 2H)``.

    The backward half needs the end of the clip, so it cannot run on live audio.
    """
    f, _ = lstm_forward(x, fwd_params)
    b, _ = lstm_forward(x, bwd_params, reverse=True)
    return np.concatenate([f, b], axis=1)
