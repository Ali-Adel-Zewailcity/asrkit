"""Self-attention: scaled dot-product, multi-head, and relative-position attention."""
from __future__ import annotations

import numpy as np

from .ops import softmax

__all__ = ["scaled_dot_product_attention", "multi_head_attention", "sinusoidal_positions",
           "relative_positional_encoding", "rel_shift", "rel_multi_head_attention", "init_attention_params"]


def scaled_dot_product_attention(q, k, v, mask=None):
    """``softmax(q k^T / sqrt(d)) v`` -> ``(output, weights)``.

    ``q`` ``(..., Tq, d)``, ``k`` ``(..., Tk, d)``, ``v`` ``(..., Tk, dv)``; ``mask`` broadcastable to
    ``(..., Tq, Tk)`` with ``True`` where attention is allowed.  A query that may attend to nothing
    gets all-zero weights.  Cost: ``O(Tq Tk d)``: quadratic in the length.
    """
    q, k, v = (np.asarray(a, dtype=float) for a in (q, k, v))
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    return _attend(scores, v, mask)


def _attend(scores, v, mask):
    if mask is not None:
        mask = np.broadcast_to(np.asarray(mask, dtype=bool), scores.shape)
        scores = np.where(mask, scores, -np.inf)
    w = softmax(np.where(np.isfinite(scores), scores, -1e30), axis=-1)
    if mask is not None:
        w = np.where(mask, w, 0.0)
        s = w.sum(axis=-1, keepdims=True)
        w = np.divide(w, s, out=np.zeros_like(w), where=s > 0)
    return w @ v, w


def init_attention_params(rng, d_model: int, n_heads: int, relative: bool = False) -> dict:
    """Random projection weights (``wq, wk, wv, wo``; plus ``wpos, u, v`` when ``relative``)."""
    rng = np.random.default_rng(rng)
    if d_model % n_heads:
        raise ValueError("d_model must be divisible by n_heads")
    s = 1.0 / np.sqrt(d_model)
    p = {n: rng.normal(0, s, (d_model, d_model)) for n in ("wq", "wk", "wv", "wo")}
    if relative:
        dh = d_model // n_heads
        p["wpos"] = rng.normal(0, s, (d_model, d_model))
        p["u"] = rng.normal(0, 0.1, (n_heads, dh))
        p["v"] = rng.normal(0, 0.1, (n_heads, dh))
    return p


def _heads(x, n_heads):
    T, D = x.shape
    return x.reshape(T, n_heads, D // n_heads).transpose(1, 0, 2)        # (h, T, dh)


def _merge(x):
    h, T, dh = x.shape
    return x.transpose(1, 0, 2).reshape(T, h * dh)


def multi_head_attention(x, params: dict, n_heads: int, mask=None, context=None):
    """Multi-head attention over ``x`` ``(T, D)``; with ``context`` ``(Tc, D)`` it is cross-attention.

    Returns ``(output (T, D), weights (n_heads, T, Tc))``.  Self-attention is a sum over frames, so it
    does not know the order unless positions are added to ``x`` or used in the scores.
    """
    x = np.asarray(x, dtype=float)
    ctx = x if context is None else np.asarray(context, dtype=float)
    q, k, v = (_heads(a @ params[n], n_heads) for a, n in ((x, "wq"), (ctx, "wk"), (ctx, "wv")))
    out, w = scaled_dot_product_attention(q, k, v, mask)
    return _merge(out) @ params["wo"], w


def sinusoidal_positions(T: int, d_model: int, offset: int = 0) -> np.ndarray:
    """Absolute sinusoidal position vectors ``(T, d_model)`` (``d_model`` even)."""
    if d_model % 2:
        raise ValueError("d_model must be even")
    pos = np.arange(offset, offset + T)[:, None]
    div = np.exp(-np.log(10000.0) * np.arange(0, d_model, 2) / d_model)
    pe = np.zeros((T, d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def relative_positional_encoding(T: int, d_model: int) -> np.ndarray:
    """Sinusoids for relative distances ``T - 1, T - 2, ..., 0, ..., -(T - 1)``: shape ``(2T - 1, d_model)``."""
    if d_model % 2:
        raise ValueError("d_model must be even")
    rel = np.arange(T - 1, -T, -1)[:, None].astype(float)
    div = np.exp(-np.log(10000.0) * np.arange(0, d_model, 2) / d_model)
    pe = np.zeros((2 * T - 1, d_model))
    pe[:, 0::2] = np.sin(rel * div)
    pe[:, 1::2] = np.cos(rel * div)
    return pe


def rel_shift(x):
    """Pick, for query ``i`` and key ``j``, the column of ``x`` ``(..., T, 2T - 1)`` that holds distance ``i - j``.

    Result ``(..., T, T)``: ``out[i, j] = x[i, T - 1 - i + j]``.
    """
    x = np.asarray(x)
    T = x.shape[-2]
    idx = (T - 1) - np.arange(T)[:, None] + np.arange(T)[None, :]
    return np.take_along_axis(x, np.broadcast_to(idx, x.shape[:-2] + (T, T)), axis=-1)


def rel_multi_head_attention(x, params: dict, n_heads: int, mask=None):
    """Self-attention whose scores depend on the *distance* between two frames, not on their numbers.

    ``score(i, j) = ((q_i + u) . k_j + (q_i + v) . r_{i-j}) / sqrt(d_head)`` with learned global biases
    ``u``, ``v`` and a projection ``wpos`` of the relative sinusoids.  A model trained on short clips
    can then be run on longer ones.  Returns ``(output, weights)``.
    """
    x = np.asarray(x, dtype=float)
    T, D = x.shape
    q, k, v = (_heads(x @ params[n], n_heads) for n in ("wq", "wk", "wv"))
    r = _heads(relative_positional_encoding(T, D) @ params["wpos"], n_heads)      # (h, 2T-1, dh)
    ac = np.einsum("htd,hsd->hts", q + params["u"][:, None, :], k)
    bd = rel_shift(np.einsum("htd,hrd->htr", q + params["v"][:, None, :], r))
    scores = (ac + bd) / np.sqrt(D // n_heads)
    out, w = _attend(scores, v, mask)
    return _merge(out) @ params["wo"], w
