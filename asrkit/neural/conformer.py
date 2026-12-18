"""A Conformer encoder block and stack (forward pass, NumPy).

A block runs a convolution module (local detail) and an attention module (global view) in every layer,
between two half-step feed-forward layers (the "macaron" shape); residual connections wrap every
module.  The configuration switches make the block ablatable: no convolution module, one full feed-forward
layer instead of two halves, ReLU instead of Swish, absolute instead of relative positions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .attention import (init_attention_params, multi_head_attention, rel_multi_head_attention,
                        sinusoidal_positions)
from .conv import depthwise_conv1d
from .masks import causal_mask, chunk_mask
from .ops import batch_norm_infer, glu, layer_norm, linear, relu, swish
from .subsampling import conv_subsample, init_conv_subsampling

__all__ = ["ConformerConfig", "init_conformer_block", "conformer_block", "init_conformer_encoder",
           "conformer_encoder", "count_parameters"]


@dataclass(frozen=True)
class ConformerConfig:
    """Block shape and ablation switches.

    ``causal`` masks attention to the past and makes the depthwise convolution look left only;
    ``chunk_size`` (with ``left_chunks``) instead uses chunked attention (the convolution stays causal).
    """

    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 256
    kernel_size: int = 15
    macaron: bool = True
    use_conv: bool = True
    activation: str = "swish"
    relative_positions: bool = True
    causal: bool = False
    chunk_size: int | None = None
    left_chunks: int | None = None

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.activation not in ("swish", "relu"):
            raise ValueError("activation must be 'swish' or 'relu'")
        if self.kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")

    def with_(self, **kw) -> "ConformerConfig":
        """Copy with some fields changed (e.g. ``cfg.with_(use_conv=False)`` for an ablation)."""
        return replace(self, **kw)


def _act(cfg):
    return swish if cfg.activation == "swish" else relu


def _init_ff(rng, d, d_ff):
    return {"ln_g": np.ones(d), "ln_b": np.zeros(d),
            "w1": rng.normal(0, 1 / np.sqrt(d), (d, d_ff)), "b1": np.zeros(d_ff),
            "w2": rng.normal(0, 1 / np.sqrt(d_ff), (d_ff, d)), "b2": np.zeros(d)}


def _ff(x, p, act):
    return linear(act(linear(layer_norm(x, p["ln_g"], p["ln_b"]), p["w1"], p["b1"])), p["w2"], p["b2"])


def init_conformer_block(rng, cfg: ConformerConfig) -> dict:
    """Random parameters for one block (only the parts the config uses)."""
    rng = np.random.default_rng(rng)
    d = cfg.d_model
    p: dict = {"ff1": _init_ff(rng, d, cfg.d_ff),
               "mhsa": {**init_attention_params(rng, d, cfg.n_heads, cfg.relative_positions),
                        "ln_g": np.ones(d), "ln_b": np.zeros(d)},
               "ln_out_g": np.ones(d), "ln_out_b": np.zeros(d)}
    if cfg.macaron:
        p["ff2"] = _init_ff(rng, d, cfg.d_ff)
    if cfg.use_conv:
        p["conv"] = {"ln_g": np.ones(d), "ln_b": np.zeros(d),
                     "pw1": rng.normal(0, 1 / np.sqrt(d), (d, 2 * d)),
                     "dw": rng.normal(0, 1 / np.sqrt(cfg.kernel_size), (cfg.kernel_size, d)),
                     "bn_mean": np.zeros(d), "bn_var": np.ones(d), "bn_g": np.ones(d), "bn_b": np.zeros(d),
                     "pw2": rng.normal(0, 1 / np.sqrt(d), (d, d))}
    return p


def _attention_mask(T, cfg):
    if cfg.chunk_size is not None:
        return chunk_mask(T, cfg.chunk_size, cfg.left_chunks)
    return causal_mask(T) if cfg.causal else None


def conformer_block(x, params: dict, cfg: ConformerConfig):
    """One block on ``x`` ``(T, d_model)`` -> ``(T, d_model)``.

    ``x + 1/2 FF`` -> ``+ MHSA`` -> ``+ Conv`` -> ``+ 1/2 FF`` -> LayerNorm (with a single full ``FF``
    in place of the two halves when ``macaron`` is off).  The convolution module is: LayerNorm,
    pointwise convolution doubling the channels, GLU gate, depthwise convolution, batch norm, activation,
    pointwise convolution.
    """
    x = np.asarray(x, dtype=float)
    act = _act(cfg)
    ff_scale = 0.5 if cfg.macaron else 1.0
    x = x + ff_scale * _ff(x, params["ff1"], act)
    m = params["mhsa"]
    h = layer_norm(x, m["ln_g"], m["ln_b"])
    mask = _attention_mask(len(x), cfg)
    if cfg.relative_positions:
        a, _ = rel_multi_head_attention(h, m, cfg.n_heads, mask)
    else:
        a, _ = multi_head_attention(h, m, cfg.n_heads, mask)
    x = x + a
    if cfg.use_conv:
        c = params["conv"]
        h = glu(layer_norm(x, c["ln_g"], c["ln_b"]) @ c["pw1"], axis=-1)
        pad = "causal" if (cfg.causal or cfg.chunk_size is not None) else "same"
        h = depthwise_conv1d(h, c["dw"], padding=pad)
        h = act(batch_norm_infer(h, c["bn_mean"], c["bn_var"], c["bn_g"], c["bn_b"]))
        x = x + h @ c["pw2"]
    if cfg.macaron:
        x = x + 0.5 * _ff(x, params["ff2"], act)
    return layer_norm(x, params["ln_out_g"], params["ln_out_b"])


def init_conformer_encoder(rng, cfg: ConformerConfig, n_blocks: int, in_dim: int, n_subsampling_layers: int = 2) -> dict:
    """Parameters of a full encoder: strided-convolution subsampling, input projection, ``n_blocks`` blocks."""
    rng = np.random.default_rng(rng)
    ch = cfg.d_model
    return {"subsample": init_conv_subsampling(rng, in_dim, ch, n_subsampling_layers),
            "proj": rng.normal(0, 1 / np.sqrt(ch), (ch, cfg.d_model)),
            "blocks": [init_conformer_block(rng, cfg) for _ in range(n_blocks)]}


def conformer_encoder(x, params: dict, cfg: ConformerConfig, stride: int = 2) -> np.ndarray:
    """Log-mel frames ``(T, D)`` -> encoder columns ``(ceil(T / stride ** L), d_model)``.

    With ``relative_positions=False`` sinusoidal absolute positions are added after the projection.
    """
    y = conv_subsample(x, params["subsample"], stride) @ params["proj"]
    if not cfg.relative_positions:
        y = y + sinusoidal_positions(len(y), cfg.d_model)
    for blk in params["blocks"]:
        y = conformer_block(y, blk, cfg)
    return y


def count_parameters(params) -> int:
    """Total number of array elements in a (nested) parameter structure."""
    if isinstance(params, np.ndarray):
        return int(params.size)
    if isinstance(params, dict):
        return sum(count_parameters(v) for v in params.values())
    if isinstance(params, (list, tuple)):
        return sum(count_parameters(v) for v in params)
    return 0
