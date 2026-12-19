"""Convolutional encoder and decoder of a neural audio codec (forward pass only).

The encoder turns a waveform ``(n,)`` into ``ceil(n / prod(strides))`` latent vectors of size ``dim``: an
input convolution, then one block per stride (a residual unit and a strided convolution that doubles the
channels), a recurrent layer, and an output convolution.  The decoder is its mirror image: transposed
convolutions upsample by the same strides and return a waveform of ``T * prod(strides)`` samples.  All
convolutions are zero-padded so that lengths come out exactly; ``causal=True`` pads on the left only, so a
latent frame never depends on samples after its own block (streaming).

This follows the design of published neural codecs (e.g. SoundStream, EnCodec).  Weights are plain arrays
(random from ``init_*``, or filled from any framework); there is no training here.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Sequence

import numpy as np

from .conv import conv1d, conv_transpose1d
from .ops import elu
from .rnn import init_lstm_params, lstm_forward

__all__ = ["CodecNetConfig", "codec_downsampling", "init_codec_encoder", "codec_encoder", "init_codec_decoder",
           "codec_decoder"]


@dataclass(frozen=True)
class CodecNetConfig:
    """Shape of the codec networks.

    ``channels`` is the width after the input convolution (doubled by every strided block); ``dim`` the size
    of one latent vector; ``strides`` the downsampling factor of each encoder block (the decoder uses them
    in reverse order); ``n_lstm_layers`` the depth of the recurrent layer; ``kernel`` the kernel of the first
    and last convolution; ``causal`` selects left-only padding.
    """

    channels: int = 32
    dim: int = 128
    strides: tuple = (2, 4, 5, 8)
    n_lstm_layers: int = 2
    kernel: int = 7
    causal: bool = False

    def __post_init__(self):
        if self.channels < 2 or self.dim < 1 or self.n_lstm_layers < 0 or self.kernel < 1:
            raise ValueError("need channels >= 2, dim >= 1, n_lstm_layers >= 0 and kernel >= 1")
        if not self.strides or min(self.strides) < 1:
            raise ValueError("strides must be a non-empty sequence of integers >= 1")


def codec_downsampling(strides: Sequence[int]) -> int:
    """Total downsampling factor ``prod(strides)``: samples per latent frame."""
    out = 1
    for s in strides:
        out *= int(s)
    return out


def _conv_same_ceil(x, w, b, stride: int, causal: bool):
    """Convolution whose output has ``ceil(T / stride)`` frames for any ``T`` (zero padding)."""
    K = w.shape[0]
    total = K - stride
    n_frames = (len(x) - K + total) / stride + 1
    ideal = (ceil(n_frames) - 1) * stride + (K - total)
    extra = ideal - len(x)
    right_total = 0 if causal else total // 2
    left = total - right_total
    return conv1d(x, w, b, stride=stride, padding=(left, right_total + max(extra, 0)))


def _init_conv(rng, k: int, c_in: int, c_out: int) -> dict:
    return {"w": rng.normal(scale=1.0 / np.sqrt(k * c_in), size=(k, c_in, c_out)), "b": np.zeros(c_out)}


def _init_residual(rng, channels: int) -> dict:
    hidden = max(1, channels // 2)
    return {"c1": _init_conv(rng, 3, channels, hidden), "c2": _init_conv(rng, 1, hidden, channels)}


def _residual(x, p, causal: bool):
    y = _conv_same_ceil(elu(x), p["c1"]["w"], p["c1"]["b"], 1, causal)
    y = _conv_same_ceil(elu(y), p["c2"]["w"], p["c2"]["b"], 1, causal)
    return x + y


def _init_lstm_stack(rng, width: int, n_layers: int) -> list:
    return [init_lstm_params(rng, width, width) for _ in range(n_layers)]


def _lstm_stack(x, layers: list):
    if not layers:
        return x
    y = x
    for p in layers:
        y, _ = lstm_forward(y, p)
    return y + x                                           # skip connection around the stack


def init_codec_encoder(rng, cfg: CodecNetConfig = CodecNetConfig(), in_channels: int = 1) -> dict:
    """Random encoder weights for ``cfg`` (``rng`` is a seed or a ``numpy.random.Generator``)."""
    rng = np.random.default_rng(rng)
    c = cfg.channels
    params = {"first": _init_conv(rng, cfg.kernel, in_channels, c), "blocks": []}
    for s in cfg.strides:
        params["blocks"].append({"res": _init_residual(rng, c), "down": _init_conv(rng, 2 * s, c, 2 * c)})
        c *= 2
    params["lstm"] = _init_lstm_stack(rng, c, cfg.n_lstm_layers)
    params["last"] = _init_conv(rng, cfg.kernel, c, cfg.dim)
    return params


def codec_encoder(x, params: dict, cfg: CodecNetConfig = CodecNetConfig()) -> np.ndarray:
    """Waveform ``(n,)`` (or ``(n, C)``) -> latent frames ``(ceil(n / prod(strides)), dim)``."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("x must be a non-empty waveform of shape (n,) or (n, channels)")
    h = _conv_same_ceil(x, params["first"]["w"], params["first"]["b"], 1, cfg.causal)
    for s, blk in zip(cfg.strides, params["blocks"]):
        h = _residual(h, blk["res"], cfg.causal)
        h = _conv_same_ceil(elu(h), blk["down"]["w"], blk["down"]["b"], s, cfg.causal)
    h = _lstm_stack(h, params["lstm"])
    return _conv_same_ceil(elu(h), params["last"]["w"], params["last"]["b"], 1, cfg.causal)


def init_codec_decoder(rng, cfg: CodecNetConfig = CodecNetConfig(), out_channels: int = 1) -> dict:
    """Random decoder weights for ``cfg``: the mirror image of :func:`init_codec_encoder`."""
    rng = np.random.default_rng(rng)
    c = cfg.channels * 2 ** len(cfg.strides)
    params = {"first": _init_conv(rng, cfg.kernel, cfg.dim, c), "lstm": _init_lstm_stack(rng, c, cfg.n_lstm_layers),
              "blocks": []}
    for s in reversed(cfg.strides):
        params["blocks"].append({"up": _init_conv(rng, 2 * s, c, c // 2), "res": _init_residual(rng, c // 2)})
        c //= 2
    params["last"] = _init_conv(rng, cfg.kernel, c, out_channels)
    return params


def codec_decoder(z, params: dict, cfg: CodecNetConfig = CodecNetConfig()) -> np.ndarray:
    """Latent frames ``(T, dim)`` -> waveform ``(T * prod(strides),)`` (``(n, C)`` for several channels)."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != cfg.dim or len(z) == 0:
        raise ValueError(f"z must be a non-empty (T, {cfg.dim}) array")
    h = _conv_same_ceil(z, params["first"]["w"], params["first"]["b"], 1, cfg.causal)
    h = _lstm_stack(h, params["lstm"])
    for s, blk in zip(reversed(cfg.strides), params["blocks"]):
        total = blk["up"]["w"].shape[0] - s
        right = total if cfg.causal else total // 2 + total % 2       # causal: drop the tail, which spreads forward
        h = conv_transpose1d(elu(h), blk["up"]["w"], blk["up"]["b"], stride=s, trim=(total - right, right))
        h = _residual(h, blk["res"], cfg.causal)
    y = _conv_same_ceil(elu(h), params["last"]["w"], params["last"]["b"], 1, cfg.causal)
    return y[:, 0] if y.shape[1] == 1 else y
