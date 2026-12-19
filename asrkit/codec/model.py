"""A neural codec assembled from the encoder / decoder networks and a residual quantiser.

``encode`` turns a waveform into integers (``(T, Q)`` codes, one per codebook per latent frame) and
``decode`` turns the integers back into a waveform.  The weights are plain arrays (random, or filled from any
framework); :meth:`NeuralCodec.fit_codebooks` fits the codebooks with k-means on encoder outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..neural.codec_nets import (CodecNetConfig, codec_decoder, codec_downsampling, codec_encoder,
                                 init_codec_decoder, init_codec_encoder)
from .bitrate import codec_bit_rate, codec_frame_rate, raw_bit_rate
from .rvq import rvq_decode, rvq_encode, train_rvq_codebooks

__all__ = ["CodecConfig", "NeuralCodec"]


@dataclass(frozen=True)
class CodecConfig:
    """``sample_rate`` in Hz, the network shape ``net``, entries per codebook, and number of codebooks."""

    sample_rate: int = 24000
    net: CodecNetConfig = field(default_factory=CodecNetConfig)
    codebook_size: int = 1024
    n_codebooks: int = 8

    def __post_init__(self):
        if self.sample_rate < 1 or self.codebook_size < 2 or self.n_codebooks < 1:
            raise ValueError("need sample_rate >= 1, codebook_size >= 2 and n_codebooks >= 1")


class NeuralCodec:
    """Encoder, residual quantiser and decoder, with the bit-rate bookkeeping.

    ``NeuralCodec(cfg, seed)`` draws random weights and codebooks; pass ``encoder``, ``decoder`` and
    ``codebooks`` to use existing ones.
    """

    def __init__(self, cfg: CodecConfig = CodecConfig(), rng=0, encoder: dict | None = None,
                 decoder: dict | None = None, codebooks: Sequence | None = None):
        self.cfg = cfg
        rng = np.random.default_rng(rng)
        self.encoder = init_codec_encoder(rng, cfg.net) if encoder is None else encoder
        self.decoder = init_codec_decoder(rng, cfg.net) if decoder is None else decoder
        self.codebooks = ([rng.normal(size=(cfg.codebook_size, cfg.net.dim)) for _ in range(cfg.n_codebooks)]
                          if codebooks is None else [np.asarray(c, dtype=float) for c in codebooks])
        if len(self.codebooks) != cfg.n_codebooks:
            raise ValueError(f"expected {cfg.n_codebooks} codebooks, got {len(self.codebooks)}")

    # ------------------------------------------------------------------ rates
    @property
    def frame_rate(self) -> float:
        """Latent frames (and code vectors) per second."""
        return codec_frame_rate(self.cfg.sample_rate, self.cfg.net.strides)

    def bit_rate(self, n_codebooks: int | None = None) -> float:
        """Bits per second of the code stream for ``n_codebooks`` stages (default: all of them)."""
        n = self.cfg.n_codebooks if n_codebooks is None else n_codebooks
        return codec_bit_rate(self.frame_rate, n, self.cfg.codebook_size)

    @property
    def raw_bit_rate(self) -> float:
        """Bits per second of 16-bit PCM at this sample rate."""
        return raw_bit_rate(self.cfg.sample_rate, 16)

    # ------------------------------------------------------------------- pipeline
    def latents(self, x) -> np.ndarray:
        """Encoder output ``(T, dim)`` before quantisation."""
        return codec_encoder(x, self.encoder, self.cfg.net)

    def encode(self, x, n_codebooks: int | None = None) -> np.ndarray:
        """Waveform ``(n,)`` -> integer codes ``(ceil(n / prod(strides)), Q)``."""
        return rvq_encode(self.latents(x), self.codebooks, n_codebooks).ids

    def decode(self, ids, n_samples: int | None = None) -> np.ndarray:
        """Integer codes ``(T, Q)`` -> waveform; ``n_samples`` trims the padding of the last frame."""
        y = codec_decoder(rvq_decode(ids, self.codebooks), self.decoder, self.cfg.net)
        if n_samples is not None:
            if not 0 <= n_samples <= len(y):
                raise ValueError(f"n_samples must be in [0, {len(y)}]")
            y = y[:n_samples]
        return y

    def reconstruct(self, x, n_codebooks: int | None = None) -> np.ndarray:
        """``decode(encode(x))`` with the original length."""
        return self.decode(self.encode(x, n_codebooks), n_samples=len(np.asarray(x)))

    def fit_codebooks(self, waveforms: Sequence, rng=None, max_iter: int = 30) -> None:
        """Fit every codebook with k-means on the encoder outputs of ``waveforms`` (stage by stage)."""
        Z = np.concatenate([self.latents(w) for w in waveforms])
        self.codebooks = train_rvq_codebooks(Z, self.cfg.n_codebooks, self.cfg.codebook_size, rng=rng,
                                             max_iter=max_iter)

    @property
    def samples_per_frame(self) -> int:
        """``prod(strides)``."""
        return codec_downsampling(self.cfg.net.strides)
