"""Configurable feature extraction, from waveform to model input.

waveform -> (pre-emphasis) -> frame -> window -> |DFT|^2 -> mel filterbank -> log -> DCT -> +delta, delta-delta
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config as C
from ..audio.io import load_audio
from ..audio.ops import pre_emphasis
from ..dsp.framing import num_frames, samples_from_ms
from .mel import apply_filterbank, log_compress, mel_filterbank
from .mfcc import add_deltas, mfcc_from_log_mel
from .spectrogram import power_spectrogram, spectrogram_db, stft


@dataclass(frozen=True)
class FrontEndConfig:
    sample_rate: int = C.DEFAULT_SAMPLE_RATE
    frame_ms: float = C.FRAME_MS
    hop_ms: float = C.HOP_MS
    n_fft: int = C.N_FFT
    window: str = "hamming"
    preemphasis: float = 0.0      # 0 disables; 0.97 is the usual value
    n_mels: int = C.N_MELS
    fmin: float = 0.0
    fmax: float | None = None
    n_mfcc: int = C.N_MFCC
    use_deltas: bool = True
    log_eps: float = C.LOG_EPS
    log_mode: str = "ln"          # "ln" or "db"

    @property
    def frame_len(self) -> int:
        return samples_from_ms(self.frame_ms, self.sample_rate)

    @property
    def hop(self) -> int:
        return samples_from_ms(self.hop_ms, self.sample_rate)

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def n_mfcc_total(self) -> int:
        return self.n_mfcc * (3 if self.use_deltas else 1)


class FrontEnd:
    """Configurable feature extractor: the ONE entry point every model uses."""

    def __init__(self, config: FrontEndConfig | None = None, **overrides):
        cfg = config or FrontEndConfig()
        if overrides:
            cfg = FrontEndConfig(**{**cfg.__dict__, **overrides})
        self.config = cfg
        self.filterbank = mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sample_rate, cfg.fmin, cfg.fmax)

    def num_frames(self, n_samples: int) -> int:
        return num_frames(n_samples, self.config.frame_len, self.config.hop)

    def stft(self, x) -> np.ndarray:
        c = self.config
        x = np.asarray(x, dtype=float)
        if c.preemphasis:
            x = pre_emphasis(x, c.preemphasis)
        return stft(x, c.frame_len, c.hop, c.n_fft, c.window)

    def power_spectrogram(self, x) -> np.ndarray:
        return power_spectrogram(self.stft(x))

    def spectrogram_db(self, x) -> np.ndarray:
        return spectrogram_db(self.stft(x))

    def mel_energies(self, x) -> np.ndarray:
        return apply_filterbank(self.power_spectrogram(x), self.filterbank)

    def log_mel(self, x) -> np.ndarray:
        return log_compress(self.mel_energies(x), self.config.log_eps, self.config.log_mode)

    def mfcc(self, x) -> np.ndarray:
        m = mfcc_from_log_mel(self.log_mel(x), self.config.n_mfcc)
        return add_deltas(m) if self.config.use_deltas else m

    def __call__(self, x, kind: str = "log_mel") -> np.ndarray:
        fn = {"log_mel": self.log_mel, "mfcc": self.mfcc, "spectrogram": self.spectrogram_db,
              "stft": self.stft, "mel_energies": self.mel_energies}.get(kind)
        if fn is None:
            raise ValueError(f"unknown feature kind {kind!r}")
        return fn(x)

    def extractor(self, kind: str = "log_mel"):
        """A plain ``waveform -> features`` callable (handy for datasets and data loaders)."""
        return lambda x: self(x, kind)

    def from_file(self, path, kind: str = "log_mel", offset: float = 0.0, duration: float | None = None) -> np.ndarray:
        """Load an audio file (mono, resampled to ``config.sample_rate``) and extract features."""
        x, _ = load_audio(path, target_fs=self.config.sample_rate, mono=True, offset=offset,
                          duration=duration, dtype=np.float64)
        return self(x, kind)
