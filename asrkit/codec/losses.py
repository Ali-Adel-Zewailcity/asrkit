"""Training objectives of a neural audio codec, as functions of plain arrays.

A codec is trained with five terms, each with one job:

* ``time_domain_loss``: the samples stay close to the original (L1 on the waveform);
* ``multiscale_spectral_loss``: the energy stays close in mel bands, measured at several window sizes;
* ``adversarial_generator_loss``: the reconstruction fools a discriminator ("judge") into scoring it real;
* ``discriminator_loss``: the judge learns to tell real audio from reconstructions;
* ``feature_matching_loss``: the reconstruction looks like the original *inside* the judge, layer by layer;
* the commitment loss (:func:`asrkit.codec.rvq_commitment_loss`): the encoder stays near its codewords.

The discriminator itself is not part of this package: its outputs (scores and intermediate feature maps)
are passed in as arrays.  Only the commitment term has a gradient here (:func:`asrkit.codec.vq_backward`);
the rest are values, for evaluation and for checking a framework implementation.

Provenance: the terms and the 64 mel bands, window sizes ``2 ** 5 ... 2 ** 11`` and hop of a quarter window
follow the EnCodec design.  The exact reduction used here (mean absolute difference plus ``alpha`` times mean
squared difference of mel *energies*, Hann window, hinge form of the adversarial terms, relative L1 feature
matching) is this package's own reading of that design, and no loss weights are built in.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..features.mel import apply_filterbank, mel_filterbank
from ..features.spectrogram import power_spectrogram, stft

__all__ = ["time_domain_loss", "mel_spectrogram", "multiscale_spectral_loss", "adversarial_generator_loss",
           "discriminator_loss", "feature_matching_loss", "combine_losses"]


def _pair(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"signals must have the same shape; got {x.shape} and {y.shape}")
    return x, y


def time_domain_loss(x, x_hat) -> float:
    """Mean absolute difference between the original and the reconstructed samples."""
    x, x_hat = _pair(x, x_hat)
    return float(np.mean(np.abs(x - x_hat))) if x.size else 0.0


def mel_spectrogram(x, sample_rate: float, window: int, n_mels: int = 64, hop: int | None = None) -> np.ndarray:
    """Mel-band energies ``(T, n_mels)`` with an analysis window of ``window`` samples (hop ``window / 4``).

    A Hann window and ``n_fft = window`` are used; when the window is so short that some mel filters fall
    between two FFT bins, those filters are given the nearest bin (see :func:`asrkit.features.mel_filterbank`).
    """
    hop = max(1, window // 4) if hop is None else hop
    X = stft(x, frame_len=window, hop=hop, n_fft=window, window="hann", pad_end=True)
    H = mel_filterbank(n_mels, window, sample_rate)
    return apply_filterbank(power_spectrogram(X), H)


def multiscale_spectral_loss(x, x_hat, sample_rate: float, window_exponents: Sequence[int] = range(5, 12),
                             n_mels: int = 64, alpha: float = 1.0) -> float:
    """Spectral distance averaged over window sizes ``2 ** e`` (default 32 ... 2048 samples, 7 scales).

    For each scale the mel-band energies ``S`` of the original and ``S_hat`` of the reconstruction are
    compared with ``mean |S - S_hat| + alpha * mean (S - S_hat) ** 2``; the scales are then averaged.  Several
    window sizes cover both fine timing (short windows) and fine frequency detail (long windows).
    """
    x, x_hat = _pair(x, x_hat)
    if x.ndim != 1:
        raise ValueError("x must be a mono waveform of shape (n,)")
    exps = list(window_exponents)
    if not exps:
        raise ValueError("window_exponents must not be empty")
    total = 0.0
    for e in exps:
        w = 2 ** int(e)
        S, S_hat = mel_spectrogram(x, sample_rate, w, n_mels), mel_spectrogram(x_hat, sample_rate, w, n_mels)
        d = S - S_hat
        total += float(np.mean(np.abs(d)) + alpha * np.mean(d ** 2)) if d.size else 0.0
    return total / len(exps)


def _as_list(scores) -> list:
    if isinstance(scores, np.ndarray) or not isinstance(scores, (list, tuple)):
        scores = [scores]
    return [np.asarray(s, dtype=float) for s in scores]


def adversarial_generator_loss(d_fake) -> float:
    """Hinge loss of the generator: ``mean_k mean max(0, 1 - D_k(x_hat))``.

    ``d_fake`` is the discriminator's score(s) for reconstructions: one array, or a list with one array per
    discriminator.  The loss is 0 once every score is at least 1 (judged "real").
    """
    ds = _as_list(d_fake)
    return float(np.mean([np.mean(np.maximum(0.0, 1.0 - d)) for d in ds]))


def discriminator_loss(d_real, d_fake) -> float:
    """Hinge loss of the discriminator: ``mean_k [ mean max(0, 1 - D_k(x)) + mean max(0, 1 + D_k(x_hat)) ]``.

    Real audio should score at least ``+1`` and reconstructions at most ``-1``.
    """
    dr, df = _as_list(d_real), _as_list(d_fake)
    if len(dr) != len(df):
        raise ValueError("d_real and d_fake must list the same number of discriminators")
    return float(np.mean([np.mean(np.maximum(0.0, 1.0 - r)) + np.mean(np.maximum(0.0, 1.0 + f))
                          for r, f in zip(dr, df)]))


def feature_matching_loss(features_real, features_fake, eps: float = 1e-8) -> float:
    """Distance between discriminator feature maps of the original and the reconstruction.

    ``features_*[k][l]`` is the array produced by layer ``l`` of discriminator ``k``.  Each layer contributes
    ``mean |real - fake| / mean |real|`` (a relative L1 distance) and the result is the mean over all layers
    of all discriminators.
    """
    if len(features_real) != len(features_fake):
        raise ValueError("features_real and features_fake must list the same number of discriminators")
    terms = []
    for fr, ff in zip(features_real, features_fake):
        if len(fr) != len(ff):
            raise ValueError("each discriminator must give the same number of layers for real and fake")
        for a, b in zip(fr, ff):
            a, b = _pair(a, b)
            terms.append(np.mean(np.abs(a - b)) / (np.mean(np.abs(a)) + eps) if a.size else 0.0)
    if not terms:
        raise ValueError("no feature maps were given")
    return float(np.mean(terms))


def combine_losses(losses: Mapping[str, float], weights: Mapping[str, float]) -> float:
    """Weighted sum ``sum_name weights[name] * losses[name]``; every loss needs an explicit weight."""
    missing = set(losses) - set(weights)
    if missing:
        raise ValueError(f"no weight given for: {sorted(missing)}")
    return float(sum(weights[k] * v for k, v in losses.items()))
