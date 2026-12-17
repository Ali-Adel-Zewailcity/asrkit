"""Optional plots (need matplotlib). Imported lazily so the core library has no plotting dependency."""
from __future__ import annotations

import numpy as np


def _plt():
    import matplotlib.pyplot as plt
    return plt


def plot_waveform(x, fs, ax=None, title="Waveform"):
    plt = _plt()
    ax = ax or plt.gca()
    ax.plot(np.arange(len(x)) / fs, x, lw=0.6)
    ax.set(xlabel="time (s)", ylabel="amplitude", title=title)
    return ax


def plot_spectrogram(S_db, fs, hop, ax=None, title="Spectrogram"):
    """``S_db`` is ``(T, bins)`` as returned by ``spectrogram_db``."""
    plt = _plt()
    ax = ax or plt.gca()
    ax.imshow(S_db.T, origin="lower", aspect="auto", cmap="magma",
              extent=[0, S_db.shape[0] * hop / fs, 0, fs / 2])
    ax.set(xlabel="time (s)", ylabel="frequency (Hz)", title=title)
    return ax


def plot_pitch_contour(track, ax=None, title="Pitch contour (F0)"):
    plt = _plt()
    ax = ax or plt.gca()
    ax.plot(track.times, track.f0, ".-")
    ax.set(xlabel="time (s)", ylabel="F0 (Hz)", title=title)
    return ax


def plot_degradation(results, axes=None):
    """WER against sampling rate and against bit depth (two panels; output of ``degradation_sweep``)."""
    plt = _plt()
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, (kind, label) in zip(axes, (("sampling_rate", "sampling rate (Hz)"), ("bit_depth", "bit depth (bits)"))):
        rows = sorted((r for r in results if r.kind == kind), key=lambda r: r.setting)
        ax.plot([r.setting for r in rows], [r.wer for r in rows], "o-")
        ax.set(xlabel=label, ylabel="WER", ylim=(-0.05, max(1.05, max((r.wer for r in rows), default=1.0) + 0.05)))
    return axes
