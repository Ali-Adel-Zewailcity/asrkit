"""Discrete Fourier transform: reference DFT, radix-2 FFT, bin frequencies, leakage measure."""
from __future__ import annotations

import numpy as np


def next_pow2(n: int) -> int:
    """Smallest power of two >= n (400 -> 512)."""
    return 1 << (int(n) - 1).bit_length()


def zero_pad(x, n: int) -> np.ndarray:
    """Pad with zeros to length ``n`` (400 samples -> 512 means 112 zeros)."""
    x = np.asarray(x)
    if n < len(x):
        raise ValueError("n must be >= len(x)")
    return np.pad(x, (0, n - len(x)))


def dft_naive(x, n_fft: int | None = None) -> np.ndarray:
    """Direct ``X[k] = sum_n x[n] exp(-j 2 pi k n / N)`` - O(N^2).

    Read it as: multiply the frame by a probe wave of k cycles per frame and add up.
    """
    x = np.asarray(x, dtype=float)
    N = n_fft or len(x)
    x = zero_pad(x, N)
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return W @ x


def fft_radix2(x) -> np.ndarray:
    """Recursive radix-2 FFT - the same DFT in O(N log N). N must be a power of 2."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    if N & (N - 1):
        raise ValueError("radix-2 FFT needs a power-of-two length; zero-pad first")
    if N == 1:
        return x
    even, odd = fft_radix2(x[0::2]), fft_radix2(x[1::2])
    tw = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + tw, even - tw])


def dft_frames(frames, n_fft: int, method: str = "numpy") -> np.ndarray:
    """One-sided DFT of every row -> ``(T, n_fft // 2 + 1)`` complex.

    ``method``: ``"numpy"`` (fast), ``"fft"`` (own radix-2) or ``"naive"``.
    """
    frames = np.asarray(frames, dtype=float)
    if method == "numpy":
        return np.fft.rfft(frames, n=n_fft, axis=-1)
    fn = {"fft": lambda f: fft_radix2(zero_pad(f, n_fft)), "naive": lambda f: dft_naive(f, n_fft)}[method]
    out = np.stack([fn(f)[: n_fft // 2 + 1] for f in np.atleast_2d(frames)])
    return out if frames.ndim == 2 else out[0]


def num_bins(n_fft: int) -> int:
    """One-sided spectrum has ``N/2 + 1`` bins (512 -> 257)."""
    return n_fft // 2 + 1


def bin_spacing(n_fft: int, fs: float) -> float:
    """Frequency resolution ``fs / N`` (512 @ 16 kHz -> 31.25 Hz)."""
    return fs / n_fft


def bin_frequencies(n_fft: int, fs: float) -> np.ndarray:
    """Centre frequency of each bin: ``k * fs / N``."""
    return np.arange(num_bins(n_fft)) * fs / n_fft


def leakage_ratio(x, window=None, n_fft: int | None = None, half_width: int = 2) -> float:
    """Fraction of spectral energy lying outside the main lobe (+- ``half_width`` bins).

    3 cycles/frame sits exactly on a bin (~0 leakage); 3.5 cycles falls between
    bins and the energy leaks everywhere. Tapering windows reduce far leakage.
    """
    x = np.asarray(x, dtype=float)
    if window is not None:
        x = x * window
    p = np.abs(np.fft.rfft(x, n=n_fft or len(x))) ** 2
    k = int(np.argmax(p))
    lo, hi = max(k - half_width, 0), k + half_width + 1
    return float(1.0 - p[lo:hi].sum() / p.sum())
