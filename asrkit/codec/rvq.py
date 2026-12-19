"""Residual vector quantisation: quantise, subtract, and quantise what is left.

One codebook is too coarse to rebuild good sound.  Residual quantisation chains several: stage 1 quantises the
vector, stage 2 quantises the *residual* (what stage 1 missed), stage 3 the residual of that, and so on.  The
decoder adds the chosen codewords up.  ``Q`` codebooks of ``K`` entries store only ``Q * K`` vectors but
reach ``K ** Q`` different points.  Every extra stage adds ``frame_rate * log2(K)`` bits per second.  If the
number of stages is drawn at random during training, one model serves every bit rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .bitrate import codec_bit_rate
from .vq import nearest_codeword, train_codebook

__all__ = ["RVQResult", "rvq_encode", "rvq_decode", "rvq_commitment_loss", "train_rvq_codebooks", "rvq_capacity",
           "sample_n_codebooks"]


def _books(codebooks) -> list:
    books = [np.asarray(c, dtype=float) for c in codebooks]
    if not books or any(b.ndim != 2 or len(b) == 0 for b in books):
        raise ValueError("codebooks must be a non-empty sequence of non-empty (K, D) arrays")
    if len({b.shape[1] for b in books}) != 1:
        raise ValueError("all codebooks must have the same dimension")
    return books


@dataclass
class RVQResult:
    ids: np.ndarray            # (N, Q)      one code per stage
    quantized: np.ndarray      # (N, D)      sum of the chosen codewords
    inputs: np.ndarray         # (Q, N, D)   what each stage quantised: z, then the successive residuals
    codewords: np.ndarray      # (Q, N, D)   the codeword each stage chose
    errors: np.ndarray         # (Q,)        mean distance to z after each stage (index q: stages 0..q applied)


def rvq_encode(z, codebooks: Sequence, n_codebooks: int | None = None) -> RVQResult:
    """Quantise the rows of ``z`` ``(N, D)`` (or one vector ``(D,)``) with the first ``n_codebooks`` stages."""
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z[None]
    books = _books(codebooks)
    if z.ndim != 2 or z.shape[1] != books[0].shape[1]:
        raise ValueError("z must be (N, D) with D equal to the codebook dimension")
    Q = len(books) if n_codebooks is None else int(n_codebooks)
    if not 1 <= Q <= len(books):
        raise ValueError(f"n_codebooks must be in [1, {len(books)}]")
    residual = z.copy()
    ids, inputs, words, errors = [], [], [], []
    approx = np.zeros_like(z)
    for q in range(Q):
        inputs.append(residual.copy())
        i = nearest_codeword(residual, books[q])
        w = books[q][i]
        residual = residual - w
        approx = approx + w
        ids.append(i)
        words.append(w)
        errors.append(float(np.mean(np.linalg.norm(z - approx, axis=1))) if len(z) else 0.0)
    return RVQResult(np.stack(ids, axis=1), approx, np.stack(inputs), np.stack(words), np.array(errors))


def rvq_decode(ids, codebooks: Sequence) -> np.ndarray:
    """Codes ``(N, Q)`` (or ``(Q,)``) -> the sum of the chosen codewords, ``(N, D)``."""
    books = _books(codebooks)
    ids = np.asarray(ids, dtype=int)
    if ids.ndim == 1:
        ids = ids[None]
    if ids.ndim != 2 or ids.shape[1] > len(books):
        raise ValueError(f"ids must be (N, Q) with Q <= {len(books)}")
    out = np.zeros((len(ids), books[0].shape[1]))
    for q in range(ids.shape[1]):
        if ids[:, q].size and (ids[:, q].min() < 0 or ids[:, q].max() >= len(books[q])):
            raise ValueError(f"stage {q} codes must lie in [0, {len(books[q])})")
        out += books[q][ids[:, q]]
    return out


def rvq_commitment_loss(result: RVQResult) -> float:
    """``sum over stages of mean_n ||z_c - q_c(z_c)||^2`` with ``z_c`` the input of stage ``c``.

    Only the encoder is pulled towards the codewords (they are constants here).
    """
    diff = result.inputs - result.codewords
    if diff.shape[1] == 0:
        return 0.0
    return float(np.sum(np.mean(np.sum(diff ** 2, axis=2), axis=1)))


def train_rvq_codebooks(X, n_codebooks: int, codebook_size: int, rng=None, max_iter: int = 50) -> list:
    """Fit the stages one after the other with k-means: stage ``q`` is trained on the residuals of stages ``< q``.

    Returns a list of ``n_codebooks`` arrays ``(codebook_size, D)``.
    """
    if n_codebooks < 1:
        raise ValueError("n_codebooks must be >= 1")
    rng = np.random.default_rng(rng)
    residual = np.asarray(X, dtype=float)
    books = []
    for _ in range(n_codebooks):
        book = train_codebook(residual, codebook_size, rng=rng, max_iter=max_iter)
        residual = residual - book[nearest_codeword(residual, book)]
        books.append(book)
    return books


def rvq_capacity(codebook_sizes: Sequence[int]) -> tuple:
    """``(stored_vectors, reachable_points)``: ``sum(K_q)`` and ``prod(K_q)``.

    Two codebooks of 4 entries store 8 vectors but reach 16 points.
    """
    sizes = [int(k) for k in codebook_sizes]
    if not sizes or min(sizes) < 1:
        raise ValueError("codebook_sizes must be a non-empty sequence of integers >= 1")
    reach = 1
    for k in sizes:
        reach *= k
    return sum(sizes), reach


def sample_n_codebooks(rng, frame_rate: float, codebook_size: int, bandwidths_bps: Sequence[float]) -> int:
    """Draw a target bit rate uniformly from ``bandwidths_bps`` and return how many codebooks it uses.

    Training with a random number of stages makes one model work at every listed bit rate.  Each bandwidth
    must be a multiple of the cost of one codebook (``frame_rate * log2(codebook_size)``).
    """
    rng = np.random.default_rng(rng)
    if not len(bandwidths_bps):
        raise ValueError("bandwidths_bps must not be empty")
    bps = float(rng.choice(np.asarray(bandwidths_bps, dtype=float)))
    one = codec_bit_rate(frame_rate, 1, codebook_size)
    n = bps / one
    if one <= 0 or abs(n - round(n)) > 1e-6 or round(n) < 1:
        raise ValueError(f"{bps:g} bit/s is not a whole number of codebooks ({one:g} bit/s each)")
    return int(round(n))
