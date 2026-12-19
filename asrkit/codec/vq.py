"""Vector quantisation: replace each vector by the index of its nearest codeword.

Vector quantisation is k-means on the encoder output: the codebook holds the cluster centres, the *code* of
a vector is the number of its nearest centre, and decoding looks the centre up again.  A codebook with
``K`` entries turns a whole vector into one integer worth ``log2 K`` bits.

Choosing the nearest codeword is an ``argmin``, which has no gradient: nudging the vector does not move the
chosen centre.  The *straight-through estimator* therefore copies the gradient arriving at the quantised
vector to the input vector as if quantisation were the identity.  A commitment term keeps the encoder output
near the codeword it picked, and the codebook itself is not trained by gradients but moved to the running
average of the vectors that chose it (:func:`ema_update_codebook`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..gmm.kmeans import kmeans, kmeans_plus_plus_init

__all__ = ["VQResult", "nearest_codeword", "vq_encode", "vq_decode", "vector_quantize", "train_codebook",
           "commitment_loss", "vq_backward", "init_ema_state", "ema_update_codebook"]


def _vectors(z) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z[None]
    if z.ndim != 2:
        raise ValueError("vectors must have shape (D,) or (N, D)")
    return z


def _codebook(codebook, dim: int | None = None) -> np.ndarray:
    c = np.asarray(codebook, dtype=float)
    if c.ndim != 2 or len(c) == 0:
        raise ValueError("codebook must be a non-empty (K, D) array")
    if dim is not None and c.shape[1] != dim:
        raise ValueError(f"codebook has dimension {c.shape[1]} but the vectors have {dim}")
    return c


@dataclass
class VQResult:
    ids: np.ndarray          # (N,)   index of the nearest codeword
    quantized: np.ndarray    # (N, D) the codewords themselves
    error: np.ndarray        # (N,)   Euclidean distance between each vector and its codeword


def nearest_codeword(z, codebook) -> np.ndarray:
    """Index of the nearest codeword (Euclidean distance) for each row of ``z``: ``(N,)`` integers.

    Ties go to the lowest index.  ``z`` is ``(N, D)`` (or one vector ``(D,)``), ``codebook`` ``(K, D)``.
    """
    z = _vectors(z)
    c = _codebook(codebook, z.shape[1])
    d2 = (z ** 2).sum(1)[:, None] - 2.0 * z @ c.T + (c ** 2).sum(1)[None, :]
    return np.argmin(d2, axis=1).astype(int)


def vq_encode(z, codebook) -> np.ndarray:
    """Vectors -> integer codes (alias of :func:`nearest_codeword`)."""
    return nearest_codeword(z, codebook)


def vq_decode(ids, codebook) -> np.ndarray:
    """Integer codes -> codewords ``(N, D)``: a table lookup."""
    c = _codebook(codebook)
    ids = np.asarray(ids, dtype=int)
    if ids.size and (ids.min() < 0 or ids.max() >= len(c)):
        raise ValueError(f"codes must lie in [0, {len(c)})")
    return c[ids]


def vector_quantize(z, codebook) -> VQResult:
    """Quantise every row of ``z``: codes, codewords and the distance to the original vectors."""
    z = _vectors(z)
    ids = nearest_codeword(z, codebook)
    q = vq_decode(ids, codebook)
    return VQResult(ids, q, np.linalg.norm(z - q, axis=1))


def train_codebook(X, size: int, rng=None, max_iter: int = 50) -> np.ndarray:
    """Fit a codebook with k-means (k-means++ start): ``(size, D)`` centres of the rows of ``X``."""
    X = _vectors(X)
    if size < 1 or size > len(X):
        raise ValueError("size must be between 1 and the number of vectors")
    centers = kmeans_plus_plus_init(X, size, rng=rng)
    return kmeans(X, centers, max_iter=max_iter).centers


def commitment_loss(z, quantized) -> float:
    """``mean_n ||z_n - q(z_n)||^2``: how far the encoder output is from the codeword it picked.

    The codeword is treated as a constant (stop-gradient): only the encoder is pulled towards it.
    """
    z, q = _vectors(z), _vectors(quantized)
    if z.shape != q.shape:
        raise ValueError("z and quantized must have the same shape")
    return float(np.mean(np.sum((z - q) ** 2, axis=1)))


def vq_backward(grad_quantized, z, quantized, commitment_weight: float = 1.0) -> np.ndarray:
    """Gradient of the loss with respect to the encoder output ``z``.

    Straight-through estimator: the gradient arriving at the quantised vectors (``grad_quantized``) is copied
    to ``z`` unchanged.  To it is added the gradient of ``commitment_weight * commitment_loss(z, quantized)``
    with the codewords held fixed, ``commitment_weight * 2 (z - q) / N``.
    """
    z, q = _vectors(z), _vectors(quantized)
    g = np.asarray(grad_quantized, dtype=float).reshape(z.shape)
    return g + commitment_weight * 2.0 * (z - q) / len(z)


def init_ema_state(codebook):
    """Starting state ``(count, total)`` for :func:`ema_update_codebook`: ``count = 1`` and ``total = codebook``."""
    c = _codebook(codebook)
    return np.ones(len(c)), c.copy()


def ema_update_codebook(codebook, ema_count, ema_total, z, ids, decay: float = 0.99, eps: float = 1e-8):
    """Move each codeword towards the running average of the vectors that chose it.

    ``count_k <- decay * count_k + (1 - decay) * n_k`` and ``total_k <- decay * total_k + (1 - decay) *
    sum of the vectors assigned to k``; the new codeword is ``total_k / count_k``.  A codeword nobody chose
    keeps its position, because its count and total shrink by the same factor.  Returns
    ``(new_codebook, new_count, new_total)``; the inputs are not modified.
    """
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in [0, 1)")
    z = _vectors(z)
    c = _codebook(codebook, z.shape[1])
    ids = np.asarray(ids, dtype=int)
    if ids.shape != (len(z),) or (ids.size and (ids.min() < 0 or ids.max() >= len(c))):
        raise ValueError("ids must hold one code in [0, K) per vector")
    K = len(c)
    n_k = np.bincount(ids, minlength=K).astype(float)
    sum_k = np.zeros_like(c)
    np.add.at(sum_k, ids, z)
    count = decay * np.asarray(ema_count, dtype=float) + (1.0 - decay) * n_k
    total = decay * np.asarray(ema_total, dtype=float) + (1.0 - decay) * sum_k
    return total / np.maximum(count, eps)[:, None], count, total
