"""k-means clustering (the hard-assignment version of EM)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class KMeansResult:
    centers: np.ndarray
    labels: np.ndarray
    history: list = field(default_factory=list)     # [(centers, labels), ...] per round
    n_iter: int = 0


def _as2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def kmeans_plus_plus_init(X, k: int, rng=None) -> np.ndarray:
    """Spread-out starting centres."""
    X = _as2d(X)
    rng = np.random.default_rng(rng)
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
        total = d2.sum()
        p = d2 / total if total > 0 else np.full(len(X), 1.0 / len(X))
        centers.append(X[rng.choice(len(X), p=p)])
    return np.array(centers)


def kmeans(X, init_centers, max_iter: int = 100) -> KMeansResult:
    """Repeat until nobody switches:

    1. Assign: every point joins the nearer centre.
    2. Update: each centre walks to the average of its group.
    """
    X = _as2d(X)
    centers = _as2d(np.array(init_centers, dtype=float))
    labels = None
    history = []
    for it in range(1, max_iter + 1):
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = d2.argmin(axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            return KMeansResult(centers, labels, history, it - 1)
        labels = new_labels
        for m in range(len(centers)):
            if np.any(labels == m):
                centers[m] = X[labels == m].mean(axis=0)
        history.append((centers.copy(), labels.copy()))
    return KMeansResult(centers, labels, history, max_iter)
