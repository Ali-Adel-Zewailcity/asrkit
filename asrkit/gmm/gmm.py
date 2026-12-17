"""Gaussian mixture models with diagonal covariance, fitted with EM.

``p(x) = sum_m c_m N(x; mu_m, var_m)`` with ``sum_m c_m = 1``.

* E-step: share every point between the components in proportion to their density there,
  ``r_tm = c_m N(x_t; m) / sum_k c_k N(x_t; k)``.
* M-step: refit every component with each point counted with its share,
  ``mu_m = sum_t r_tm x_t / sum_t r_tm``, ``var_m = sum_t r_tm (x_t - mu_m)^2 / sum_t r_tm``,
  ``c_m = sum_t r_tm / T``.

If every share is exactly 0 or 1 this is k-means.
"""
from __future__ import annotations

import numpy as np

from ..utils.logmath import logsumexp
from .gaussian import diag_gaussian_logpdf
from .kmeans import kmeans, kmeans_plus_plus_init


def _as2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


class DiagonalGMM:
    def __init__(self, weights, means, variances, var_floor: float = 1e-3):
        self.weights = np.asarray(weights, dtype=float)
        self.means = _as2d(np.asarray(means, dtype=float)) if np.ndim(means) < 2 else np.asarray(means, dtype=float)
        self.variances = _as2d(np.asarray(variances, dtype=float)) if np.ndim(variances) < 2 else np.asarray(variances, dtype=float)
        self.var_floor = var_floor
        if not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("mixture weights must sum to 1")

    # ------------------------------------------------------------ shape --
    @property
    def n_components(self) -> int:
        return len(self.weights)

    @property
    def n_features(self) -> int:
        return self.means.shape[1]

    # ------------------------------------------------------------ score --
    def component_log_prob(self, X) -> np.ndarray:
        """``(T, M)`` matrix of ``log c_m + log N(x_t; mu_m, var_m)``."""
        X = _as2d(X)
        return np.stack([np.log(self.weights[m] + 1e-300) + diag_gaussian_logpdf(X, self.means[m], self.variances[m])
                         for m in range(self.n_components)], axis=1)

    def log_prob(self, X) -> np.ndarray:
        """``log p(x_t)`` per frame - this is ``log b_j(x_t)`` when used as an HMM emission."""
        return logsumexp(self.component_log_prob(X), axis=1)

    def score(self, X) -> float:
        return float(np.sum(self.log_prob(X)))

    # ----------------------------------------------------------- E-step --
    def responsibilities(self, X, hard: bool = False) -> np.ndarray:
        """Shares ``r_tm``; they sum to 1 over the bumps for each frame."""
        comp = self.component_log_prob(X)
        if hard:
            r = np.zeros_like(comp)
            r[np.arange(len(comp)), comp.argmax(axis=1)] = 1.0
            return r
        return np.exp(comp - logsumexp(comp, axis=1, keepdims=True))

    # ----------------------------------------------------------- M-step --
    def m_step(self, X, resp, sample_weight=None, update_weights: bool = True,
               update_means: bool = True, update_variances: bool = True) -> None:
        """Weighted averages. ``sample_weight`` lets an HMM pass in state shares gamma_t(j)."""
        X = _as2d(X)
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        R = resp * w[:, None]
        Nm = R.sum(axis=0)
        for m in range(self.n_components):
            if Nm[m] < 1e-10:
                continue                      # dead component: keep old parameters
            mu = self.means[m] if not update_means else (R[:, m] @ X) / Nm[m]
            if update_variances:
                var = (R[:, m] @ (X - mu) ** 2) / Nm[m]
                self.variances[m] = np.maximum(var, self.var_floor)
            self.means[m] = mu
        if update_weights:
            tot = Nm.sum()
            if tot > 0:
                self.weights = Nm / tot

    # -------------------------------------------------------------- fit --
    @classmethod
    def from_data(cls, X, n_components: int, rng=None, var_floor: float = 1e-3, init_centers=None):
        """Initialise with k-means: centres, group fractions, group variances."""
        X = _as2d(X)
        M = min(n_components, len(X))
        rng = np.random.default_rng(rng)
        centers = kmeans_plus_plus_init(X, M, rng) if init_centers is None else init_centers
        km = kmeans(X, centers)
        gvar = np.maximum(X.var(axis=0), var_floor)
        means, variances, weights = [], [], []
        for m in range(M):
            pts = X[km.labels == m]
            means.append(km.centers[m])
            variances.append(np.maximum(pts.var(axis=0), var_floor) if len(pts) > 1 else gvar)
            weights.append(max(len(pts), 1))
        weights = np.array(weights, dtype=float)
        return cls(weights / weights.sum(), np.array(means), np.array(variances), var_floor)

    def fit(self, X, n_iter: int = 100, tol: float = 1e-5, sample_weight=None, hard: bool = False,
            **m_step_flags) -> list[float]:
        """Alternate E and M steps from the current parameters; returns avg log-lik per iteration."""
        X = _as2d(X)
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        history: list[float] = []
        for _ in range(n_iter):
            lp = self.log_prob(X)
            history.append(float(np.sum(w * lp) / max(w.sum(), 1e-300)))
            self.m_step(X, self.responsibilities(X, hard=hard), sample_weight=w, **m_step_flags)
            if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
                break
        return history

    @classmethod
    def fit_data(cls, X, n_components: int, n_iter: int = 100, tol: float = 1e-5, rng=None,
                 var_floor: float = 1e-3) -> "DiagonalGMM":
        """Convenience: k-means init then EM."""
        g = cls.from_data(X, n_components, rng, var_floor)
        g.fit(X, n_iter=n_iter, tol=tol)
        return g

    def sample(self, n: int, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        comp = rng.choice(self.n_components, size=n, p=self.weights)
        return self.means[comp] + rng.standard_normal((n, self.n_features)) * np.sqrt(self.variances[comp])
