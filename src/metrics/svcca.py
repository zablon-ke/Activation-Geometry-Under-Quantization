"""
svcca.py

Reproduction of SVCCA (Singular Vector Canonical Correlation Analysis),
Raghu, Gilmer, Yosinski & Sohl-Dickstein, NeurIPS 2017,
"SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning
Dynamics and Interpretability."  https://arxiv.org/abs/1706.05806

Algorithm (Sec. 3 of the paper):
  1. Given two sets of activations X, Y in R^(n_samples x n_neurons) for the
     same inputs, at two "layers" (here: full-precision layer vs its
     quantized counterpart), first truncate each via SVD to the subspace
     capturing `variance_threshold` of the variance. This denoises and
     equalizes dimensionality before comparison.
  2. Run Canonical Correlation Analysis (CCA) between the two truncated
     subspaces to get a set of canonical correlation coefficients rho_i.
  3. The SVCCA similarity is the mean canonical correlation, optionally
     weighted (PWCCA, Morcos et al. 2018) by how much each canonical
     direction explains of the original activations.

Lower SVCCA similarity => the two layers' representations occupy more
different subspaces => (in this repo's use case) more geometric distortion
introduced by quantization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SVCCAResult:
    mean_cca_corr: float          # plain SVCCA score (paper's headline number)
    pwcca_score: float            # projection-weighted variant (Morcos et al. 2018)
    n_components_x: int
    n_components_y: int
    cca_correlations: np.ndarray


def _svd_truncate(X: np.ndarray, variance_threshold: float = 0.99) -> np.ndarray:
    """Center columns, SVD, keep top components explaining `variance_threshold` of variance."""
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var_ratio = np.cumsum(S ** 2) / np.sum(S ** 2)
    k = int(np.searchsorted(var_ratio, variance_threshold) + 1)
    k = max(k, 1)
    # project onto top-k left singular vectors (subspace coords), matches
    # the paper's step of working in the reduced SVD subspace
    return U[:, :k] * S[:k], k


def _cca(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Compute canonical correlations between X (n x p) and Y (n x q) via the
    standard whitening approach: correlations are singular values of
    Sigma_xx^{-1/2} Sigma_xy Sigma_yy^{-1/2}.
    """
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    n = X.shape[0]

    def whiten(A, eps=1e-8):
        cov = (A.T @ A) / (n - 1)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, eps, None)
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        return A @ inv_sqrt

    Xw = whiten(X)
    Yw = whiten(Y)
    cross_cov = (Xw.T @ Yw) / (n - 1)
    svals = np.linalg.svd(cross_cov, compute_uv=False)
    return np.clip(svals, 0.0, 1.0)


def svcca(acts_x: np.ndarray, acts_y: np.ndarray, variance_threshold: float = 0.99) -> SVCCAResult:
    """
    acts_x, acts_y: (n_samples, n_neurons) activation matrices for the SAME
    inputs at two comparable layers (e.g. full-precision layer i vs
    quantized layer i).
    """
    Xr, kx = _svd_truncate(acts_x, variance_threshold)
    Yr, ky = _svd_truncate(acts_y, variance_threshold)
    k = min(kx, ky)
    Xr, Yr = Xr[:, :k], Yr[:, :k]

    rhos = _cca(Xr, Yr)
    mean_corr = float(np.mean(rhos))

    # PWCCA (Morcos et al. 2018): weight each canonical correlation by how
    # much of X's original activity aligns with that canonical direction,
    # rather than averaging all directions uniformly.
    weights = np.abs(Xr).sum(axis=0)
    weights = weights / (weights.sum() + 1e-12)
    pwcca_score = float(np.sum(weights[: len(rhos)] * rhos) / (np.sum(weights[: len(rhos)]) + 1e-12))

    return SVCCAResult(mean_corr, pwcca_score, kx, ky, rhos)
