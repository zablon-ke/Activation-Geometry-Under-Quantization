"""
subspace_drift.py

Quantization-induced Subspace Drift (QSD) — the geometric metric this repo
proposes, distinct from (and compared against) the SVCCA baseline.

Where SVCCA asks "how correlated are the two representations," QSD asks a
more geometric question: "how much did quantization rotate/collapse the
principal subspace that the activations live in?" It combines two classic
linear-algebra tools:

  1. Principal (Grassmann) angles between the top-k left-singular subspaces
     of the full-precision vs quantized activation matrices. This is the
     standard way to measure the angle between two subspaces of possibly
     different bases (Golub & Van Loan, Matrix Computations, ch. 12).
     0 degrees = identical subspace, 90 degrees = orthogonal (maximally
     rotated) subspace.

  2. Effective rank collapse: effective rank (Roy & Vetterli, 2007,
     "The Effective Rank: A Measure of Effective Dimensionality") is the
     exponential of the Shannon entropy of the normalized singular value
     spectrum. Quantization noise tends to inflate small singular values
     with quantization error, which *increases* apparent rank in a
     misleading way in raw rank, but *decreases* effective rank once you
     account for how much variance those directions actually carry — a
     drop in effective rank signals the representation is collapsing onto
     fewer meaningfully-informative directions.

QSD = alpha * mean_principal_angle_rad + beta * relative_effective_rank_drop

Both alpha, beta default to 0.5 (equal weight); exposed as parameters so a
user can re-weight based on which failure mode they care about.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QSDResult:
    qsd_score: float
    mean_principal_angle_deg: float
    effective_rank_x: float
    effective_rank_y: float
    relative_effective_rank_drop: float


def _top_k_left_singular_vectors(X: np.ndarray, k: int) -> np.ndarray:
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return U[:, :k]


def _principal_angles(Ux: np.ndarray, Uy: np.ndarray) -> np.ndarray:
    """
    Principal angles between subspaces spanned by orthonormal bases Ux, Uy
    (each n_samples x k), via the SVD of Ux^T Uy (cosines of the angles are
    the singular values). Standard result, see Golub & Van Loan ch.12.
    """
    M = Ux.T @ Uy
    svals = np.linalg.svd(M, compute_uv=False)
    svals = np.clip(svals, -1.0, 1.0)
    return np.arccos(svals)


def _effective_rank(X: np.ndarray) -> float:
    """Roy & Vetterli (2007) effective rank: exp(entropy of normalized singular values)."""
    X = X - X.mean(axis=0, keepdims=True)
    S = np.linalg.svd(X, compute_uv=False)
    p = S / (S.sum() + 1e-12)
    p = p[p > 1e-12]
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def quantization_subspace_drift(
    acts_full: np.ndarray,
    acts_quant: np.ndarray,
    k: int = 10,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> QSDResult:
    """
    acts_full, acts_quant: (n_samples, n_neurons) activations for the SAME
    inputs, from the full-precision model and its quantized variant,
    respectively, at one comparable layer.
    """
    k_eff = min(k, acts_full.shape[0], acts_full.shape[1], acts_quant.shape[1])
    Ux = _top_k_left_singular_vectors(acts_full, k_eff)
    Uy = _top_k_left_singular_vectors(acts_quant, k_eff)

    angles = _principal_angles(Ux, Uy)
    mean_angle_rad = float(np.mean(angles))
    mean_angle_deg = float(np.degrees(mean_angle_rad))

    er_x = _effective_rank(acts_full)
    er_y = _effective_rank(acts_quant)
    rel_drop = float((er_x - er_y) / (er_x + 1e-12))

    # normalize angle to [0,1] by dividing by pi/2 (max possible angle) so it
    # is on a comparable scale to the rank-drop term before combining
    norm_angle = mean_angle_rad / (np.pi / 2)
    qsd = alpha * norm_angle + beta * rel_drop

    return QSDResult(
        qsd_score=float(qsd),
        mean_principal_angle_deg=mean_angle_deg,
        effective_rank_x=er_x,
        effective_rank_y=er_y,
        relative_effective_rank_drop=rel_drop,
    )
