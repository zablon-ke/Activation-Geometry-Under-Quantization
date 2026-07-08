import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics.subspace_drift import quantization_subspace_drift, _effective_rank, _principal_angles, _top_k_left_singular_vectors


def test_identical_activations_give_zero_drift():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 32))
    result = quantization_subspace_drift(X, X.copy(), k=8)
    assert result.qsd_score < 1e-6
    assert result.mean_principal_angle_deg < 1e-3


def test_orthogonal_subspaces_give_max_principal_angle():
    n = 100
    Ux = np.eye(n)[:, :5]
    # a basis orthogonal to the first 5 columns of the identity
    Uy = np.eye(n)[:, 5:10]
    angles = _principal_angles(Ux, Uy)
    assert np.allclose(np.degrees(angles), 90.0, atol=1e-3)


def test_larger_perturbation_increases_drift_score():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 24))
    small = X + 0.01 * rng.normal(size=X.shape)
    large = X + 3.0 * rng.normal(size=X.shape)

    drift_small = quantization_subspace_drift(X, small, k=8).qsd_score
    drift_large = quantization_subspace_drift(X, large, k=8).qsd_score

    assert drift_large > drift_small


def test_effective_rank_bounds():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 32))
    er = _effective_rank(X)
    # effective rank must be between 1 and min(n_samples, n_features)
    assert 1.0 <= er <= min(X.shape)
