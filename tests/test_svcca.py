import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics.svcca import svcca


def test_identical_activations_give_perfect_similarity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 32))
    result = svcca(X, X.copy())
    assert result.mean_cca_corr > 0.999
    assert result.pwcca_score > 0.999


def test_orthogonal_random_activations_give_low_similarity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 32))
    Y = rng.normal(size=(500, 32))  # independent, unrelated
    result = svcca(X, Y)
    # independent gaussians should show low, not perfect, similarity
    assert result.mean_cca_corr < 0.9


def test_small_noise_degrades_similarity_less_than_large_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 24))
    small_noise = X + 0.01 * rng.normal(size=X.shape)
    large_noise = X + 2.0 * rng.normal(size=X.shape)

    sim_small = svcca(X, small_noise).mean_cca_corr
    sim_large = svcca(X, large_noise).mean_cca_corr

    assert sim_small > sim_large
