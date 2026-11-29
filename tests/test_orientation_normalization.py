"""Sampled normalization checks preserve the unrenormalized Haar estimator."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.stats import qmc

from python.models import Model, OrientationDistribution, zyzMat
from python.models.model import uniform_psi
from python.models.gamma_tensor_avg import gamma_tensor_avg_sobol
from python.models.global_affine_model_avg import (
    affine_magnetization_avg_sobol, average_magnetization_sobol,
)
from python.models.local_affine_model import F


def normalized_density(alpha, beta, gamma):
    """Positive separable density; each factor has Haar mean one."""
    return (1 + 0.3 * np.cos(alpha)) * (1 + 0.2 * np.cos(beta)) * (1 + 0.4 * np.sin(gamma))


def average(kind, model, psi, **settings):
    settings = {"power": 8, "seed": 0, "batch_size": 31, **settings}
    if kind == "gamma":
        return gamma_tensor_avg_sobol([0.0, 0.4, 0.8], model.m0, model.m1, model.R, psi=psi, **settings)
    if kind == "field":
        return affine_magnetization_avg_sobol([0.1, 0.0, 0.2], model.m0, model.m1, model.R, psi=psi, **settings)
    return average_magnetization_sobol(model.m0, model.m1, model.R, psi=psi, **settings)


@pytest.mark.parametrize("kind", ["gamma", "field", "volume"])
@pytest.mark.parametrize("mass", [0.5, 2.0, 1e308])
def test_unnormalized_constant_density_is_rejected(vortex_model, kind, mass):
    with np.errstate(all="raise"), pytest.raises(ValueError, match="sampled Haar integral") as caught:
        average(kind, vortex_model, lambda alpha, beta, gamma: mass)
    assert "normalization_tol" in str(caught.value)
    assert "increase power" in str(caught.value)


@pytest.mark.parametrize("kind", ["gamma", "field", "volume"])
def test_unnormalized_nonconstant_density_is_rejected(vortex_model, kind):
    def doubled(alpha, beta, gamma):
        return 2 * normalized_density(alpha, beta, gamma)

    with pytest.raises(ValueError, match="sampled Haar integral"):
        average(kind, vortex_model, doubled)


@pytest.mark.parametrize("kind", ["gamma", "field", "volume"])
def test_normalized_custom_density_keeps_original_weights(vortex_model, kind):
    # With m1=0 the spatial average is trivial. Independent direct sums of
    # rotated m0 therefore check all three estimators without reproducing
    # the numerical volume-integration algorithm.
    model = Model(vortex_model.m0, np.zeros((3, 3)), R=vortex_model.R)
    samples = qmc.Sobol(d=6 if kind == "volume" else 3, scramble=True, rng=0).random_base2(8)
    alpha = 2 * np.pi * samples[:, 0]
    beta = np.arccos(1 - 2 * samples[:, 1])
    gamma = 2 * np.pi * samples[:, 2]
    weights = normalized_density(alpha, beta, gamma)
    sampled_mass = weights.mean()
    assert 1e-5 < abs(sampled_mass - 1) < 1e-3
    rotated = (zyzMat(alpha, beta, gamma) @ model.m0[..., None])[..., 0]
    if kind == "gamma":
        amplitude = rotated * F(np.linalg.norm([0.0, 0.4, 0.8]) * model.R)
        expected = np.mean(weights[:, None, None] * amplitude[:, :, None] * amplitude[:, None, :], axis=0)
    else:
        expected = np.mean(weights[:, None] * rotated, axis=0)

    actual = average(kind, model, normalized_density)
    assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)
    assert not np.allclose(actual, expected / sampled_mass, atol=1e-10, rtol=1e-6)


def test_underresolved_normalized_density_can_use_more_samples_or_explicit_tolerance(vortex_model):
    p4 = OrientationDistribution("p4")

    def custom_p4(alpha, beta, gamma):
        return p4(alpha, beta, gamma)

    settings = dict(power=4, seed=1)
    with pytest.raises(ValueError, match="increase power"):
        average("gamma", vortex_model, custom_p4, **settings)
    coarse = average("gamma", vortex_model, custom_p4, normalization_tol=0.1, **settings)
    # The corresponding built-in density has analytically known mass one.
    known = average("gamma", vortex_model, p4, **settings)
    assert_allclose(coarse, known)
    assert np.all(np.isfinite(average("gamma", vortex_model, custom_p4, power=12, seed=1)))


@pytest.mark.parametrize("kind", ["gamma", "field", "volume"])
@pytest.mark.parametrize("distribution", ["uniform", "hemisphere", "p4", "compensated"])
def test_analytically_normalized_builtin_densities_allow_coarse_sampling(vortex_model, kind, distribution):
    result = average(kind, vortex_model, OrientationDistribution(distribution), power=4, seed=1)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("kind", ["gamma", "field", "volume"])
def test_uniform_function_and_default_remain_identical(vortex_model, kind):
    assert_allclose(average(kind, vortex_model, uniform_psi), average(kind, vortex_model, None))


def test_custom_subclass_cannot_bypass_the_normalization_check(vortex_model):
    class DoubledUniform(OrientationDistribution):
        def __call__(self, alpha, beta, gamma):
            return 2 * super().__call__(alpha, beta, gamma)

    with pytest.raises(ValueError, match="sampled Haar integral"):
        average("gamma", vortex_model, DoubledUniform("uniform"))


@pytest.mark.parametrize("kind", ["gamma", "field", "volume"])
@pytest.mark.parametrize("tolerance", [np.nan, np.inf, -np.inf, -0.1, [0.01]])
def test_normalization_tolerance_must_be_finite_nonnegative_scalar(vortex_model, kind, tolerance):
    with pytest.raises(ValueError, match="normalization_tol"):
        average(kind, vortex_model, None, normalization_tol=tolerance)
