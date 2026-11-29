"""Small numerical regressions; no large-load or memory benchmarks."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from python.models import Model, OrientationDistribution, zyzMat
from python.models import local_affine_model as local
from python.models import global_affine_model as global_model
from python.models.gamma_tensor import gamma_tensor
from python.models.gamma_tensor_avg import (
    gamma_spectra, gamma_tensor_avg_analytical, gamma_tensor_avg_sobol,
    gamma_tensor_avg_vortex_analytical,
)
from python.models.global_affine_model_avg import (
    affine_magnetization_avg_analytical, affine_magnetization_avg_sobol,
    average_magnetization_analytical, average_magnetization_sobol,
)
from python.models.G_tensor_avg import G_tensor_avg, G_tensor_avg_analytical, G_tensor_avg_from_spectra
from python.models.SANS_cross_sections_basic import (
    basic_cross_sections, basic_cross_sections_analytical, basic_cross_sections_from_spectra,
)
from python.models.SANS_cross_sections_derived import derived_cross_sections
from python.models.SANS_detector_grid import detector_grid
from python.models.real_space_grid import real_space_grid


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", ["q", "m0", "m1", "R"])
def test_direct_fourier_and_tensor_functions_reject_nonfinite_inputs(vortex_model, invalid, name):
    q = np.array([0.0, 0.4, 0.8])
    m0, m1, R = vortex_model.m0.copy(), vortex_model.m1.copy(), vortex_model.R
    if name == "q":
        q[1] = invalid
    elif name == "m0":
        m0[0] = invalid
    elif name == "m1":
        m1[0, 0] = invalid
    else:
        R = invalid

    calls = [
        lambda: local.affine_magnetization_fourier(q, m0, m1, R),
        lambda: global_model.affine_magnetization_fourier(q, m0, m1, R, 0.2, 0.4, 0.6),
        lambda: gamma_tensor(q, m0, m1, R, 0.2, 0.4, 0.6),
        lambda: gamma_spectra(np.linalg.norm(q), m0, m1, R),
        lambda: gamma_tensor_avg_analytical(q, m0, m1, R),
        lambda: gamma_tensor_avg_vortex_analytical(q, m0, m1, R),
        lambda: gamma_tensor_avg_sobol(q, m0, m1, R, power=2),
        lambda: G_tensor_avg_analytical(q, m0, m1, R),
        lambda: basic_cross_sections_analytical(q, m0, m1, R),
    ]
    if name != "q":
        calls += [
            lambda: Model(m0, m1, R),
            lambda: local.affine_magnetization(q, m0, m1, R),
            lambda: affine_magnetization_avg_analytical(q, m0, m1, R),
            lambda: affine_magnetization_avg_sobol(q, m0, m1, R, power=2),
            lambda: average_magnetization_analytical(m0, m1, R),
            lambda: average_magnetization_sobol(m0, m1, R, power=2),
        ]
    for call in calls:
        with np.errstate(all="raise"), pytest.raises(ValueError, match=name):
            call()


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_positions_and_form_factor_arguments_are_rejected(affine_model, invalid):
    m = affine_model
    positions = np.array([[0.0, invalid, 0.1]])
    for call in (
        lambda: local.affine_magnetization(positions, m.m0, m.m1, m.R),
        lambda: global_model.affine_magnetization(positions, m.m0, m.m1, m.R, 0.1, 0.2, 0.3),
        lambda: affine_magnetization_avg_analytical(positions, m.m0, m.m1, m.R),
        lambda: affine_magnetization_avg_sobol(positions, m.m0, m.m1, m.R, power=2),
    ):
        with np.errstate(all="raise"), pytest.raises(ValueError, match="x must be finite"):
            call()
    for form_factor in (local.F, local.F_u):
        with np.errstate(all="raise"), pytest.raises(ValueError, match="u must be finite"):
            form_factor([0.0, invalid])
    for angle in range(3):
        angles = [0.1, 0.2, 0.3]
        angles[angle] = invalid
        with np.errstate(all="raise"), pytest.raises(ValueError, match="must be finite"):
            zyzMat(*angles)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_projection_and_contractions_reject_nonfinite_tensors(invalid):
    q = [0.0, 0.4, 0.8]
    tensor = np.eye(3, dtype=complex)
    tensor[0, 1] = complex(0.1, invalid)
    with pytest.raises(ValueError, match="Gamma must be finite"):
        G_tensor_avg(q, tensor)
    with pytest.raises(ValueError, match="G must be finite"):
        basic_cross_sections(tensor)
    for name in ("gamma_perp", "gamma_cross", "K"):
        arguments = dict(gamma_perp=1.0, gamma_cross=0.1, K=1.0)
        arguments[name] = invalid
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            basic_cross_sections_from_spectra(q, **arguments)
        if name != "K":
            arguments.pop("K")
            with pytest.raises(ValueError, match=f"{name} must be finite"):
                G_tensor_avg_from_spectra(q, **arguments)
    with pytest.raises(ValueError, match="K must be finite"):
        basic_cross_sections(np.eye(3), K=invalid)
    for name in ("I_M", "I_P", "I_chi", "I_N", "I_NM"):
        basic = dict(I_M=2.0, I_P=0.3, I_chi=0.1)
        nuclear = dict(I_N=0.0, I_NM=0.0)
        (basic if name in basic else nuclear)[name] = invalid
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            derived_cross_sections(basic, **nuclear)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_grid_axes_reject_nonfinite_inputs(invalid):
    with pytest.raises(ValueError, match="q must be a finite"):
        detector_grid([0.5, invalid], [0.0])
    with pytest.raises(ValueError, match="theta must be a finite"):
        detector_grid([0.5], [0.0, invalid])
    with pytest.raises(ValueError, match="x must be a finite"):
        real_space_grid([0.0, invalid], [0.0], [0.0], 1.0)


@pytest.mark.parametrize("weight", [np.nan, np.inf, -np.inf, -0.1, 1j, 0.0])
def test_sobol_averages_reject_invalid_density_weights(affine_model, weight):
    m = affine_model
    settings = dict(psi=lambda alpha, beta, gamma: weight, power=3)
    for call in (
        lambda: gamma_tensor_avg_sobol([0.0, 0.4, 0.8], m.m0, m.m1, m.R, **settings),
        lambda: affine_magnetization_avg_sobol([0.1, 0.0, 0.2], m.m0, m.m1, m.R, **settings),
        lambda: average_magnetization_sobol(m.m0, m.m1, m.R, **settings),
    ):
        with pytest.raises(ValueError, match="psi"):
            call()


@pytest.mark.parametrize("name, invalid", [
    ("power", value) for value in (np.nan, np.inf, -np.inf, -1, 1.5, True)
] + [
    ("batch_size", value) for value in (np.nan, np.inf, -np.inf, 0, -1, 1.5, True)
])
def test_sobol_counts_fail_clearly_before_sampling(affine_model, name, invalid):
    m = affine_model
    settings = dict(power=3, batch_size=4)
    settings[name] = invalid
    for call in (
        lambda: gamma_tensor_avg_sobol([0.0, 0.4, 0.8], m.m0, m.m1, m.R, **settings),
        lambda: affine_magnetization_avg_sobol([0.1, 0.0, 0.2], m.m0, m.m1, m.R, **settings),
        lambda: average_magnetization_sobol(m.m0, m.m1, m.R, **settings),
    ):
        with pytest.raises(ValueError, match=f"{name} must be an integer"):
            call()


@pytest.mark.parametrize("distribution", ["uniform", "hemisphere", "p4", "compensated"])
def test_tensor_and_magnetization_averages_are_independent_of_batch_size(affine_model, distribution):
    m = affine_model
    q = np.array([[0.0, 0.0, 0.7], [0.6, 0.8, 0.0]])
    positions = np.array([[0.0, 0.0, 0.0], [0.1, -0.2, 0.3]])
    settings = dict(power=8, seed=2, psi=OrientationDistribution(distribution))
    calls = (
        lambda batch: gamma_tensor_avg_sobol(q, m.m0, m.m1, m.R, batch_size=batch, **settings),
        lambda batch: affine_magnetization_avg_sobol(positions, m.m0, m.m1, m.R, batch_size=batch, **settings),
        lambda batch: average_magnetization_sobol(m.m0, m.m1, m.R, batch_size=batch, **settings),
    )
    for call in calls:
        reference = call(256)
        # One sample per batch, nondividing partitions, and a batch larger
        # than the entire sequence exercise the different loop boundaries.
        for batch in (1, 31, 127, 512):
            assert_allclose(call(batch), reference, atol=2e-14, rtol=2e-13)


@pytest.mark.parametrize("case", ["affine_uniform", "vortex_hemisphere"])
def test_small_sobol_convergence_against_analytical_tensor_and_spin_flip(
    affine_model, vortex_model, case,
):
    m = affine_model if case == "affine_uniform" else vortex_model
    psi = None if case == "affine_uniform" else OrientationDistribution("hemisphere")
    q = np.array([[0.0, 0.0, 0.7], [0.6, 0.8, 0.0]])
    reference = (
        gamma_tensor_avg_analytical(q, m.m0, m.m1, m.R)
        if case == "affine_uniform" else
        gamma_tensor_avg_vortex_analytical(q, m.m0, m.m1, m.R, distribution="hemisphere")
    )

    def spin_flip(tensor):
        basic = basic_cross_sections(G_tensor_avg(q, tensor))
        return derived_cross_sections(basic)["I_sf"]

    reference_sf = spin_flip(reference)
    mean_errors = []
    for power in (8, 11, 14):
        errors = []
        for seed in (0, 1, 2):
            numerical = gamma_tensor_avg_sobol(
                q, m.m0, m.m1, m.R, psi=psi, power=power, seed=seed, batch_size=127,
            )
            errors.append([
                np.linalg.norm(numerical - reference) / np.linalg.norm(reference),
                np.linalg.norm(spin_flip(numerical) - reference_sf) / np.linalg.norm(reference_sf),
            ])
        mean_errors.append(np.mean(errors, axis=0))
    mean_errors = np.asarray(mean_errors)
    assert np.all(np.isfinite(mean_errors))
    # Check final accuracy and a substantial aggregate improvement. There
    # is no requirement of monotonic error reduction for each seed or point.
    assert np.all(mean_errors[-1] < 1e-3), mean_errors
    assert np.all(mean_errors[-1] < 0.15 * mean_errors[0]), mean_errors
