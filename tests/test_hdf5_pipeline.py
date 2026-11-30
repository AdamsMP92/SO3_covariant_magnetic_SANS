"""Exercise real MaMMoS files, branch selection and sequential postprocessing."""

from importlib import import_module

import h5py
import mammos_entity as me
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.stats import qmc

from python.generate_data.gen_data import gen_data
from python.generate_data.initialize_data import initialize_hdf5
from python.generate_data.load_model import load_model
from python.generate_data.add_magnetization_data import add_magnetization_data
from python.generate_data.add_average_gamma_tensor_data import add_average_gamma_tensor_data
from python.generate_data.add_average_G_tensor_data import add_average_G_tensor_data
from python.generate_data.add_SANS_cross_sections_data import add_SANS_cross_sections_data
from python.models import Model, OrientationDistribution


def custom_density(alpha, beta, gamma):
    """Importable normalized density without a registered analytical branch."""
    return 1 + 0.3 * np.cos(beta)


def read_tensor(branch):
    return np.stack([
        np.stack([branch[first + second].value for second in "xyz"], axis=-1)
        for first in "xyz"
    ], axis=-2)


@pytest.mark.parametrize("distribution", ["uniform", "hemisphere", "p4", "compensated", "custom"])
def test_complete_pipeline_roundtrip(tmp_path, monkeypatch, vortex_model, distribution):
    model = vortex_model
    model.psi = custom_density if distribution == "custom" else OrientationDistribution(distribution)
    filename = tmp_path / "model.h5"
    q = np.array([0.4, 1.2])
    theta = np.array([-np.pi, 0.0, np.pi / 2])

    # The volume mean must use the exact spatial integral and 3D orientation
    # sampling, not the retained six-dimensional reference benchmark.
    dimensions = []
    original_sobol = qmc.Sobol

    def record_sobol(*args, **kwargs):
        dimensions.append(kwargs["d"])
        return original_sobol(*args, **kwargs)

    monkeypatch.setattr(qmc, "Sobol", record_sobol)
    assert gen_data(model, filename, q, theta, grid_points=3, power=13, seed=0, batch_size=256) == filename
    assert dimensions == [3, 3, 3]

    data = me.from_hdf5(filename)
    assert {name for name, _ in data} == {
        "model", "real_space", "detector", "average_magnetization",
        "average_gamma_tensor", "average_G_tensor", "SANS_cross_sections",
    }
    assert_array_equal(data["model"]["m0"].value, model.m0)
    assert_array_equal(data["model"]["m1"].value, model.m1)
    assert data["model"]["R"].value == model.R
    assert data["model"]["psi"]["name"] == distribution
    real = data["real_space"]
    assert {name for name, _ in real} == {"x", "y", "z", "mx", "my", "mz"}
    assert all(item.value.shape == (7,) for _, item in real)
    assert_allclose(real["mx"].value, -7 * real["y"].value)
    assert_allclose(real["my"].value, 7 * real["x"].value)
    assert_allclose(real["mz"].value, 1)
    assert real["mx"].description
    assert real["mx"].q.unit.is_equivalent(1)
    assert_array_equal(data["detector"]["q_axis"].value, q)
    assert_array_equal(data["detector"]["theta_axis"].value, theta)

    expected_methods = {"qmc"} if distribution == "custom" else {"qmc", "analytical"}
    for group in ("average_gamma_tensor", "average_G_tensor", "average_magnetization"):
        assert {name for name, _ in data[group]} == expected_methods
    direction = np.stack([
        np.zeros((3, 2)), data["detector"]["qy"].value, data["detector"]["qz"].value,
    ], axis=-1)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    for method in expected_methods:
        for group in ("average_gamma_tensor", "average_G_tensor"):
            tensor = read_tensor(data[group][method])
            assert tensor.shape == (3, 2, 3, 3)
            assert np.iscomplexobj(tensor)
            assert_allclose(tensor, tensor.conj().swapaxes(-1, -2), atol=1e-14)
            assert np.linalg.eigvalsh(tensor).min() >= -1e-12
        G = read_tensor(data["average_G_tensor"][method])
        assert_allclose((G @ direction[..., None])[..., 0], 0, atol=1e-14)
        mean = data["average_magnetization"][method]
        for component in ("mx", "my", "mz"):
            assert mean[component].value.shape == (7,)
        assert mean["volume_mean"].value.shape == (3,)
        scattering = data["SANS_cross_sections"][method]
        for family in ("basic", "derived"):
            for _, channel in scattering[family]:
                assert channel.value.shape == (3, 2)
                assert np.isfinite(channel.value).all()
        assert_allclose(scattering["basic"]["I_M"].value, np.trace(G, axis1=-2, axis2=-1).real)
        assert_allclose(scattering["derived"]["I_unp"].value, scattering["basic"]["I_M"].value)

    if distribution != "custom":
        for group in ("average_gamma_tensor", "average_G_tensor"):
            assert_allclose(read_tensor(data[group]["qmc"]), read_tensor(data[group]["analytical"]), atol=5e-3, rtol=0)
        expected_mean = [0, 0, 0.5] if distribution == "hemisphere" else [0, 0, 0]
        assert_allclose(data["average_magnetization"]["analytical"]["volume_mean"].value, expected_mean)
        assert_allclose(data["average_magnetization"]["qmc"]["volume_mean"].value, expected_mean, atol=1e-3)
        analytical = data["average_gamma_tensor"]["analytical"]
        assert ("spectra" in analytical) == (distribution != "compensated")
        if "spectra" in analytical:
            assert {name for name, _ in analytical["spectra"]} == {"perpendicular", "parallel", "cross"}
            assert all(item.value.shape == (2,) for _, item in analytical["spectra"])

    with h5py.File(filename) as handle:
        assert handle.attrs["generation_complete"] == np.bool_(True)
        loaded = load_model(handle)
        assert_allclose(loaded.psi(0.2, 0.7, -0.4), model.psi(0.2, 0.7, -0.4))
        assert handle["real_space"].attrs["grid_points_per_axis"] == 3
        assert handle["average_gamma_tensor/qmc"].attrs["power"] == 13
        assert handle["average_gamma_tensor/qmc"].attrs["seed"] == 0


def test_p4_parameter_survives_model_serialization(tmp_path, affine_model):
    affine_model.psi = OrientationDistribution("p4", epsilon=-0.6)
    filename = tmp_path / "p4.h5"
    initialize_hdf5(affine_model, filename)
    with h5py.File(filename) as handle:
        loaded = load_model(handle)
    assert loaded.psi.name == "p4"
    assert loaded.psi.epsilon == -0.6


def test_existing_file_and_real_space_are_not_overwritten(tmp_path, vortex_model):
    filename = tmp_path / "existing.h5"
    initialize_hdf5(vortex_model, filename)
    add_magnetization_data(filename, grid_points=3)
    original = filename.read_bytes()
    with pytest.raises(FileExistsError):
        initialize_hdf5(vortex_model, filename)
    with pytest.raises(ValueError, match="already contains real_space"):
        add_magnetization_data(filename, grid_points=5)
    assert filename.read_bytes() == original


def test_postprocessing_consumes_the_stored_tensors(tmp_path, vortex_model):
    filename = tmp_path / "stages.h5"
    initialize_hdf5(vortex_model, filename)
    theta = np.array([0.0, np.pi / 3])
    add_average_gamma_tensor_data(filename, [0.5], theta, power=4, seed=0, batch_size=8)
    with h5py.File(filename, "r+") as handle:
        del handle["average_gamma_tensor/analytical"]
        for name in handle["average_gamma_tensor/qmc"]:
            handle[f"average_gamma_tensor/qmc/{name}"][...] = {"xx": 4, "yy": 1}.get(name, 0)
    projected = add_average_G_tensor_data(filename)
    assert_allclose(projected["qmc"]["xx"].value, 4)
    assert_allclose(projected["qmc"]["zz"].value[:, 0], (np.sin(theta) * np.cos(theta))**2, atol=1e-15)
    with h5py.File(filename, "r+") as handle:
        del handle["average_gamma_tensor"]
        for name in handle["average_G_tensor/qmc"]:
            handle[f"average_G_tensor/qmc/{name}"][...] = {"xx": 4, "yy": 2, "zz": 1}.get(name, 0)
    scattering = add_SANS_cross_sections_data(filename)
    assert_allclose(scattering["qmc"]["derived"]["I_sf"].value, 6)
    assert_allclose(scattering["qmc"]["derived"]["I_unp"].value, 7)


def test_non_importable_density_fails_before_creating_file(tmp_path, vortex_model):
    filename = tmp_path / "lambda.h5"
    vortex_model.psi = lambda alpha, beta, gamma: 1.0
    with pytest.raises(ValueError, match="cannot be imported"):
        initialize_hdf5(vortex_model, filename)
    assert not filename.exists()


@pytest.fixture
def complete_data_file(tmp_path, vortex_model):
    filename = tmp_path / "complete.h5"
    gen_data(vortex_model, filename, [0.5], [0.0], grid_points=3,
             power=4, seed=0, batch_size=8)
    return filename


@pytest.mark.parametrize("as_string", [False, True])
def test_gen_data_skips_existing_file_without_starting_generation(
    complete_data_file, monkeypatch, capsys, vortex_model, as_string,
):
    path = complete_data_file
    original = path.read_bytes()
    original_mtime = path.stat().st_mtime_ns
    generation = import_module("python.generate_data.gen_data")

    def unexpected_generation(*args, **kwargs):
        pytest.fail("An existing file must be skipped before generation starts.")

    monkeypatch.setattr(generation, "initialize_hdf5", unexpected_generation)
    filename = str(path) if as_string else path
    assert gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True) == filename
    assert capsys.readouterr().out == f"Data already generated: {filename}\n"
    assert path.read_bytes() == original
    assert path.stat().st_mtime_ns == original_mtime


@pytest.mark.parametrize("damage", ["empty", "not_hdf5", "truncated"])
def test_gen_data_rejects_unreadable_existing_file_without_modifying_it(
    tmp_path, capsys, vortex_model, damage,
):
    filename = tmp_path / "damaged.h5"
    if damage == "truncated":
        initialize_hdf5(vortex_model, filename)
        content = filename.read_bytes()
        filename.write_bytes(content[:len(content) // 2])
    else:
        filename.write_bytes(b"" if damage == "empty" else b"Not an HDF5 file.")
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns

    with pytest.raises(ValueError, match="cannot be read as HDF5") as caught:
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)

    assert str(filename) in str(caught.value)
    assert capsys.readouterr().out == ""
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime
    assert list(tmp_path.iterdir()) == [filename]


@pytest.mark.parametrize("group", [
    "model", "real_space", "detector", "average_magnetization",
    "average_gamma_tensor", "average_G_tensor", "SANS_cross_sections",
])
def test_gen_data_rejects_missing_main_group_without_modifying_file(
    complete_data_file, vortex_model, capsys, group,
):
    filename = complete_data_file
    with h5py.File(filename, "r+") as handle:
        del handle[group]
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns

    with pytest.raises(ValueError, match=f"required groups: {group}") as caught:
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)

    assert str(filename) in str(caught.value)
    assert capsys.readouterr().out == ""
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime


def test_gen_data_rejects_dataset_instead_of_main_group(complete_data_file, vortex_model):
    filename = complete_data_file
    with h5py.File(filename, "r+") as handle:
        del handle["real_space"]
        handle.create_dataset("real_space", data=[1.0])
    original = filename.read_bytes()

    with pytest.raises(ValueError, match="required groups: real_space"):
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)

    assert filename.read_bytes() == original


@pytest.mark.parametrize("module_name", ["case_study1", "case_study2"])
def test_case_study_stops_at_damaged_file_without_generating_other_files(
    tmp_path, monkeypatch, module_name,
):
    module = import_module(f"python.case_studies.{module_name}")
    monkeypatch.setattr(module, "__file__", str(tmp_path / "python/case_studies/case.py"))
    output = tmp_path / "output/data"
    output.mkdir(parents=True)
    filename = output / f"{module_name}_1.h5"
    filename.write_bytes(b"Not an HDF5 file.")
    original = filename.read_bytes()

    with pytest.raises(ValueError, match="cannot be read as HDF5"):
        module.main()

    assert list(output.iterdir()) == [filename]
    assert filename.read_bytes() == original


def test_gen_data_skip_existing_generates_missing_file(tmp_path, vortex_model):
    filename = tmp_path / "new.h5"
    gen_data(vortex_model, filename, [0.5], [0.0], grid_points=3,
             power=4, seed=0, batch_size=8, skip_existing=True)
    data = me.from_hdf5(filename)
    assert {name for name, _ in data} == {
        "model", "real_space", "detector", "average_magnetization",
        "average_gamma_tensor", "average_G_tensor", "SANS_cross_sections",
    }
    with pytest.raises(FileExistsError):
        gen_data(vortex_model, filename, [0.5], [0.0])


@pytest.mark.parametrize("stage", [
    "add_magnetization_data", "add_average_magnetization_data",
    "add_average_gamma_tensor_data", "add_average_G_tensor_data",
    "add_SANS_cross_sections_data",
])
@pytest.mark.parametrize("exception", [KeyboardInterrupt, RuntimeError])
def test_interrupted_generation_is_preserved_and_not_skipped(
    tmp_path, monkeypatch, vortex_model, capsys, stage, exception,
):
    generation = import_module("python.generate_data.gen_data")
    filename = tmp_path / "interrupted.h5"

    def interrupt(*args, **kwargs):
        # The incomplete marker must already be on disk before computation.
        with h5py.File(filename, "r") as handle:
            assert handle.attrs["generation_complete"] == np.bool_(False)
        raise exception("Controlled interruption")

    monkeypatch.setattr(generation, stage, interrupt)
    with pytest.raises(exception, match="Controlled interruption"):
        gen_data(vortex_model, filename, [0.5], [0.0], grid_points=3,
                 power=4, seed=0, batch_size=8)

    with h5py.File(filename, "r") as handle:
        assert "model" in handle
        assert handle.attrs["generation_complete"] == np.bool_(False)
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns

    def unexpected_generation(*args, **kwargs):
        pytest.fail("Interrupted data must not be replaced or resumed.")

    monkeypatch.setattr(generation, "initialize_hdf5", unexpected_generation)
    with pytest.raises(ValueError, match="Cannot skip existing HDF5 file"):
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)
    assert capsys.readouterr().out == ""
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("after_write", [False, True])
def test_interruption_in_final_write_cannot_be_mistaken_for_completion(
    tmp_path, monkeypatch, vortex_model, after_write,
):
    filename = tmp_path / "last_write.h5"
    original_writer = me.EntityCollection.to_hdf5

    def interrupted_writer(self, handle, *args, **kwargs):
        if kwargs.get("name") == "SANS_cross_sections":
            if after_write:
                original_writer(self, handle, *args, **kwargs)
            else:
                handle.create_group("SANS_cross_sections")
            raise KeyboardInterrupt("Final write interrupted")
        return original_writer(self, handle, *args, **kwargs)

    monkeypatch.setattr(me.EntityCollection, "to_hdf5", interrupted_writer)
    with pytest.raises(KeyboardInterrupt, match="Final write interrupted"):
        gen_data(vortex_model, filename, [0.5], [0.0], grid_points=3,
                 power=4, seed=0, batch_size=8)
    with h5py.File(filename, "r") as handle:
        # All seven groups exist, even if the final write never finished.
        assert len(handle) == 7
        assert bool(handle["SANS_cross_sections"].keys()) == after_write
        assert handle.attrs["generation_complete"] == np.bool_(False)
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns
    with pytest.raises(ValueError, match="generation_complete is not True"):
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("distribution", ["uniform", "custom"])
def test_complete_legacy_file_without_marker_is_skipped_without_modification(
    tmp_path, vortex_model, distribution,
):
    if distribution == "custom":
        vortex_model.psi = custom_density
    filename = tmp_path / "legacy.h5"
    gen_data(vortex_model, filename, [0.5], [0.0], grid_points=3,
             power=8, seed=0, batch_size=8)
    with h5py.File(filename, "r+") as handle:
        del handle.attrs["generation_complete"]
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns
    assert gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True) == filename
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("marker", [False, 1, "True", [True]])
def test_invalid_completion_marker_is_not_accepted(complete_data_file, vortex_model, marker):
    filename = complete_data_file
    with h5py.File(filename, "r+") as handle:
        del handle.attrs["generation_complete"]
        handle.attrs["generation_complete"] = marker
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns
    with pytest.raises(ValueError, match="generation_complete is not True"):
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime


def test_legacy_file_with_empty_final_group_is_not_accepted(complete_data_file, vortex_model):
    filename = complete_data_file
    with h5py.File(filename, "r+") as handle:
        del handle.attrs["generation_complete"]
        del handle["SANS_cross_sections"]
        handle.create_group("SANS_cross_sections")
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns
    with pytest.raises(ValueError, match="missing or invalid final SANS datasets"):
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("path", [
    "parameters/P", "qmc/basic/I_chi", "analytical/derived/I_unp",
])
@pytest.mark.parametrize("replacement_group", [False, True])
def test_complete_marker_does_not_hide_missing_or_invalid_final_dataset(
    complete_data_file, vortex_model, path, replacement_group,
):
    filename = complete_data_file
    path = f"SANS_cross_sections/{path}"
    with h5py.File(filename, "r+") as handle:
        del handle[path]
        if replacement_group:
            handle.create_group(path)
    original, mtime = filename.read_bytes(), filename.stat().st_mtime_ns
    with pytest.raises(ValueError, match=f"final SANS datasets: {path}"):
        gen_data(vortex_model, filename, [0.5], [0.0], skip_existing=True)
    assert filename.read_bytes() == original
    assert filename.stat().st_mtime_ns == mtime
