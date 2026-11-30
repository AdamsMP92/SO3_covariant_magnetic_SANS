"""Generate affine-model data and SANS cross sections in one HDF5 file."""

from pathlib import Path

import h5py
import numpy as np

from .initialize_data import initialize_hdf5
from .add_magnetization_data import add_magnetization_data
from .add_average_magnetization_data import add_average_magnetization_data
from .add_average_gamma_tensor_data import add_average_gamma_tensor_data
from .add_average_G_tensor_data import add_average_G_tensor_data
from .add_SANS_cross_sections_data import add_SANS_cross_sections_data


def gen_data(
    model, filename, q, theta, *, grid_points=21, power=14, seed=0, batch_size=1024,
    skip_existing=False,
):
    """Run the available data-generation steps in order and return filename.

    q and theta specify the detector axes; grid_points sets the number of
    real-space points per axis before the sphere cut. Both QMC steps use
    the supplied power, seed and batch_size. The output file must be new
    unless skip_existing=True, which checks an existing file before skipping.
    New runs set generation_complete=False before the numerical steps and
    True only after every step has finished writing. Interrupted files are
    preserved for inspection; they are never automatically resumed or replaced.
    Older files without a marker must contain all expected main groups and
    final SANS datasets. These structural checks do not validate array values.
    """
    if skip_existing and Path(filename).is_file():
        _validate_existing_file(filename)
        print(f"Data already generated: {filename}")
        return filename

    initialize_hdf5(model, filename)
    _set_generation_complete(filename, False)
    add_magnetization_data(filename, grid_points=grid_points)
    add_average_magnetization_data(
        filename, power=power, seed=seed, batch_size=batch_size,
    )
    add_average_gamma_tensor_data(
        filename, q, theta, power=power, seed=seed, batch_size=batch_size,
    )
    add_average_G_tensor_data(filename)
    add_SANS_cross_sections_data(filename)
    _set_generation_complete(filename, True)
    return filename


def _set_generation_complete(filename, complete):
    with h5py.File(filename, "r+") as handle:
        handle.attrs.modify("generation_complete", complete)
        handle.flush()


def _validate_existing_file(filename):
    prefix = f"Cannot skip existing HDF5 file '{filename}'"
    unchanged = "The file was not modified or regenerated."
    try:
        with h5py.File(filename, "r") as handle:
            missing = [
                name for name in (
                    "model", "real_space", "detector", "average_magnetization",
                    "average_gamma_tensor", "average_G_tensor", "SANS_cross_sections",
                )
                if not isinstance(handle.get(name), h5py.Group)
            ]
            if missing:
                raise ValueError(
                    f"{prefix}: missing or invalid required groups: "
                    f"{', '.join(missing)}. {unchanged}"
                )
            if "generation_complete" in handle.attrs:
                complete = handle.attrs["generation_complete"]
                if not isinstance(complete, (bool, np.bool_)) or not complete:
                    raise ValueError(
                        f"{prefix}: generation_complete is not True; generation "
                        f"was interrupted or did not finish. {unchanged}"
                    )

            # Older bundled files have no completion marker. Check the final
            # write's datasets as well, rather than accepting an empty group.
            # This also detects missing final datasets in marked files.
            missing = _missing_sans_datasets(handle)
            if missing:
                raise ValueError(
                    f"{prefix}: missing or invalid final SANS datasets: "
                    f"{', '.join(missing)}. {unchanged}"
                )
    except (OSError, KeyError, RuntimeError) as error:
        raise ValueError(
            f"{prefix}: it cannot be read as HDF5 ({error}). {unchanged}"
        ) from error


def _missing_sans_datasets(handle):
    paths = [f"SANS_cross_sections/parameters/{name}" for name in ("P", "K", "I_N", "I_NM")]
    methods = ("qmc", "analytical") if "analytical" in handle["average_G_tensor"] else ("qmc",)
    for method in methods:
        for family, names in (
            ("basic", ("I_M", "I_P", "I_chi")),
            ("derived", ("I_sf", "I_pp", "I_mm", "I_pm", "I_mp", "I_plus", "I_minus", "I_unp")),
        ):
            paths.extend(f"SANS_cross_sections/{method}/{family}/{name}" for name in names)
    return [path for path in paths if not isinstance(handle.get(path), h5py.Dataset)]
