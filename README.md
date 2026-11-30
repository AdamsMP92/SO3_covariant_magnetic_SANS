# SO(3)-covariant magnetic SANS

A forward pipeline for a sphere-supported affine magnetization model:

```text
Model(m0, m1, R, psi)
  -> global Fourier magnetization
  -> orientation-averaged Gamma
  -> transverse projection G
  -> basic and derived SANS cross sections
```

Each generated MaMMoS HDF5 file contains the model, its local real-space field,
the averaged magnetization, and the forward chain on a common detector grid.
QMC provides the numerical branch. Known cases also receive an analytical
branch, including the three radial Gamma spectra where applicable.

## Project status

| Description | Badge |
| --- | --- |
| Tests on `main` | [![Tests](https://github.com/AdamsMP92/SO3_covariant_magnetic_SANS/actions/workflows/tests.yml/badge.svg?branch=main&event=push)](https://github.com/AdamsMP92/SO3_covariant_magnetic_SANS/actions/workflows/tests.yml?query=branch%3Amain) |
| Interactive notebook | [![Launch Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AdamsMP92/SO3_covariant_magnetic_SANS/main?urlpath=lab/tree/notebooks/inspect_data.ipynb) |
| Latest GitHub release | [![GitHub release](https://img.shields.io/github/v/release/AdamsMP92/SO3_covariant_magnetic_SANS)](https://github.com/AdamsMP92/SO3_covariant_magnetic_SANS/releases/latest) |
| Archived release on Zenodo (v1.4) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24326646.svg)](https://doi.org/10.5281/zenodo.24326646) |
| Python version | [![Python 3.11](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)](pixi.toml) |
| License | [![MIT license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) |

## Run the case studies and figures

Use Pixi **0.83.0 or newer**; the GitHub Actions workflow tests with **0.83.0**.
The five HDF5 datasets are included in [`output/data/`](output/data/), ready
for the figures and notebook. Install the locked environment and run commands
from the repository root:

```sh
pixi install --locked
pixi run --locked test
pixi run fig1
pixi run fig2
```

`mammos-entity` is installed from its upstream `main` branch. `pixi.lock`
records the exact commit used by Pixi. Run `pixi update mammos-entity`
to select a newer upstream commit, then rerun `pixi run --locked test`.

To generate missing datasets, run `pixi run data` for both case studies
sequentially, or `pixi run data1` and `pixi run data2` individually:

- Case study 1: the same axial linear vortex with uniform, hemisphere and P4
  orientations, saved as `output/data/case_study1_1.h5` through `_3.h5`.
- Case study 2: a displaced circular and a centered elliptic vortex with
  uniform orientations, saved as `output/data/case_study2_1.h5` and `_2.h5`.

`data`, `data1` and `data2` skip existing HDF5 files with a
`Data already generated: ...` message and generate only missing files.
Before skipping, they check that the file opens as HDF5 and contains the expected
main groups and final SANS datasets. New files must also carry the completion
marker described below. Unreadable or incomplete files stop the run with an error naming
the file; they are not overwritten or regenerated. Figure commands read the HDF5 files and use
their analytical branch; they do not trigger data generation. They save
`output/fig1.png` and `output/fig2.png`, with accompanying JSON reports.
All paper-figure panels use `paperfig`.

The figure modules accept `--data-dir` and `--output-dir`, for example:

```sh
pixi run fig2 --data-dir output/data --output-dir output
pixi run notebook
```

The notebook reads the file selected by its `path` variable. `pixi run check`
is an alias for the test suite.

`pixi run notebook-test` executes every code cell with a fresh Python kernel
and offscreen rendering, using the bundled HDF5 data. The notebook CI job
runs this after pytest on pushes and pull requests. Both jobs cover `linux-64`
(Ubuntu) and `osx-arm64` (macOS ARM64); executed notebooks are retained as
separate artifacts per platform for seven days. The local output is
`output/ci/inspect_data.executed.ipynb`; the source notebook is unchanged.
This checks Python execution, including PyVista/Trame, rather than frontend
JavaScript rendering in VS Code or JupyterLab.

## Run the notebook on Binder

[Open the notebook on Binder](https://mybinder.org/v2/gh/AdamsMP92/SO3_covariant_magnetic_SANS/main?urlpath=lab/tree/notebooks/inspect_data.ipynb).

Binder installs the packages in `.binder/environment.yml`, registers the
notebook kernel, and uses the HDF5 datasets included in the repository;
no data generation is needed during the image build. The PyVista view uses off-screen
rendering and Jupyter's server proxy to display the interactive scene.
Binder resolves `mammos-entity` from upstream `main` when building its image.

## Python API and incremental export

```python
from pathlib import Path
import numpy as np
import mammos_entity as me

from python.models import Model, OrientationDistribution
from python.generate_data import gen_data

model = Model(
    m0=[0, 0, 1],
    m1=[[0, -7, 0], [7, 0, 0], [0, 0, 0]],
    R=1,
    psi=OrientationDistribution("p4", epsilon=0.9),
)
filename = Path("output/data/p4_example.h5")
filename.parent.mkdir(parents=True, exist_ok=True)
q = np.linspace(0.05, 5, 8) / model.R
theta = np.linspace(-np.pi, np.pi, 12, endpoint=False)
gen_data(model, filename, q, theta, grid_points=9, power=12, seed=0)

data = me.from_hdf5(filename)
gamma_xy = data["average_gamma_tensor"]["qmc"]["xy"].value
spin_flip = data["SANS_cross_sections"]["analytical"]["derived"]["I_sf"].value
```

`gen_data` returns the filename. By default, an existing file raises
`FileExistsError`; pass `skip_existing=True` to check and skip it instead,
as the case-study commands do. The check covers HDF5 readability, main groups,
final SANS datasets and the completion marker when present, not array values
or agreement with the requested model and sampling
parameters. Parameter changes require a new filename or explicitly moving
the previous file aside. For a new file it calls these functions in order, each from
the corresponding module in `python.generate_data`:

1. `initialize_hdf5(model, filename)` creates the file and stores the model.
2. `add_magnetization_data(filename, grid_points=...)` stores coordinates and
   the local magnetization.
3. `add_average_magnetization_data(filename, power=..., seed=..., batch_size=...)`
   stores the averaged global field and volume mean.
4. `add_average_gamma_tensor_data(filename, q, theta, power=..., seed=..., batch_size=...)`
   stores the detector grid and averaged Gamma.
5. `add_average_G_tensor_data(filename)` projects the stored Gamma.
6. `add_SANS_cross_sections_data(filename)` evaluates the stored G, or the
   analytical spectra when available.

Each step reads its model and existing results from the HDF5 file and refuses
to replace a group that already exists. Writes are incremental: if a later
step fails, earlier groups remain available for inspection or continuation.
The orientation density is specified once in the model.

`gen_data` sets the root HDF5 attribute `generation_complete=False` after
initialization and flushes it before starting the numerical steps. Only after
all steps have finished writing is it changed to `True` and flushed again.
An interruption leaves an incomplete file; rerunning the case study stops
without modifying, regenerating or automatically resuming it. Earlier files
without this attribute, including the bundled datasets and files assembled
through the incremental API, remain readable and may be skipped only if the
required main groups and final SANS datasets exist. No marker is added to
those files during the check. The marker records successful pipeline completion;
it is not a guarantee against filesystem failure or later data corruption.

## Model and analytical cases

`Model` stores real `m0` of shape `(3,)`, real `m1` of shape `(3, 3)`, a positive
sphere radius `R`, and a callable `psi(alpha, beta, gamma)`.

Named densities are `"uniform"` (the default), `"hemisphere"`, `"p4"` and
`"compensated"`, relative to the normalized SO(3) Haar measure. P4 defaults to
epsilon=0.9; use `OrientationDistribution("p4", epsilon=...)` to choose another
coefficient with `abs(epsilon) <= 1`.

Custom densities must be importable Python functions, already normalized to
`integral psi dQ = 1`. The file stores their module and qualified name; that
module must remain available to reload the model. Their code and sampled
orientation weights are not embedded. Custom densities use QMC and are not
automatically assigned an analytical case.

The Sobol functions check the sampled Haar integral of a custom density,
`mean(psi)`, against 1 with absolute `normalization_tol=1e-3` (configurable
on the three Sobol averaging functions). A failed check raises `ValueError`;
normalize the density or increase `power` if sampling is insufficient.
This is a numerical plausibility check, not a proof of normalization.
The weights are never automatically renormalized. Built-in densities are
normalized analytically and do not need this sampled check.

Analytical first moments exist for all four named densities. Analytical Gamma,
G and SANS channels are available for:

- Any affine model with the uniform density.
- An axial linear vortex with hemisphere, P4 or compensated density.

The compensated vortex has an anisotropic analytical tensor without three
radial spectra. Uniform affine models and hemisphere/P4 axial vortices also
store `perpendicular`, `parallel` and `cross` spectra. Only the perpendicular
and cross spectra enter G and the purely magnetic SANS cross sections.
Unsupported analytical branches are omitted.

The spatial volume integral of an affine field over the centered sphere is
exact. Routine generation therefore uses only a 3D Sobol orientation average
for the QMC volume mean. The independent 6D orientation/volume integration in
`python/models/global_affine_model_avg.py` is retained as a reference benchmark
and is not run or exported by the generation pipeline.

## Saved data

```text
model/
  m0, m1, R
  psi/                       name and parameters, or custom module/qualname
real_space/
  x, y, z, mx, my, mz         local body-frame field after the sphere cut
average_magnetization/
  qmc/                       mx, my, mz at the stored positions; volume_mean
  analytical/                same quantities, where available
detector/
  q_axis, theta_axis          one-dimensional point axes
  q, theta, qy, qz            two-dimensional point arrays
average_gamma_tensor/
  qmc/                       all nine complex components xx through zz
  analytical/                same components, where available
    spectra/                 perpendicular, parallel, cross, where applicable
average_G_tensor/
  qmc/                       all nine complex components
  analytical/                same components, where available
SANS_cross_sections/
  parameters/                P, K, I_N, I_NM
  qmc/
    basic/                   I_M, I_P, I_chi
    derived/                 I_sf, I_pp, I_mm, I_pm, I_mp, I_plus, I_minus, I_unp
  analytical/                basic and derived channels, where available
```

Numerical entities retain their ontology label, unit and description. QMC
settings `power`, `seed` and `batch_size` are HDF5 attributes of the respective
QMC groups. The sample count is `2**power`.

Detector arrays and tensor components have shape `(n_theta, n_q)`. The beam
is along x, with `qx=0`, `qy=q*sin(theta)` and `qz=q*cos(theta)`. Theta is in
radians from +z towards +y. Detector q values are positive because the
transverse projection needs a direction. There are no bin-edge arrays.
The figure code repeats the first angular row to close the periodic circle
for display; the stored point grid remains unchanged.

`real_space_grid(x, y, z, R)` constructs coordinates only. Its regular variant
uses `np.linspace(-R, R, grid_points)` along each axis and keeps points with
`x*x+y*y+z*z <= R*R`, including surface points within floating-point roundoff.
`add_magnetization_data` evaluates the local field at those positions and
stores the six one-dimensional arrays shown above.

Data use dimensionless coordinates and coefficients, with `F(0)=1`. To obtain
the unitary Fourier amplitude, multiply the stored normalized amplitude by
`V_s/(2*pi)**1.5`; Gamma and G acquire the square of that factor. Generation
currently fixes `P=e_z`, `K=1` and `I_N=I_NM=0`, recorded under
`SANS_cross_sections/parameters`. Display color normalizations are applied by
the figures.

## Source layout

- `python/models/`: local/global models, rotation, averages, projection,
  cross sections and coordinate grids.
- `python/generate_data/`: incremental MaMMoS HDF5 generation.
- `python/case_studies/`: the model parameters and sampling for the two figures.
- `python/paper_figures/`: paperfig figures reading the analytical HDF5 branch.
- `tests/`: numerical/analytical comparisons, independent reference calculations,
  HDF5 roundtrips, figure-data integration, nonfinite-input rejection, batch
  invariance and small Sobol convergence checks against analytical references.

The five HDF5 datasets under `output/data/` are tracked in Git. The Pixi
environment and Python runtime artifacts are excluded.
