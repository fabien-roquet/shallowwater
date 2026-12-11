# Shallow Water Model

**Author:** Fabien Roquet, Department of Marine Sciences, University of Gothenburg.

**Email:** [fabien.roquet@gu.se](mailto:fabien.roquet@gu.se)

An educational Python package for geophysical fluid dynamics and oceanography.
It solves shallow-water equations on a staggered C-grid and includes single-layer,
reduced-gravity, and N-layer models, with scripts and notebooks illustrating waves,
adjustment, wind-driven circulation, and barotropic/baroclinic instability.

The package is distributed on [PyPI](https://pypi.org/project/shallowwater/).
**The current PyPI distribution does not include the multilayer module.**
Install from this source checkout to use the multilayer API and experiments.

The single-layer API remains available. The multilayer API has a **rigid lid by
default**, optional free surface, an optional deep inactive reservoir, and
solid-bottom relief confined to the lowest reference layer. Linearization about
rest and full nonlinear evolution are selectable; a linear-about-rest run does
not include instability of an evolving background current.

Start with [installation](#installation), the [quick start](#quick-start-single-layer),
or the [experiment catalogue](#experiment-catalogue). The printable package guide
is available as [LaTeX source](docs/shallowwater_guide.tex) and
[PDF](docs/shallowwater_guide.pdf).

ChatGPT has been used to assist in developing the code and documentation.

## Repository contents

| Location | Contents |
| --- | --- |
| `src/shallowwater/` | Model parameters, C-grid operators, integration, forcing, diagnostics and plotting. |
| `scripts/` | Twenty numbered experiment families and shared rendering/continuation helpers. |
| `notebooks/` | Numbered experiment notebooks corresponding to the scripts. |
| `labs/` | Five guided laboratory activities, with notebooks and written instructions. |
| `MT1562_python_lab_waves/` | Course installation instructions, student/solution notebooks, example data and lectures. |
| `tests/` | Numerical, physical, API, backend and course-material regression checks. |
| `tools/` | Longer physical validations, performance benchmarks and development tools. |
| `docs/` | Package guide, multilayer equations/API and physical-validation report. |
| `animations/` | Generated GIFs, figures, histories and checkpoints; ignored by git. |

## Installation

Use a source checkout for the full experiment collection and the current
multilayer implementation. Use **Python 3.10 or newer** for the current source
(which uses Python 3.10 union annotations). Package metadata still declares
3.9+, so that lower bound alone is insufficient for this checkout. Select a
Python version compatible with the optional Numba version installed locally.
Run the following from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead.
The declared dependencies are NumPy, Matplotlib, Pillow and Jupyter. Optional
Numba acceleration can be installed with:

```bash
python -m pip install -e ".[numba]"
python -c "import shallowwater; print(shallowwater.backend_info())"
```

The published distribution is available at
[pypi.org/project/shallowwater](https://pypi.org/project/shallowwater/):

```bash
python -m pip install shallowwater
# Optional acceleration:
python -m pip install "shallowwater[numba]"
```

**This PyPI release does not include the multilayer module.** For
`MultilayerParams`, `run_multilayer_model` and experiments 16–20, use the source
checkout and editable installation above. Installing the distribution also does
not create the repository's scripts, notebooks and course files as a working
directory. Developers using uv may use `uv sync` and prefix Python commands with
`uv run`.

Some experiment renderers require **FFmpeg** on PATH; `ffmpeg -version` checks
availability. The basic `animate_eta(...).save("example.gif")` helper can instead
write GIFs with Pillow. Building the guide requires a LaTeX installation with
`latexmk`/`pdflatex`, independently of the Python package.

Select the numerical backend before Python imports the package:

```bash
SHALLOWWATER_USE_NUMBA=0 python your_script.py  # NumPy
SHALLOWWATER_USE_NUMBA=1 python your_script.py  # optional Numba
```

In PowerShell use `$env:SHALLOWWATER_USE_NUMBA = "1"` before the Python command.
Use `backend_info()` to inspect the selected backend. Recalculate time steps
when changing gravity, depth, resolution, currents or dissipation.

## Quick start: single layer

This launches a small Gaussian height disturbance in a closed rotating basin
and saves a GIF. Lengths are metres, times seconds, velocities m/s, and wind
stress N/m².

```python
from pathlib import Path
import numpy as np
from shallowwater import (
    ModelParams, make_grid, setup_initial_state, zero_forcing,
    compute_dt_cfl, run_model, animate_eta,
)

grid = make_grid(48, 32, 600e3, 400e3)
params = ModelParams(H=1000., f0=1e-4, beta=0., linear=True)

def initial(grid, params):
    return setup_initial_state(
        grid, params, mode="gaussian_bump", amp=.05, R=60e3,
    )

dt = compute_dt_cfl(grid, params, cfl=.2)
out = run_model(
    3600., dt, grid, params, zero_forcing, initial, save_every=4,
)
Path("animations").mkdir(exist_ok=True)
movie = animate_eta(
    out, grid, vmin=-.05, vmax=.05, remove_mean=False,
    contour_levels=np.linspace(-.05, .05, 11),
)
movie.save("animations/quickstart.gif", fps=10)
```

`ModelParams.linear` defaults to `True`; set it to `False` for nonlinear mass
transport and momentum advection. A reduced restoring gravity provides the
legacy 1.5-layer approximation. `run_model` uses full fixed time steps, so its
last time can exceed `tmax` by less than one step; read `out["time"]` for actual
times. `compute_dt_cfl` estimates the wave/advection limit; rotation, explicit
diffusion and drag may require a smaller step.

## Quick start: multilayer

The following initializes an internal-interface bump at rest. It illustrates
adjustment, rather than a prebalanced unstable jet. The default here is full
nonlinear dynamics with a rigid lid.

```python
import numpy as np
from shallowwater import (
    MultilayerParams, make_grid, reference_layer_thicknesses,
    compute_multilayer_dt, run_multilayer_model,
    multilayer_diagnostics, save_multilayer_restart,
)

grid = make_grid(32, 16, 800e3, 400e3, periodic_x=True)
params = MultilayerParams(H=(500., 1500.), densities=(1025., 1027.))

def initial(grid, params):
    x, y = np.meshgrid(grid.x_c, grid.y_c)
    xi = 2*np.exp(-((x-400e3)**2 + (y-200e3)**2)/(60e3)**2)
    h = reference_layer_thicknesses(params, grid)
    h[0] -= xi
    h[1] += xi
    return dict(
        h=h, u=np.zeros((2, grid.Ny, grid.Nx+1)),
        v=np.zeros((2, grid.Ny+1, grid.Nx)),
    )

dt = .5*compute_multilayer_dt(grid, params, initial(grid, params))
out = run_multilayer_model(
    6*3600., dt, grid, params, ic_fn=initial, save_every=10,
    out_vars=("h", "u", "v", "z_interfaces", "lid_pressure"),
)
last = {key: out[key][-1] for key in ("h", "u", "v")}
print(multilayer_diagnostics(last, grid, params)["total_energy"])
save_multilayer_restart("multilayer_restart.npz", out["restart"])
```

Use `rigid_lid=False` to retain the surface mode and recompute `dt`. For 2.5
layers, keep two active `H`/`densities` entries and add
`lower_boundary="reservoir", reservoir_density=1029.`. The half layer is deep
and motionless; no floating-point layer-count argument is used.

The multilayer runner returns NumPy histories, diagnostics and a restart record.
Its `tmax` is a duration, including after a restart; the final step is shortened
to finish that duration. Under a rigid lid, `z_interfaces[0]` is fixed and
`lid_pressure` is diagnostic pressure divided by reference density, **not sea
level**. The two runners have different state and callback contracts; see
[main functions](#main-functions) and the [multilayer API](docs/multilayer.md).

## Running scripts and notebooks

From the repository root, with the environment activated:

```bash
python scripts/02_gravity_waves.py --smoke
python scripts/18_multilayer_modes.py --layers 3
python scripts/19_topographic_rossby.py
python scripts/20_surface_comparison.py --smoke
jupyter lab
```

The `--smoke` examples are brief execution checks, not full physical validations.
Many newer scripts offer `--quick`, `--replot`, `--case` or output-directory
options; check their `--help`. Older converted scripts such as 01, 05, 07, 08
and 09 run their configured experiments directly and do not have a general CLI.
Do not assume the same options work for every script.

`--replot`, where supported, requires compatible saved data. Caches and
checkpoints are different: experiment caches check their numerical/forcing
configuration, whereas a restart requires the caller to supply matching forcing
and hooks. Full wind spin-ups and free-surface instability integrations can take
considerably longer than smoke runs. Modern families keep colour limits fixed;
periodic display copies do not multiply simulated energies.

Optional platform runners list examples or run a selected script:

```bash
sh scripts/run_scripts_mac.sh --list
sh scripts/run_scripts_mac.sh --python scripts/02_gravity_waves.py
bash scripts/run_scripts_linux.sh --list
```

On PowerShell use `scripts/run_scripts_windows.ps1 -List`; without the plain
Python option, platform wrappers use uv. Their run-all options also launch the
long experiments.

## Experiment catalogue

Scripts below are under `scripts/`; corresponding numbered notebooks are under
`notebooks/`. These are teaching experiments. Automated regression tests are
listed separately under [validation](#validation).

| No. | Experiment | Main process |
| --- | --- | --- |
| 01 | [Wind gyres](scripts/01_wind_gyre.py) | Wind-driven basin circulation; linear and nonlinear responses. |
| 02 | [Gravity waves](scripts/02_gravity_waves.py) | Gaussian disturbance with and without rotation; current directions. |
| 03 | [Tsunami shoaling](scripts/03_tsunami_shoaling_sponge.py) | Propagation from deep water toward a shelf, shoaling and absorption. |
| 04 | [Tides](scripts/04_tides.py) | Periodic tidal-potential forcing with and without rotation. |
| 05 | [Abyssal circulation](scripts/05_abyssal_flow.py) | Localized source and compensating sink in a rotating basin. |
| 06 | [Seiches](scripts/06_seiche.py) | Standing basin modes, including the (m,n)=(1,0) mode. |
| 07 | [Equatorial waves](scripts/07_equatorial_waves.py) | Equatorial Kelvin-wave propagation on an equatorial beta plane. |
| 08 | [Storm surge](scripts/08_storm_surge.py) | Moving atmospheric pressure and wind over a shallow shelf. |
| 09 | [Coastal Kelvin waves](scripts/09_wind_driven_kelvin_wave.py) | Alongshore wind, coastal setup and release of coastal waves. |
| 10 | [Geostrophic adjustment](scripts/10_geostrophic_adjustment.py) | Bump/vortex adjustment, rotation comparisons, reduced gravity and 3D views. |
| 11 | [Rossby eddies](scripts/11_Rossby_wave_propagation.py) | Several eddy sizes; linear/nonlinear and cyclone/anticyclone comparisons. |
| 12 | [Reduced-gravity gyres](scripts/12_wind_gyre_reduced_gravity.py) | Linear and nonlinear wind-driven active-layer circulation. |
| 13 | [Barotropic instability](scripts/13_barotropic_instability.py) | Wind-spun-up zonal jet in a periodic channel; advection comparison. |
| 14 | [Double-gyre adjustment](scripts/14_double_gyre_adjustment.py) | Balanced patches, reversed wind and progressively stronger wind forcing. |
| 15 | [Inertial motion](scripts/15_inertial_waves.py) | Inertial oscillations, inertia-gravity waves and a localized packet. |
| 16 | [Baroclinic instability](scripts/16_baroclinic_instability.py) | Two-layer sheared flow, growing waves, eddies and energy conversion. |
| 17 | [Beta and wind forcing](scripts/17_baroclinic_forcing.py) | Beta stabilization and baroclinic instability generated by surface stress. |
| 18 | [Multilayer modes](scripts/18_multilayer_modes.py) | Vertical modes with 2.5, three and 5.5 layers; both surface treatments. |
| 19 | [Topographic Rossby waves](scripts/19_topographic_rossby.py) | Opposite bottom slopes reverse propagation with planetary beta set to zero. |
| 20 | [Surface-treatment comparison](scripts/20_surface_comparison.py) | Matched nonlinear baroclinic instability under rigid lid and free surface. |

## Main functions

The following names are imported from `shallowwater` unless a submodule is shown.

| Task | Main entry points |
| --- | --- |
| Grid and parameters | `make_grid`, `Grid`, `ModelParams`, `MultilayerParams`. |
| Single-layer integration | `setup_initial_state`, `geostrophic_velocities_from_eta`, `compute_dt_cfl`, `run_model`, `tendencies`, `enforce_bcs`. |
| Wind and other forcing | `zero_forcing`, `uniform_wind_forcing`, `wind_gyre_forcing`, `make_wind_forcing`, `make_wind_forcing_from_file`, `center_wind_to_staggered`; tidal, storm-surge, coastal-wind and source/sink helpers. |
| Depth and absorption | `center_depth`, `depth_on_u`, `depth_on_v`, `shelf_bathymetry`, `load_bathymetry`, `wave_speed`, `make_sponge_hook`, `sponge_mask_eta`. |
| Visualizations | `animate_eta`, `animate_eta_spectrum`, `coast_hovmoller`, `plot_forcings`. |
| Multilayer initialization | `reference_layer_thicknesses`, `column_depth`, `multilayer_normal_modes`, `modal_initial_state`. |
| Multilayer evolution | `compute_multilayer_dt`, `run_multilayer_model`, `save_multilayer_restart`, `load_multilayer_restart`. |
| Multilayer diagnostics | `multilayer_diagnostics`, `multilayer_energy_budget`, `multilayer_pv`. |
| Geometry/hydrostatics (`shallowwater.multilayer`) | `layer_elevations`, `pressure_coupling`, `hydrostatic_potential`, `linear_wave_speeds`, `validate_multilayer_state`. |
| Environment | `backend_info`, `__version__`. |

The single-layer initializer returns `(eta, u, v)` and forcing returns
`(taux_u, tauy_v, Q_eta)` or additionally a potential `phi_eta`. The multilayer
initializer returns `{"h": ..., "u": ..., "v": ...}`; its forcing returns a
mapping with optional `taux_u`, `tauy_v` and layer-wise `Q`. Existing tuple
forcing factories must be adapted before use with the multilayer runner.

For N layers, `h` has shape `(N, Ny, Nx)`, `u` `(N, Ny, Nx+1)` and `v`
`(N, Ny+1, Nx)`. Under a solid-bottom rigid lid, layer sources must sum to zero
in every column. `bottom_height` is upward relief from the nominal bottom,
whereas single-layer `H` is positive-down resting depth. See the
[PDF guide](docs/shallowwater_guide.pdf) for descriptions and runnable examples.

## Validation

Install pytest separately when running development checks:

```bash
python -m pip install pytest
SHALLOWWATER_USE_NUMBA=0 python -m pytest -q
SHALLOWWATER_USE_NUMBA=1 python -m pytest -q
python tools/validate_multilayer_configurations.py
python tools/validate_multilayer.py
python tools/benchmark_multilayer.py --profile --memory
```

The current checkout passes 240 tests with each backend. Longer validations
cover 40 gravity modes across layer counts/closures, instability growth and
resolution, energy/PV behaviour, topographic waves, and matched surface
treatments. Detailed evidence, costs and coverage limits are in
[physical validation](docs/multilayer_validation.md). These are measured
numerical checks; the spatial scheme does not conserve energy/PV exactly.

The model does not provide general wetting/drying, outcropping, evolving density,
entrainment or arbitrary open boundaries. Multilayer relief is limited to the
lowest layer over a solid bottom. General-N waves and weak nonlinear flows are
validated through five active layers; finite-amplitude instability validation
is currently two-layer. The [action plan](MULTILAYER_PLAN.md) records completed
M1–M6 work and deferred extensions.

## Learning material and documentation

- [Guided labs](labs/README.md): waves in a box; tsunami shoaling; wind/storm/coastal processes; rotation/geostrophy/Rossby waves; ocean pathways. Their notebooks are in `labs/`.
- [Course material](MT1562_python_lab_waves/README.md) and [course installation](MT1562_python_lab_waves/INSTALLATION.md).
- [Package guide: PDF](docs/shallowwater_guide.pdf) and [LaTeX source](docs/shallowwater_guide.tex).
- [Multilayer equations and API](docs/multilayer.md), [validation](docs/multilayer_validation.md), and [development plan](MULTILAYER_PLAN.md).

Build the standalone guide from the repository root:

```bash
latexmk -pdf -cd docs/shallowwater_guide.tex
```

The following sections retain detailed settings and reproduction notes for
individual experiments.

## Tsunami shoaling example

Run `python scripts/03_tsunami_shoaling_sponge.py` to generate
`animations/eta_03_tsunami_shoaling_sponge.gif`. The matching tutorial is
`notebooks/03_tsunami.ipynb`.

Experiment 03 uses a **4,800 × 4,800 km square domain**, 320 × 320 cells, and a
20 cm Gaussian source of radius 120 km at x = 1,600 km, y = 2,400 km. The
4,000 m deep ocean slopes to 80 m over the easternmost 900 km. A seven-hour
run shows propagation, geometric spreading and shoaling toward the right.
Weak bottom drag has a **24-hour momentum damping time**; 600 km absorbing
layers on the west, north and south reduce returning waves. The eastern
coast remains reflecting, so its maximum height includes reflection as well
as shoaling. The map keeps equal x/y scales, fixed ±4 cm colours and depth
contours. A centreline time–distance plot and peak-height profile are saved
as `experiment_03_shoaling_diagnostics.png`.

Use `--drag-hours 0` to disable bottom drag, `--hours` to set duration,
`--quick` for a 160 × 160 grid, and `--replot` to redraw a matching saved run.
`experiment_03_tsunami.npz` and its JSON record bathymetry, heights, times and
configuration fingerprints. The guided tsunami labs remain separate:

```text
labs/02_tsunami_shoaling.md
labs/02_tsunami_shoaling_sv.md
notebooks/02_tsunami_shoaling.ipynb
src/shallowwater/bathymetry.py
src/shallowwater/sponge.py
```

This is a teaching example for propagation and shoaling, with no wetting and
drying or inundation.

## Bathymetry and wind maps from files

Version 0.1.4 adds small validated input helpers while preserving the existing
solver interfaces.

Bathymetry maps may be loaded from `.npy`, `.npz`, `.csv`, or `.txt` files:

```python
H = load_bathymetry("bathymetry.npz", grid)
params = ModelParams(H=H)
```

The map must have exact cell-centre shape `(Ny, Nx)`, contain finite positive
depth in metres, and use array order `(y, x)`. The loader does not interpolate,
reproject, or create dry land.

A static cell-centred wind-stress map can be loaded once and wrapped in the
normal forcing-callable interface:

```python
forcing_fn = make_wind_forcing_from_file(
    "wind.npz",
    grid,
    envelope=lambda t: min(1.0, t / 3600.0),
)
```

The `.npz` file contains `tau_x` and `tau_y`, both `(Ny, Nx)` in N m^-2.

## Keeping notebooks clean

Notebook outputs should not be committed to git.

To strip outputs manually:

```bash
uv run python scripts/strip_notebooks.py notebooks/*.ipynb
```

Then commit the cleaned notebooks:

```bash
git add notebooks/*.ipynb
git commit -m "Clean notebook outputs"
```

A git pre-commit hook may also be used, but it is optional. If a custom hook causes problems, disable it with:

```bash
git config --unset core.hooksPath
```

## Experiment 02: gravity waves with and without rotation

```bash
python scripts/02_gravity_waves.py
```

`eta_02.gif` shows rotation on the left and no rotation on the right, with
synchronized physical times and one fixed height color scale. Filled contours
(`contourf`) give smooth colour-band boundaries with 21 fixed levels. Equal-length
arrows show current direction only, every four cells (16 × 16 per panel).
Zero and negligible currents are hidden; arrow length does not encode speed.
Contours are lightened to keep the currents visible. Playback remains at
**10 fps**, with frames saved every two steps instead of four: physical motion
is half as fast. The run covers **1.5 days instead of three**, retaining the
original movie length of about 29 seconds. The separate nonrotating movie and
previous rotating movie are preserved under `animations/archive/`.

Height and C-grid velocities are cached in `experiment_02.npz` and
`experiment_02b_no_rotation.npz`, with model/parameter fingerprints. Use
`--replot` to redraw matching histories, `--fps` to adjust playback,
`--arrow-scale` to control direction-arrow length (smaller means longer), and
`--arrow-stride` for spacing. `--quick` and `--smoke` provide shorter workflows.
The comparison JSON records physical times, frame count, playback duration,
color limits and arrow settings. The notebook calls the same implementation
and retains the coastline diagnostics.

The public `animate_eta` helper also supports single-panel velocity overlays
through `velocity_arrows=True` and optional `arrow_stride`, `arrow_reference`
and `arrow_scale`. Save `out_vars=("eta", "u", "v")` when running the model.
Existing eta-only callers retain their original behavior by default.

## Experiment 04: tides with and without rotation

Run `python scripts/04_tides.py` to produce one `eta_04.gif`, with rotation
on the left and no rotation on the right. Both panels share physical times,
21 fixed filled-contour levels, a common colour bar, and 10 fps playback.
The original 128 × 128 grid, 4000 km square basin, 4000 m depth, three-day
integration, 15-day drag and identical M2 equilibrium-tide forcing are
retained; only f differs (10⁻⁴ s⁻¹ versus zero).

The old separate GIFs are preserved under `animations/archive/` after the
comparison has rendered successfully. Height/time caches and configuration
JSON are saved for both cases. Use `--replot` to redraw matching histories,
`--quick` for a smaller grid, or `--smoke` for a short check. The notebook
`notebooks/04_tides.ipynb` runs the same comparison and retains the coastal
time–distance diagnostics.

## Experiment 06: comparing seiche modes

`eta_06.gif` places `(m,n)=(1,0)` on the left and `(1,1)` on the right,
at common physical times and with a shared ±0.10 m scale. The left mode
varies only along x; the right mode has structure in both directions.
Their periods are about 11.22 and 7.93 hours respectively.

```bash
python scripts/06_seiche.py
python scripts/06_seiche.py --modes 0,0 1,0 0,1 1,1
```

The original basin, grid, depth and forcing-free, frictionless, nonrotating
linear equations are unchanged. Runs cover three periods of the slowest
selected oscillating mode, giving 33.65 hours for the default pair.
The optional `(0,0)` mode is a stationary uniform offset; spatial means are
retained so it remains visible. A stationary-only selection uses the `(1,0)`
period as its observation window. Mode histories and configuration/diagnostic
JSON are cached. Use `--replot` to redraw matching simulations; the notebook
calls the same code.

## Experiment 10: adjustment toward a near-steady vortex

```bash
python scripts/10_geostrophic_adjustment.py
```

`eta_10.gif` now uses coastal momentum friction to absorb returning waves,
instead of the former uniform three-day Rayleigh drag. The damping increases
quadratically toward all four walls across an 800 km band, with a one-hour
limiting coastal time. The basin centre is undamped, and height is not directly
relaxed, preserving mass while allowing the balanced circulation to remain.
The original f-plane, Gaussian bump, partial geostrophic initialization and
160 × 160 grid are retained. The run extends to eight inertial periods
(5.82 days) to show the nearly settled state.

At default resolution, the final height maximum is about 0.376 m. Over the
last inertial period, interior height variability is about 0.008% of its RMS
anomaly, with pressure/Coriolis residual acceleration about 0.0025% of the
Coriolis scale. This is evolved model output, not a prescribed equilibrium.
Diagnostics refer to the undamped interior; exact geostrophic balance is not
imposed within the coastal friction band.

Use `--periods`, `--sponge-hours` and `--sponge-width-km` to explore damping,
`--quick` or `--smoke` for shorter workflows, and `--replot` to redraw matching
saved height/velocity histories. The notebook calls the same implementation.
`experiment_10_adjustment_diagnostics.png` shows the energy and balance
histories; `experiment_10_friction.png` shows the damping field. The configuration
and final diagnostics are recorded beside the numerical cache. The sponge
applies only nonpositive kinetic-energy work and leaves the mass tendency
unchanged apart from the model's original continuity equation.

Experiment 10 also has two separate **two-panel linear 3D animations**,
with rotation on the left and f = 0 on the right:

- `eta_10_3d.gif`: the original H = 1000 m Gaussian bump of radius 200 km,
  partially stabilized by an initial geostrophic vortex. Both panels start
  with identical height and velocity fields computed with the rotating f.
- `eta_10_3d_large.gif`: the same height bump, but **zero initial velocity**.
  It uses **H = 1000 m and reduced gravity g = 0.01 m/s²**, giving
  Ld = sqrt(gH)/|f| = 31.62 km and **R/Ld ≈ 6.32** in the rotating panel.
  The nonrotating panel uses the same H and g; Ld is not defined at f = 0. The larger R/Ld supports stronger retention of
  the bump by geostrophic adjustment, without imposing an initial vortex.

```bash
python scripts/10_geostrophic_adjustment.py --view 3d
python scripts/10_geostrophic_adjustment.py --view 3d --3d-case original --replot
python scripts/10_geostrophic_adjustment.py --view 3d --3d-case large --replot
```

The default 3D command produces both GIFs and their `_initial.png` / `_final.png`
stills. `--3d-case` selects just one. The original movie stops at **5 hours**, with two-minute saved intervals.
The reduced-gravity movie stops at **300 hours**, with frames every **3 hours**
and the clock labelled in hours throughout. At 10 fps it lasts 10.1 seconds.
This shows the visible adjustment; it does not claim the strict 1% force-balance
criterion is met by 300 hours. `--large-hours 0` enables the optional longer
convergence run. Current readouts use mm/s for this weak-flow case.
Both views zoom to **[1000,3000] × [1000,3000] km** while simulating the full
4000 km basin. Colour/height scales and cameras are fixed. Smooth vertex
colours, supersampling and per-pixel depth checks give smooth surfaces and
hide arrows behind the bump; vertical relief is exaggerated.

Equal-length horizontal arrows show direction on a 10 × 10 grid, only where
speed exceeds 10% of the maximum sampled speed across that rotation pair.
Their display length is 55 km. Each panel reports its peak sampled current.
Caches are `experiment_10_3d_{linear,large}_{rotating,nonrotating}.npz` plus
configuration JSON; `experiment_10_3d.json` and `experiment_10_3d_large.json`
record display settings, balance diagnostics and the reference deformation
radius. `--hours` controls the original comparison; `--large-hours` sets the large-case
duration in hours and `--large-frame-hours`
controls reduced-gravity snapshot spacing and `--large-max-days` its safety
limit. The latter resumes a compatible unfinished checkpoint. Use `--frames`
to limit the reduced-gravity movie frame count; `--view both` also renders the original 2D experiment.

`eta_10_large.gif` provides a standard 2D map of the **same rotating data** used
in `eta_10_3d_large.gif`, with matching 300-hour duration and three-hour frames.
It follows the original eta_10 map style: sea-level anomaly, a fixed shared-time
colour range and 21 contour levels. To render directly from the saved history:

```bash
python scripts/10_geostrophic_adjustment.py --view large-map
```

Generating the large 3D comparison also produces this 2D companion. No separate
simulation is run for the map. `experiment_10_large.json` records the source,
times and plotting settings.

The **small** companion changes only the Gaussian radius to **100 km**:
`eta_10_3d_small.gif` (also saved as `eta10_3d_small.gif`) compares rotation and
f = 0, and `eta_10_small.gif` maps the rotating history in 2D. It uses the same
H = 1000 m, g = 0.01 m/s², 50 cm Gaussian coefficient, zero initial currents,
300-hour duration, three-hour snapshots, grid, friction and views as the large
case. Thus R/Ld is approximately 3.16. Its 2D colour scale matches the existing
large map for direct comparison.

```bash
python scripts/10_geostrophic_adjustment.py --view 3d --3d-case small
python scripts/10_geostrophic_adjustment.py --view small-map
```

## Experiment 11: linear and nonlinear Rossby eddies

```bash
python scripts/11_Rossby_wave_propagation.py
```

All five Gaussian movies now show **linear SW on the left and full nonlinear SW
on the right**, using identical initial fields, grids, drag and time steps:

- `eta_11_large_eddy.gif`: R = 3 Ld.
- `eta_11_medium_eddy.gif`: R = Ld.
- `eta_11_small_eddy.gif`: R = Ld/3.
- `eta_11_tiny_eddy.gif`: R = Ld/10, positive height, anticyclonic.
- `eta_11_tiny_eddy_cyclonic.gif`: the exact sign reversal of the tiny initial
  height and geostrophic velocities; all other settings match the anticyclone.

The source Gaussian amplitude is 15 cm and Ld = 313 km; the older three
initial height fields have their basin mean removed. The three older cases retain
the 4000 × 3000 km basin, 192 × 128 grid, 15-day drag and 20-day duration. Tiny
cases retain the 800 × 600 km basin, 256 × 192 grid, 120-day drag and 60-day run.
The new nonlinear branch uses `linear=False`, retaining both momentum and
thickness advection; the existing linear reference uses `linear=True`.
The older velocity initialization retains its 0.95 balance factor and six-cell
wall taper; the tiny cases retain factor 1 and no taper. No nonlinear
gradient-wind correction is applied.
In particular, the tiny anticyclone is deliberately permitted to adjust under
centrifugal acceleration. Its cyclone counterpart illustrates the sign asymmetry.
The f-plane gradient-wind limit for the specified positive Gaussian profile is
A ≤ f² R²/(8g) = 12.5 cm at R = Ld/10. This is a balance restriction for that
profile, not a prediction of numerical failure or complete vortex destruction.
With the default settings, the nonlinear anticyclonic peak falls from about
15 cm to 12.5 cm during the first day; the cyclone deepens to about 17 cm.
Both nonlinear vortices remain compact through day 60, with southward
anticyclonic and northward cyclonic deflection. The initial shape adjusts;
the anticyclone is not destroyed outright.

Both tiny movies use the original coarse time spacing from start to end
(about half a day per frame), without a separate initial sampling phase. Both
panels share the same physical times. Extra early states remain available in
the numerical caches for diagnostics; the movies select the existing coarse
states without interpolation. Numerical integration keeps its fixed small
time step throughout.

All panels share kilometre axes, a fixed ±0.08 m height scale, and contours every
0.01 m. Each case saves separate `experiment_11_*_linear.npz` and
`experiment_11_*_nonlinear.npz` histories with configuration and diagnostic JSON.
Compatible old tiny linear histories can supply later frames; missing early
frames are integrated, never interpolated. Caches include the exact initial
fields, saved steps, parameters, solver source and experiment fingerprints.
`experiment_11_*_comparison.png` shows peak signed height, early adjustment and
the relative RMS height difference; the matching JSON preserves those series.
Signed height is eta for anticyclones and minus eta for the cyclone, and its
maximum is not a material-vortex tracker.

Select one case with `--case large`, `medium`, `small`, `tiny` or `tiny-cyclonic`;
`--case existing` runs only the three older radii. Use `--replot` for matching
saved pairs, `--quick` for lower spatial resolution, or `--smoke --frames 4` for
a short workflow check. `--days` and `--frames` control the tiny runs. For example:

```bash
python scripts/11_Rossby_wave_propagation.py --case tiny-cyclonic
python scripts/11_Rossby_wave_propagation.py --case existing --replot
```

The filtered-wave GIF remains removed from the default family. Its diagnostic
can still be explicitly requested with `--variant short-waves`; `--variant both`
adds it to the requested Gaussian comparisons. That optional initial-height
filter removes basin sine modes with K Ld < 8, so retained total wavelengths
are below 0.79 Ld. The restriction applies at initialization and does not
suppress later scale coupling. The notebook calls the same comparison code and
retains the linear dispersion/group-velocity explanation.

## Experiment 12: reduced-gravity wind-gyre comparison

```bash
python scripts/12_wind_gyre_reduced_gravity.py
```

`eta_12.gif` now shows linear SW on the left and nonlinear SW on the right,
with one common fixed height scale and contour levels. Both runs start at rest
and use the original 3000 × 3000 km basin, 128 × 128 grid, H = 500 m,
g′ = 0.2 m/s², f₀ = 10⁻⁴ s⁻¹, β = 2 × 10⁻¹¹ m⁻¹ s⁻¹, r = 3 × 10⁻⁷ s⁻¹,
Ah = 500 m²/s and wind-stress amplitude 0.1 N/m². They run for 730 days.
The conservative nonlinear-case CFL bound is used for both, with 121 common
physical output times. The `linear` flag is the only differing model parameter.

`--replot` redraws matching saved numerical histories. `--case linear` or
`--case nonlinear` computes one branch without rendering, and the default
`--case both` assembles the comparison. Use `--quick`, `--smoke`, `--days`,
`--frames`, `--output-dir`, or `--progress` as needed. Caches contain solver,
experiment and parameter fingerprints. Kinetic-energy histories and the shared
color scale/times are saved as comparison diagnostics. The notebook calls the
same implementation and retains the wind and coastline diagnostics.
The former separate movies are preserved under `animations/archive/` when the
comparison is first rendered; `eta_12b_nonlinear.gif` is no longer generated.

## Experiments 13 and 14: forced jets and double-gyre adjustment

These experiments evolve the full shallow-water state from rest under wind
stress. They do not prescribe or linearize about a reference circulation.
Run them from the repository root (or use an absolute script path):

```bash
python scripts/13_barotropic_instability.py
python scripts/14_double_gyre_adjustment.py
```

Use `--quick` for a lower-resolution demonstration, `--smoke --frames 5` for a
short workflow check, and `--format mp4` for MP4 output instead of GIF (requires
FFmpeg). `--frames` sets the approximate number of saved frames, including the
initial and final states. `--output-dir PATH` changes the output location. The
NumPy backend works without numba; `SHALLOWWATER_USE_NUMBA=1` enables optional
acceleration. Default runs integrate many simulated days and take longer than
the smoke checks. Companion notebooks are `notebooks/13_barotropic_instability.ipynb` and
`notebooks/14_double_gyre_adjustment.ipynb`; they call the same scripts.
These scripts are guarded by `if __name__ == "__main__"`, so
importing them does not launch a simulation.

### 13 — Wind-driven jet and barotropic instability

`13_barotropic_instability.py` uses a 2000 × 1200 km channel, periodic in x and
closed with free-slip walls in y. A steady eastward surface stress proportional
to `sech²((y-yc)/W)`, with `W = 100 km`, builds a jet from rest for 25 days. A tiny
balanced periodic disturbance is then added, and the unchanged stress acts for
another 200 days. The main comparison uses strong wind with momentum advection
enabled and disabled. Add `--include-weak` to also run the weak-wind case for
numerical diagnostics. `--days` sets the evolution time after the seed; the
default 201 frames retain about one day per frame through day 200. Use
`--replot` to redraw matching saved diagnostics without reintegration, or
`--case strong` / `--case strong_no_advection` to compute a branch separately.
All cases retain nonlinear mass
transport and the dependence of wind acceleration on local layer thickness.

The default grid is 160 × 96 (`--quick`: 80 × 48). The weak and strong peak
stresses are 0.005 and 0.08 N m⁻². The seed combines zonal modes 4 and 5; its
surface-height amplitude coefficient is 0.002 m. The diagnostics include eddy
kinetic energy about the instantaneous zonal mean, mean velocity, and the
meridional gradient of the zonal-mean shallow-water PV `(f + zeta)/(H + eta)`.
A PV-gradient sign change is a necessary indicator in the appropriate inviscid
parallel-flow setting, not proof of a growing instability. Use the time history
of eddy energy and a resolution comparison as well. The advection-off case is a
controlled term-removal experiment, not the package's fully linear mode.

Generated files in `animations/`:

- `eta_13_barotropic_instability.gif`: two columns (advection on/off), with
  rotational velocity streamfunction and contours on top and relative vorticity
  below. Each row uses the same fixed color scale across both cases.
  The old spin-up animation is no longer generated; an existing copy is moved
  to `animations/archive/` when that archive name is free.
- `experiment_13_diagnostics.png`: eddy energy, final jet, and final PV gradient.
- `experiment_13_*.npz` and `.json`: numerical diagnostics, coordinates, stress,
  spin-up histories, streamfunction and vorticity fields, run parameters, and
  the final full eta/u/v state for later continuation.

The streamfunction satisfies `laplacian(psi) = zeta`, with periodic x and
constant values at the channel walls. Their difference preserves the integral
of the zonal-mean velocity across the channel. The convention is
`u_rot = -dpsi/dy`, `v_rot = dpsi/dx`, with a zero spatial-mean gauge. This
diagnoses the nondivergent part of velocity; shallow-water flow also contains
a divergent component. It is not an approximation based on surface height.

A perfectly symmetric unseeded numerical jet stays symmetric. The reproducible
seed makes the growth comparison explicit. The background is allowed to evolve
throughout; the seeded interval is not an eigenmode calculation about a frozen
jet. Use a wider domain or a different seed to explore permitted wavelengths,
and refine the grid before interpreting a measured growth rate quantitatively.

### 14 — Persistent patches and a linear/nonlinear wind ramp

Experiment 14 contains two independent comparisons, selected with `--part`:

```bash
python scripts/14_double_gyre_adjustment.py --part patches
python scripts/14_double_gyre_adjustment.py --part wind-ramp
```

Without `--part`, both run. `--quick` reduces resolution; `--smoke --frames 5`
checks the complete workflow with very short simulations. `--replot` redraws
saved fields without repeating integration; it also accepts `--part`.

The patch comparison uses a 2000 × 1600 km closed basin with sinusoidal wind
stress, 20-day Rayleigh drag, viscosity of 2000 m² s⁻¹, peak stress 0.015 N m⁻²,
and beta 5e-12 m⁻¹ s⁻¹. Both wind signs spin up independently for 240 days.
Each background branches into a control and an identical balanced central
patch (0.08 m, Gaussian radius 180 km), followed for 45 days.

`eta_14_balanced_patch.gif` uses a 2 × 2 layout: eastward central jet on top,
westward jet below, total height on the left and departure from the matched
control on the right. Black contours show the evolving control height. The
separate comparison and reversed-wind GIFs are retired. Stationarity depends
on wavelength, current and PV distribution; the patch Hovmöller diagrams in
`experiment_14_wave_propagation.png` show the actual propagation.

The new `eta_14_wind_step.gif` has **two panels: truly linear (`linear=True`)
and fully nonlinear (`linear=False`)**. Both begin nearly at rest with the same
tiny balanced seed and receive exactly the same wind history. The default uses
broad double-gyre stress `-tau0*cos(2*pi*y/Ly)`, rather than the earlier narrow
wind band. A 0.1-percent prescribed perturbation is identical in both cases.

The conservative default is a 2000 × 1600 km basin, beta 2e-11 m⁻¹ s⁻¹,
40-day Rayleigh drag, and uniform viscosity of 1000 m² s⁻¹. Wind grows from
zero to 0.04 N m⁻² over 120 days and is held for another 120 days. The default
grid is 128 × 96 (`--quick`: 96 × 64). These settings retain a western-intensified
circulation and moderate nonlinear recirculation. They are **not a demonstrated
barotropic-instability threshold**; the gentler default settles nearly steadily.
Experiment 13 remains the controlled barotropic-instability demonstration.

To continue the saved baseline through successive stronger winds:

```bash
python scripts/14_double_gyre_adjustment.py --part wind-ramp --increase-wind \
  --wind-levels .06 .08 .10 .12 .14 .16 .20 .24 .30 .40
```

Each level rises continuously over 60 days and is held for 60 days. Set
`--wind-stage-days` and `--wind-hold-days` to change those durations.
`--wind-drag-days` and `--wind-viscosity` optionally change dissipation in both
models at the start of continuation; omitting them preserves the baseline.
A first level of `.04` allows adjustment to changed dissipation before raising
the wind. Both panels follow identical stress histories and time steps.
Stage checkpoints include their parent state, forcing, solver and parameters.
The combined continuation is saved separately as `experiment_14_wind_sweep.npz`
and `.json`; the original baseline remains available. Rendering replaces
`eta_14_wind_step.gif`, preserving its baseline copy under `animations/archive/`.
Use `--increase-wind --replot --part wind-ramp` to redraw the continuation.

The sweep screens fluctuations during constant-wind holds and their estimated
mean-flow shear production. It adds a 120-day fixed-wind confirmation when a growing disturbance is found,
and stops if variability persists, or before including a stage whose eastern
boundary current dominates. These screens
cannot certify barotropic instability: growing disturbances must be confirmed
under fixed wind and checked for numerical convergence. A steady nonlinear
recirculation is not counted as instability.

In the continuation with the original dissipation, disturbances decay through
0.30 N m⁻² and grow during the 0.40 N m⁻² hold. They continue growing during an
additional 120 days at constant wind, with positive mean-shear energy production.
This brackets an onset in this particular run; it is not a measured critical
stress. The required forcing produces strong currents and much weaker western
intensification than the moderate baseline.

The current movie uses a cleaner continuation that halves both the viscosity
and the drag rate (80-day drag, 500 m² s⁻¹ viscosity). Allow the saved gyre to adjust at 0.04 N m⁻² before raising
the wind:

```bash
python scripts/14_double_gyre_adjustment.py --part wind-ramp --increase-wind \
  --wind-levels .04 .06 .08 .10 --wind-stage-days 60 --wind-hold-days 120 \
  --wind-drag-days 80 --wind-viscosity 500
```

At 0.10 N m⁻² the disturbance grows and then remains variable during the
additional 120-day fixed-wind check. The held-wind western/eastern current RMS
ratio is about 3.3 and the mean-shear production is positive. Peak speed during
that check is about 2.9 m s⁻¹. The movie displays the dissipation values, including
the change from baseline settings at the start of continuation. Modified-mixing
checkpoints live in their own subdirectory so the original sweep remains reusable.
The developed variability also persists on a 192 × 144 grid: over held-wind
days 30–80, mean kinetic energy differs by about 0.2% and temporal fluctuation
energy by about 7% from the 128 × 96 run. This checks persistence after
interpolating the disturbed state, not convergence of the onset threshold.
The fields and comparison are saved as `experiment_14_wind_sweep_refined.npz`
and `experiment_14_wind_sweep_validation.json`. Finite-window shear-production
averages depend on the oscillation phase and are not a closed eddy-energy budget.

The previous 6000 km narrow-band example used weak beta and long drag times,
and developed an eastern jet-impact/recirculation regime with much stronger
flow. Small numerical energy defects and grid agreement did not establish that
it represented the intended western-intensified ocean gyre. Its saved fields
and movie are archived under `animations/archive/` when replaced.

Use `--ramp-days`, `--ramp-hold-days`, `--ramp-tau-max`, `--ramp-drag-days`,
`--ramp-viscosity`, `--ramp-beta`, and `--ramp-length-km` for controlled
comparisons. `--ramp-wind-profile jet` retains a narrow-band sensitivity case;
`--ramp-wind-width-km` applies to that profile. Optional enhanced coastal mixing
is set with `--ramp-boundary-viscosity` and `--ramp-boundary-width-km`. The default
coastal value equals the interior value, so mixing is uniform. The optional
extra operator is conservative `div(nu grad(velocity))`, with a regression test
that its discrete kinetic-energy work is non-positive. It does not damp height.

The usual coloring is height; `--ramp-field vorticity` redraws the same
simulation with vorticity coloring. Each panel also has contours of its field.
The ramp archive `experiment_14_wind_ramp.npz` includes height and velocity
histories, vorticity, wind, temporal variability about a roughly 20-day mean,
a shear-production estimate, and an inviscid energy-budget defect. Statistics
near the first/last half-window are affected by temporal endpoint padding.

`experiment_14_wind_ramp_diagnostics.png` shows mean kinetic energy, temporal
variability, and western/eastern boundary-current strength. The index uses meridional-velocity RMS in
equal-width outer 15-percent strips, excluding the northern/southern 10 percent
of the basin. A ratio above one indicates western dominance. The run metadata
summarizes that ratio, speed and kinetic energy. Energy and variability alone
must not be treated as proof of a physically appropriate instability.

Individual cases can be computed using `--ramp-case linear` or `nonlinear`;
the default `both` assembles the comparison. At least 161 snapshots are saved
for full ramp runs. Matching cases can be reused for assembly and replotting.

The closed-basin vorticity stencil was corrected during development of this
case: both derivatives are now evaluated at C-grid corners before averaging
to centres. The previous offset derivatives could create spurious irregular
flow at stronger wind. NumPy and numba use the same corrected stencil, with
analytic-mode and boundary regressions. Numerical spin-up checkpoints include
a solver-source fingerprint and are invalidated when those sources change.

Patch spin-ups and wind-ramp cases are cached with their configurations.
Changing only patch amplitude can reuse its background; `--fresh-spinup` forces
a new patch spin-up. Generated `.npz`, `.json`, images and movies remain ignored
by git. The old step simulation and movie are preserved under
`animations/archive/` when the new ramp movie is rendered.

### Solver options used by these experiments

```python
grid = make_grid(Nx, Ny, Lx, Ly, periodic_x=True)
params = ModelParams(linear=False, momentum_advection=False)
```

`periodic_x` defaults to `False`. For a periodic C-grid, the first and last
columns of `u` represent the same face; the first is independent. The solver
enforces their equality, including in saved states, and retains zero normal
velocity at the y walls. Periodic stencils cover gradients, interpolations,
vorticity, depth averaging, wind-map averaging, and viscosity. Channel-specific
stencils use NumPy and reuse backend operators where applicable; the existing
closed-basin operators retain optional numba acceleration.

`momentum_advection` defaults to `True`. With `linear=False`, setting it to
`False` removes both the relative-vorticity and kinetic-energy-gradient terms
in the vector-invariant momentum equation, retaining Coriolis, surface pressure,
wind, drag, and viscosity. With `linear=True`, momentum advection is already
absent regardless of this flag. The original linear/nonlinear defaults remain
unchanged. Wall-normal momentum tendencies are now constrained at each RK stage,
so saved wall velocities obey the same boundary condition used for fluxes.

### Longer wind-step animation: 2,160 days

The displayed wind-step comparison now extends the existing **1,080-day**
trajectory to **2,160 days**. It restarts both models from their saved final
eta/u/v fields and holds the final wind at **0.10 N/m²** for another 1,080 days.
The existing 80-day drag, 500 m²/s viscosity, grid and equations are retained.
The original trajectory is preserved sample for sample; the balanced-patch
experiment is separate.

```bash
python scripts/14_double_gyre_adjustment.py --extend-wind-days 1080
python scripts/14_double_gyre_adjustment.py --extend-wind-days 1080 --replot
```

Restart chunks are cached under `animations/wind_step_extension/`, and each
branch has an `experiment_14_wind_extended_sweep_{linear,nonlinear}.npz`
history with final restart states. The combined archive and metadata use
`experiment_14_wind_extended_sweep`. The GIF has **481 frames at 10 fps**, about
twice its former playback duration. Its earlier version is preserved as
`animations/archive/eta_14_wind_step_before_extension.gif`. For separate jobs,
add `--ramp-case linear` or `--ramp-case nonlinear`, then use the replot command
to assemble and render them. The physical continuation is uninterrupted;
temporal-mean diagnostics retain the existing centred-filter convention
within each saved chunk.

## Experiment 15: inertial motion and inertia–gravity waves

```bash
python scripts/15_inertial_waves.py
```

This family uses the existing linear shallow-water model on an f-plane, with
periodic x, impermeable y walls, no forcing, no drag and no viscosity. It
illustrates horizontal inertial motion and Poincaré waves in a depth-averaged
layer; it does not represent the vertical structure of three-dimensional
inertial waves. The parameters are H = 100 m, g = 9.81 m s⁻², and
|f| = 10⁻⁴ s⁻¹, giving a reference inertial period Tf = 17.45 hours and
deformation radius Ld = 313 km.

- `velocity_15_inertial_rotation.gif`: a near-inertial standing mode with
  K Ld = 0.2, compared between hemispheres. Arrows show model velocities; the
  lower panels trace velocity space, showing clockwise northern and
  anticlockwise southern rotation. The dotted circle is the analytical pure
  inertial limit, not an additional numerical run or a particle trajectory.
  The finite-wavelength mode has frequency 1.02 |f| and is slightly elliptical.
- `eta_15_poincare_regimes.gif`: the same initial velocity amplitude at
  K Ld = 0.2, 1 and 5. The channel widths differ to set these scales; all panels
  use the same physical clock, velocity-arrow scale and fixed height scale.
  The period decreases and the motion becomes more gravity dominated as
  omega² = f² + g H K². `experiment_15_dispersion.png` shows the dispersion
  relation and numerical velocity time series.
- `eta_15_wave_packet.gif`: a localized meridional velocity packet, with and
  without rotation. It starts with zero height, zonal velocity and linear PV,
  so it excites the wave branch rather than an initially balanced eddy.
  Height maps, arrows and Hovmöller plots show splitting, propagation and the
  oscillatory response. The run ends before the main packet reaches the walls;
  faint dispersive tails may travel faster than the central packet.

All flows are independent of x, avoiding complications from zonal propagation
and Kelvin-wave excitation. Uniform cross-wall inertial flow is not imposed.
The standing mode has v = V sin(pi y/Ly) initially, with u = eta = 0, and
satisfies the wall boundary conditions exactly. Spatial C-grid averaging
slightly changes its frequency; tests compare to the exact discrete mode and
check hemisphere symmetry, mass and energy. Rotation also limits the time step
so a coarse gravity-wave CFL cannot leave inertial oscillations unresolved.

Use `--case rotation`, `--case regimes` or `--case packet` to run one movie;
`--quick` reduces meridional resolution, `--smoke` exercises the full workflow
briefly, and `--replot` reuses matching saved numerical histories. Each case
writes a numerical `.npz` history and `.json` configuration/diagnostics; caches
include solver and experiment fingerprints. The matching notebook calls this
same script. See [Price's Coriolis tutorial, part 2](https://ocw.mit.edu/courses/res-12-001-topics-in-fluid-dynamics-fall-2024/mitres_12_001_f24_essay3_pt2.pdf)
for the shallow-water inertia–gravity dispersion relation and inertial limit.

## Experiment 16: two-layer baroclinic instability

The current animation family follows a localized, vertically sheared jet and a
moving internal interface in the full nonlinear two-layer model, with a rigid
lid and no wind. Both reference layers are 500 m deep; densities are 1025 and
1027 kg/m³, f = 1e-4 s⁻¹, and Ah = 2 m²/s. The internal deformation radius is
21.9 km. The background interface has a tanh profile, balanced by opposing
sech² jets with peak speeds ±0.025 m/s.

Two wavelengths are simulated on a 458 × 172 km periodic channel (64×24 cells),
then repeated twice for a four-wavelength display. The dashed seam and captions
identify that repetition. Energies and diagnostics are integrated only over the
simulated domain. The histories run for 250 days with one frame every 1.25 days
at 10 fps; all axes and colour ranges remain fixed.

The three views use the same numerical history:

- `animations/eta_16_baroclinic_instability.gif`: interface displacement,
  upper/lower relative vorticity ζ/f, and transport-weighted barotropic
  streamfunction. There are no current arrows or energy curves in this view.
- `animations/eta_16_displacement_energy.gif`: interface displacement and
  energy curves side by side, including barotropic kinetic energy.
- `animations/eta_16_baroclinic_instability_3d.gif`: a smooth, shaded internal
  interface coloured by upper-layer relative vorticity. The floor shows
  barotropic streamfunction. Vertical relief is exaggerated and no arrows are
  drawn; the 3D interpolation is cosmetic and does not change model data.

Reproduce all three, resuming compatible numerical checkpoints where available:

```bash
SHALLOWWATER_USE_NUMBA=1 python scripts/16_baroclinic_instability.py --localized --quick --days 250 --frame-days 1.25 --output-dir animations/experiment_16_two_waves --render-dir animations
```

Add `--replot` to require existing compatible data, and `--view maps`,
`--view energy` or `--view 3d` to render only one view. `--view all` is the default.
Here `--quick` selects 32 cells per wavelength, giving 64 zonal cells for the
new two-wave simulation; omit it for 64 cells per wavelength. `--wavelengths`
controls the physical localized-channel length, while `--display-repeats`
changes only the drawing. Without `--localized`, the original uniform-shear
single-wavelength, 180-day validation case remains available. GIF encoding
requires ffmpeg. The [notebook](notebooks/16_baroclinic_instability.ipynb) calls
this implementation.

Data and restarts are under `animations/experiment_16_two_waves/`. Movie metadata
in `experiment_16_maps.json`, `experiment_16_energy.json` and
`experiment_16_3d.json` identify the physical domain, visual copies, units and
fixed plot ranges. The earlier uniform-shear experiment and localized four-wave
histories are retained. The two-wave computation reproduces the four-wave
energies per wavelength to 5e-10 relative tolerance. Minimum layer thickness is
492.28 m; numerical energy defect is 1.27% of peak eddy energy and the maximum
PV spectral-tail fraction is 0.49%.

The blue energy curve is **zonal-mean APE**. Its rebound after about day 151
comes with an eddy meridional thickness flux that rebuilds the mean interface
slope. This is consistent with nonlinear wave–mean-flow vacillation. The walls
may affect the cycle; the budget does not isolate a reflection mechanism.
`experiment_16_ape_rebound.json` and the saved flow diagnostics record the signed
mean/eddy transport contributions. See the [validation report](docs/multilayer_validation.md)
for the earlier uniform-shear QG benchmark, controls and resolution checks.


## Experiment 17: beta stabilization and wind-driven instability

`17_baroclinic_forcing.py` adds two complementary rigid-lid, nonlinear two-layer
experiments. They use the same layer properties and periodic channel dimensions
as experiment 16, with two physical wavelengths repeated twice for display.

**Beta stabilization:** `animations/eta_17_beta_stabilization.gif` compares
β/βcrit = 0, 0.5 and 1.5 for identical vertically sheared, uniform zonal currents
(±0.025 m/s) and the same 1 m seed. Each basic interface slope is corrected for
its local f(y), so all three initial currents are balanced. Here
βcrit = f₀²(U₁−U₂)/(g′H) = 5.22e-11 m⁻¹ s⁻¹ is the equal-depth QG threshold.
The movie shows interface **departure from its zonal mean**: this removes the
different balanced slopes from the comparison. The first two cases grow; the
strong-beta case has same-sign basic-state PV gradients and remains bounded.
The 180-day validation includes measured growth against independent QG
predictions and `animations/experiment_17_beta_diagnostics.png`.

**Wind-generated instability:** `animations/eta_17_wind_driven.gif` starts with
exactly flat interfaces and zero velocity. Upper-layer stress ramps over 20 days
to τx = 0.01 sin(πy/Ly) N/m²; bottom drag has a 50-day time scale. Wind runs use Ah=50 m²/s to damp
grid-scale vorticity during saturation (the beta sweep uses Ah=2 m²/s). A temporary
1% zero-zonal-mean wind modulation breaks symmetry during the first ten days;
it is then removed. The remaining steady wind builds the jet and interface
slope, supplying their energy. The movie shows interface displacement,
upper/lower relative vorticity and barotropic streamfunction. A separate
linear-about-rest control receives identical forcing; it cannot represent
instability of the evolving current. Diagnostics distinguish late eddy growth
from directly forced spin-up and check wind input, dissipation and APE transfer.
The wind run extends to 600 days. This is an idealized channel demonstration,
not a calibrated ocean circulation experiment.

```bash
SHALLOWWATER_USE_NUMBA=1 python scripts/17_baroclinic_forcing.py --case beta
SHALLOWWATER_USE_NUMBA=1 python scripts/17_baroclinic_forcing.py --case wind
```

Default resolution is 64×24, with snapshots every 1.5 days and GIFs at 10 fps.
The wind movie draws every second snapshot (three days per frame).
`--case all` runs both families; `--replot` requires matching saved checkpoints;
`--diagnostics-only` skips rendering. Every numerical cache records parameters,
forcing and a physics fingerprint. Histories and restarts live under
`animations/experiment_17/`; `experiment_17_*_validation.json` and diagnostics
figures record quantitative checks. The matching notebook calls the same script.


## Experiment 18: vertical modes with 2.5, three and N + 1/2 layers

The multilayer API now has numerical wave validation for 1, 2, 3 and 5 active
layers, with both solid-bottom and inactive-reservoir closures and both surface
treatments. Forty propagating modes are checked against the discrete wave
frequencies, with amplitude, energy, volume, restart and backend checks. A
one-layer rigid solid column has no gravity mode; its barotropic dynamics are
tested separately. Broader finite-amplitude instability validation remains
limited to the two-layer examples.

```bash
SHALLOWWATER_USE_NUMBA=1 python scripts/18_multilayer_modes.py --layers 2 --boundary reservoir
SHALLOWWATER_USE_NUMBA=1 python scripts/18_multilayer_modes.py --layers 3
SHALLOWWATER_USE_NUMBA=1 python scripts/18_multilayer_modes.py --layers 5 --boundary reservoir
SHALLOWWATER_USE_NUMBA=1 python scripts/18_multilayer_modes.py --layers 3 --surface free
```

These generate `eta_18_2p5_layers.gif`, `eta_18_3_layers.gif`,
`eta_18_5p5_layers.gif`, and `eta_18_3_layers_free.gif` under `animations/`.
The half layer is a deep motionless reservoir. The map shows interface
displacement; the section shows all active layers with labelled vertical relief
exaggeration. Colour limits and axes are fixed. Defaults retain full nonlinear
terms with a small wave amplitude and f=0, isolating the vertical gravity modes.
Use `--mode` to select a zero-based index sorted from slow to fast, `--linear`
for the resting-state linear equations, and `--replot` to require compatible
cached histories. Normal-mode vectors are available through
`multilayer_normal_modes`; `modal_initial_state` creates the plane-wave seed.
The [notebook](notebooks/18_multilayer_modes.ipynb) reproduces these four views.

## Experiment 19: topographic Rossby waves

The multilayer solver supports optional `bottom_height` over a solid bottom,
confined to the lowest reference layer. Positive values are upward relief from
`-sum(H)`; they must leave the lowest layer positive. Use
`reference_layer_thicknesses(params, grid)` to build the flat-interface resting
state. Under a rigid lid the pressure solver switches from its direct FFT solve
to FFT-preconditioned conjugate gradients for variable total depth. Both surface
treatments, exact rest, manufactured pressure, energy, projection and restart
geometry are tested. No reservoir bathymetry, land masks or outcropping.

```bash
SHALLOWWATER_USE_NUMBA=1 python scripts/19_topographic_rossby.py
```

`animations/eta_19_topographic_rossby.gif` compares flat, northward-shoaling and
northward-deepening bottoms with planetary beta=0. Full nonlinear terms are
retained at small amplitude. The plotted variable is **transport streamfunction**,
not sea level: the one-layer rigid lid stays flat. Reversing the slope reverses
the Rossby-wave propagation; measured frequencies agree with the effective-beta
approximation within 1%. The [notebook](notebooks/19_topographic_rossby.ipynb)
calls the same implementation. Geometry and closure details are in the
[multilayer API document](docs/multilayer.md#bathymetry-example-and-geometric-restrictions).

## Experiment 20: rigid-lid versus free-surface instability

```bash
SHALLOWWATER_USE_NUMBA=1 python scripts/20_surface_comparison.py
```

`animations/eta_20_surface_comparison.gif` compares the same nonlinear two-layer
shear instability under rigid lid and free surface, including saturation over
180 days. Both begin with the same internal interface and projected velocities;
the free surface includes its geostrophically balanced elevation. The comparison
retains g=9.81 m/s² and densities 1025/1027 kg/m³. The free-surface run resolves
the fast external gravity mode and is substantially more expensive.

The movie shows internal-interface departure from the zonal mean on shared,
fixed scales. One physical wavelength is repeated twice per panel. Actual free
sea-level amplitude, early growth and eddy energy are in the separate
`experiment_20_surface_diagnostics.png`; lid pressure is never displayed as sea
level. Histories and checkpoints are under
`animations/m6_validation/surface_comparison/`. `--replot` requires matching
caches, `--case rigid/free` computes either branch, and `--smoke` runs a short
example. The [notebook](notebooks/20_surface_comparison.ipynb) uses the same script.

Validation commands for the M6 configuration and topographic additions:

```bash
SHALLOWWATER_USE_NUMBA=1 python tools/validate_multilayer_configurations.py
SHALLOWWATER_USE_NUMBA=0 python tools/validate_multilayer_configurations.py --output-dir animations/m6_validation/configurations_numpy
SHALLOWWATER_USE_NUMBA=1 python tools/benchmark_multilayer.py --profile --memory
```

The [validation report](docs/multilayer_validation.md) records measured agreement,
costs and limitations. The [development plan](MULTILAYER_PLAN.md) tracks the
completed gates and deferred extensions.
