# Multilayer physical validation

The experimental solver has passed M1–M6 for the documented regimes below.
The original M4 growth benchmark is followed by finite-amplitude two-layer
experiments, a broader configuration matrix, solid-bottom bathymetry checks,
and a matched rigid-lid/free-surface instability comparison. Outcropping and
arbitrary strong vertical shear remain outside the validated scope.

## Reproduce the checks

From the checkout:

```bash
SHALLOWWATER_USE_NUMBA=1 MPLCONFIGDIR=/tmp/shallowwater-review-mpl .venv/bin/python -m pytest -q
SHALLOWWATER_USE_NUMBA=0 MPLCONFIGDIR=/tmp/shallowwater-review-mpl .venv/bin/python -m pytest -q
SHALLOWWATER_USE_NUMBA=1 MPLCONFIGDIR=/tmp/shallowwater-review-mpl .venv/bin/python tools/validate_multilayer.py
```

The test suite includes direct subprocess comparison of complete nonlinear
NumPy/Numba evolutions for solid-bottom and inactive-reservoir configurations.
The longer benchmark saves configurations, model/source fingerprints, full
histories, measured growth amplitudes, energy series, `summary.json` and
`validation.png` in `animations/multilayer_validation/`. Matching cached runs
can be reused; `--force` recomputes them. Generated files remain outside git.

## Energy and potential vorticity diagnostics

Public functions:

```python
from shallowwater import (
    multilayer_diagnostics, multilayer_energy_budget, multilayer_pv,
)
```

`multilayer_diagnostics(state, grid, params)` reports per-layer volume and
momentum, kinetic/potential/total energy, zonal mean and eddy energy, integrated
PV and potential enstrophy. Energy is in joules, volume in m³ and momentum in
kg m/s. Mean/eddy kinetic energy uses thickness-weighted zonal velocities.

Potential energy is rho0/2 times the area integral of delta_h^T A delta_h, using
the symmetric hydrostatic coupling. For a solid-bottom two-layer rigid lid it
reduces to rho0 g'/2 times the integral of the squared interface displacement.
Kinetic energy uses face volumes and half weights at duplicate periodic faces
and wall faces. Linear runs use reference thickness in kinetic energy.

`multilayer_pv` reports the cell-centre estimate q_i=(f+zeta_i)/h_i in 1/(m s).
Enstrophy and PV integrals use this same estimate. They are diagnostic quantities,
not advertised as exactly conserved invariants of the current spatial scheme.

`multilayer_energy_budget(state, t, grid, params, forcing_fn=None, hooks=None)`
reports instantaneous power in watts: wind work, bottom/reservoir and interfacial
drag, viscosity, mass sources, hooks, actual energy tendency, and the remaining
numerical residual. The actual tendency is the analytic chain rule of the
discrete energy along the model tendencies. Tests check it independently against
a centred finite difference of energy.

Interfacial forces cancel in the column momentum budget and remove relative-flow
energy. Uniform-flow tests compare drag evolution with an independently solved
two-layer linear momentum ODE. Velocity-Laplacian viscosity with spatially varying
thickness is not guaranteed to dissipate this discrete energy; its actual signed
work is exposed. Exact discrete energy or PV conservation would require further
changes to the advection/Coriolis discretization.

## Wave propagation and spatial convergence

- Equal-depth three-layer rigid-lid waves reproduce the two closed-form internal
  speeds sqrt(g' H) and sqrt(g' H/3). Existing tests cover two-layer external and
  internal waves, reservoir modes and one-layer limits.
- Interior inertial oscillations reproduce f, with walls many internal-wave travel
  distances away. The absolute velocity error tolerance is 1.2e-7 m/s for an
  initial 0.1 m/s current over one inertial period.
- A two-layer internal Rossby wave gives an angular frequency about
  -8.45e-8 s⁻¹ against the small-frequency QG prediction -8.41e-8 s⁻¹ (about 0.5%
  difference). The test allows 2.5% for finite resolution and the QG approximation.
  This also tests the internal deformation radius in a dynamical calculation.
- A single nonrotating barotropic streamfunction mode translates in a uniform
  flow without changing shape in the continuous rigid-lid equations. The test
  compares transported PV against that analytic solution after a quarter-domain
  translation. Doubling a 12×12 grid to 24×24 and 48×48 decreases relative PV
  error by approximately four each time, as expected for second-order space
  differences. Energy and potential-enstrophy errors also decrease; at 48×48
  their relative drift must be below 1e-8 and 1e-6 respectively.

Nonlinear temporal convergence and bitwise restart parity remain covered by
the earlier tests. The temporal error decreases by a factor between seven and
nine on halving dt, consistent with third-order SSP-RK3 integration.

## Small-amplitude baroclinic instability

The benchmark uses two active 500 m layers, densities 1025 and 1027 kg/m³,
g=9.81 m/s², rho0=1025 kg/m³, f=1e-4 s⁻¹, beta=0 and no dissipation or forcing.
Background currents are +0.025 and -0.025 m/s, with an interface slope in thermal
wind balance. Layer depths remain close to their reference values.

The internal deformation radius is approximately 21.9 km. Channel wavenumbers
are k=0.6/Ld and l=0.4/Ld, giving an x-periodic wavelength about 229 km and channel
width about 172 km. The shear Rossby number delta_U/(f Ld) is about 0.023.
A 0.001 m interface disturbance is initialized using the growing QG eigenmode.
The full nonlinear SW equations are integrated for two predicted e-folding times,
about 60.1 days; growth is fitted after the first half e-folding time.

The independent reference is the two-layer Phillips QG normal-mode problem:

```text
F_i = f²/(g' H_i), K² = k²+l²
M = [[-K²-F_1, F_1], [F_2, -K²-F_2]]
Q_y = [beta+F_1(U_1-U_2), beta-F_2(U_1-U_2)]
c M psi = (diag(U) M + diag(Q_y)) psi
growth rate sigma = k Im(c).
```

For equal depths, beta=0 and U_1=-U_2=U, the closed-form unstable branch is
sigma=k U sqrt((2F-K²)/(2F+K²)). A unit test independently checks the matrix
reference against this expression and verifies neutral branches. This is a
small-Rossby-number reference, not exact full-SW theory; finite interface-slope
and ageostrophic corrections can remain at infinite horizontal resolution.
The channel setup and thermal-wind mechanism are described in
[Oxford's two-layer baroclinic-wave tutorial](https://www.physics.ox.ac.uk/research/group/geophysical-and-astrophysical-fluid-dynamics/tutorials/1/1-5).

Reference growth rate: 3.85330e-7 s⁻¹, or an e-folding time about 30.0 days.

| Grid | Measured growth s⁻¹ | Difference from QG | Numerical energy loss / eddy energy gained |
| --- | ---: | ---: | ---: |
| 16 × 12 | 3.66479e-7 | -4.89% | 3.96% |
| 24 × 18 | 3.76935e-7 | -2.18% | 1.73% |
| 32 × 24 | 3.80623e-7 | -1.22% | 0.97% |

The finest growing-mode fit has R² greater than 0.99999. A no-shear control has
negligible fitted growth (about 1.1e-5 of the unstable reference). Doubling the
seed amplitude changes the coarse-grid growth rate by less than 2e-7 relatively,
confirming that this comparison measures the small-perturbation regime.

Mean potential energy decreases and eddy energy increases; mean kinetic energy
also participates in the exchange. At 32×24, mean PE decreases by about 14.08 MJ,
eddy energy increases by 15.50 MJ and mean KE decreases by 1.56 MJ. Total numerical
energy loss is about 0.15 MJ. Normalizing this loss by the evolving eddy energy,
as in the table, avoids hiding numerical errors behind the much larger background
energy reservoir.

The benchmark requires converging growth/energy errors, finest growth within 2%
of QG, finest energy defect below 1.1% of eddy energy gained, exponential growing
fits, negligible control growth, seed-amplitude independence and positive layer
thicknesses. It also checks column depth and transport divergence. These limits
apply to this resolved weak-shear experiment, not all multilayer initial states.

## Constraint roundoff in long integrations

The longer growth runs exposed off-constraint growth from accumulated floating-
point errors, which short integrations did not show. The runner now represents
bottom thickness as a dependent variable under a solid-bottom lid and removes
roundoff transport divergence after RK combinations. The physical stage
tendencies still use the pressure constraint derived in the equations document.

Cleanup rejects depth changes exceeding 128 machine epsilons times total depth,
and rejects transport corrections exceeding 1e-10 times max(1, maximum absolute
layer transport). It is not a positivity limiter or a repair for invalid time
steps. Tests explicitly reject genuine mass violations; conservation and
third-order temporal convergence tests still pass. Pressure solvability checks
allow the estimated roundoff of the input flux differences while independently
rejecting incompatible actual mass sources.

## Finite-amplitude animation follow-up

The numerical checks below describe the original uniform-shear case. The current
localized-jet movie revision is described under [revised views](#revised-localized-jet-views).

[Experiment 16](../README.md#experiment-16-two-layer-baroclinic-instability)
now follows the instability through nonlinear saturation and rolled-up eddies.
It uses the same physical channel, with a 1 m seed, 64×48 cells, Ah=2 m²/s and
180 days of integration. Initial exponential growth fitted over days 10–40 is
3.75525e-7 s⁻¹ (R²=0.999925), 2.54% below the inviscid small-amplitude QG reference.
Finite seed amplitude, finite resolution and viscosity distinguish this run from
the linear-regime benchmark above.

Peak eddy energy is 7.394e13 J, about 242 times its initial value. Minimum layer
thickness is 477.98 m; layer-volume drift is below 4.1e-12 relatively. The maximum
energy defect, after accounting for viscosity work, is 0.6045% of peak eddy energy,
and PV power in the upper spectral third stays below 0.187%.

A 32×24 repeat gives peak eddy energy 7.251e13 J (1.93% lower), energy defect
2.19% of peak eddy energy and PV-tail fraction 1.78%. The finer grid therefore
reduces the measured numerical errors while retaining the same large-scale
energy evolution. A matched 32×24 no-shear control has no eddy-energy amplification.
Late-time filaments are not claimed to agree pointwise between resolutions.

`scripts/16_baroclinic_instability.py --compare` evaluates twelve saved-run checks
and writes `animations/experiment_16_validation.json` and a comparison figure.
The animation itself has 241 frames with uniform 0.75-day spacing at 10 fps;
its interface/PV ranges and all colorbar dimensions have been verified fixed
throughout the GIF.

## Revised localized jet views

The current three-movie family uses the existing localized jet, with
xi_0(y)=(f delta_U/g') W tanh((y-Ly/2)/W) and opposing sech² velocities,
where W=Ly/6. The simulation contains two wavelengths on a 458×172 km,
64×24 grid; two visual copies produce the four-wavelength panorama. H, density
contrast, f, viscosity, initial seed and grid spacing match the earlier
four-wavelength localized case. The run spans 250 days at 1.25-day output spacing.

The two-wave integrated energies multiplied by two match the four-wave energies
to 5e-10 relative tolerance, validating the domain reduction for this symmetric
initial condition. Repeated copies are not independent simulations. Minimum
thickness is 492.28 m, the energy defect is 1.27% of peak eddy energy and the PV
spectral-tail fraction stays below 0.50%. The uniform-shear Phillips growth rate
is not an exact reference for a tanh jet; its metadata now marks that comparison
inapplicable rather than reporting a misleading fundamental-wavenumber value.

Main maps show interface height, layer relative curl divided by f, and the
barotropic streamfunction. The latter is recovered from the divergence-free,
transport-weighted velocity sum(h_i u_i)/sum(h_i), not the unweighted velocity
half-sum. Tests reconstruct its transverse velocity and verify a weighted-flow
analytical example. There are no current arrows. The separate energy movie
also shows barotropic KE; barotropic and zonal-eddy KE are overlapping
diagnostics, so their curves are not additive compartments.

The 3D movie uses the interface as its geometry, upper-layer relative vorticity
as surface colour and barotropic streamfunction on the floor. Cubic interpolation,
shading and exaggerated relief are drawing choices only. Simulation fields,
energies and flux budgets are unchanged by interpolation or periodic repetition.

### Mean APE rebound

For each saved state the zonal-mean continuity equation is evaluated directly:

```text
partial_t mean(h_i) = -partial_y mean(h_i v_i)
mean(h_i v_i) = mean(h_i) mean(v_i) + mean(h_i' v_i')
d mean(APE)/dt = rho0 Lx integral mean(Phi_i) partial_t mean(h_i) dy.
```

The discrete calculation uses the model's face thicknesses and divergence.
It is checked against the actual layer tendencies and an independent centred
energy derivative. In the two-wave run, mean APE reaches 2.254e11 J at day
151.25 and subsequently rises by 5.725e12 J. From that time to day 250, the
sampled eddy-transport contribution is +9.447e12 J, while mean transport contributes
-3.833e12 J. Their +5.615e12 J sum differs from the saved energy change by about
1.9%, reflecting finite output-time quadrature; no exact time-integrated closure
is claimed at this cadence.

The mean north-minus-south interface contrast changes from +14.86 m initially
to -6.90 m at day 250. Thus the mean interface passes through near-flatness and
develops opposite tilt. Mean APE, quadratic in displacement from a flat interface,
can rise during this nonlinear wave–mean-flow exchange. This behaviour is
consistent with [baroclinic wave–mean oscillations](https://journals.ametsoc.org/view/journals/atsc/63/11/jas3788.1.xml).
The normal velocity at the sidewalls is zero, but this does not exclude a role
for the walls in setting phases and timing; a width/boundary sensitivity study
would be needed to isolate a reflection mechanism.

`animations/experiment_16_ape_rebound.json` records the measured contrast and
transport integrals. The source fields, streamfunction, barotropic KE and power
series are in `animations/experiment_16_two_waves/`.

## Experiment 17: beta stabilization and wind-generated flow

The beta sweep holds the uniform zonal velocities ±0.025 m/s fixed and uses
β/βcrit = 0, 0.5, 1.5, where βcrit = f₀²ΔU/(g′H). The basic interface includes
the zero-mean quadratic correction needed for thermal-wind balance with f(y).
The common seed uses local face f. This is a finite-channel, full nonlinear SW
comparison against a QG threshold, rather than a claim that the QG threshold
is exact at finite Rossby number.

At β=0 and 0.5βcrit, early amplitude growth rates are 3.68e-7 and 3.27e-7 s⁻¹
(respectively 4.4% below and 2.7% above the inviscid QG predictions). At
1.5βcrit, both unperturbed layer PV gradients are positive throughout the
channel. Eddy energy remains bounded at 2.42 times its initial value over
180 days, compared with more than 200-fold amplification in the unstable cases.
The largest numerical energy defect is 2.19% of peak eddy energy. All six beta
comparison checks pass; see `animations/experiment_17_beta_validation.json`.
Stable cases can propagate and exchange energy without exponential growth.

The wind case uses exactly resting, flat initial data. Upper-layer stress has a
broad sin(πy/Ly) profile; it ramps for 20 days and is then held fixed. A temporary
1% zonal wind variation is removed after ten days. Consequently later growth
is not sustained by direct zonally varying forcing. A linear-about-rest control
uses identical stress and bottom drag. Wind work and dissipative power are
included explicitly in the energy balance, and meridional eddy thickness flux
measures transfer out of zonal-mean APE. The control is not a tangent model
linearized about the evolving current.

Uniform-stress exploratory runs remained stable and are preserved separately
under directories ending `_uniform_stress_trial`. They are not represented as
instability demonstrations. The meridionally varying mean stress supplies the
vorticity forcing needed for the final wind-generated jet in this setup.

### Wind-run validation (Ah = 50 m²/s)

The final 64×24 run spans 600 days. Eddy energy grows by
3.79e+09 times its value when the ten-day wind
seed ends, and exceeds the linear control peak by
3.79e+09. Meridional eddy thickness transport
releases 8.864e+14 J of mean APE up to
the eddy-energy peak at day 477. Integrated wind work is
2.543e+15 J. Numerical energy defect is
0.74% of wind input and
2.78% of peak eddy energy.
Minimum layer thickness is 450.12 m. All eight wind checks pass.

For snapshots whose eddy energy exceeds 0.01% of its peak, the maximum
high-wavenumber PV power fraction is
0.22%. The unfiltered maximum is
5.67% during the first days of wind
spin-up, when interface eddies are less than 0.1 mm RMS. Both raw and active
fractions are retained in the report.
A 32×12 repeat also becomes unstable. The 1 m RMS interface-eddy threshold is
crossed at day 421.5 on the production grid and day
423 on the coarse grid; peak eddy energies differ by
3.9%. This supports the qualitative
instability mechanism; onset timing and nonlinear morphology are not established
as converged quantitative predictions. The earlier Ah=2 runs are retained in
`*_low_viscosity_trial` directories; they show sharper, poorly resolved late
vorticity structure and are not the final animation data.

Reports: `animations/experiment_17_wind_validation.json`,
`animations/experiment_17_wind_resolution.json`, and
`animations/experiment_17_wind_diagnostics.png`. Both GIFs have globally fixed
colour limits and axes. The beta GIF has 121 frames; the wind GIF has 201,
all at 10 fps. All 184 tests pass with each backend; the short all-case rendering
smoke run also passes.

## M6 configuration, bathymetry and surface-treatment gate

### Layer-count and closure matrix

`tools/validate_multilayer_configurations.py` propagated every gravity mode for
1, 2, 3 and 5 active layers across solid-bottom/reservoir and rigid/free choices:
40 propagating cases, all passed independently with both backends. Maximum
relative frequency error against the **discrete** C-grid mode reference is
1.267e-06; maximum relative energy drift is 2.531e-04; maximum layer
volume drift is 3.634e-13. This isolates time stepping from the known
second-order spatial dispersion. Histories agree across backends to
1.71e-12 m in layer thickness. A one-layer solid-bottom lid has no gravity mode
and is covered instead by barotropic projection/PV tests.

Examples in experiment 18 use **nonlinear** dynamics at small amplitude: 2.5,
three and 5.5 layers, plus a free-surface three-layer case. They are separate
from the linear reference matrix. Their relative energy drifts are below
1e-6 over one slow-mode period. Plot sections label their relief exaggeration.
The broader layer-count gate validates waves and weak nonlinear forced flows;
it does not claim finite-amplitude instability validation for every N.

### Solid-bottom relief

`bottom_height` changes only the lowest resting thickness. Tests cover exact
rest with flat surface/internal interfaces (N=1,2,4, both surfaces and horizontal
boundary choices), independent legacy one-layer tendencies, a chain-rule
energy check, variable-coefficient manufactured pressure, a roughly 40:1 depth
contrast, kinetic-energy-orthogonal projection, shear preservation,
nonconvergence rejection, and geometry-aware bitwise restart parity.

Experiment 19 retains nonlinear terms and has planetary beta=0. Opposite slopes
produce westward/eastward topographic Rossby waves; measured frequencies differ
from the effective-beta approximation by 0.839%. Relative energy drift is
3.26e-9 and maximum saved transport divergence is below 1.74e-21 m/s. Saved
variable-depth pressure solves need at most six CG iterations in this example.
The flat-bottom control stays stationary. Its maps show transport
streamfunction, never an evolving sea level under the rigid lid.

### Matched surface treatments

Experiment 20 integrates the same two-layer instability for 180 days on 24×18
cells, retaining g=9.81 m/s² and the 1025/1027 kg/m³ densities. The free surface
is initialized with the required geostrophic elevation; the initial internal
interface and velocities match the projected rigid-lid case.

All seven comparison checks pass. Relative interface difference through day 60
is 0.074%; fitted early growth
rates differ by 0.052%. Peak eddy energies agree within
0.042%. Both runs remain
positive, conserve layer volumes and reach nonlinear saturation. Maximum actual
free-surface elevation is 3.67 cm; lid
height is identically zero. This demonstrates agreement in a regime with small
surface motion; it does not assert equivalence for external gravity waves or
large surface displacements.

The selected time steps are 360 s (lid) and
11.318 s (free). Recorded wall times are about
1.1 and 13.9 minutes respectively
on this machine. These long-run timings include ordinary concurrent validation
load and are indicative, not a portable performance guarantee.

### Performance and memory

Profiling found periodic curl/diffusion and repeated pressure operations among
the principal costs. The implementation now uses compiled periodic kernels
when Numba is selected, caches discrete FFT inverse eigenvalues, reuses the
verified pressure residual, and computes base Coriolis arrays once per layer
loop. Random rectangular/seam/wall tests reproduce the NumPy reference stencils,
including 1×1 grids. The same optimized source passes the original five-case
Phillips benchmark: all 12 checks, 1.22% finest growth error and 0.971% numerical
energy defect relative to eddy-energy gain.

Benchmarks below use 64×32 cells, 200 requested steps, nonlinear dynamics,
Ah=10 m²/s, rigid solid columns, and exclude imports/JIT warm-up. Numba is used
for before/after/relief. Relief amplitude is 20% of lowest nominal thickness
(10% of total depth for two layers, 4% for five). Timings are medians, with
raw repeats and profiles saved. Five after repeats and three before repeats
were measured on the same arm64 machine. These are short local
measurements and naturally include machine-load variability.

| Layers | Before [ms/step] | After [ms/step] | Reduction | NumPy [ms/step] | Relief [ms/step] | Traced peak [MiB] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2.84 | 2.30 | 19.1% | 3.44 | 9.69 | 1.65 |
| 5 | 4.67 | 3.38 | 27.7% | 5.94 | 9.08 | 3.75 |

The traced peak covers allocations during the run, including retained output;
it excludes interpreter/import/JIT baseline and is not process RSS. The table
shows two or three stored states (floating-point step rounding may add a final
short step). History cost for T snapshots is approximately
8 T N [Ny Nx + Ny(Nx+1) + (Ny+1)Nx] bytes for h/u/v alone. Additional interface,
pressure and diagnostic histories add to this; choose `out_vars` and
`save_every` accordingly. Work arrays scale with layer count and grid size;
hydrostatic matrix application is O(N² Ny Nx), and each pressure FFT is
O(Nx Ny log(Nx Ny)). Variable-depth solves multiply pressure cost by their
CG iteration count and retain matrix-free storage. The bounded FFT cache holds
at most 16 grid spectra. The explicit free surface additionally reduces the
allowed time step through its external mode. No new runtime dependency was
introduced.

Reproduce the measurements with `tools/benchmark_multilayer.py --profile
--memory`; use `--relief .2`, `--surface free`, `--boundary reservoir` and
`--layers` to inspect other regimes. Set `SHALLOWWATER_USE_NUMBA=0` for the
NumPy branch. Raw reports are `animations/m6_validation/performance_*.json`.

### Supported and deferred regimes

| Configuration | Evidence | Current limit |
| --- | --- | --- |
| Solid, flat, rigid lid | Full mode matrix; two-layer instability through saturation; barotropic PV transport | Strong shear/outcropping not certified |
| Solid, flat, free surface | Full mode matrix; matched two-layer instability; nonlinear three-layer mode | Explicit external-mode time step |
| Inactive reservoir, rigid or free surface | Full mode matrix; weak nonlinear forcing; 2.5/5.5-layer examples | No solid-column projection; arbitrary-N instability not benchmarked |
| Solid with relief, either surface | Exact rest, independent one-layer fluxes, pressure/energy/restarts; topographic waves | Lowest reference layer only; fully wet rectangle |

Bathymetry above a reservoir is rejected. Fixed, stable Boussinesq densities,
positive layers and rectangular closed/x-periodic boundaries remain required.
No entrainment, active density, wetting/drying, outcropping, open boundaries,
moving topography or general locally uncompensated rigid-solid volume sources.
Energy/PV conservation is measured and converges in the tested cases; the
current spatial operators do not conserve these invariants exactly. General
bathymetry/shear instability convergence is not established by the wave cases.

### Evidence and reproduction

- `animations/m6_validation/configurations/summary.json` and the matching
  `configurations_numpy/summary.json`: 40-mode matrices, configurations, source
  fingerprints and per-case histories/restarts.
- `backend_agreement.json`: direct numerical-history comparison.
- `topographic/summary.json`: six topographic/control checks.
- `surface_comparison/summary.json`: seven matched-instability checks.
- `phillips_regression/summary.json`: all 12 original instability checks.
- `performance_before.json`, `performance_after.json`, `performance_numpy.json`
  and `performance_bathymetry.json`: timing repeats, allocation peaks/profiles.

All **240 tests pass with each backend**, including the original regressions.
Experiments 16 and 17 also pass short all-view rendering smoke runs under the
extended model. Experiments 18–20 have runnable notebooks and fixed plot scales.
