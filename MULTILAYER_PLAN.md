# Multilayer shallow water development plan

Status: M1–M6 complete for the documented regimes. The solver has broader
layer-count/surface validation, solid-bottom relief, nonlinear instability
comparisons and measured performance/cost documentation. Deferred physical
extensions are listed below; completion does not certify arbitrary strong flows.

Last updated: 2026-12-11.

Build a multilayer shallow-water solver for baroclinic instability and related
teaching experiments. Support N active layers, with either a solid bottom or a
deep motionless lower reservoir. Enable rigid lid by default throughout the
multilayer API, including its one-active-layer configurations. Retain an explicit
free-surface option and preserve the existing single-layer API and experiments.

## Tracking conventions

- Check a task only after its implementation and relevant validation pass.
- Record evidence, commands and remaining limitations in the development log.
- Complete each milestone's acceptance gate before building experiments on it.
- Update the current milestone and next action when work stops or resumes.

Current milestone: M6 complete (2026-12-11).

Next action: no remaining task in the agreed M1–M6 scope. Select a separately
scoped extension from Deferred work when needed. The completed evidence and
supported-regime matrix are in `docs/multilayer_validation.md`.

## Agreed scope

- [x] Inspect the existing single-layer solver and identify reusable components.
- [x] Agree an N-layer architecture, validated first with two active layers.
- [x] Agree `rigid_lid=True` as the multilayer default.
- [x] Agree full nonlinear dynamics for the first instability demonstration.
- [x] Implement and validate the solver milestones below within documented regimes.

| Configuration | Active layers | Lower boundary | Default surface treatment |
| --- | ---: | --- | --- |
| N layers | N | Solid bottom | Rigid lid |
| N + 1/2 layers | N | Deep motionless denser reservoir | Rigid lid |

Initial scope: hydrostatic Boussinesq dynamics, fixed stable layer densities,
immiscible layers, flat bottom, x-periodic channels and closed rectangular basins.
Layers must remain positive. No entrainment, mixing, outcropping or wetting and
drying in the first version. Add bathymetry only after the flat-bottom validation
passes. Keep the existing model available throughout development.

## M1 Formulation and public interface

- [x] Write the layer continuity and vector-invariant momentum equations, with
  explicit elevation, density, pressure and interface sign conventions.
- [x] Specify thickness `h[layer, y, x]` and staggered layer velocities `u`, `v`;
  distinguish reference thickness from instantaneous thickness.
- [x] Derive hydrostatic pressure coupling for a solid bottom and for a motionless
  deep reservoir; verify the one-layer and reduced-gravity limits algebraically.
- [x] Specify separate choices for lower boundary and `rigid_lid`, avoiding a
  floating-point layer-count parameter such as `2.5` in the numerical core.
- [x] Specify a multilayer parameter object and runner; proposed public names are
  `MultilayerParams` and `run_multilayer_model`.
- [x] Define forcing, hook, output, restart and cache contracts, including derived
  surface/interface elevations and diagnostic lid pressure.
- [x] Define the linear option as linearization about rest with specified reference
  thicknesses. Explain that it cannot demonstrate shear instability around a
  finite background current; retain independent momentum-advection control.

Acceptance gate: equations and API document cover 1, 1.5, 2, 2.5 and arbitrary N,
with worked two-layer pressure and geostrophic-balance examples.

Gate passed: [equations and API contract](docs/multilayer.md),
`src/shallowwater/multilayer.py` and the analytical/configuration tests in
`tests/test_multilayer.py`. Tests cover
one-layer limits, two-layer wave speeds and thermal-wind sign, direct hydrostatic
reconstruction, reservoir closure, N-layer modes and the default surface choice.

## M2 Layer state and free-surface dynamics

Implement the free-surface branch first as a validation reference; the public
multilayer default remains rigid lid once the solver is released.

- [x] Add configuration validation for ordered densities, positive thicknesses,
  compatible shapes and lower-boundary requirements.
- [x] Reuse existing 2D C-grid operators per layer initially; keep their existing
  NumPy and Numba interfaces intact.
- [x] Implement conservative layer mass fluxes and coupled pressure gradients.
- [x] Implement layer momentum advection, rotation, lateral viscosity and drag.
- [x] Apply wind stress to the upper layer and solid-bottom drag to the lowest
  layer; make any reservoir drag an explicit separate choice.
- [x] Implement optional interfacial stress with equal and opposite momentum
  exchange and a dissipative energy budget.
- [x] Adapt the integrator, snapshots and restarts to the layer dimension.
- [x] Compute explicit stability bounds using the fastest coupled gravity mode,
  layer currents, rotation and configured dissipation.
- [x] Stop with useful diagnostics before a layer becomes invalid; do not silently
  repair negative thickness by clipping away a mass-budget error.

Acceptance gate: one-layer results agree with the existing solver; two-layer
external/internal wave speeds and individual layer-volume budgets pass tests.

Gate passed: `multilayer_dynamics.py` and `multilayer_runner.py`, tested against
legacy linear integrations and nonlinear one-layer tendencies, analytical
propagating modes and per-layer volume budgets. Restart files preserve prognostic
transports and absolute time; nonautonomous split runs match uninterrupted runs
bitwise. A six-hour adjustment example in the equations document was executed.

## M3 Rigid lid and pressure constraint

For a solid-bottom column, a fixed surface constrains the sum of layer thicknesses
to the prescribed water-column depth and requires divergence-free total transport
when there is no net volume source. The lid pressure enforces that constraint.
For an inactive lower reservoir, the bottom active interface can move: the same
fixed-active-depth constraint must not be imposed. Derive its closure from the
motionless reservoir and fixed surface together.

- [x] Derive the discrete pressure equation for each lower-boundary choice,
  including the treatment of wind, layer sources and boundary fluxes.
- [x] Implement the solid-bottom thickness-weighted elliptic pressure solve using
  discrete gradients/divergence consistent with the C-grid transport equations.
- [x] Define wall/periodic boundary conditions, pressure gauge, solvability checks,
  solver tolerance and convergence-failure behaviour.
- [x] Choose a solver and dependency strategy suited to the lightweight package;
  verify the discrete operator before optimizing or adding a dependency.
- [x] Enforce the constraint at consistent time-integration stages; validate the
  resulting order of accuracy rather than adding an unchecked end-of-step fix.
- [x] Implement and validate the distinct rigid-lid reservoir closure.
- [x] Reject incompatible volume sources or require an explicitly configured
  compensating flux; do not silently remove their global mean.
- [x] Diagnose volume-constraint error, transport divergence and pressure residual.
- [x] Use internal-mode and advective stability bounds for constrained runs, while
  retaining explicit Coriolis and diffusion restrictions.
- [x] Test that the default is rigid lid for every multilayer configuration and
  that `rigid_lid=False` selects the validated free-surface branch.

Acceptance gate: constraints remain within documented tolerances, no external
surface-gravity mode remains in solid-bottom rigid-lid runs, and slow internal
dynamics agree with free-surface solutions in the appropriate small-surface-motion
limit. Verify reservoir cases against their own reduced-gravity limits.

Gate passed for flat bottoms: solve the constant total-depth discrete Laplacian
with NumPy FFTs/even reflection, with no added dependency. Integrate thickness and
face transports so lid constraints are linear and maintained at every SSP-RK3
stage. Tests measure stage constraints, nonlinear third-order time convergence,
steady thermal-wind balance and slow-motion agreement with the free-surface model.
The inactive-reservoir branch uses its own closure and has no solid-column solve.

Source limitation: under a solid-bottom lid, each forcing/hook source must be
locally column compensated (`sum(Q)=0`); other sources are rejected explicitly.
Supporting general globally compensated but locally nonzero column sources is
deferred because it changes the transport constraint. Current support does not
claim outcropping, variable bottom depth or validated strongly sheared regimes.

## M4 Physical and numerical validation

- [x] Preserve the full existing regression suite and legacy public API.
- [x] Test motionless flat and hydrostatically balanced states.
- [x] Test inertial oscillations and geostrophically balanced sheared currents.
- [x] Test vertical normal modes for two and three or more layers against the
  eigenvalues of the linear pressure/thickness coupling.
- [x] Test internal deformation radii and linear Rossby-wave propagation.
- [x] Measure mass, energy and momentum budgets where the chosen boundaries and
  forcing imply conservation; demonstrate convergence of numerical errors.
- [x] Check layer potential vorticity behaviour in smooth unforced runs without
  claiming exact discrete PV conservation from the current operators.
- [x] Check drag and interfacial stress energy sinks against diagnosed budgets.
- [x] Verify temporal/spatial convergence, backend agreement and restart parity.
- [x] Establish a reproducible two-layer instability benchmark with a documented
  linear growth-rate reference using the same parameters and boundaries.

Acceptance gate: record tolerances and convergence evidence, including separate
growth-rate validation for instability and nonlinear robustness checks.

Gate passed in the documented flat-bottom regimes: see
[physical validation](docs/multilayer_validation.md),
`tests/test_multilayer_physics.py` and `tools/validate_multilayer.py`.
The full suite has 165 passing tests with each backend. The longer five-case
benchmark passes all 12 quantitative checks, including resolution convergence,
no-shear/amplitude controls and energy conversion. At 32×24, measured growth is
1.22% below the Phillips QG reference and numerical energy loss is 0.97% of eddy
energy gained. The reference is asymptotic QG, not exact full-SW theory.

Long-run correction: accumulated roundoff exposed off-constraint growth beyond
short-test durations. Under a solid-bottom lid, bottom thickness is now dependent,
and guarded roundoff-only transport projections follow RK combinations. Genuine
mass/transport violations still abort. Temporal convergence, mass budgets and
bitwise restart parity pass with this correction. Finite-amplitude saturation
and strongly sheared/outcropping states remain unvalidated.

## M5 First baroclinic instability experiment

- [x] Choose an unused experiment number when implementation begins: 16 is reserved.
- [x] Set up a two-layer periodic channel with a flat bottom and rigid lid.
- [x] Construct a discretely balanced zonal flow with vertical shear and a tilted
  interface; choose weak horizontal shear to limit barotropic contamination.
- [x] Select resolved deformation radius, channel dimensions and shear supporting
  a growing mode, while keeping layers positive and initial Rossby number small.
- [x] Add a small balanced disturbance and retain full nonlinear dynamics.
- [x] Measure exponential perturbation growth before nonlinear saturation, and
  diagnose mean available potential energy conversion to eddy energy.
- [x] Run a stable or weaker-shear comparison and resolution checks to distinguish
  physical growth from initialization noise and numerical instability.
- [x] Plot interface displacement, layer currents/PV and growth/energy diagnostics
  with fixed color ranges, contour levels and layout throughout each animation.
- [x] Label diagnostic lid pressure separately from surface elevation: the rigid
  lid has no evolving sea-level anomaly to animate.
- [x] Save reproducible configurations, checkpoints and rendering metadata; add a
  runnable script, notebook and README entry.

Acceptance gate: the demonstration shows growing baroclinic waves and eddies,
supported by growth-rate and energy-conversion evidence.

Gate passed: `scripts/16_baroclinic_instability.py`, its notebook and
`animations/eta_16_baroclinic_instability.gif` (180 days, 64×48 grid, 241 frames).
The internal interface, upper/lower PV and current arrows, and energy conversion
are shown on fixed axes/scales. Initial 1 m seed; Ah=2 m²/s; no wind/bottom drag.
Peak eddy energy grows by 242 times; minimum thickness is 477.98 m. Numerical
energy defect is 0.60% of peak eddy energy and PV spectral tail is below 0.19%.
A 32×24 repeat agrees on peak energy within 2% and shows larger numerical error;
a 32×24 no-shear control does not amplify. All twelve saved-run comparison checks
pass. Fine-grid early growth is 2.54% below the inviscid QG reference. Full suite:
168 tests pass with each backend. GIF timing, color ranges and colorbar geometry
were checked across every frame. Reproduction commands and scope limits are in
the README and physical-validation report.

Display revision (2026-12-11): the current movie family uses the localized tanh
interface/sech² jets, with two simulated wavelengths repeated twice in x.
The 250-day, 64×24 physical history is saved separately in
`animations/experiment_16_two_waves/`; earlier uniform-shear and four-wave runs
are retained. Main maps now show interface displacement, upper/lower relative
vorticity and transport-weighted barotropic streamfunction, with no arrows or
energy panel. Displacement/energy and a smooth 3D interface have separate GIFs.
All share 201 frames at 10 fps and fixed plot scales. Display copies do not
multiply integrated energy. The two-wave energies times two reproduce the
four-wave energies to 5e-10 relative tolerance. All 174 tests pass with each
backend, including streamfunction reconstruction, relative curl, periodic
drawing and the mean-APE flux budget.

APE rebound diagnosis: mean APE reaches its minimum at day 151.25, then eddy
meridional thickness transport rebuilds the mean interface profile. The initial
north–south interface contrast +14.86 m becomes -6.90 m at day 250: the mean
profile overshoots flatness and tilts oppositely. The budget demonstrates an
interior energy transfer, but does not isolate wall influence on its timing.

## M6 Generalization and follow-up experiments

- [x] Demonstrate the same API with 2.5 layers, three layers and N + 1/2 layers;
  validate both surface treatments for each supported lower-boundary choice.
- [x] Add tested bathymetry support, initially confined to the lowest layer over
  a solid bottom; document geometric restrictions.
- [x] Add wind-driven spin-up after the initialized instability case is established.
- [x] Demonstrate beta stabilization with matched shear, basic-state balance,
  PV-gradient checks and an independent QG growth comparison.
- [x] Compare rigid-lid and free-surface instability experiments.
- [x] Profile layer loops and the pressure solve, then optimize measured bottlenecks.
- [x] Document supported regimes, runtime/memory costs and deferred limitations.

Acceptance gate: advertised configurations have working examples and regression
coverage; distinguish fully validated features from experimental extensions.

## Development log

| Date | Milestone | State and evidence | Next action |
| --- | --- | --- | --- |
| 2026-12-09 | Planning | Existing solver inspected; scope and rigid-lid default agreed; implementation has not started. | Complete M1 equations and API contract. |
| 2026-12-09 | M1 complete; M2 started | Added immutable `MultilayerParams`, state validation, interface geometry, hydrostatic pressure matrices and resting-state modal speeds. Documented both lower-boundary closures and the runner contract. Full suite: 112 passed with Numba enabled; new suite: 36 passed with Numba disabled. | Implement layer tendencies and free-surface integration, then M3 pressure projection. |
| 2026-12-09 | M2 complete; M3 flat-bottom gate passed | Added nonlinear layer dynamics, wind/drag/interfacial stress, transport SSP-RK3, FFT lid pressure projection, step bounds, snapshots and versioned restarts. Full suite: 152 passed with each backend. Six-hour documented example: max column-depth drift 5.46e-12 m, transport divergence 1.09e-18 m/s and pressure residual RMS 1.88e-23 m/s². | M4 energy/PV budgets, spatial convergence and instability growth-rate benchmark. |
| 2026-12-09 | M4 documented-regime gate passed | Added energy/PV and power-budget diagnostics; inertial, three-layer mode, Rossby and material-PV convergence tests; direct backend evolution comparison. Added a reproducible five-case 60-day nonlinear SW growth benchmark. Finest growth error 1.22% against QG; energy defect 0.97% of eddy gain. All 12 benchmark checks and 165 tests with each backend pass. Fixed pressure cancellation tolerance and long-run roundoff constraint drift. | M5 experiment 16: finite-amplitude instability and animation through saturation. |
| 2026-12-09 | M5 complete | Added the 180-day two-layer instability GIF, notebook, resumable checkpoints and quality diagnostics. Verified finite-amplitude no-shear control and 32×24/64×48 resolution comparison. Peak eddy energy agrees within 2%; fine-grid energy defect 0.60%. All 12 comparison checks and 168 tests with each backend pass. | M6 extensions remain; requested animation complete. |
| 2026-12-11 | M5 animation revision complete | Computed two localized-jet wavelengths through 250 days and repeated them twice for display. Added relative-vorticity/barotropic maps, a separate displacement/energy movie, and a shaded 3D interface. No arrows. Diagnosed mean-APE rebound from signed meridional fluxes and reversed mean tilt. Energy per wavelength matches the older four-wave calculation; 174 tests pass with each backend. | M6 follow-ups remain. |

Verification commands for the latest entry:

```bash
SHALLOWWATER_USE_NUMBA=1 MPLCONFIGDIR=/tmp/shallowwater-review-mpl .venv/bin/python -m pytest -q
SHALLOWWATER_USE_NUMBA=0 MPLCONFIGDIR=/tmp/shallowwater-review-mpl .venv/bin/python -m pytest -q
SHALLOWWATER_USE_NUMBA=1 MPLCONFIGDIR=/tmp/shallowwater-review-mpl .venv/bin/python tools/validate_multilayer.py
```

## Deferred work

Layer outcropping, wetting and drying, entrainment, active density evolution,
temperature/salinity tracers, general open boundaries and additional vertical
physics require separate plans. Revisit positivity-preserving transport if the
validated instability experiments approach vanishing layer thickness.
General locally nonzero column sources under a solid-bottom rigid lid are also
deferred; only locally compensated sources are implemented in that configuration.


### Experiment 17 follow-up complete (2026-12-11)

Added `scripts/17_baroclinic_forcing.py` and its notebook. The 180-day beta sweep
compares zero, half-critical and supercritical beta at identical vertical shear.
Strong beta remains bounded with same-sign layer PV gradients; the other cases
grow at rates close to the independent QG calculation. The wind experiment
starts exactly flat and motionless, ramps upper-layer sinusoidal stress, removes
its small symmetry-breaking wind seed after ten days, and integrates 600 days.
It develops baroclinic eddies and extracts mean APE, while the linear-about-rest
control stays nearly zonal. Final wind viscosity is 50 m²/s; beta viscosity
remains 2 m²/s. Movies show fixed scales and repeat two physical wavelengths
for four-wave displays. Quantitative reports and a second-resolution wind run
are recorded in `docs/multilayer_validation.md`; timing and morphology remain
resolution-sensitive. All 184 tests pass with both backends. Other M6 items
remain open.


### M6 acceptance gate complete (2026-12-11)

- Propagated all 40 gravity modes for 1, 2, 3 and 5 active layers with both
  lower boundaries and surface choices, independently with NumPy and Numba.
  Added generic normal-mode helpers, weak nonlinear configuration tests and
  experiment 18 (2.5, three, 5.5, and free-surface three-layer examples).
- Added immutable lowest-layer `bottom_height`, local resting geometry,
  hydrostatic/energy consistency and FFT-preconditioned matrix-free CG pressure.
  Tests cover exact rest, manufactured solutions/strong depth contrast, weighted
  projection, energy, legacy one-layer parity and geometry-aware restart parity.
  Experiment 19 measures opposite topographic Rossby propagation at beta=0.
- Compared matched rigid-lid/free-surface nonlinear two-layer instability for
  180 days, with balanced initial free elevation. All seven comparison checks
  pass. Experiment 20 and its notebook show shared-scale interface evolution;
  separate diagnostics distinguish real sea level from lid pressure.
- Profiled and optimized periodic kernels and pressure work; measured roughly
  19–28% elapsed-time reductions in the two-/five-layer benchmark, with raw
  before/after profiles, NumPy/relief costs and memory figures retained.
- Documented supported regimes, limits, computational costs, all reproduction
  commands, notebooks and new animations. General-N waves/weak nonlinear forcing
  are validated; arbitrary-N finite-amplitude instability and strongly sheared
  topographic flows are not claimed as validated.

Validation: 240 tests pass with each backend. The original five-case Phillips
benchmark again passes all twelve checks. Both 40-mode matrices, six topographic
checks and seven surface-comparison checks pass. See
`docs/multilayer_validation.md` for measured values and evidence paths. Existing
user experiments and earlier numerical histories were retained.
