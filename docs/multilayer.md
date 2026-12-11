# Multilayer equations and implementation contract

Status: an experimental multilayer integrator is implemented, with optional
solid-bottom relief confined to the lowest reference layer,
rigid lid by default, optional free surface, conservative layer mass fluxes and
a diagnostic pressure solve. Analytical and numerical tests cover wave speeds,
balance, volume/constraint preservation, nonlinear temporal convergence and
restart parity. Energy/PV, convergence and small-amplitude instability results
are recorded in the [physical validation report](multilayer_validation.md).
Experiment 16 now demonstrates finite-amplitude instability and eddies with
control/resolution checks; see [its instructions](../README.md#experiment-16-two-layer-baroclinic-instability)
and [the development plan](../MULTILAYER_PLAN.md) for completed and follow-up work.

## Conventions and state

Use the hydrostatic Boussinesq approximation with fixed, strictly increasing
densities and no exchange of mass between layers. Density differences enter
buoyancy; a common `rho0` enters inertia. Use small relative density contrasts.
`g` is the prescribed surface restoring acceleration. This is a layered model,
not an implementation of continuously stratified or nonhydrostatic dynamics.

In this document active layers are numbered 1 to N from top to bottom; Python
indices start at zero. Boundary elevations z_0 through z_N increase upward,
with a reference surface at z_0=0. Thickness is h_i=z_(i-1)-z_i and reference
thickness is H_i. Write delta h=h-H and delta z=z-z_reference.

Nominal `H_i` are uniform and set flat resting internal interfaces. Optional
`bottom_height=b(y,x)` shifts the solid bottom upward from `-sum(H)`:

```text
H_reference,i = H_i                    (i < N)
H_reference,N = H_N - b(y,x)
D(y,x) = sum(H) - b(y,x)
delta h = h - H_reference
```

All pressure and energy anomalies use this **resting** reference geometry.
This adds no moving reference trajectory or prescribed background current.
Relief must leave the lowest reference layer strictly positive. `bottom_height`
is rejected above an inactive reservoir. Shape contracts:

| Field | Shape | Meaning and units |
| --- | --- | --- |
| `h` | `(N, Ny, Nx)` | Actual layer thickness, m |
| `u` | `(N, Ny, Nx+1)` | Zonal layer velocity, m/s |
| `v` | `(N, Ny+1, Nx)` | Meridional layer velocity, m/s |
| `z_interfaces` | `(N+1, Ny, Nx)` | All boundaries, including surface and bottom/reservoir interface, m |
| `lid_pressure` | `(Ny, Nx)` | Lid pressure anomaly divided by rho0, m²/s² |

Rigid lid fixes z_0=0, not lid pressure. Interface height and lid pressure must
not be presented as an evolving sea level. The existing single-layer `eta` state
and public functions retain their current meanings.

## Layer equations

For each layer, with horizontal velocity vector u_i and relative vorticity zeta_i:

```text
partial_t h_i = -div(h_i u_i) + Q_i
partial_t u_i + (f + zeta_i) k cross u_i
    = -grad(Phi_i + |u_i|²/2) + stress_i/(rho0 h_i) + dissipation_i
```

The discrete implementation will reuse the existing staggered 2D operators per
layer. Wind stress acts on the top layer; solid-bottom drag acts on the bottom
layer. Any interfacial stress contributes equal and opposite forces per area,
not equal accelerations in layers with different thicknesses.

`linear=True` replaces h_i in mass fluxes and stress denominators by the
resting reference thicknesses H_reference,i and
omits momentum advection. It linearizes about rest. It does not retain the
background-shear interactions needed for a linear shear-instability calculation.
The default for the new configuration is `linear=False`.
`momentum_advection=False` independently omits only momentum advection when
`linear=False`, keeping nonlinear mass fluxes.

## Hydrostatic pressure and lower boundary

Define g'_j=g(rho_(j+1)-rho_j)/rho0 at every active internal interface.
For a reservoir, also define g'_N using the reservoir density. Pressure-potential
anomalies in active layer i obey

```text
Phi_i = pi + g delta z_0 + sum_(j=1 to i-1) g'_j delta z_j
```

For a free surface pi=0. For a rigid lid pi is the lid pressure divided by rho0.
Reference hydrostatic potentials are constant horizontally and are subtracted.

### Solid bottom

z_N=-D, where D=sum(H)-bottom_height (or sum(H) for a flat bottom). For a free surface, delta z_0=sum(delta h), and
Phi=A delta h with the symmetric matrix

```text
A_ik = g + sum_(j=1 to min(i,k)-1) g'_j.
```

For rigid lid, sum(delta h)=0 and the hydrostatic part has the same matrix with
the common g term removed. Phi also contains the unknown common pi. It must be
determined dynamically from the total-transport constraint; it cannot be
replaced by zero. `hydrostatic_potential` therefore requires an explicit
`lid_pressure` argument in this configuration.

One active rigid-lid layer over a solid bottom has no thickness/gravity mode,
but can still have horizontally nondivergent barotropic flow. It needs the
pressure projection just as the multilayer solid-bottom case does.

### Deep motionless reservoir

The additional layer has a specified denser `reservoir_density`, no prognostic
velocity and effectively infinite depth. Its spatial pressure-potential anomaly
is zero. Unlike a solid bottom, z_N is allowed to move.

Define a_i=sum_(j=i to N) g'_j and G=g+sum_(j=1 to N) g'_j. Eliminating the
reservoir pressure gives:

```text
A_rigid,ik = sum_(j=max(i,k) to N) g'_j
Phi_rigid = A_rigid delta h
pi_rigid = sum_i a_i delta h_i

delta z_0,free = (sum_i a_i delta h_i) / G
A_free = A_rigid - a a^T / G
Phi_free = A_free delta h
```

These are derived from the pressure relation above and the zero reservoir
pressure condition. Both surface choices have N active gravity modes; the
inactive reservoir has already removed an independent external mode. A rigid
lid does not require divergence-free *active-layer* total transport here:
motion of the bottom active interface is balanced by the inactive reservoir.
No solid-bottom column projection should be applied to this configuration.

For one active layer, rigid lid gives Phi=g' delta h: the usual reduced-gravity
equations. Keeping the free-surface correction gives
Phi=[g g'/(g+g')] delta h under these pressure conventions; for g' much smaller
than g this approaches the same reduced-gravity limit. Thus “free surface” does
not reintroduce a full-depth external mode into an inactive-reservoir model.

## Worked two-layer balance and wave limits

With a solid bottom, let xi be upward displacement of the internal interface.
For rigid lid delta h_1=-xi and delta h_2=xi. Then

```text
Phi_1 = pi
Phi_2 = pi + g' xi
f U_1 = -partial_y pi
f U_2 = -partial_y(pi + g' xi)
f (U_1-U_2) = g' partial_y xi.
```

A positive northward interface slope therefore supports a more eastward upper
current for positive f. A balanced initialization must satisfy both layer
momentum balances, as well as the rigid-lid transport constraint.

The internal rigid-lid long-wave speed satisfies
c_internal²=g' H_1 H_2/(H_1+H_2). With a free surface, squared speeds are the
roots of lambda²-T lambda+P=0, where T=g(H_1+H_2)+g'H_2 and
P=g g'H_1 H_2. The one-layer free-surface limit is c²=gH.

For arbitrary N, free-surface and reservoir speeds are obtained from the
symmetric matrix sqrt(H) A sqrt(H). For solid-bottom rigid lid, restrict this
matrix to vectors orthogonal to sqrt(H) before taking eigenvalues; N-1 gravity
modes remain. `linear_wave_speeds` returns ascending speeds about rest, not a
complete CFL bound for a flowing or dissipative simulation.

## Rigid-lid pressure discretization

The integrator evolves thickness and face transports m_i=h_face,i u_i, using
reference H at faces for `linear=True`. Total transport is M=sum(m_i). The
solid-bottom rigid-lid constraints are linear in these prognostic variables:

```text
sum_i h_i = D
div(M) = 0
```

At each SSP-RK3 stage, first calculate h_t=-div(m)+Q and the velocity acceleration
a_i excluding the common lid pressure. The provisional transport tendency is
R_i=h_face,i a_i + u_i (h_face,i)_t. The second term is essential in nonlinear
runs; omit it only for the linear option's fixed H. Then solve and correct:

```text
div(D grad(pi)) = div(sum_i R_i)
(m_i)_t = R_i - h_face,i grad(pi)
```

For a flat bottom D=sum(H) is constant, even with nonlinear, spatially varying
individual layer thicknesses. Over relief, D is spatially variable and fixed
in time. Face coefficients are arithmetic averages of this same D, matching
the sum of layer face thicknesses. The discrete divergence and gradient compose into the same
operator used by the solve. The resulting derivatives preserve the linear
constraints, and SSP-RK3 combinations preserve them at each stage. Tests verify
third-order temporal convergence in a nonlinear sheared flow and observe the
constraints inside stage callbacks. Bottom thickness is a dependent variable;
after RK combinations, roundoff drift in this affine constraint and in total
transport is removed with strict correction bounds. Larger violations abort.
The [validation report](multilayer_validation.md#constraint-roundoff-in-long-integrations)
describes this long-run roundoff treatment and its regression checks.

Initial impermeability/periodicity is enforced on a copy of the input velocities.
A one-time transport projection removes any incompatible divergent barotropic
component, applying the same velocity correction in every layer at each face.
`initial_projection_max_velocity_change` reports the largest velocity change
from this projection. Restart transports are checked rather than reprojected.

Closed walls require the normal correction needed to enforce zero transport;
x-periodic runs require periodic pressure. Fix the constant pressure gauge to
zero mean. The implementation uses NumPy FFTs with even reflection at closed
walls and the exact discrete C-grid Laplacian eigenvalues, with no SciPy
dependency. With variable depth, the negative discrete operator is symmetric
positive semidefinite; conjugate gradients operates on its mean-zero subspace,
preconditioned by the constant-depth FFT inverse at mean D. No dense matrix is
formed. Default relative CG tolerance is 1e-11 and the iteration limit is 300.
Nonconvergence raises an error rather than accepting an unconstrained step.
Saved solid-bottom diagnostics include `pressure_iterations`. A nonzero mean right-hand side beyond relative tolerance 1e-12,
allowing for estimated roundoff in the input flux differences, is rejected.
The solve checks its maximum discrete residual against
1e-9 times the maximum right-hand side (also allowing input-flux roundoff); diagnostics
also report the actual RMS residual, transport divergence and column-depth error.

The first solid-bottom implementation requires each forcing/hook mass source to
be locally compensated: sum_i Q_i=0 in every column. It explicitly rejects even
globally balanced sources that require a nonzero local divergence of total
transport. General local net-column sources would require a time-dependent
constraint and source derivatives; they are deferred, never mean-subtracted.
Reservoir and free-surface configurations allow net active-layer mass sources.

An invalid/nonpositive thickness aborts integration without clipping. This is
not a positivity-preserving transport scheme or an outcropping model. The step
bound covers modal gravity waves, advection, rotation, viscosity and drag; it
does not certify hyperbolicity of arbitrarily strongly sheared multilayer flows.

## API and persistence contract

Available now:

```python
from shallowwater import MultilayerParams
from shallowwater.multilayer import linear_wave_speeds

params = MultilayerParams(H=(500., 1500.), densities=(1025., 1027.))
assert params.rigid_lid
speeds = linear_wave_speeds(params)

reservoir_params = MultilayerParams(
    H=(300., 700.), densities=(1025., 1026.),
    lower_boundary="reservoir", reservoir_density=1028.,
)
```

The helper module also provides `reference_layer_thicknesses`, `column_depth`,
`layer_elevations`, `pressure_coupling`,
`hydrostatic_potential` and `validate_multilayer_state`. Parameters copy input
sequences into immutable tuples. A zero-thickness layer or invalid rigid-lid
column is rejected rather than silently clipped.

Available runner:
`run_multilayer_model(tmax, dt, grid, params, forcing_fn=None, ic_fn=None, ...)`.
Here `tmax` is integration duration, and optional `start_time` sets absolute
callback/output time. A restart supplies its own absolute time. The final step
is shortened to end exactly at the requested time. Do not pass these parameters
to the existing `run_model`.

- Initial conditions return a mapping with `h`, `u`, `v` using the shapes above.
- Forcing returns a mapping with top-surface `taux_u`, `tauy_v` on 2D face grids
  (N/m²), and optional `Q` on all layer centres (m/s). Omitted fields are zero.
  Top-surface stresses are distributed by the solver, not by repeating them into
  every layer. General layer momentum forcing uses hooks. Scalar fields are
  broadcast; arrays must have exactly the stated grid shapes.
- Hooks return optional additive `dh`, `du`, `dv` tendencies of the matching layer
  shapes. Hooks run before constraint enforcement. Incompatible net sources fail
  validation; arbitrary hooks cannot bypass rigid-lid constraints.
  Callbacks must be deterministic and must not mutate the state: pressure
  diagnostics evaluate tendencies at saved states in addition to RK stages.
- Histories contain `time` and selected fields, each with a leading time axis.
  Derived `z_interfaces` and `lid_pressure` are optional outputs; free-surface
  runs reject `lid_pressure` as an output. Reported lid pressure is recomputed
  from the saved state and absolute time, in m²/s², rather than taken from an
  intermediate RK stage. Choose fields with `out_vars`; defaults are h/u/v.
- The result also contains `diagnostics` and a versioned `restart` record storing
  absolute time, full h and prognostic face transports, grid, parameters and dt.
  Use `save_multilayer_restart(path, result['restart'])` and
  `load_multilayer_restart(path)`, then pass `restart=record` to the runner.
  Grid/parameters/schema and the physical state are validated. Pressure is
  diagnostic and needs no warm start. Tests obtain bitwise-identical continued
  results at the same dt, including nonautonomous wind forcing.
- Restarts are state checkpoints, not forcing-aware caches. Callers must supply
  the same forcing and hooks for equivalent continuation. Experiment caches,
  when added, must also include model/forcing fingerprints and numerical settings;
  a partial plotting history is not a restart.

Dissipation parameters are `Ah` (m²/s), `r_bottom` and `r_reservoir` (1/s, mutually
restricted to the matching lower boundary). `interfacial_drag` is an optional
sequence of N-1 nonnegative coefficients (m/s): stress/rho0 equals the coefficient
times the velocity difference across that interface. Its layer forces cancel
and its relative-motion energy contribution is negative.

## Minimal two-layer run

```python
import numpy as np
from shallowwater import MultilayerParams, make_grid, compute_multilayer_dt, run_multilayer_model

grid = make_grid(32, 16, 800e3, 400e3, periodic_x=True)
params = MultilayerParams(H=(500., 1500.), densities=(1025., 1027.))

def initial(grid, params):
    x, y = np.meshgrid(grid.x_c, grid.y_c)
    xi = 5 * np.exp(-((x-400e3)**2 + (y-200e3)**2) / (60e3)**2)
    return dict(
        h=np.stack((500.-xi, 1500.+xi)),
        u=np.zeros((2, grid.Ny, grid.Nx+1)),
        v=np.zeros((2, grid.Ny+1, grid.Nx)),
    )

dt = .5 * compute_multilayer_dt(grid, params, initial(grid, params))
out = run_multilayer_model(
    6*3600., dt, grid, params, ic_fn=initial,
    out_vars=('h', 'u', 'v', 'z_interfaces', 'lid_pressure'),
)
```

This initializes an unbalanced internal-interface displacement at rest to observe
adjustment. It is not yet a baroclinic-instability demonstration. Run with
`rigid_lid=False` to retain the surface mode over a solid bottom, recalculating
dt for the changed configuration.

## References

The overall layered vector-invariant formulation follows the approach described
in the [MOM6 equations documentation](https://mom6.readthedocs.io/en/main/equations.html).
The solid-bottom transport projection follows the pressure-method principle in
the [MITgcm rigid-lid algorithm](https://mitgcm.readthedocs.io/en/latest/algorithm/algorithm.html#pressure-method-with-rigid-lid).
The matrices and limits above state the specific conventions derived for this
implementation; neither reference is a substitute for its analytical tests.


## Vertical modes and configuration examples

`multilayer_normal_modes(params)` returns ascending `speeds` and layer-by-mode
`thickness` and `velocity` arrays. Thickness vectors have unit maximum magnitude;
velocity vectors satisfy H_i u_i = c delta h_i. Solid-bottom rigid lids have
N-1 modes; every inactive-reservoir configuration has N. The vectors come from
the symmetric energy-coordinate eigenproblem, restricted to zero column
thickness anomaly when appropriate. `modal_initial_state` creates a resolved
right-moving periodic plane wave and requires f0=beta=0. It accepts both linear
and nonlinear configurations; the normal-mode prediction is a resting-state,
small-amplitude reference.

Neither helper claims global modes over bathymetry. `linear_wave_speeds` requires
an explicit `reference_thickness` N-vector for local speeds in a topographic
configuration. The runner instead uses a conservative maximum local row-sum
wave bound, including in its topographic linear branch.

Runnable examples (rigid lid is the default):

```bash
python scripts/18_multilayer_modes.py --layers 2 --boundary reservoir
python scripts/18_multilayer_modes.py --layers 3
python scripts/18_multilayer_modes.py --layers 5 --boundary reservoir
python scripts/18_multilayer_modes.py --layers 3 --surface free
```

Each displays actual interface displacement and a vertical section with clearly
labelled relief exaggeration. The corresponding notebook calls the same script.
`tools/validate_multilayer_configurations.py` propagates all 40 gravity modes
for 1, 2, 3 and 5 active layers across both surface/lower-boundary choices,
checking phase, amplitude, energy, volume and restart continuity. A one-layer
solid-bottom rigid lid has no gravity mode; its barotropic dynamics are tested
separately. This validates waves and weak nonlinear flows for the broader
configuration matrix, not finite-amplitude instability growth rates for every N.

## Bathymetry example and geometric restrictions

```python
import numpy as np
from shallowwater import MultilayerParams, reference_layer_thicknesses
x, y = np.meshgrid(grid.x_c, grid.y_c)
bottom = 100*np.exp(-((x-grid.Lx/2)/(grid.Lx/6))**2
                   -((y-grid.Ly/2)/(grid.Ly/6))**2)
params = MultilayerParams(H=(300., 700.), densities=(1025., 1027.),
                         bottom_height=bottom)
h_rest = reference_layer_thicknesses(params, grid)
```

`bottom_height` is an elevation anomaly in metres, not positive-down total depth.
Positive values make the lowest layer shallower; negative values deepen it.
`reference_layer_thicknesses` returns an independent writable `(N,Ny,Nx)` array
for initialization; `column_depth` returns D. Parameters make an immutable copy
of the supplied geometry and include it in restart validation. Old flat-bottom
restart records remain readable because the new parameter defaults to None.

The supported geometry is a rectangular, fully wet C-grid, with flat resting
surface/internal interfaces and relief confined to the lowest solid-bottom
layer. No land masks, stair steps through upper interfaces, wetting/drying,
outcropping, evolving bottom or reservoir topography. The transport scheme is
not positivity preserving and still stops on invalid thickness. Tests cover
both surface choices, linear/nonlinear fluxes, exact rest, manufactured variable
pressure, weighted orthogonal projection, sources/energy, and geometry-aware
restart parity. An additional manufactured solve tests a roughly 40:1 depth
contrast; this does not certify highly contrasted nonlinear flows.

`python scripts/19_topographic_rossby.py` compares flat, northward-shoaling and
northward-deepening columns at planetary beta=0. It plots **transport
streamfunction**, since the one-layer rigid lid has no evolving sea level.
D(y)=H exp[-beta_eff(y-Ly/2)/f] supplies an effective topographic beta of opposite
sign for the two slopes. All nonlinear terms remain active at small Rossby
number. Tests measure the expected propagation direction/frequency and energy
and transport-constraint errors.

## Rigid lid versus free surface

`python scripts/20_surface_comparison.py` computes the same two-layer shear
instability with both surface treatments. The free surface includes its
geostrophic slope (g eta_y = -f U_1) and the seed's surface pressure. Both runs
start with the same internal interface and projected velocities. Simply
switching off the lid with eta=0 would unbalance the background current.

The comparison retains g=9.81 m/s² and the 1025/1027 kg/m³ densities, so the
free-surface run must resolve the fast external gravity mode. It is substantially
more expensive. Early growth and interface agreement are checked before
nonlinear saturation; late trajectories need not remain pointwise identical.
Both curves are reported alongside actual free-surface elevation. Diagnostic
lid pressure is never substituted for sea level. `--smoke` runs a short example;
`--replot` requires compatible cached numerical histories.


## Runtime, memory and validated scope

See the [M6 validation gate](multilayer_validation.md#m6-configuration-bathymetry-and-surface-treatment-gate)
for the measured cost table, allocation formula and regime matrix. In this
checkout, two-/five-layer 64×32 rigid-lid benchmarks take about 2.3/3.4 ms per
step with warmed Numba; variable depth is more costly because each pressure
solve iterates. These values depend on hardware and configuration. Storing all
h/u/v snapshots often dominates memory on long integrations. Use `save_every`
and `out_vars`, and keep a full restart when continuation is needed.

The matched two-layer free-surface example needs a roughly 32 times smaller
step than rigid lid and took about twelve times as long overall. Reservoir
free-surface closures do not introduce that independent external mode. General
N is implemented and its waves/weak nonlinear forcing are validated through
five active layers; finite-amplitude instability evidence remains two-layer.
More complicated boundary geometry and vertical physics require separate work.
