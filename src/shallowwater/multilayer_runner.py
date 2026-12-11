"""Experimental SSP-RK3 integration of layered shallow water."""
from dataclasses import asdict
import json

import numpy as np

from .grid import make_grid
from .multilayer import (
    MultilayerParams, _thickness, layer_elevations, linear_wave_speeds,
    pressure_coupling, validate_multilayer_state, reference_layer_thicknesses,
)
from .multilayer_dynamics import (
    _boundaries, _to_transport, _to_velocity, _transport_rhs,
    _validate_transport_constraint, project_initial_transport,
    _clean_stage_constraints,
)


def compute_multilayer_dt(grid, params, state=None, *, cfl=.4):
    """Conservative explicit step bound for waves, advection, rotation and drag.

    Uses the exact resting modal speed in linear runs, and a matrix row-sum
    upper bound with instantaneous (or reference) thicknesses in nonlinear runs. This
    does not establish hyperbolicity of arbitrarily strongly sheared flows.
    """
    if not np.isfinite(cfl) or not 0 < cfl <= .5:
        raise ValueError("Use a finite cfl in (0, 0.5].")
    if state is not None:
        validate_multilayer_state(state, grid, params)
        umax, vmax = np.max(np.abs(state["u"])), np.max(np.abs(state["v"]))
        h = reference_layer_thicknesses(params, grid) if params.linear else np.asarray(state["h"])
        minimum_depth = float(np.min(h))
    else:
        umax = vmax = 0.
        h = reference_layer_thicknesses(params, grid)
        minimum_depth = float(h.min())
    if params.linear and params.bottom_height is None:
        wave_speed = max(linear_wave_speeds(params), default=0.)
    else:
        squared = np.max(h * np.abs(pressure_coupling(params)).sum(axis=1)[:, None, None])
        wave_speed = np.sqrt(squared)
    inverse_step = (wave_speed + umax) / grid.dx + (wave_speed + vmax) / grid.dy
    bounds = [cfl / inverse_step] if inverse_step else [np.inf]
    max_f = np.max(np.abs(params.f0 + params.beta * (grid.y_v - params.y0)))
    if max_f:
        bounds.append(.5 / max_f)
    if params.Ah:
        bounds.append(.2 / (params.Ah * (grid.dx**-2 + grid.dy**-2)))
    drag_rate = max(params.r_bottom, params.r_reservoir)
    if params.interfacial_drag:
        drag_rate += 4. * max(params.interfacial_drag) / minimum_depth
    if drag_rate:
        bounds.append(.5 / drag_rate)
    return float(min(bounds))


def _grid_signature(grid):
    return {name: getattr(grid, name) for name in ("Nx", "Ny", "Lx", "Ly", "periodic_x")}


def _validate_restart(restart, grid, params):
    if restart.get("schema_version") != 1:
        raise ValueError("Unsupported multilayer restart schema.")
    if restart["grid"] != _grid_signature(grid) or MultilayerParams(**restart["parameters"]) != params:
        raise ValueError("Restart grid/parameters do not match the requested configuration.")
    if not np.isfinite(restart["time"]) or restart["time"] < 0:
        raise ValueError("Restart time must be finite and nonnegative.")
    transport = restart["transport"]
    _thickness(transport["h"], params)
    validate_multilayer_state(_to_velocity(transport, grid, params), grid, params)
    _validate_transport_constraint(transport, grid, params)


def save_multilayer_restart(path, restart):
    """Save the runner's restart record, including its prognostic transports.

    Forcing and hooks are caller-owned; continuation must supply the same time-
    dependent functions. This is a state checkpoint, not a forcing-aware cache.
    """
    params = MultilayerParams(**restart["parameters"])
    grid = make_grid(**restart["grid"])
    _validate_restart(restart, grid, params)
    metadata = {k: v for k, v in restart.items() if k != "transport"}
    # A file object preserves the caller's exact filename (no implicit .npz).
    with open(path, "wb") as handle:
        np.savez_compressed(handle, metadata=json.dumps(metadata), **restart["transport"])


def load_multilayer_restart(path):
    """Read and validate a restart without pickle; pass it to the runner unchanged."""
    with np.load(path, allow_pickle=False) as saved:
        restart = json.loads(str(saved["metadata"]))
        restart["transport"] = {key: saved[key].copy() for key in ("h", "u", "v")}
    params = MultilayerParams(**restart["parameters"])
    _validate_restart(restart, make_grid(**restart["grid"]), params)
    return restart


def run_multilayer_model(tmax, dt, grid, params, forcing_fn=None, ic_fn=None, *,
                         save_every=10, out_vars=("h", "u", "v"), hooks=None,
                         start_time=0., restart=None):
    """Integrate for ``tmax`` seconds, returning histories and a restart record.

    Initial conditions return a mapping of h/u/v. Forcing and hooks use the
    mapping contracts in docs/multilayer.md. Saved times and callback times are
    absolute, starting at ``start_time`` or at the supplied restart time.

    Velocities initially obey impermeability/periodicity; solid-bottom rigid-lid
    fluxes are projected once onto the admissible transport space. The magnitude
    of this change is reported. Later stages integrate prognostic thickness and
    transports, whose rigid-lid constraints are linear; no mass correction or
    stage-by-stage thickness clipping is performed.
    """
    if not isinstance(params, MultilayerParams):
        raise TypeError("Use MultilayerParams with run_multilayer_model.")
    if not np.isfinite(tmax) or tmax < 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Use finite tmax >= 0 and dt > 0.")
    if not np.isfinite(start_time) or start_time < 0:
        raise ValueError("start_time must be finite and nonnegative.")
    if not isinstance(save_every, (int, np.integer)) or save_every < 1:
        raise ValueError("save_every must be a positive integer.")
    allowed = {"h", "u", "v", "z_interfaces"}
    if params.rigid_lid:
        allowed.add("lid_pressure")
    if not set(out_vars) <= allowed or len(set(out_vars)) != len(out_vars):
        raise ValueError(f"out_vars must be distinct names from {sorted(allowed)}.")
    if restart is not None:
        if ic_fn is not None or start_time != 0.:
            raise ValueError("A restart supplies both initial state and start time.")
        _validate_restart(restart, grid, params)
        transport = {k: v.copy() for k, v in restart["transport"].items()}
        start_time = restart["time"]
        initial_correction = 0.
    else:
        if ic_fn is None:
            raise ValueError("Supply ic_fn or a restart record.")
        initial = ic_fn(grid, params)
        state = {k: np.array(initial[k], dtype=float, copy=True) for k in ("h", "u", "v")}
        validate_multilayer_state(state, grid, params)
        _boundaries(state, grid)
        original = _to_transport(state, grid, params)
        transport = project_initial_transport(original, grid, params)
        corrected = _to_velocity(transport, grid, params)
        initial_correction = max(float(np.max(np.abs(corrected[k] - state[k]))) for k in ("u", "v"))
    histories = {name: [] for name in ("time",) + tuple(out_vars)}
    diagnostics = {}

    def save(time):
        state = _to_velocity(transport, grid, params)
        _, diag = _transport_rhs(transport, time, grid, params, forcing_fn, hooks)
        histories["time"].append(time)
        for name in out_vars:
            value = (layer_elevations(state["h"], params) if name == "z_interfaces"
                     else diag["lid_pressure"] if name == "lid_pressure" else state[name])
            histories[name].append(value.copy())
        for key, value in diag.items():
            if key != "lid_pressure":
                diagnostics.setdefault(key, []).append(value)

    save(start_time)
    nsteps = int(np.ceil(tmax / dt))
    for step in range(nsteps):
        time = start_time + step * dt
        step_dt = min(dt, tmax - step * dt)
        if step_dt > compute_multilayer_dt(grid, params, _to_velocity(transport, grid, params)) * (1. + 1.e-12):
            raise ValueError(f"dt exceeds the multilayer explicit stability bound at t={time:g} s; reduce dt.")

        def rhs(value, stage_time):
            try:
                _thickness(value["h"], params)
                return _transport_rhs(value, stage_time, grid, params, forcing_fn, hooks)[0]
            except ValueError as exc:
                raise ValueError(f"Multilayer stage failed at t={stage_time:g} s, step {step+1}: {exc}") from exc

        first = rhs(transport, time)
        y1 = {k: transport[k] + step_dt * first[k] for k in transport}
        y1 = _clean_stage_constraints(y1,grid,params)
        second = rhs(y1, time + step_dt)
        y2 = {k: .75 * transport[k] + .25 * (y1[k] + step_dt * second[k]) for k in transport}
        y2 = _clean_stage_constraints(y2,grid,params)
        third = rhs(y2, time + .5 * step_dt)
        transport = {k: transport[k] / 3. + (2. / 3.) * (y2[k] + step_dt * third[k]) for k in transport}
        transport = _clean_stage_constraints(transport,grid,params)
        _thickness(transport["h"], params)
        if (step + 1) % save_every == 0 or step + 1 == nsteps:
            save(start_time + min((step+1) * dt, tmax))
    result = {k: np.asarray(v) for k, v in histories.items()}
    result["diagnostics"] = {k: np.asarray(v) for k, v in diagnostics.items()}
    result["initial_projection_max_velocity_change"] = initial_correction
    result["restart"] = dict(schema_version=1, time=start_time + tmax, dt=dt,
                             grid=_grid_signature(grid), parameters=asdict(params),
                             transport={k: v.copy() for k, v in transport.items()})
    return result
