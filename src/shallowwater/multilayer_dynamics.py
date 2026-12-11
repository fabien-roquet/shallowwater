"""Layer tendencies and rigid-lid pressure constraints on the C-grid."""
import numpy as np

from . import operators, channel
from .dynamics import enforce_bcs, coriolis_on_u, coriolis_on_v
from .multilayer import (
    hydrostatic_potential, pressure_coupling, validate_multilayer_state,
    reference_layer_thicknesses, column_depth,
)

from .multilayer_pressure import solve_lid_pressure,depth_laplacian,pressure_gradient as _gradient


def _operators(grid):
    return channel if grid.periodic_x else operators


def _boundaries(state, grid):
    for u, v in zip(state["u"], state["v"]):
        enforce_bcs(u, v, grid.periodic_x)


def _face_depths(h, grid, params):
    op = _operators(grid)
    depth = np.broadcast_to(reference_layer_thicknesses(params), h.shape) if params.linear else h
    return (np.stack([op.avg_center_to_u(hi) for hi in depth]),
            np.stack([op.avg_center_to_v(hi) for hi in depth]))


def _to_transport(state, grid, params):
    hu, hv = _face_depths(state["h"], grid, params)
    return dict(h=state["h"].copy(), u=hu * state["u"], v=hv * state["v"])


def _to_velocity(transport, grid, params):
    hu, hv = _face_depths(transport["h"], grid, params)
    return dict(h=transport["h"], u=transport["u"] / hu, v=transport["v"] / hv)


def _divergence_roundoff(fx, fy, grid):
    """Absolute cancellation scale, based on the fluxes before differencing."""
    return 32.*np.finfo(float).eps*(np.max(np.abs(fx))/grid.dx+np.max(np.abs(fy))/grid.dy)


def _field(value, shape, name):
    field = np.asarray(value, dtype=float)
    if field.shape not in ((), shape) or not np.all(np.isfinite(field)):
        raise ValueError(f"{name} must be finite and scalar or have shape {shape}.")
    return np.broadcast_to(field, shape)


def _source_compatibility(dh, params):
    if params.rigid_lid and params.lower_boundary == "solid":
        # Local compensation avoids a time derivative of an imposed net-column
        # source in the differentiated transport constraint. General sources are
        # explicitly deferred; they must not be silently mean-subtracted.
        summed = dh.sum(axis=0)
        scale = np.max(np.abs(dh))
        if np.max(np.abs(summed)) > 1.e-12 * max(scale, np.finfo(float).tiny):
            raise ValueError("Solid-bottom rigid lid currently requires column-compensated sources (sum Q=0).")


def _unconstrained_velocity_rhs(state, t, grid, params, forcing_fn, hooks):
    op = _operators(grid)
    h, u, v = (state[k] for k in ("h", "u", "v"))
    hu, hv = _face_depths(h, grid, params)
    forcing = {} if forcing_fn is None else forcing_fn(t, grid, params)
    if not isinstance(forcing, dict) or set(forcing) - {"taux_u", "tauy_v", "Q"}:
        raise ValueError("Multilayer forcing must be a mapping with taux_u, tauy_v and/or Q.")
    source = _field(forcing.get("Q", 0.), h.shape, "Q").copy()
    _source_compatibility(source, params)
    dh = np.stack([-op.divergence(fx, fy, grid.dx, grid.dy)
                   for fx, fy in zip(hu * u, hv * v)]) + source
    potential = hydrostatic_potential(h, params, **(
        {"lid_pressure": 0.} if params.rigid_lid and params.lower_boundary == "solid" else {}))
    du, dv = np.zeros_like(u), np.zeros_like(v)
    base_f_u, base_f_v = coriolis_on_u(grid, params), coriolis_on_v(grid, params)
    for k in range(params.n_layers):
        f_u, f_v = base_f_u, base_f_v
        bernoulli = potential[k]
        if not params.linear and params.momentum_advection:
            uc, vc = op.avg_u_to_center(u[k]), op.avg_v_to_center(v[k])
            bernoulli = bernoulli + .5 * (uc**2 + vc**2)
            curl = op.curl_on_center(u[k], v[k], grid.dx, grid.dy)
            f_u = f_u + op.avg_center_to_u(curl)
            f_v = f_v + op.avg_center_to_v(curl)
        du[k] = f_u * op.v_on_u(v[k]) - op.grad_x_on_u(bernoulli, grid.dx)
        dv[k] = -f_v * op.u_on_v(u[k]) - op.grad_y_on_v(bernoulli, grid.dy)
        if params.Ah:
            du[k] += params.Ah * op.laplacian_u(u[k], grid.dx, grid.dy)
            dv[k] += params.Ah * op.laplacian_v(v[k], grid.dx, grid.dy)
    du[0] += _field(forcing.get("taux_u", 0.), u.shape[1:], "taux_u") / (params.rho0 * hu[0])
    dv[0] += _field(forcing.get("tauy_v", 0.), v.shape[1:], "tauy_v") / (params.rho0 * hv[0])
    bottom_drag = params.r_bottom if params.lower_boundary == "solid" else params.r_reservoir
    du[-1] -= bottom_drag * u[-1]
    dv[-1] -= bottom_drag * v[-1]
    for k, coefficient in enumerate(params.interfacial_drag):
        stress_u, stress_v = coefficient * (u[k+1] - u[k]), coefficient * (v[k+1] - v[k])
        du[k] += stress_u / hu[k]
        du[k+1] -= stress_u / hu[k+1]
        dv[k] += stress_v / hv[k]
        dv[k+1] -= stress_v / hv[k+1]
    for hook in hooks or ():
        extra = hook(state, t, grid, params)
        if not isinstance(extra, dict) or set(extra) - {"dh", "du", "dv"}:
            raise ValueError("Multilayer hooks must return a mapping with dh, du and/or dv.")
        extra_h = _field(extra.get("dh", 0.), h.shape, "hook dh")
        _source_compatibility(extra_h, params)
        dh += extra_h
        du += _field(extra.get("du", 0.), u.shape, "hook du")
        dv += _field(extra.get("dv", 0.), v.shape, "hook dv")
    for ui, vi in zip(du, dv):
        enforce_bcs(ui, vi, grid.periodic_x)
    return dict(h=dh, u=du, v=dv)


def _transport_rhs(transport, t, grid, params, forcing_fn=None, hooks=None):
    state = _to_velocity(transport, grid, params)
    validate_multilayer_state(state, grid, params)
    rhs = _unconstrained_velocity_rhs(state, t, grid, params, forcing_fn, hooks)
    hu, hv = _face_depths(state["h"], grid, params)
    op = _operators(grid)
    if params.linear:
        d_hu, d_hv = 0., 0.
    else:
        d_hu = np.stack([op.avg_center_to_u(x) for x in rhs["h"]])
        d_hv = np.stack([op.avg_center_to_v(x) for x in rhs["h"]])
    rhs["u"] = hu * rhs["u"] + state["u"] * d_hu
    rhs["v"] = hv * rhs["v"] + state["v"] * d_hv
    diagnostics = {}
    if params.rigid_lid and params.lower_boundary == "solid":
        forcing_divergence = op.divergence(rhs["u"].sum(axis=0), rhs["v"].sum(axis=0), grid.dx, grid.dy)
        pressure, pressure_info = solve_lid_pressure(forcing_divergence, grid, column_depth(params),
                                      roundoff_tolerance=_divergence_roundoff(rhs['u'],rhs['v'],grid)*params.n_layers, return_info=True)
        gx, gy = _gradient(pressure, grid)
        rhs["u"] -= hu * gx
        rhs["v"] -= hv * gy
        divergence = op.divergence(transport["u"].sum(axis=0), transport["v"].sum(axis=0), grid.dx, grid.dy)
        diagnostics.update(lid_pressure=pressure,
                           pressure_residual_rms=pressure_info['residual_rms'],
                           pressure_iterations=pressure_info['iterations'],
                           transport_divergence_max=float(np.max(np.abs(divergence))),
                           column_depth_error_max=float(np.max(np.abs(state["h"].sum(axis=0)-column_depth(params)))))
    elif params.rigid_lid:
        below = np.cumsum(params.reduced_gravities[::-1])[::-1]
        dh = state["h"] - reference_layer_thicknesses(params)
        diagnostics["lid_pressure"] = np.einsum("i,iyx->yx", below, dh)
    return rhs, diagnostics


def project_initial_transport(transport, grid, params):
    """Project a copy of the initial fluxes; leave thickness and layer shear intact."""
    result = {k: v.copy() for k, v in transport.items()}
    if params.rigid_lid and params.lower_boundary == "solid":
        divergence = _operators(grid).divergence(result["u"].sum(axis=0), result["v"].sum(axis=0), grid.dx, grid.dy)
        impulse = solve_lid_pressure(divergence, grid, column_depth(params),
                                     roundoff_tolerance=_divergence_roundoff(result['u'],result['v'],grid)*params.n_layers)
        gx, gy = _gradient(impulse, grid)
        hu, hv = _face_depths(result["h"], grid, params)
        result["u"] -= hu * gx
        result["v"] -= hv * gy
    return result


def _validate_transport_constraint(transport, grid, params):
    if params.rigid_lid and params.lower_boundary == "solid":
        divergence = _operators(grid).divergence(transport["u"].sum(axis=0), transport["v"].sum(axis=0), grid.dx, grid.dy)
        scale = np.max(np.abs(transport["u"])) / grid.dx + np.max(np.abs(transport["v"])) / grid.dy
        if np.max(np.abs(divergence)) > max(1.e-12, 1.e-10 * scale):
            raise ValueError("Velocities violate the solid-bottom rigid-lid transport constraint.")


def _clean_stage_constraints(transport, grid, params):
    """Remove roundoff drift from the affine lid constraints after RK combinations.

    Bottom thickness is a dependent variable. Refuse any discrepancy larger
    than floating-point accumulation at one stage; this is not a mass fixer for
    invalid steps. The extra flux projection removes only roundoff accumulated
    by summation/RK arithmetic, preventing off-manifold numerical growth.
    """
    if not (params.rigid_lid and params.lower_boundary=='solid'):
        return transport
    depth=column_depth(params)
    error=np.max(np.abs(transport['h'].sum(axis=0)-depth))
    if error > 128.*np.finfo(float).eps*np.max(depth):
        raise ValueError('Rigid-lid RK stage left its column-depth constraint beyond roundoff.')
    transport['h'][-1]=depth-transport['h'][:-1].sum(axis=0)
    corrected=project_initial_transport(transport,grid,params)
    flux_scale=max(float(np.max(np.abs(transport[k]))) for k in ('u','v'))
    correction=max(float(np.max(np.abs(corrected[k]-transport[k]))) for k in ('u','v'))
    if correction > 1.e-10*max(flux_scale,1.):
        raise ValueError('Rigid-lid RK stage requires a transport correction beyond roundoff.')
    return corrected


def multilayer_tendencies(state, t, grid, params, forcing_fn=None, hooks=None):
    """Return (velocity-state tendencies, pressure diagnostics) without mutation.

    For solid-bottom rigid lid the input velocities must already satisfy the
    transport constraint. The runner projects initial velocities and integrates
    transports, preserving this constraint at all Runge--Kutta stages.
    """
    state = {k: np.array(state[k], dtype=float, copy=True) for k in ("h", "u", "v")}
    validate_multilayer_state(state, grid, params)
    _boundaries(state, grid)
    transport = _to_transport(state, grid, params)
    _validate_transport_constraint(transport, grid, params)
    rhs, diagnostics = _transport_rhs(transport, t, grid, params, forcing_fn, hooks)
    hu, hv = _face_depths(state["h"], grid, params)
    op = _operators(grid)
    d_hu = 0. if params.linear else np.stack([op.avg_center_to_u(x) for x in rhs["h"]])
    d_hv = 0. if params.linear else np.stack([op.avg_center_to_v(x) for x in rhs["h"]])
    rhs["u"] = (rhs["u"] - state["u"] * d_hu) / hu
    rhs["v"] = (rhs["v"] - state["v"] * d_hv) / hv
    return rhs, diagnostics
