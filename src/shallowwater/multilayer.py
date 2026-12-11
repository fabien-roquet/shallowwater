"""Experimental multilayer configuration, geometry and hydrostatic coupling.

See docs/multilayer.md for the conventions and integration contract.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MultilayerParams:
    """Boussinesq layers, numbered from the surface downward.

    ``H`` and ``densities`` have one entry per active layer. A ``reservoir``
    lower boundary also needs a denser ``reservoir_density``. Rigid lid is the
    default for both lower-boundary choices. Reference thicknesses are spatially
    uniform except for optional relief in the lowest solid-bottom layer.
    ``bottom_height`` is a centre-grid elevation above the nominal flat bottom,
    positive upward. It must leave the lowest reference layer positive.
    Densities are used only in buoyancy;
    inertia uses the common reference density ``rho0``.
    """

    H: Sequence[float]
    densities: Sequence[float]
    lower_boundary: str = "solid"
    reservoir_density: Optional[float] = None
    rigid_lid: bool = True
    g: float = 9.81
    rho0: float = 1025.0
    f0: float = 1.e-4
    beta: float = 0.0
    y0: float = 0.0
    linear: bool = False
    momentum_advection: bool = True
    Ah: float = 0.0
    r_bottom: float = 0.0
    r_reservoir: float = 0.0
    interfacial_drag: Sequence[float] = ()  # stress/rho0 = coefficient * velocity jump [m²/s²]
    bottom_height: Optional[Sequence[Sequence[float]]] = None

    def __post_init__(self):
        for name in ("H", "densities"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.ndim != 1 or values.size == 0:
                raise ValueError(f"{name} must be a nonempty one-dimensional sequence.")
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(f"{name} must contain finite positive values.")
            object.__setattr__(self, name, tuple(float(x) for x in values))
        if len(self.H) != len(self.densities):
            raise ValueError("H and densities must have one entry per active layer.")
        if np.any(np.diff(self.densities) <= 0):
            raise ValueError("densities must increase strictly downward.")
        for name in ("g", "rho0"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
            object.__setattr__(self, name, float(value))
        for name in ("f0", "beta", "y0"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("Ah", "r_bottom", "r_reservoir"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
            object.__setattr__(self, name, float(value))
        drag = np.asarray(self.interfacial_drag, dtype=float)
        if drag.ndim != 1 or drag.size not in (0, self.n_layers - 1):
            raise ValueError("interfacial_drag needs N-1 coefficients, or an empty sequence.")
        if not np.all(np.isfinite(drag)) or np.any(drag < 0):
            raise ValueError("interfacial_drag must be finite and nonnegative.")
        object.__setattr__(self, "interfacial_drag", tuple(float(x) for x in drag))
        for name in ("rigid_lid", "linear", "momentum_advection"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean.")
            object.__setattr__(self, name, bool(getattr(self, name)))
        if self.lower_boundary not in ("solid", "reservoir"):
            raise ValueError("lower_boundary must be 'solid' or 'reservoir'.")
        if self.lower_boundary == "solid":
            if self.reservoir_density is not None:
                raise ValueError("A solid bottom cannot have reservoir_density.")
            if self.r_reservoir:
                raise ValueError("r_reservoir is only valid above an inactive reservoir.")
        elif (self.reservoir_density is None
              or not np.isfinite(self.reservoir_density)
              or self.reservoir_density <= self.densities[-1]):
            raise ValueError("reservoir_density must be finite and denser than every active layer.")
        if self.lower_boundary == "reservoir" and self.r_bottom:
            raise ValueError("Use r_reservoir, not solid-bottom drag, above an inactive reservoir.")
        if self.reservoir_density is not None:
            object.__setattr__(self, "reservoir_density", float(self.reservoir_density))
        if self.bottom_height is not None:
            bottom = np.asarray(self.bottom_height, dtype=float)
            if self.lower_boundary != "solid":
                raise ValueError("bottom_height requires a solid bottom, not an inactive reservoir.")
            if bottom.ndim != 2 or 0 in bottom.shape or not np.all(np.isfinite(bottom)):
                raise ValueError("bottom_height must be a finite nonempty centre-grid 2D array.")
            if np.any(bottom >= self.H[-1]):
                raise ValueError("bottom_height must leave the lowest reference layer positive.")
            object.__setattr__(self, "bottom_height", tuple(tuple(float(x) for x in row) for row in bottom))

    @property
    def n_layers(self):
        return len(self.H)

    @property
    def reduced_gravities(self):
        """Density jumps below active layers, including a reservoir if present."""
        densities = self.densities
        if self.lower_boundary == "reservoir":
            densities = densities + (self.reservoir_density,)
        return self.g * np.diff(densities) / self.rho0


def reference_layer_thicknesses(params, grid=None):
    """Resting thicknesses [m], with flat surface and active internal interfaces.

    Return (N, Ny, Nx) for a supplied grid or a topographic configuration;
    otherwise (N, 1, 1). The returned array is independent and writable.
    """
    shape = (grid.Ny, grid.Nx) if grid is not None else (1, 1)
    if params.bottom_height is not None:
        bottom = np.asarray(params.bottom_height)
        if grid is not None and bottom.shape != shape:
            raise ValueError("bottom_height shape must match the centre grid.")
        shape = bottom.shape
    result = np.broadcast_to(np.asarray(params.H)[:, None, None], (params.n_layers,) + shape).copy()
    if params.bottom_height is not None:
        result[-1] -= bottom
    return result


def column_depth(params):
    """Fixed solid-column depth: scalar for a flat bottom, 2D with relief."""
    return sum(params.H) if params.bottom_height is None else sum(params.H)-np.asarray(params.bottom_height)


def _thickness(h, params):
    h = np.asarray(h, dtype=float)
    if h.ndim != 3 or h.shape[0] != params.n_layers or 0 in h.shape[1:]:
        raise ValueError("h must have shape (n_layers, Ny, Nx) with nonempty horizontal axes.")
    if not np.all(np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("Every layer thickness must be finite and positive.")
    if params.bottom_height is not None and np.shape(params.bottom_height) != h.shape[1:]:
        raise ValueError("bottom_height shape must match the layer centre grid.")
    if params.rigid_lid and params.lower_boundary == "solid":
        depth = column_depth(params)
        if not np.allclose(h.sum(axis=0), depth, rtol=0., atol=1.e-10 * depth):
            raise ValueError("A solid-bottom rigid lid requires sum(h) == column depth in every column.")
    return h


def validate_multilayer_state(state, grid, params):
    """Check thickness, C-grid shapes and finite velocities without modifying them.

    Transport divergence and velocity boundary conditions are the future runner's
    responsibility; this is a geometry/array validation, not a pressure projection.
    """
    h = _thickness(state["h"], params)
    shapes = {"h": (params.n_layers, grid.Ny, grid.Nx),
              "u": (params.n_layers, grid.Ny, grid.Nx + 1),
              "v": (params.n_layers, grid.Ny + 1, grid.Nx)}
    for name, shape in shapes.items():
        value = h if name == "h" else np.asarray(state[name])
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite with shape {shape}.")


def layer_elevations(h, params):
    """Return all N+1 absolute boundary elevations [m], positive upward.

    Entry 0 is the surface/lid; entry N is the solid bottom or the moving
    interface with the inactive reservoir. The reference surface is z=0.
    """
    h = _thickness(h, params)
    dh = h - reference_layer_thicknesses(params)
    if params.rigid_lid:
        surface = np.zeros(h.shape[1:])
    elif params.lower_boundary == "solid":
        surface = dh.sum(axis=0)
    else:
        jumps = params.reduced_gravities
        below = np.cumsum(jumps[::-1])[::-1]
        surface = np.einsum("i,iyx->yx", below, dh) / (params.g + jumps.sum())
    return np.concatenate((surface[None], surface[None] - np.cumsum(h, axis=0)))


def pressure_coupling(params):
    """Return the symmetric thickness-to-pressure-potential matrix [m/s²].

    Potential anomalies have units m²/s². For a solid-bottom rigid lid this is
    only the baroclinic part; a common diagnostic lid pressure must be added.
    Reservoir matrices already eliminate the motionless reservoir pressure.
    """
    n = params.n_layers
    i, j = np.indices((n, n))
    jumps = params.reduced_gravities
    if params.lower_boundary == "solid":
        cumulative = np.concatenate(([0.], np.cumsum(jumps)))
        return cumulative[np.minimum(i, j)] + (0. if params.rigid_lid else params.g)
    below = np.cumsum(jumps[::-1])[::-1]
    coupling = below[np.maximum(i, j)]
    if not params.rigid_lid:
        coupling = coupling - np.outer(below, below) / (params.g + jumps.sum())
    return coupling


def hydrostatic_potential(h, params, *, lid_pressure=None):
    """Pressure-potential anomalies [m²/s²] in all active layers.

    Solid-bottom rigid-lid calls MUST supply diagnostic ``lid_pressure`` (scalar
    or (Ny, Nx), divided by rho0). Use ``pressure_coupling`` for the baroclinic
    part alone. This function does not solve the transport constraint.
    Reservoir lid pressure is determined by the stationary-reservoir closure;
    an independently supplied lid pressure is incompatible with that closure.
    """
    h = _thickness(h, params)
    dh = h - reference_layer_thicknesses(params)
    potential = np.einsum("ij,jyx->iyx", pressure_coupling(params), dh)
    if params.rigid_lid and params.lower_boundary == "solid":
        if lid_pressure is None:
            raise ValueError("Supply diagnostic lid_pressure for a solid-bottom rigid lid.")
        pressure = np.asarray(lid_pressure, dtype=float)
        if pressure.shape not in ((), h.shape[1:]) or not np.all(np.isfinite(pressure)):
            raise ValueError("lid_pressure must be finite and scalar or have shape (Ny, Nx).")
        potential += pressure
    elif lid_pressure is not None:
        raise ValueError("lid_pressure is only an input for a solid-bottom rigid lid.")
    return potential


def linear_wave_speeds(params, *, reference_thickness=None):
    """Ascending long gravity-wave speeds [m/s] about rest, without rotation.

    These are modal speeds, not a complete time-step bound for flowing states.
    A solid-bottom rigid lid removes the external gravity mode: N-1 speeds
    remain (none for one layer). Reservoir configurations have N active modes.
    """
    if params.bottom_height is not None and reference_thickness is None:
        raise ValueError("Topography has no global vertical wave speeds; supply local reference_thickness.")
    thickness = np.asarray(params.H if reference_thickness is None else reference_thickness, dtype=float)
    if thickness.shape != (params.n_layers,) or not np.all(np.isfinite(thickness)) or np.any(thickness <= 0):
        raise ValueError("reference_thickness must have N finite positive entries.")
    root_h = np.sqrt(thickness)
    matrix = root_h[:, None] * pressure_coupling(params) * root_h[None, :]
    if params.rigid_lid and params.lower_boundary == "solid":
        # Restrict thickness perturbations to sum(dh)=0 in energy coordinates.
        _, _, vh = np.linalg.svd(root_h[None], full_matrices=True)
        basis = vh[1:].T
        matrix = basis.T @ matrix @ basis
    squared_speeds = np.linalg.eigvalsh(matrix)
    if np.any(squared_speeds < 0):
        raise ValueError("The configured hydrostatic coupling has a negative modal eigenvalue.")
    return np.sqrt(squared_speeds)
