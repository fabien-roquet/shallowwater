"""Analytical checks of the experimental multilayer hydrostatic foundation."""
from dataclasses import replace

import numpy as np
import pytest

from shallowwater import MultilayerParams, make_grid
from shallowwater.multilayer import (
    hydrostatic_potential, layer_elevations, linear_wave_speeds,
    pressure_coupling, validate_multilayer_state,
)


def params(n=2, **kwargs):
    return MultilayerParams(H=np.arange(1, n + 1) * 200.,
                           densities=1025. + np.arange(n) * 2., **kwargs)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("boundary", ["solid", "reservoir"])
def test_rigid_lid_is_default_for_every_layer_configuration(n, boundary):
    p = params(n, lower_boundary=boundary,
               **({"reservoir_density": 1040.} if boundary == "reservoir" else {}))
    assert p.rigid_lid is True
    assert p.n_layers == n
    assert not replace(p, rigid_lid=False).rigid_lid
    assert len(linear_wave_speeds(p)) == (n - 1 if boundary == "solid" else n)


@pytest.mark.parametrize("changes", [
    {"H": []}, {"H": [200.]}, {"H": [[200., 400.]]},
    {"H": [0., 400.]}, {"H": [np.nan, 400.]},
    {"densities": [1025., 1025.]}, {"densities": [1026., 1025.]},
    {"g": 0.}, {"rho0": -1.}, {"f0": np.inf},
    {"rigid_lid": "false"}, {"lower_boundary": "other"},
    {"reservoir_density": 1030.}, {"lower_boundary": "reservoir"},
    {"lower_boundary": "reservoir", "reservoir_density": 1027.},
    {"r_bottom": -1.}, {"r_reservoir": 1.e-6}, {"Ah": np.inf},
    {"interfacial_drag": [-1.]}, {"interfacial_drag": [1., 2.]},
    {"lower_boundary": "reservoir", "reservoir_density": 1030., "r_bottom": 1.e-6},
])
def test_invalid_configuration_is_rejected(changes):
    options = dict(H=[200., 400.], densities=[1025., 1027.])
    options.update(changes)
    with pytest.raises(ValueError):
        MultilayerParams(**options)


def test_configuration_copies_mutable_input_sequences():
    H, densities = [200., 400.], np.array([1025., 1027.])
    p = MultilayerParams(H=H, densities=densities)
    H[0] = 0.
    densities[0] = 0.
    assert p.H == (200., 400.)
    assert p.densities == (1025., 1027.)


@pytest.mark.parametrize("rigid", [False, True])
def test_one_layer_limits(rigid):
    solid = params(1, rigid_lid=rigid)
    h = np.full((1, 3, 4), solid.H[0] + (0. if rigid else 1.))
    if rigid:
        np.testing.assert_array_equal(hydrostatic_potential(h, solid, lid_pressure=0.), 0.)
        assert linear_wave_speeds(solid).size == 0
    else:
        np.testing.assert_allclose(hydrostatic_potential(h, solid), solid.g)
        np.testing.assert_allclose(linear_wave_speeds(solid), np.sqrt(solid.g * solid.H[0]))
    reservoir = params(1, rigid_lid=rigid, lower_boundary="reservoir", reservoir_density=1027.)
    gp = reservoir.reduced_gravities[0]
    effective_g = gp if rigid else gp * reservoir.g / (reservoir.g + gp)
    np.testing.assert_allclose(pressure_coupling(reservoir), [[effective_g]])
    np.testing.assert_allclose(linear_wave_speeds(reservoir), np.sqrt(effective_g * reservoir.H[0]))


def test_two_layer_wave_speeds_against_closed_form():
    p = params(rigid_lid=False)
    h1, h2 = p.H
    gp = p.reduced_gravities[0]
    trace = p.g * (h1 + h2) + gp * h2
    determinant = p.g * gp * h1 * h2
    fast_squared = .5 * (trace + np.sqrt(trace**2 - 4. * determinant))
    expected = np.sqrt([determinant / fast_squared, fast_squared])
    np.testing.assert_allclose(linear_wave_speeds(p), expected, rtol=1.e-12)
    np.testing.assert_allclose(linear_wave_speeds(replace(p, rigid_lid=True)),
                               [np.sqrt(gp * h1 * h2 / (h1 + h2))], rtol=1.e-12)


@pytest.mark.parametrize("boundary", ["solid", "reservoir"])
@pytest.mark.parametrize("rigid", [False, True])
def test_pressure_matches_direct_interface_hydrostatics(boundary, rigid):
    p = params(3, lower_boundary=boundary, rigid_lid=rigid,
               **({"reservoir_density": 1035.} if boundary == "reservoir" else {}))
    rng = np.random.default_rng(42)
    dh = rng.normal(size=(3, 4, 5))
    if rigid and boundary == "solid":
        dh -= dh.mean(axis=0)
    h = np.asarray(p.H)[:, None, None] + dh
    z = layer_elevations(h, p)
    reference_z = np.r_[0., -np.cumsum(p.H)][:, None, None]
    dz = z - reference_z
    lid = rng.normal(size=(4, 5)) if rigid and boundary == "solid" else 0.
    if rigid and boundary == "reservoir":
        lid = -np.einsum("i,iyx->yx", p.reduced_gravities, dz[1:])
    expected = np.broadcast_to(p.g * dz[0] + lid, h.shape).copy()
    for k in range(1, p.n_layers):
        expected[k] += np.einsum("i,iyx->yx", p.reduced_gravities[:k], dz[1:k+1])
    actual = hydrostatic_potential(h, p, **({"lid_pressure": lid} if rigid and boundary == "solid" else {}))
    np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-11)
    np.testing.assert_allclose(z[:-1] - z[1:], h)
    if boundary == "solid":
        np.testing.assert_allclose(z[-1], -sum(p.H))
    else:
        reservoir_phi = p.g * dz[0] + lid + np.einsum("i,iyx->yx", p.reduced_gravities, dz[1:])
        np.testing.assert_allclose(reservoir_phi, 0., atol=1.e-11)
    if rigid:
        np.testing.assert_array_equal(z[0], 0.)


def test_two_layer_thermal_wind_sign_and_pressure_balance():
    p = params()
    y = np.linspace(-100.e3, 100.e3, 16)[:, None]
    upper_u, lower_u = .2, -.1
    z_interface_anomaly = p.f0 * (upper_u - lower_u) / p.reduced_gravities[0] * y
    h = np.stack((p.H[0] - z_interface_anomaly, p.H[1] + z_interface_anomaly))
    potential = hydrostatic_potential(h, p, lid_pressure=-p.f0 * upper_u * y)
    acceleration = -np.gradient(potential, y[:, 0], axis=1)
    expected = np.broadcast_to(p.f0 * np.array([upper_u, lower_u])[:, None, None], h.shape)
    np.testing.assert_allclose(acceleration, expected, rtol=1.e-12, atol=1.e-16)


def test_inactive_reservoir_does_not_constrain_total_active_depth():
    p = params(lower_boundary="reservoir", reservoir_density=1030.)
    h = np.broadcast_to(np.array(p.H)[:, None, None], (2, 3, 4)).copy()
    h[0] += 10.
    z = layer_elevations(h, p)
    np.testing.assert_allclose(z[-1], -sum(p.H) - 10.)
    assert np.isfinite(hydrostatic_potential(h, p)).all()
    with pytest.raises(ValueError, match=r"sum\(h\)"):
        layer_elevations(h, params())


def test_solid_lid_requires_diagnostic_pressure_and_other_closures_reject_it():
    p = params()
    h = np.array(p.H)[:, None, None]
    with pytest.raises(ValueError, match="Supply diagnostic"):
        hydrostatic_potential(h, p)
    with pytest.raises(ValueError, match="lid_pressure must"):
        hydrostatic_potential(h, p, lid_pressure=np.zeros((4, 5)))
    with pytest.raises(ValueError, match="only an input"):
        hydrostatic_potential(h, replace(p, rigid_lid=False), lid_pressure=0.)


def test_state_validation_rejects_bad_shapes_nonfinite_values_and_vanishing_layers():
    grid = make_grid(8, 6, 800.e3, 600.e3)
    p = params()
    state = {"h": np.broadcast_to(np.array(p.H)[:, None, None], (2, 6, 8)).copy(),
             "u": np.zeros((2, 6, 9)), "v": np.zeros((2, 7, 8))}
    validate_multilayer_state(state, grid, p)
    for key, value in [("h", np.zeros((2, 6, 8))), ("u", np.zeros((2, 6, 8))),
                       ("v", np.full((2, 7, 8), np.nan))]:
        with pytest.raises(ValueError):
            validate_multilayer_state(dict(state, **{key: value}), grid, p)
    np.testing.assert_array_equal(state["h"][:, 0, 0], p.H)


def test_multiple_internal_modes_and_free_surface_rigid_lid_limit():
    p = params(4)
    # Increase the surface restoring force without changing density jumps.
    free = replace(p, rigid_lid=False, g=p.g * 1.e5, rho0=p.rho0 * 1.e5)
    internal = linear_wave_speeds(p)
    np.testing.assert_allclose(linear_wave_speeds(free)[:-1], internal, rtol=2.e-6)
    assert np.all(internal > 0)
