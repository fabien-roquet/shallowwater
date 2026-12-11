"""Coastal momentum friction removes kinetic energy without damping mass."""
from pathlib import Path
import runpy
import sys

import numpy as np

from shallowwater import ModelParams, make_grid

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
EXP = runpy.run_path(str(SCRIPTS/'10_geostrophic_adjustment.py'))


def test_coastal_friction_damps_energy_and_leaves_the_centre_undamped():
    grid = make_grid(32, 24, 4e6, 4e6)
    hook, mask = EXP['momentum_sponge'](grid, width=800e3, tau=3600.)
    rng = np.random.default_rng(10)
    state = dict(eta=rng.normal(size=(grid.Ny, grid.Nx)),
                 u=rng.normal(size=(grid.Ny, grid.Nx+1)),
                 v=rng.normal(size=(grid.Ny+1, grid.Nx)))
    de, du, dv = hook(state, 0., grid, ModelParams())
    assert de is None
    assert np.sum(state['u']*du)+np.sum(state['v']*dv) < 0
    assert 0 <= mask.min() <= mask.max() <= 1
    assert mask[grid.Ny//2, grid.Nx//2] == 0
    assert du[grid.Ny//2, grid.Nx//2] == 0
    assert dv[grid.Ny//2, grid.Nx//2] == 0
    assert mask[0, 0] > 0


def test_finely_sampled_adjustment_matches_uninterrupted_run(tmp_path):
    from types import SimpleNamespace
    from _adjustment_3d import run_3d_case
    from shallowwater import run_model, zero_forcing

    args = SimpleNamespace(hours=4., smoke=False, sponge_width_km=800.,
                           sponge_hours=1., output_dir=tmp_path, replot=False)
    def setup(args):
        grid = make_grid(16, 16, 4e6, 4e6)
        params = ModelParams(H=1000., f0=1e-4, beta=0., r=0., linear=True)
        return grid, params, 14400., 2*np.pi/params.f0, 30., 1
    grid, params, data = run_3d_case(args, setup, EXP['ic_balanced_fraction'], EXP['momentum_sponge'])
    assert params.linear is True
    sponge, _ = EXP['momentum_sponge'](grid, width=800e3, tau=3600.)
    reference = run_model(14400., 30., grid, params, zero_forcing,
                          EXP['ic_balanced_fraction'], save_every=480, hooks=[sponge])
    np.testing.assert_allclose(data['eta'][-1], reference['eta'][-1], rtol=0., atol=1e-14)
    rows, cols = data['arrow_rows'], data['arrow_cols']
    u, v = reference['u'][-1], reference['v'][-1]
    np.testing.assert_allclose(data['u_arrow'][-1],
                               (.5*(u[:, :-1]+u[:, 1:]))[np.ix_(rows, cols)], atol=1e-14)
    np.testing.assert_allclose(data['v_arrow'][-1],
                               (.5*(v[:-1]+v[1:]))[np.ix_(rows, cols)], atol=1e-14)
    assert data['time'][0] == 0. and data['time'][-1] == 14400.
    spacing = np.diff(data['time'])
    np.testing.assert_allclose(spacing, 120.)
    _, no_rotation, other = run_3d_case(args, setup, EXP['ic_balanced_fraction'],
                                        EXP['momentum_sponge'], f0=0.)
    assert no_rotation.f0 == 0.
    assert no_rotation.linear is True
    np.testing.assert_array_equal(data['time'], other['time'])
    np.testing.assert_array_equal(data['eta'][0], other['eta'][0])
    np.testing.assert_array_equal(data['u_arrow'][0], other['u_arrow'][0])
    np.testing.assert_array_equal(data['v_arrow'][0], other['v_arrow'][0])
    assert not np.allclose(data['u_arrow'][30], other['u_arrow'][30])
    assert not np.allclose(data['v_arrow'][30], other['v_arrow'][30])
    assert not np.allclose(data['eta'][-1], other['eta'][-1])


def test_surface_arrow_directions_are_normalized_and_hide_negligible_currents():
    from _adjustment_3d import arrow_directions
    u = np.array([[3., -6., 0., 1e-12]])
    v = np.array([[4., 8., 0., 0.]])
    east, north, moving = arrow_directions(u, v)
    np.testing.assert_allclose(east[0, :2], [.6, -.6])
    np.testing.assert_allclose(north[0, :2], [.8, .8])
    np.testing.assert_array_equal(moving, [[True, True, False, False]])
    _, _, moving = arrow_directions(np.array([[.09, .10, .11]]), np.zeros((1, 3)),
                                     reference_speed=1.)
    np.testing.assert_array_equal(moving, [[False, False, True]])


def test_reduced_gravity_bump_starts_from_rest_and_rotation_pairs_share_depth(tmp_path):
    from types import SimpleNamespace
    from _adjustment_3d import run_3d_case
    args = SimpleNamespace(hours=.1, smoke=False, sponge_width_km=800.,
                           sponge_hours=1., output_dir=tmp_path, replot=False)
    def setup(args):
        grid = make_grid(16, 16, 4e6, 4e6)
        params = ModelParams(H=1000., f0=1e-4, beta=0., r=0., linear=True)
        return grid, params, 360., 2*np.pi/params.f0, 30., 1
    runs = {}
    for variant in ('linear', 'large'):
        for rotation, f0 in (('rotating', None), ('nonrotating', 0.)):
            _, params, data = run_3d_case(args, setup, EXP['ic_balanced_fraction'],
                                         EXP['momentum_sponge'], variant=variant, f0=f0,
                                         duration_seconds=360. if variant == 'large' else None)
            assert params.linear is True
            if variant == 'large':
                assert params.H == 1000. and params.g == .01
                np.testing.assert_allclose(np.sqrt(params.g*params.H)/1e-4, np.sqrt(10.)/1e-4)
            else:
                assert params.H == 1000.
            runs[variant, rotation] = data
    baseline = runs['linear', 'rotating']
    for (variant, rotation), data in runs.items():
        np.testing.assert_array_equal(data['eta'][0], baseline['eta'][0])
        np.testing.assert_array_equal(data['time'], runs[variant, 'rotating']['time'])
        for key in ('u_arrow', 'v_arrow'):
            if variant == 'large':
                np.testing.assert_array_equal(data[key][0], 0.)
            else:
                np.testing.assert_array_equal(data[key][0], baseline[key][0])


def test_nonrotating_linear_pressure_gradient_does_not_remove_interior_vorticity():
    from dataclasses import replace
    from shallowwater import zero_forcing, operators
    from shallowwater.dynamics import tendencies
    grid = make_grid(32, 32, 4e6, 4e6)
    reference = ModelParams(H=1000., f0=1e-4, beta=0., r=0., linear=True)
    eta, u, v = EXP['ic_balanced_fraction'](grid, reference)
    sponge, mask = EXP['momentum_sponge'](grid, width=800e3, tau=3600.)
    _, du, dv = tendencies(dict(eta=eta, u=u, v=v), 0., grid,
                           replace(reference, f0=0.), zero_forcing, hooks=[sponge])
    curl_tendency = operators.curl_on_center(du, dv, grid.dx, grid.dy)
    np.testing.assert_allclose(curl_tendency[9:-9, 9:-9], 0., rtol=0., atol=1e-20)
    assert np.max(np.abs(operators.curl_on_center(u, v, grid.dx, grid.dy))) > 0.


def test_balance_criterion_checks_a_whole_inertial_cycle():
    from _adjustment_reduced_gravity import balance_window
    times = [0., .5, 1., 1.5, 2.]
    heights = np.ones((5, 3))
    # An instantaneous zero residual at the endpoint is insufficient.
    oscillating = balance_window(times, [0., 1., 0., 1., 0.], np.ones(5), heights, 1.)
    assert oscillating['rms_force_misfit'] > .5
    steady = balance_window(times, np.full(5, 1e-6), np.ones(5), heights, 1.)
    assert steady['rms_force_misfit'] < .01 and steady['relative_height_variability'] == 0.
    assert steady['evaluation_window_hours']*3600 >= 1.
    assert balance_window(times[:2], [0., 0.], [1., 1.], heights[:2], 1.) is None


def test_small_reduced_gravity_case_changes_only_the_gaussian_radius(tmp_path):
    from types import SimpleNamespace
    from _adjustment_3d import run_3d_case
    args = SimpleNamespace(hours=.1, smoke=False, sponge_width_km=800.,
                           sponge_hours=1., output_dir=tmp_path, replot=False)
    def setup(args):
        grid = make_grid(32, 32, 4e6, 4e6)
        params = ModelParams(H=1000., f0=1e-4, beta=0., r=0., linear=True)
        return grid, params, 360., 2*np.pi/params.f0, 30., 1
    runs = {}
    for variant in ('large', 'small'):
        _, params, data = run_3d_case(args, setup, EXP['ic_balanced_fraction'],
                                     EXP['momentum_sponge'], variant=variant, duration_seconds=360.)
        runs[variant] = params, data
    large_params, large = runs['large']; small_params, small = runs['small']
    assert large_params == small_params
    np.testing.assert_array_equal(large['time'], small['time'])
    # Halving R multiplies the exponent of the unshifted Gaussian by four.
    np.testing.assert_allclose(small['eta'][0], .5*(large['eta'][0]/.5)**4, rtol=1e-13, atol=1e-15)
    for data in (large, small):
        np.testing.assert_array_equal(data['u_arrow'][0], 0.)
        np.testing.assert_array_equal(data['v_arrow'][0], 0.)
