"""Continuations preserve history and restart under constant terminal forcing."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _gyre_wind_extend import append_history, endpoint
from _gyre_wind_sweep import integrate_stage
from _gyre_wind_ramp import wind_stress, forcing_mixing_fingerprint
from _experiment_tools import DAY, model_fingerprint
from shallowwater import ModelParams, make_grid, make_wind_forcing, compute_dt_cfl, run_model


def test_append_preserves_original_samples_and_one_boundary_frame():
    eta = np.arange(12.).reshape(3, 2, 2)
    first = dict(time_days=np.array([0., 2., 4.]), eta=eta, x=np.array([1., 2.]),
                 y=np.array([1., 2.]), temporal_mean_window_days=np.array([3., 3., 3.]))
    following = dict(time_days=np.array([0., 1., 2.]), eta=np.stack([eta[-1], eta[-1]+1, eta[-1]+2]),
                     temporal_mean_window_days=5.)
    result = append_history(first, following)
    np.testing.assert_array_equal(result['time_days'], [0., 2., 4., 5., 6.])
    np.testing.assert_array_equal(result['eta'][:3], eta)
    np.testing.assert_array_equal(result['eta'][-1], eta[-1]+2)
    np.testing.assert_array_equal(result['temporal_mean_window_days'], [3., 3., 3., 5., 5.])
    np.testing.assert_array_equal(result['x'], first['x'])


def test_endpoint_matches_parameters_solver_and_exact_terminal_height(tmp_path):
    params = ModelParams(H=200., linear=False)
    metadata = dict(stages=[dict(target=.1, confirmation=True)],
                    continuation_parameters=dict(nonlinear=asdict(params)))
    path = tmp_path/'experiment_14_wind_sweep_nonlinear_0p100_confirmation.npz'
    eta = np.ones((6, 8)); u = np.full((6, 9), .1); v = np.full((7, 8), .2)
    np.savez_compressed(path, eta=np.stack([eta*0, eta]), u=np.stack([u*0, u]), v=np.stack([v*0, v]))
    path.with_suffix('.json').write_text(json.dumps(dict(configuration=dict(
        parameters=asdict(params), solver_fingerprint=model_fingerprint(),
        forcing_mixing_fingerprint=forcing_mixing_fingerprint()))))
    state, _ = endpoint(tmp_path, 'nonlinear', metadata, eta)
    for actual, expected in zip(state, (eta, u, v)):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='No matching'):
        endpoint(tmp_path, 'nonlinear', metadata, eta+.001)


def test_equal_wind_targets_are_a_constant_forcing_continuation():
    grid = make_grid(10, 8, 2e6, 1.6e6)
    params = ModelParams(H=200., f0=1e-4, beta=2e-11, y0=grid.Ly/2,
                         r=1/(80*DAY), Ah=500., linear=False, Hmin_frac=0.)
    initial = (np.zeros((8, 10)), np.zeros((8, 11)), np.zeros((9, 10)))
    continued = integrate_stage(initial, grid, params, .1, .1, ramp_days=1., hold_days=2., frames=7)
    duration = 3*DAY
    bound = min(compute_dt_cfl(grid, params, umax=8., cfl=.4),
                .2/(params.Ah*(grid.dx**-2+grid.dy**-2)))
    steps = int(np.ceil(duration/bound)); dt = duration/steps
    stress = wind_stress(grid, .1, profile='double-gyre')
    forcing = make_wind_forcing(stress, np.zeros_like(stress), grid)
    direct = run_model(np.nextafter(duration, 0.), dt, grid, params, forcing,
                       lambda g, p: initial, save_every=int(np.ceil(steps/6)))
    np.testing.assert_array_equal(continued['eta'], np.asarray(direct['eta']))
    np.testing.assert_array_equal(continued['u'], np.asarray(direct['u']))
    np.testing.assert_array_equal(continued['v'], np.asarray(direct['v']))
