"""Propagation, conservation and constraint checks for the multilayer runner."""
from dataclasses import replace

import numpy as np
import pytest

from shallowwater import (
    ModelParams, MultilayerParams, compute_multilayer_dt, make_grid,
    run_model, run_multilayer_model, zero_forcing,
    save_multilayer_restart, load_multilayer_restart,
)
from shallowwater.multilayer import linear_wave_speeds, pressure_coupling
from shallowwater.multilayer_dynamics import (
    _gradient, multilayer_tendencies, solve_lid_pressure,
)
from shallowwater import channel, operators
from shallowwater.dynamics import tendencies


def resting(grid, params):
    return dict(h=np.broadcast_to(np.array(params.H)[:, None, None],
                                 (params.n_layers, grid.Ny, grid.Nx)).copy(),
                u=np.zeros((params.n_layers, grid.Ny, grid.Nx+1)),
                v=np.zeros((params.n_layers, grid.Ny+1, grid.Nx)))


@pytest.mark.parametrize("periodic", [False, True])
def test_lid_pressure_solves_the_discrete_operator(periodic):
    grid = make_grid(23, 17, 460.e3, 170.e3, periodic_x=periodic)
    op = channel if periodic else operators
    x, y = np.meshgrid(grid.x_c, grid.y_c)
    expected = np.cos((2 if periodic else 1) * np.pi * x/grid.Lx) * np.cos(3*np.pi*y/grid.Ly)
    gx, gy = _gradient(expected, grid)
    rhs = 1200. * op.divergence(gx, gy, grid.dx, grid.dy)
    pressure = solve_lid_pressure(rhs, grid, 1200.)
    np.testing.assert_allclose(pressure, expected, atol=3.e-15)
    gx, gy = _gradient(pressure, grid)
    np.testing.assert_allclose(1200.*op.divergence(gx, gy, grid.dx, grid.dy), rhs, atol=1.e-19)
    with pytest.raises(ValueError, match="global mean"):
        solve_lid_pressure(rhs + 1.e-4, grid, 1200.)


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("boundary,rigid", [("solid", False), ("solid", True),
                                             ("reservoir", False), ("reservoir", True)])
def test_rest_is_stationary_for_all_surface_and_bottom_choices(n, boundary, rigid):
    grid = make_grid(10, 8, 400.e3, 320.e3, periodic_x=True)
    p = MultilayerParams(H=[200.] * n, densities=1025. + np.arange(n),
                         lower_boundary=boundary, rigid_lid=rigid,
                         **({"reservoir_density": 1040.} if boundary == "reservoir" else {}))
    fields = ("h", "u", "v", "z_interfaces") + (("lid_pressure",) if rigid else ())
    out = run_multilayer_model(100., 10., grid, p, ic_fn=resting, out_vars=fields)
    for key in fields:
        np.testing.assert_allclose(out[key][-1], out[key][0], rtol=0., atol=5.e-13)
    assert out["time"][-1] == 100.


def test_one_free_surface_layer_matches_legacy_linear_integration():
    grid = make_grid(24, 16, 480.e3, 320.e3, periodic_x=True)
    p = MultilayerParams(H=[400.], densities=[1025.], rigid_lid=False, linear=True,
                         f0=1.e-4, beta=2.e-11, r_bottom=1.e-6, Ah=20.)
    legacy = ModelParams(H=400., f0=p.f0, beta=p.beta, r=p.r_bottom, Ah=p.Ah, linear=True)
    x, y = np.meshgrid(grid.x_c, grid.y_c)
    eta = .02*np.exp(-((x-grid.Lx/2)**2+(y-grid.Ly/2)**2)/(60.e3)**2)
    def ic(g, p):
        s = resting(g, p)
        s["h"][0] += eta
        return s
    def wind(t, g, p):
        return {"taux_u": .02 * np.cos(t/1000.)}
    def legacy_wind(t, g, p):
        return np.full((g.Ny, g.Nx+1), wind(t, g, p)["taux_u"]), np.zeros((g.Ny+1, g.Nx)), np.zeros((g.Ny,g.Nx))
    a = run_multilayer_model(1000., 10., grid, p, wind, ic)
    b = run_model(1000., 10., grid, legacy, legacy_wind,
                  lambda g, p: (eta.copy(), np.zeros((g.Ny,g.Nx+1)), np.zeros((g.Ny+1,g.Nx))))
    np.testing.assert_allclose(a["h"][:, 0]-400., np.array(b["eta"]), atol=8.e-12)
    for k in ("u", "v"):
        np.testing.assert_allclose(a[k][:, 0], np.array(b[k]), atol=2.e-13)


@pytest.mark.parametrize("boundary", ["solid", "reservoir"])
def test_one_layer_nonlinear_equations_match_existing_full_and_reduced_gravity(boundary):
    grid = make_grid(16, 10, 400.e3, 300.e3, periodic_x=True)
    reservoir = boundary == "reservoir"
    p = MultilayerParams(H=[400.], densities=[1025.], lower_boundary=boundary,
                         rigid_lid=reservoir, f0=1.e-4, beta=2.e-11, Ah=10.,
                         **({"reservoir_density":1027., "r_reservoir":1.e-6} if reservoir
                            else {"r_bottom":1.e-6}))
    legacy = ModelParams(H=400., g=p.reduced_gravities[0] if reservoir else p.g,
                          f0=p.f0, beta=p.beta, r=1.e-6, Ah=p.Ah, linear=False)
    state = resting(grid, p)
    x, y = np.meshgrid(grid.x_c, grid.y_c)
    state["h"][0] += .2*np.cos(2*np.pi*x/grid.Lx)*np.cos(np.pi*y/grid.Ly)
    state["u"][0] = .1*np.cos(2*np.pi*grid.x_u/grid.Lx)
    state["v"][0] = .02*np.sin(np.pi*grid.y_v/grid.Ly)[:,None]
    old_state = dict(eta=state["h"][0]-p.H[0], u=state["u"][0].copy(), v=state["v"][0].copy())
    a, _ = multilayer_tendencies(state, 0., grid, p)
    b = tendencies(old_state, 0., grid, legacy, zero_forcing)
    for key, expected in zip(("h", "u", "v"), b):
        np.testing.assert_allclose(a[key][0], expected, atol=3.e-17)


@pytest.mark.parametrize("boundary,rigid,mode", [("solid", False, 0), ("solid", False, 1),
                                                   ("solid", True, 0), ("reservoir", True, 0),
                                                   ("reservoir", False, 1)])
def test_gravity_modes_propagate_at_the_analytical_discrete_speed(boundary, rigid, mode):
    grid = make_grid(24, 2, 600.e3, 400.e3, periodic_x=True)
    p = MultilayerParams(H=[300., 600.], densities=[1025., 1027.],
                         lower_boundary=boundary, rigid_lid=rigid, linear=True, f0=0.,
                         **({"reservoir_density": 1030.} if boundary == "reservoir" else {}))
    speed = linear_wave_speeds(p)[mode]
    if rigid and boundary == "solid":
        dh = np.array([1., -1.])
    else:
        root = np.sqrt(p.H)
        _, vectors = np.linalg.eigh(root[:,None]*pressure_coupling(p)*root[None,:])
        dh = root * vectors[:, mode]
    dh *= .02/np.max(np.abs(dh))
    k = 2*np.pi/grid.Lx
    discrete_k = 2*np.sin(k*grid.dx/2)/grid.dx
    def ic(g, p):
        s = resting(g, p)
        s["h"] += dh[:,None,None]*np.cos(k*g.x_c)[None,None,:]
        s["u"] += (speed*dh/np.array(p.H))[:,None,None]*np.cos(k*g.x_u)[None,None,:]
        return s
    initial = ic(grid, p)
    duration = .6/(speed*discrete_k)
    dt = min(compute_multilayer_dt(grid, p, initial)*.8, duration/100.)
    out = run_multilayer_model(duration, dt, grid, p, ic_fn=ic, save_every=100000)
    expected = dh[:,None,None]*np.cos(k*grid.x_c-speed*discrete_k*duration)[None,None,:]
    expected = np.broadcast_to(expected, initial["h"].shape)
    np.testing.assert_allclose(out["h"][-1]-np.array(p.H)[:,None,None], expected, atol=5.e-8)


def nonlinear_case(grid, p):
    s = resting(grid, p)
    x, y = np.meshgrid(grid.x_c, grid.y_c)
    perturbation = 5.*np.cos(2*np.pi*x/grid.Lx)*np.cos(np.pi*y/grid.Ly)
    s["h"][0] += perturbation
    s["h"][-1] -= perturbation
    for layer in range(p.n_layers):
        s["u"][layer] = (.1+.1*layer)*np.cos(2*np.pi*grid.x_u/grid.Lx)[None,:]*np.sin(np.pi*grid.y_u/grid.Ly)[:,None]
        s["v"][layer] = .05*np.sin(2*np.pi*grid.x_v/grid.Lx)[None,:]*np.sin(np.pi*grid.y_v/grid.Ly)[:,None]
    return s


@pytest.mark.parametrize("periodic", [False, True])
def test_nonlinear_lid_preserves_column_depth_transport_and_layer_volumes(periodic):
    grid = make_grid(20, 12, 400.e3, 240.e3, periodic_x=periodic)
    p = MultilayerParams(H=[200., 400., 600.], densities=[1025., 1027., 1029.],
                         r_bottom=1.e-6, Ah=50., interfacial_drag=[.001, .002])
    stage_divergences = []
    def observe_stage(s, t, g, p):
        op = channel if g.periodic_x else operators
        fx = sum(op.avg_center_to_u(hi)*ui for hi,ui in zip(s["h"],s["u"]))
        fy = sum(op.avg_center_to_v(hi)*vi for hi,vi in zip(s["h"],s["v"]))
        stage_divergences.append(np.max(np.abs(op.divergence(fx,fy,g.dx,g.dy))))
        np.testing.assert_allclose(s["h"].sum(axis=0), sum(p.H), rtol=0., atol=3.e-11)
        return {}
    out = run_multilayer_model(2000., 20., grid, p, lambda t,g,p: {"taux_u": .02},
                               nonlinear_case, save_every=10, hooks=[observe_stage],
                               out_vars=("h", "u", "v", "lid_pressure"))
    volume = out["h"].sum(axis=(2,3))
    np.testing.assert_allclose(volume, np.broadcast_to(volume[0], volume.shape), rtol=2.e-14)
    np.testing.assert_allclose(out["h"].sum(axis=1), sum(p.H), rtol=0., atol=3.e-11)
    assert out["diagnostics"]["transport_divergence_max"].max() < 1.e-15
    assert out["diagnostics"]["pressure_residual_rms"].max() < 1.e-17
    assert out["diagnostics"]["column_depth_error_max"].max() < 3.e-11
    assert out["initial_projection_max_velocity_change"] > 0.
    assert len(stage_divergences) > 300 and max(stage_divergences) < 1.e-15


def test_slow_internal_motion_agrees_with_free_surface_at_small_density_contrast():
    grid = make_grid(24, 2, 600.e3, 400.e3, periodic_x=True)
    p = MultilayerParams(H=[300.,600.], densities=[1025.,1027.], linear=True, f0=0.)
    root = np.sqrt(p.H)
    free = replace(p, rigid_lid=False)
    _, vectors = np.linalg.eigh(root[:,None]*pressure_coupling(free)*root[None,:])
    free_dh = root*vectors[:,0]
    free_dh *= .02/free_dh[-1]
    k = 2*np.pi/grid.Lx
    def run(config, dh):
        c = linear_wave_speeds(config)[0]
        def ic(g,p):
            s = resting(g,p)
            s["h"] += dh[:,None,None]*np.cos(k*g.x_c)[None,None,:]
            s["u"] += (c*dh/np.array(p.H))[:,None,None]*np.cos(k*g.x_u)[None,None,:]
            return s
        dt = min(100., .8*compute_multilayer_dt(grid,config,ic(grid,config)))
        return run_multilayer_model(40000.,dt,grid,config,ic_fn=ic,save_every=100000)
    a, b = run(p,np.array([-.02,.02])), run(free,free_dh)
    np.testing.assert_allclose(a["h"][-1,1], b["h"][-1,1], rtol=0., atol=2.e-5)


def test_balanced_two_layer_shear_remains_steady_with_rotation():
    grid = make_grid(12, 20, 400.e3, 200.e3, periodic_x=True)
    p = MultilayerParams(H=[500., 1500.], densities=[1025., 1027.])
    def balanced(g, p):
        s = resting(g, p)
        xi = p.f0*(.2+.1)/p.reduced_gravities[0]*(g.y_c-g.Ly/2)[:,None]
        s["h"][0] -= xi
        s["h"][1] += xi
        s["u"][0] = .2
        s["u"][1] = -.1
        return s
    initial = balanced(grid, p)
    out = run_multilayer_model(20000., 100., grid, p, ic_fn=balanced)
    for key in ("h", "u", "v"):
        np.testing.assert_allclose(out[key][-1], initial[key], rtol=0., atol=3.e-10)


@pytest.mark.parametrize("rigid", [False, True])
def test_restart_matches_uninterrupted_nonautonomous_run(tmp_path, rigid):
    grid = make_grid(12, 8, 400.e3, 300.e3, periodic_x=True)
    p = MultilayerParams(H=[200., 400.], densities=[1025.,1027.],
                         rigid_lid=np.bool_(rigid), g=np.float32(9.81))
    forcing = lambda t,g,p: {"taux_u": .02*np.sin(t/200.)}
    first = run_multilayer_model(200., 10., grid, p, forcing, nonlinear_case)
    path = tmp_path/"checkpoint.npz"
    save_multilayer_restart(path, first["restart"])
    loaded = load_multilayer_restart(path)
    second = run_multilayer_model(200., 10., grid, p, forcing, restart=loaded)
    whole = run_multilayer_model(400., 10., grid, p, forcing, nonlinear_case)
    for key in ("h", "u", "v"):
        np.testing.assert_array_equal(second[key][-1], whole[key][-1])
    assert second["time"][0] == 200. and second["time"][-1] == 400.
    with pytest.raises(ValueError, match="grid/parameters"):
        run_multilayer_model(10., 10., grid, replace(p, g=1.), forcing, restart=loaded)


def test_stress_is_applied_to_top_and_bottom_layers_and_interface_exchange_is_dissipative():
    grid = make_grid(8, 6, 400.e3, 300.e3, periodic_x=True)
    p = MultilayerParams(H=[200., 400.], densities=[1025.,1027.], rigid_lid=False,
                         f0=0., interfacial_drag=[.02])
    state = resting(grid, p)
    state["u"][0] = .3
    state["u"][1] = -.1
    rhs, _ = multilayer_tendencies(state, 0., grid, p)
    momentum = np.array(p.H)[:,None,None]*rhs["u"]
    np.testing.assert_allclose(momentum.sum(axis=0), 0., atol=1.e-18)
    power = (momentum*state["u"]).sum(axis=0)
    np.testing.assert_allclose(power, -.02*(.4)**2)
    forced, _ = multilayer_tendencies(resting(grid,p), 0., grid, replace(p, interfacial_drag=()),
                                      lambda t,g,p: {"taux_u": .1})
    np.testing.assert_allclose(forced["u"][0], .1/(p.rho0*p.H[0]))
    np.testing.assert_array_equal(forced["u"][1], 0.)
    bottom, _ = multilayer_tendencies(state, 0., grid, replace(p, interfacial_drag=(), r_bottom=.001))
    np.testing.assert_allclose(bottom["u"][0], 0.)
    np.testing.assert_allclose(bottom["u"][1], -.001*state["u"][1])


def test_rigid_lid_sources_are_explicitly_checked_and_compensated_sources_work():
    grid = make_grid(8, 6, 400.e3, 300.e3, periodic_x=True)
    p = MultilayerParams(H=[200.,400.], densities=[1025.,1027.])
    for forcing, hooks in [(lambda t,g,p: {"Q": 1.e-4}, None),
                            (None, [lambda s,t,g,p: {"dh": 1.e-4}])]:
        with pytest.raises(ValueError, match="column-compensated"):
            run_multilayer_model(10., 10., grid, p, forcing, resting, hooks=hooks)
    source = np.zeros((2,6,8)); source[0] = 1.e-4; source[1] = -1.e-4
    out = run_multilayer_model(100., 10., grid, p, lambda t,g,p: {"Q": source}, resting)
    np.testing.assert_allclose(out["h"][-1]-out["h"][0], source*100., atol=1.e-12)


def test_invalid_thickness_and_unsafe_time_steps_fail_without_clipping():
    grid = make_grid(8, 6, 400.e3, 300.e3, periodic_x=True)
    p = MultilayerParams(H=[200.], densities=[1025.], rigid_lid=False)
    with pytest.raises(ValueError, match="stability bound"):
        run_multilayer_model(1.e6, 1.e6, grid, p, ic_fn=resting)
    with pytest.raises(ValueError, match="thickness"):
        run_multilayer_model(10., 10., grid, p, lambda t,g,p: {"Q": -100.}, resting)


def test_incompatible_standalone_lid_velocities_and_corrupted_restarts_fail():
    grid = make_grid(8, 6, 400.e3, 300.e3, periodic_x=True)
    p = MultilayerParams(H=[200.,400.], densities=[1025.,1027.])
    state = resting(grid,p)
    state["u"][0] = .1*np.sin(2*np.pi*grid.x_u/grid.Lx)
    with pytest.raises(ValueError, match="transport constraint"):
        multilayer_tendencies(state, 0., grid, p)
    out = run_multilayer_model(0., 10., grid, p, ic_fn=resting)
    out["restart"]["transport"]["u"][0] = 100.*np.sin(2*np.pi*grid.x_u/grid.Lx)
    with pytest.raises(ValueError, match="transport constraint"):
        run_multilayer_model(10., 10., grid, p, restart=out["restart"])


def test_time_step_includes_internal_modes_rotation_viscosity_and_drag():
    grid = make_grid(8, 6, 400.e3, 300.e3)
    p = MultilayerParams(H=[200.,400.], densities=[1025.,1027.], linear=True, f0=0.)
    dt = compute_multilayer_dt(grid,p)
    assert dt > 10.*compute_multilayer_dt(grid,replace(p, rigid_lid=False))
    assert compute_multilayer_dt(grid,replace(p, f0=.1)) == 5.
    assert compute_multilayer_dt(grid,replace(p, r_bottom=1.)) == .5
    assert compute_multilayer_dt(grid,replace(p, Ah=1.e10)) < 1.


def test_rigid_lid_has_third_order_temporal_convergence_for_nonlinear_flow():
    grid = make_grid(12, 8, 200.e3, 150.e3, periodic_x=True)
    p = MultilayerParams(H=[200.,400.], densities=[1025.,1027.])
    forcing = lambda t,g,p: {"taux_u": .03*np.cos(t/1000.)}
    def final(dt):
        out = run_multilayer_model(4000., dt, grid, p, forcing, nonlinear_case, save_every=100000)
        return np.concatenate([(out[k][-1]/(100. if k=="h" else 1.)).ravel() for k in ("h","u","v")])
    reference = final(5.)
    errors = [np.linalg.norm(final(dt)-reference) for dt in (80.,40.,20.)]
    ratios = np.array(errors[:-1])/errors[1:]
    assert np.all((ratios > 7.) & (ratios < 9.)), (errors, ratios)
