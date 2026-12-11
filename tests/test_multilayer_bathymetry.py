"""Bottom geometry, variable-depth projection and topographic dynamics."""
from dataclasses import replace
import numpy as np
import pytest
from shallowwater import (
    MultilayerParams,make_grid,reference_layer_thicknesses,column_depth,
    run_multilayer_model,compute_multilayer_dt,multilayer_diagnostics,multilayer_energy_budget,
    save_multilayer_restart,load_multilayer_restart,
)
from shallowwater.multilayer import layer_elevations,hydrostatic_potential,linear_wave_speeds
from shallowwater.multilayer_dynamics import multilayer_tendencies,_to_transport,project_initial_transport,_to_velocity
from shallowwater.multilayer_pressure import solve_lid_pressure,depth_laplacian


def setup(n=2,rigid=True,periodic=True,linear=False):
    g=make_grid(16,12,400e3,300e3,periodic_x=periodic)
    x,y=np.meshgrid(g.x_c,g.y_c)
    b=80.*np.cos(2*np.pi*x/g.Lx)*np.cos(np.pi*y/g.Ly)
    p=MultilayerParams(H=(300.,)*n,densities=tuple(1025.+2*k for k in range(n)),
        bottom_height=b,rigid_lid=rigid,linear=linear)
    s=dict(h=reference_layer_thicknesses(p,g),u=np.zeros((n,g.Ny,g.Nx+1)),v=np.zeros((n,g.Ny+1,g.Nx)))
    return g,p,s


@pytest.mark.parametrize('periodic',[False,True])
@pytest.mark.parametrize('rigid',[False,True])
@pytest.mark.parametrize('n',[1,2,4])
def test_rest_is_exactly_balanced_over_relief_and_all_internal_interfaces_are_flat(n,rigid,periodic):
    g,p,s=setup(n,rigid,periodic)
    z=layer_elevations(s['h'],p)
    for k in range(n):np.testing.assert_allclose(z[k],-300*k,atol=1e-13)
    np.testing.assert_allclose(z[-1],-column_depth(p),atol=1e-13)
    phi=hydrostatic_potential(s['h'],p,**({'lid_pressure':0.} if rigid else {}))
    np.testing.assert_array_equal(phi,0.)
    rhs,_=multilayer_tendencies(s,0,g,p)
    for value in rhs.values():np.testing.assert_array_equal(value,0.)
    dt=.5*compute_multilayer_dt(g,p,s)
    out=run_multilayer_model(4*dt,dt,g,p,ic_fn=lambda g,p:s)
    np.testing.assert_allclose(out['h'][-1],s['h'],atol=1e-13)
    assert multilayer_diagnostics(s,g,p)['total_energy']==0.


@pytest.mark.parametrize('periodic',[False,True])
def test_variable_pressure_matches_manufactured_solution_and_reports_failure(periodic):
    g,p,_=setup(periodic=periodic)
    x,y=np.meshgrid(g.x_c,g.y_c)
    exact=np.cos((2 if periodic else 1)*np.pi*x/g.Lx)*np.cos(np.pi*y/g.Ly)+.3*np.cos(2*np.pi*y/g.Ly)
    depth=column_depth(p);rhs=depth_laplacian(exact,g,depth)
    solved,info=solve_lid_pressure(rhs,g,depth,return_info=True)
    np.testing.assert_allclose(solved,exact-exact.mean(),atol=3e-10)
    assert abs(solved.mean())<1e-16
    assert info['iterations']>1 and info['residual_max']<1e-9*abs(rhs).max()
    # Independent finite-volume face fluxes and cell differences.
    gx=np.zeros((g.Ny,g.Nx+1));gy=np.zeros((g.Ny+1,g.Nx))
    gx[:,1:-1]=.5*(depth[:,:-1]+depth[:,1:])*np.diff(exact,axis=1)/g.dx
    if periodic:gx[:,0]=gx[:,-1]=.5*(depth[:,0]+depth[:,-1])*(exact[:,0]-exact[:,-1])/g.dx
    gy[1:-1]=.5*(depth[:-1]+depth[1:])*np.diff(exact,axis=0)/g.dy
    np.testing.assert_allclose(rhs,np.diff(gx,axis=1)/g.dx+np.diff(gy,axis=0)/g.dy,rtol=1e-13,atol=1e-22)
    with pytest.raises(ValueError,match='converge'):solve_lid_pressure(rhs,g,depth,maxiter=1)
    with pytest.raises(ValueError,match='global mean'):solve_lid_pressure(rhs+1e-5,g,depth)


@pytest.mark.parametrize('linear',[False,True])
def test_variable_column_constraints_and_restart_preserve_nontrivial_wind_run(tmp_path,linear):
    g,p,s=setup(linear=linear);p=replace(p,Ah=5.,r_bottom=1e-6)
    x,y=np.meshgrid(g.x_c,g.y_c);a=.5*np.cos(2*np.pi*x/g.Lx)*np.sin(np.pi*y/g.Ly)
    s['h'][0]-=a;s['h'][1]+=a;s['u'][0]=.01
    violations=[]
    def monitor(state,t,g,p):
        violations.append(np.max(abs(state['h'].sum(axis=0)-column_depth(p))))
        return {}
    wind=lambda t,g,p:{'taux_u':.01*np.sin(t/2000.)}
    dt=100.;out=run_multilayer_model(3000.,dt,g,p,wind,lambda g,p:s,hooks=[monitor],save_every=5)
    first=run_multilayer_model(1000.,dt,g,p,wind,lambda g,p:s,save_every=5)
    path=tmp_path/'relief.npz';save_multilayer_restart(path,first['restart'])
    rest=run_multilayer_model(2000.,dt,g,p,wind,restart=load_multilayer_restart(path),save_every=5)
    for key in ('h','u','v'):np.testing.assert_array_equal(rest[key][-1],out[key][-1])
    assert max(violations)<1e-10
    assert out['diagnostics']['transport_divergence_max'].max()<1e-12
    volumes=out['h'].sum(axis=(2,3));np.testing.assert_allclose(volumes, np.broadcast_to(volumes[0],volumes.shape),rtol=1e-13)
    # Checkpoint geometry is part of parameter identity.
    changed=replace(p,bottom_height=np.asarray(p.bottom_height)+1.)
    with pytest.raises(ValueError,match='match'):run_multilayer_model(dt,dt,g,changed,restart=rest['restart'])


def test_topographic_energy_tendency_is_the_independent_chain_rule():
    g,p,s=setup(rigid=False);p=replace(p,f0=0.)
    s['h'][0]+=.4*np.cos(2*np.pi*g.x_c/g.Lx)[None,:];s['u'][0]=.02
    wind=lambda t,g,p:{'taux_u':.02}
    rhs,_=multilayer_tendencies(s,0.,g,p,wind)
    power=multilayer_energy_budget(s,0.,g,p,wind)
    eps=.1
    energies=[multilayer_diagnostics({k:s[k]+sign*eps*rhs[k] for k in s},g,p)['total_energy'] for sign in (-1,1)]
    assert (energies[1]-energies[0])/(2*eps)==pytest.approx(power['energy_tendency'],rel=1e-5,abs=1e-2)


def test_geometry_is_immutable_rejects_outcrop_shape_and_reservoir_and_has_local_wave_speeds():
    g,p,s=setup();bottom=np.asarray(p.bottom_height).copy();copy=replace(p,bottom_height=bottom);bottom[:]=1e6
    assert copy==p
    with pytest.raises(ValueError,match='positive'):replace(p,bottom_height=np.full((g.Ny,g.Nx),300.))
    with pytest.raises(ValueError,match='solid'):replace(p,lower_boundary='reservoir',reservoir_density=1030.)
    with pytest.raises(ValueError,match='shape'):reference_layer_thicknesses(p,make_grid(4,4,1e3,1e3))
    with pytest.raises(ValueError,match='local'):linear_wave_speeds(p)
    assert np.all(linear_wave_speeds(p,reference_thickness=s['h'][:,0,0])>0.)


@pytest.mark.parametrize('slope_sign',[-1.,1.])
def test_one_layer_topographic_rossby_wave_propagates_with_the_pv_gradient(slope_sign):
    g=make_grid(32,24,800e3,400e3,periodic_x=True)
    beta_eff=slope_sign*1.e-11;f=1e-4;D=500.*np.exp(-beta_eff*(g.y_c-g.Ly/2)/f)
    bottom=np.broadcast_to(500.-D[:,None],(g.Ny,g.Nx)).copy()
    p=MultilayerParams(H=(500.,),densities=(1025.,),bottom_height=bottom,linear=True,f0=f)
    x,y=np.meshgrid(g.x_u,g.y_v);k=2*np.pi/g.Lx;l=np.pi/g.Ly
    stream=1000.*np.cos(k*x)*np.sin(l*y)
    from shallowwater import channel
    depth=reference_layer_thicknesses(p,g)
    s=dict(h=depth.copy(),u=(-np.diff(stream,axis=0)/g.dy/channel.avg_center_to_u(depth[0]))[None],
           v=(np.diff(stream,axis=1)/g.dx/channel.avg_center_to_v(depth[0]))[None])
    omega=-beta_eff*k/(k*k+l*l);duration=.6/abs(omega)
    dt=min(duration/160,.7*compute_multilayer_dt(g,p,s))
    out=run_multilayer_model(duration,dt,g,p,ic_fn=lambda g,p:s,save_every=max(1,int(duration/dt/40)))
    # Meridional transport has the streamfunction's zonal phase, up to i*k.
    weight=np.sin(l*g.y_v)[:,None]*np.exp(-1j*k*g.x_v)[None,:]
    signal=np.einsum('tyx,yx->t',out['v'][:,0]*channel.avg_center_to_v(depth[0]),weight)
    measured=-np.polyfit(out['time'],np.unwrap(np.angle(signal)),1)[0]
    assert measured==pytest.approx(omega,rel=.04)


@pytest.mark.parametrize('linear',[False,True])
def test_free_surface_one_layer_relief_tendencies_match_the_independent_legacy_model(linear):
    from shallowwater import ModelParams
    from shallowwater.dynamics import tendencies
    g,p,s=setup(n=1,rigid=False,linear=linear)
    p=replace(p,beta=2e-11,r_bottom=1e-6,Ah=3.)
    s['h'][0]+=.2*np.cos(2*np.pi*g.x_c/g.Lx)[None,:]
    s['u'][0]=.01*np.cos(np.pi*g.y_u/g.Ly)[:,None]
    s['v'][0]=.005*np.sin(np.pi*g.y_v/g.Ly)[:,None]
    legacy=ModelParams(H=column_depth(p),g=p.g,rho=p.rho0,f0=p.f0,beta=p.beta,r=p.r_bottom,Ah=p.Ah,linear=linear,Hmin_frac=0.)
    old=dict(eta=s['h'][0]-column_depth(p),u=s['u'][0],v=s['v'][0])
    original=tendencies(old,0,g,legacy,lambda *args:(.02,-.01,2e-7))
    rhs,_=multilayer_tendencies(s,0,g,p,lambda *args:{'taux_u':.02,'tauy_v':-.01,'Q':2e-7})
    for key,expected in zip(('h','u','v'),original):np.testing.assert_allclose(rhs[key][0],expected,atol=2e-18,rtol=2e-12)


def test_variable_pressure_handles_strong_depth_contrast():
    g=make_grid(24,18,400e3,300e3,periodic_x=True)
    x,y=np.meshgrid(g.x_c,g.y_c)
    depth=25.+975.*np.exp(-((x-g.Lx/2)/(.2*g.Lx))**2-((y-g.Ly/2)/(.2*g.Ly))**2)
    exact=np.cos(2*np.pi*x/g.Lx)*np.cos(np.pi*y/g.Ly)
    rhs=depth_laplacian(exact,g,depth)
    solved,info=solve_lid_pressure(rhs,g,depth,return_info=True)
    np.testing.assert_allclose(solved,exact,atol=2e-9)
    assert info['iterations']<100
    with pytest.raises(ValueError,match='depth'):solve_lid_pressure(rhs,g,-depth)
    with pytest.raises(ValueError,match='depth'):solve_lid_pressure(rhs,g,depth[:-1])


def test_variable_depth_projection_is_orthogonal_in_kinetic_energy_and_preserves_layer_shear():
    from shallowwater.dynamics import enforce_bcs
    g,p,s=setup();rng=np.random.default_rng(42)
    s['u'][:]=rng.normal(0,.01,s['u'].shape);s['v'][:]=rng.normal(0,.01,s['v'].shape)
    for u,v in zip(s['u'],s['v']):enforce_bcs(u,v,g.periodic_x)
    corrected=_to_velocity(project_initial_transport(_to_transport(s,g,p),g,p),g,p)
    difference=dict(h=s['h'],u=s['u']-corrected['u'],v=s['v']-corrected['v'])
    energies=[multilayer_diagnostics(state,g,p)['kinetic_energy'] for state in (s,corrected,difference)]
    assert energies[1]<energies[0]
    assert energies[0]-energies[1]==pytest.approx(energies[2],rel=1e-10)
    for key in ('u','v'):
        np.testing.assert_allclose(corrected[key][1]-corrected[key][0],s[key][1]-s[key][0],atol=2e-17)
