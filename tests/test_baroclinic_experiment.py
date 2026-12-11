"""Experiment-16 balance, spectrum and checkpoint/movie-clock checks."""
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

from shallowwater.multilayer_dynamics import multilayer_tendencies
from shallowwater import MultilayerParams,make_grid,multilayer_diagnostics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from _baroclinic_movies import repeat_field,flow_fields,mean_ape_conversion,_smooth

EXP=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/16_baroclinic_instability.py'))


def test_unperturbed_experiment_is_a_steady_thermal_wind():
    args=EXP['parser']().parse_args(['--smoke'])
    grid,p,state,days,intervals,config=EXP['setup'](args)
    xi=p.f0*(config['velocities'][0]-config['velocities'][1])/p.reduced_gravities[0]*(grid.y_c-grid.Ly/2)[:,None]
    state['h'][0]=p.H[0]-xi;state['h'][1]=p.H[1]+xi
    state['u'][0]=config['velocities'][0];state['u'][1]=config['velocities'][1];state['v'][:]=0.
    rhs,_=multilayer_tendencies(state,0.,grid,p)
    for value in rhs.values():np.testing.assert_allclose(value,0.,atol=1e-14)
    assert p.rigid_lid and not p.linear and p.momentum_advection
    assert intervals==4 and days==1.5


def test_spectral_tail_distinguishes_resolved_mode_from_grid_scale():
    diagnostic=EXP['spectral_tail_fraction']
    x=np.arange(24)
    assert diagnostic(np.ones((18,24)))==0.
    assert diagnostic(np.broadcast_to(np.cos(2*np.pi*x/24),(18,24)))<1e-25
    assert diagnostic(np.broadcast_to((-1.)**x,(18,24)))==pytest.approx(1.)


def test_cached_experiment_preserves_fields_and_uniform_physical_clock(tmp_path,monkeypatch):
    args=EXP['parser']().parse_args(['--smoke','--output-dir',str(tmp_path)])
    grid,p,a,config=EXP['integrate'](args)
    np.testing.assert_allclose(a['time'],np.arange(5)*config['frame_seconds'],rtol=0.,atol=1e-8)
    def forbidden(*args,**kwargs):raise AssertionError('Replot must reuse compatible checkpoints.')
    monkeypatch.setitem(EXP['integrate'].__globals__,'run_multilayer_model',forbidden)
    args.replot=True
    _,_,b,_=EXP['integrate'](args)
    for key in a:np.testing.assert_array_equal(a[key],b[key])
    args.amplitude*=2
    with pytest.raises(ValueError,match='compatible cached run'):
        EXP['integrate'](args)


def test_two_wave_initial_state_is_the_same_physical_pattern_as_four_wave_case():
    args=EXP['parser']().parse_args(['--localized','--quick'])
    two=EXP['setup'](args)
    args.wavelengths=4;four=EXP['setup'](args)
    assert two[0].Nx*2==four[0].Nx and two[0].Lx*2==four[0].Lx
    assert two[0].dx==four[0].dx and two[0].dy==four[0].dy
    for name in ('h','u','v'):
        np.testing.assert_allclose(two[2][name],four[2][name][...,:two[2][name].shape[-1]],atol=2e-14)


def test_periodic_drawing_copies_leave_source_fields_untouched():
    source=np.arange(24.).reshape(2,3,4);before=source.copy()
    drawn=repeat_field(source,2)
    np.testing.assert_array_equal(drawn[...,:4],source)
    np.testing.assert_array_equal(drawn[...,4:],source)
    drawn[:]=0
    np.testing.assert_array_equal(source,before)
    with pytest.raises(ValueError):repeat_field(source,0)


def test_barotropic_flow_is_thickness_weighted_and_not_velocity_half_sum():
    g=make_grid(12,8,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=(250.,750.),densities=(1025.,1027.))
    h=np.broadcast_to(np.array(p.H)[None,:,None,None],(1,2,8,12)).copy()
    u=np.zeros((1,2,8,13));u[:,0]=.2;u[:,1]=-.2
    v=np.zeros((1,2,9,12))
    d=flow_fields(g,p,dict(h=h,u=u,v=v))
    expected=.1*(g.y_c-g.Ly/2)[:,None]
    np.testing.assert_allclose(d['barotropic_streamfunction'][0],np.broadcast_to(expected,(8,12)),atol=1e-10)
    assert d['barotropic_kinetic_energy'][0]==pytest.approx(.5*p.rho0*1000*.1**2*g.Lx*g.Ly)
    np.testing.assert_array_equal(d['relative_vorticity'],0.)


def test_relative_vorticity_is_velocity_curl_without_thickness_or_f_term():
    g=make_grid(12,8,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=(500.,500.),densities=(1025.,1027.))
    h=np.full((1,2,8,12),500.);u=np.zeros((1,2,8,13));v=np.zeros((1,2,9,12))
    u[0,0]=4e-6*g.y_c[:,None];u[0,1]=-u[0,0]
    z=flow_fields(g,p,dict(h=h,u=u,v=v))['relative_vorticity']
    np.testing.assert_allclose(z[0,0,1:-1],-4e-6,atol=1e-20)
    np.testing.assert_allclose(z[0,1,1:-1],4e-6,atol=1e-20)


def test_mean_ape_flux_budget_matches_model_tendency_and_energy_derivative():
    from shallowwater import channel
    g=make_grid(12,10,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=(500.,500.),densities=(1025.,1027.))
    x,y=np.meshgrid(g.x_c,g.y_c)
    xi=4*np.cos(np.pi*y/g.Ly)+2*np.sin(np.pi*y/g.Ly)*np.cos(2*np.pi*x/g.Lx)
    h=np.stack((500.-xi,500.+xi));u=np.zeros((2,10,13));v=np.zeros((2,11,12))
    v[0]=1e-3*np.sin(np.pi*g.y_v/g.Ly)[:,None]*np.cos(2*np.pi*g.x_c/g.Lx)[None,:]
    v[0,[0,-1]]=0.
    v[1]=-channel.avg_center_to_v(h[0])/channel.avg_center_to_v(h[1])*v[0]
    state=dict(h=h,u=u,v=v)
    rhs,_=multilayer_tendencies(state,0.,g,p)
    budget=mean_ape_conversion(g,p,{k:value[None] for k,value in state.items()})
    e=[]
    for sign in (-1,1):
        s=dict(state,h=h+sign*rhs['h'])
        e.append(multilayer_diagnostics(s,g,p)['mean_potential_energy'])
    assert budget['mean_ape_power'][0]==pytest.approx((e[1]-e[0])/2,rel=1e-6)
    assert budget['mean_ape_power'][0]==pytest.approx(budget['mean_transport_power'][0]+budget['eddy_transport_power'][0])


def test_surface_interpolation_preserves_simulation_samples():
    source=np.random.default_rng(16).normal(size=(5,8));smooth=_smooth(source)
    assert smooth.shape==(9,15)
    np.testing.assert_allclose(smooth[::2,::2],source,atol=1e-15)
