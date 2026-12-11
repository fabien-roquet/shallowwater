"""Balance, seeding and physical surface-stress checks for experiment 17."""
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from shallowwater.multilayer_dynamics import multilayer_tendencies
from shallowwater import multilayer_energy_budget

EXP=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/17_baroclinic_forcing.py'))
DAY=86400.


@pytest.mark.parametrize('name',['beta_zero','beta_weak','beta_strong'])
def test_beta_background_is_balanced_without_changing_the_imposed_velocities(name):
    args=EXP['parser']().parse_args(['--smoke'])
    grid,p,state,_,_,cfg=EXP['case_setup'](args,name)
    assert p.Ah==args.viscosity
    y=grid.y_c-p.y0;gp=p.reduced_gravities[0]
    xi=.05/gp*(p.f0*y+.5*p.beta*(y*y-np.mean(y*y)))
    state['h'][0]=500.-xi[:,None];state['h'][1]=500.+xi[:,None]
    state['u'][0]=.025;state['u'][1]=-.025;state['v'][:]=0.
    rhs,_=multilayer_tendencies(state,0.,grid,p)
    for array in rhs.values():np.testing.assert_allclose(array,0.,atol=2e-14)
    assert np.min(p.f0+p.beta*(grid.y_v-p.y0))>0


def test_beta_removes_the_opposite_sign_pv_gradients_in_the_strong_case():
    args=EXP['parser']().parse_args(['--smoke']);seeds=[]
    for name in ['beta_zero','beta_weak','beta_strong']:
        g,p,s,_,_,_=EXP['case_setup'](args,name)
        gradient=EXP['background_pv_gradients'](g,p)
        assert np.all(gradient[0]>0)
        assert np.all(gradient[1]>0) if name=='beta_strong' else np.all(gradient[1]<0)
        seeds.append(s['h']-s['h'].mean(axis=-1,keepdims=True))
        np.testing.assert_allclose(s['h'].mean(axis=(1,2)),[500.,500.],atol=1e-12)
    for seed in seeds[1:]:np.testing.assert_allclose(seed,seeds[0],rtol=0.,atol=3e-13)


@pytest.mark.parametrize('name',['wind_nonlinear','wind_linear'])
def test_wind_case_has_no_initial_flow_or_interface_perturbation(name):
    args=EXP['parser']().parse_args(['--smoke'])
    g,p,s,_,_,_=EXP['case_setup'](args,name)
    np.testing.assert_array_equal(s['h'],500.)
    np.testing.assert_array_equal(s['u'],0.)
    np.testing.assert_array_equal(s['v'],0.)
    assert p.linear==(name=='wind_linear')
    assert p.Ah==args.wind_viscosity


def test_seed_wind_is_zero_mean_transient_and_uses_absolute_time():
    args=EXP['parser']().parse_args(['--smoke'])
    g,p,s,_,_,cfg=EXP['case_setup'](args,'wind_nonlinear')
    wind=EXP['wind_forcing'](g,cfg['wind'])
    np.testing.assert_array_equal(wind(0.,g,p)['taux_u'],0.)
    early=wind(5*DAY,g,p)['taux_u']
    expected=args.stress*np.sin(np.pi/8)**2*np.sin(np.pi*g.y_u/g.Ly)
    np.testing.assert_allclose(early[:,:-1].mean(axis=-1),expected,atol=1e-17)
    assert np.ptp(early)>0
    for time in [10*DAY,25*DAY,300*DAY]:
        stress=wind(time,g,p)['taux_u']
        np.testing.assert_allclose(stress,np.broadcast_to(stress.mean(axis=-1,keepdims=True),stress.shape))
    np.testing.assert_allclose(wind(25*DAY,g,p)['taux_u'],np.broadcast_to(args.stress*np.sin(np.pi*g.y_u/g.Ly)[:,None],early.shape))
    # The seed must excite the unstable fundamental meridional PV symmetry.
    from shallowwater import channel
    curl=channel.curl_on_center(early-early[:,:-1].mean(axis=-1,keepdims=True),np.zeros((g.Ny+1,g.Nx)),g.dx,g.dy)
    target=np.sin(np.pi*g.y_c/g.Ly)[:,None]*np.cos(4*np.pi*g.x_c/g.Lx)[None,:]
    correlation=abs(np.sum(curl*target))/(np.linalg.norm(curl)*np.linalg.norm(target))
    assert correlation>.999


def test_wind_accelerates_only_upper_layer_and_supplies_the_measured_work():
    args=EXP['parser']().parse_args(['--smoke'])
    g,p,s,_,_,cfg=EXP['case_setup'](args,'wind_nonlinear')
    wind=EXP['wind_forcing'](g,cfg['wind'])
    rhs,_=multilayer_tendencies(s,40*DAY,g,p,wind)
    stress=wind(40*DAY,g,p)['taux_u']
    np.testing.assert_allclose(rhs['u'][0],stress/(p.rho0*500.))
    np.testing.assert_array_equal(rhs['u'][1],0.)
    np.testing.assert_array_equal(rhs['h'],0.)
    s['u'][0]=.1
    power=multilayer_energy_budget(s,40*DAY,g,p,wind)
    assert power['wind_work']==pytest.approx(stress[:,:-1].mean()*.1*g.Lx*g.Ly)


def test_wind_restart_cache_preserves_absolute_clock_and_case_configuration(tmp_path,monkeypatch):
    args=EXP['parser']().parse_args(['--smoke','--output-dir',str(tmp_path)])
    result=EXP['integrate_case'](args,'wind_nonlinear')
    def forbidden(*args,**kwargs):raise AssertionError('Replot must use matching numerical data.')
    monkeypatch.setitem(EXP['integrate_case'].__globals__,'run_multilayer_model',forbidden)
    args.replot=True
    saved=EXP['integrate_case'](args,'wind_nonlinear')
    for k in ('time','h','u','v'):np.testing.assert_array_equal(result[2][k],saved[2][k])
    args.stress*=2
    with pytest.raises(ValueError,match='compatible numerical cache'):
        EXP['integrate_case'](args,'wind_nonlinear')


def test_short_smoke_validation_reports_missing_growth_without_indexing_past_history(tmp_path):
    args=EXP['parser']().parse_args(['--smoke','--output-dir',str(tmp_path),'--render-dir',str(tmp_path)])
    result=EXP['integrate_case'](args,'wind_nonlinear')
    report=EXP['wind_validation'](args,result,result)
    assert not report['checks']['grows_after_seed_removed']
    assert report['peak_eddy_day']<=2.
    assert (tmp_path/'experiment_17_wind_validation.json').exists()
