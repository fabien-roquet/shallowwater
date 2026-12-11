"""Independent physical budgets, resolved modes and convergence checks."""
from dataclasses import replace

import numpy as np
import pytest

from shallowwater import (
    MultilayerParams, make_grid, run_multilayer_model, compute_multilayer_dt,
    multilayer_diagnostics, multilayer_energy_budget, multilayer_pv,
)
from shallowwater.multilayer_dynamics import multilayer_tendencies
from shallowwater.multilayer_dynamics import _clean_stage_constraints, solve_lid_pressure
from shallowwater.multilayer_benchmarks import (
    phillips_reference, phillips_initial_state, interface_mode_amplitude,
    fit_exponential_growth,
)


def at_rest(grid, p):
    return dict(h=np.broadcast_to(np.array(p.H)[:,None,None],(p.n_layers,grid.Ny,grid.Nx)).copy(),
                u=np.zeros((p.n_layers,grid.Ny,grid.Nx+1)),v=np.zeros((p.n_layers,grid.Ny+1,grid.Nx)))


def test_uniform_flow_quadrature_does_not_double_count_periodic_faces():
    g=make_grid(12,8,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=[200.,400.],densities=[1025.,1027.],f0=0.)
    s=at_rest(g,p); s['u'][0]=.3; s['u'][1]=-.1
    d=multilayer_diagnostics(s,g,p); area=g.Lx*g.Ly
    expected=.5*p.rho0*area*(200*.3**2+400*.1**2)
    assert d['kinetic_energy']==pytest.approx(expected)
    np.testing.assert_allclose(d['layer_momentum'][:,0],p.rho0*area*np.array([200*.3,-400*.1]))
    np.testing.assert_allclose(d['layer_volume'],area*np.array(p.H))
    assert d['eddy_kinetic_energy'] < 1e-18
    np.testing.assert_array_equal(multilayer_pv(s,g,p),0.)


@pytest.mark.parametrize('rigid',[False,True])
def test_two_layer_potential_energy_is_interface_displacement_energy(rigid):
    g=make_grid(12,8,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=[500.,1500.],densities=[1025.,1027.],rigid_lid=rigid)
    s=at_rest(g,p)
    xi=5*np.cos(2*np.pi*g.x_c/g.Lx)[None,:]*np.sin(np.pi*g.y_c/g.Ly)[:,None]
    s['h'][0]-=xi;s['h'][1]+=xi
    d=multilayer_diagnostics(s,g,p)
    expected=.5*p.rho0*p.reduced_gravities[0]*np.sum(xi**2)*g.dx*g.dy
    assert d['potential_energy']==pytest.approx(expected,rel=1e-12)
    assert d['mean_potential_energy'] < 1e-15*expected
    assert d['eddy_potential_energy']==pytest.approx(expected)


def test_energy_tendency_is_the_chain_rule_and_uniform_drag_budget_closes():
    g=make_grid(12,8,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=[200.,400.],densities=[1025.,1027.],f0=0.,r_bottom=1e-4,interfacial_drag=[.02])
    s=at_rest(g,p);s['u'][0]=.3;s['u'][1]=-.1
    wind=lambda t,g,p:{'taux_u':.03}
    rhs,_=multilayer_tendencies(s,0,g,p,wind)
    b=multilayer_energy_budget(s,0,g,p,wind)
    epsilon=.01
    energies=[multilayer_diagnostics({k:s[k]+sign*epsilon*rhs[k] for k in s},g,p)['total_energy'] for sign in [-1,1]]
    assert (energies[1]-energies[0])/(2*epsilon)==pytest.approx(b['energy_tendency'],rel=2e-9)
    assert b['wind_work']==pytest.approx(g.Lx*g.Ly*.03*.3)
    assert b['interfacial_drag_work']==pytest.approx(-p.rho0*g.Lx*g.Ly*.02*.4**2)
    assert b['bottom_or_reservoir_drag_work']==pytest.approx(-p.rho0*g.Lx*g.Ly*400*1e-4*.1**2)
    assert abs(b['numerical_energy_residual']) < 1e-8*abs(b['energy_tendency'])
    out=run_multilayer_model(2000.,10.,g,p,ic_fn=lambda *args:s,save_every=20)
    energy=[multilayer_diagnostics({k:out[k][i] for k in s},g,p)['total_energy'] for i in range(len(out['time']))]
    assert np.all(np.diff(energy)<0)
    # Independent constant-coefficient momentum ODE, including interfacial exchange.
    matrix=np.array([[-.02/200,.02/200],[.02/400,-.02/400-1e-4]])
    eig,vec=np.linalg.eig(matrix)
    expected=vec@(np.exp(eig*2000)*np.linalg.solve(vec,[.3,-.1]))
    np.testing.assert_allclose(out['u'][-1,:,0,0],expected,atol=2e-12)


def _advected_vortex(n):
    g=make_grid(n,n,400e3,400e3,periodic_x=True)
    p=MultilayerParams(H=[500.],densities=[1025.],f0=0.)
    U=.2; amplitude=1000.; k=2*np.pi/g.Lx;l=np.pi/g.Ly
    def initial(g,p,time=0):
        x,y=np.meshgrid(g.x_u,g.y_v)
        psi=amplitude*np.cos(k*(x-U*time))*np.sin(l*y)
        return dict(h=np.full((1,g.Ny,g.Nx),500.),u=(U-np.diff(psi,axis=0)/g.dy)[None],
                    v=(np.diff(psi,axis=1)/g.dx)[None])
    start=initial(g,p);duration=g.Lx/(4*U)
    dt=.2*compute_multilayer_dt(g,p,start)
    out=run_multilayer_model(duration,dt,g,p,ic_fn=initial,save_every=100000)
    end={key:out[key][-1] for key in ('h','u','v')}
    exact=multilayer_pv(initial(g,p,duration),g,p)
    error=np.linalg.norm(multilayer_pv(end,g,p)-exact)/np.linalg.norm(exact)
    a,b=multilayer_diagnostics(start,g,p),multilayer_diagnostics(end,g,p)
    return error,abs(b['total_energy']/a['total_energy']-1),abs(b['layer_potential_enstrophy'][0]/a['layer_potential_enstrophy'][0]-1),a,b


def test_material_pv_transport_and_energy_enstrophy_errors_converge_with_resolution():
    # A single 2D Euler streamfunction mode translates exactly in a uniform flow:
    # its self-advection vanishes because vorticity is proportional to psi.
    results=[_advected_vortex(n) for n in (12,24,48)]
    for column in range(3):
        errors=[r[column] for r in results]
        assert errors[0]>errors[1]>errors[2]
    pv=[r[0] for r in results]
    assert 3.8 < pv[0]/pv[1] < 4.2 and 3.8 < pv[1]/pv[2] < 4.2
    assert results[-1][1] < 1e-8 and results[-1][2] < 1e-6
    for _,_,_,a,b in results:
        np.testing.assert_allclose(a['layer_volume'],b['layer_volume'],rtol=1e-13)
        np.testing.assert_allclose(a['layer_momentum'][:,0],b['layer_momentum'][:,0],rtol=1e-12)


@pytest.mark.parametrize('mode',[0,1])
def test_three_equal_layers_propagate_at_closed_form_internal_speeds(mode):
    g=make_grid(32,2,600e3,400e3,periodic_x=True)
    p=MultilayerParams(H=[500.]*3,densities=[1025.,1027.,1029.],linear=True,f0=0.)
    dh=.01*np.array([1.,0.,-1.] if mode==1 else [1.,-2.,1.])
    c=np.sqrt(p.reduced_gravities[0]*500/(1. if mode==1 else 3.))
    k=2*np.pi/g.Lx;omega=c*2*np.sin(k*g.dx/2)/g.dx
    def initial(g,p):
        s=at_rest(g,p);s['h']+=dh[:,None,None]*np.cos(k*g.x_c)[None,None,:]
        s['u']+=(c*dh/500)[:,None,None]*np.cos(k*g.x_u)[None,None,:]
        return s
    duration=.7/omega;dt=min(duration/100,.8*compute_multilayer_dt(g,p,initial(g,p)))
    out=run_multilayer_model(duration,dt,g,p,ic_fn=initial,save_every=100000)
    expected=dh[:,None,None]*np.cos(k*g.x_c-.7)[None,None,:]
    np.testing.assert_allclose(out['h'][-1]-500,np.broadcast_to(expected,(3,2,32)),atol=5e-8)


def test_inertial_oscillation_in_channel_interior_has_frequency_f():
    # The walls are many wave travel distances away from the sampled interior.
    g=make_grid(4,64,1e6,10e6,periodic_x=True)
    p=MultilayerParams(H=[1000.],densities=[1025.],lower_boundary='reservoir',
                       reservoir_density=1027.,linear=True)
    def initial(g,p):
        s=at_rest(g,p);s['u'][:]=.1;return s
    duration=2*np.pi/p.f0
    out=run_multilayer_model(duration,duration/400,g,p,ic_fn=initial,save_every=100)
    for i,t in enumerate(out['time']):
        np.testing.assert_allclose(out['u'][i,0,30:34],.1*np.cos(p.f0*t),atol=1.2e-7)
        np.testing.assert_allclose(out['v'][i,0,30:34],-.1*np.sin(p.f0*t),atol=1.2e-7)


def test_internal_rossby_wave_matches_small_frequency_qg_limit():
    g=make_grid(24,16,1e6,400e3,periodic_x=True)
    p=MultilayerParams(H=[500.,1500.],densities=[1025.,1027.],linear=True,beta=2e-11,y0=g.Ly/2)
    gp=p.reduced_gravities[0];ld=np.sqrt(gp*375)/p.f0
    k=2*np.pi/g.Lx;l=np.pi/g.Ly
    omega=-p.beta*k/(k*k+l*l+ld**-2)
    def initial(g,p):
        s=at_rest(g,p)
        xi=.01*np.cos(k*g.x_c)[None,:]*np.sin(l*g.y_c)[:,None]
        s['h'][0]-=xi;s['h'][1]+=xi
        coefficients=np.array([-p.H[1],p.H[0]])/sum(p.H)*gp
        s['u']=np.stack([-a*.01*l*np.cos(k*g.x_u)[None,:]*np.cos(l*g.y_u)[:,None]/
                          (p.f0+p.beta*(g.y_u[:,None]-p.y0)) for a in coefficients])
        s['v']=np.stack([-a*.01*k*np.sin(k*g.x_v)[None,:]*np.sin(l*g.y_v)[:,None]/
                          (p.f0+p.beta*(g.y_v[:,None]-p.y0)) for a in coefficients])
        return s
    duration=.5/abs(omega);dt=.6*compute_multilayer_dt(g,p,initial(g,p))
    out=run_multilayer_model(duration,dt,g,p,ic_fn=initial,save_every=max(1,int(duration/dt/50)))
    weights=np.sin(l*g.y_c)[:,None]*np.exp(-1j*k*g.x_c)[None,:]
    amplitude=np.array([np.sum((h[1]-p.H[1])*weights) for h in out['h']])
    measured=-np.polyfit(out['time'],np.unwrap(np.angle(amplitude)),1)[0]
    assert measured<0
    assert measured==pytest.approx(omega,rel=.025)


def test_roundoff_constraint_cleanup_never_repairs_physical_mass_errors():
    g=make_grid(8,6,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=[200.,400.],densities=[1025.,1027.])
    state=at_rest(g,p);state['h'][0]+=.001
    with pytest.raises(ValueError,match='beyond roundoff'):
        _clean_stage_constraints(state,g,p)
    # A standalone pressure source with a real mean is still rejected, even
    # when its absolute magnitude happens to be very small.
    with pytest.raises(ValueError,match='global mean'):
        solve_lid_pressure(np.full((6,8),1e-25),g,600.)


def test_full_multilayer_evolution_agrees_between_numpy_and_numba(tmp_path):
    import os
    import subprocess
    import sys
    pytest.importorskip('numba')
    script='''
import sys,numpy as np
from shallowwater import *
g=make_grid(12,8,400e3,300e3,periodic_x=True)
results={}
for boundary in ['solid','reservoir']:
 p=MultilayerParams(H=[200.,400.,600.],densities=[1025.,1027.,1029.],lower_boundary=boundary,
                    Ah=10.,interfacial_drag=[.001,.002],**({'reservoir_density':1031.} if boundary=='reservoir' else {}))
 def initial(g,p):
  x,y=np.meshgrid(g.x_c,g.y_c);a=2*np.cos(2*np.pi*x/g.Lx)*np.cos(np.pi*y/g.Ly)
  h=np.broadcast_to(np.array(p.H)[:,None,None],(3,g.Ny,g.Nx)).copy();h[0]+=a;h[-1]-=a
  u=np.zeros((3,g.Ny,g.Nx+1));v=np.zeros((3,g.Ny+1,g.Nx));u[0]=.01
  return dict(h=h,u=u,v=v)
 out=run_multilayer_model(2000.,100.,g,p,lambda t,g,p:{'taux_u':.02*np.cos(t/1000)},initial)
 for key in ['h','u','v']:results[boundary+'_'+key]=out[key]
results['backend']=backend_info()['backend']
np.savez(sys.argv[1],**results)
'''
    files=[]
    for backend in ['0','1']:
        path=tmp_path/f'backend_{backend}.npz';files.append(path)
        subprocess.run([sys.executable,'-c',script,str(path)],check=True,
                        env={**os.environ,'SHALLOWWATER_USE_NUMBA':backend},capture_output=True,text=True)
    with np.load(files[0]) as a,np.load(files[1]) as b:
        assert str(a['backend'])=='numpy' and str(b['backend'])=='numba'
        for key in a.files:
            if key!='backend':np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-12)


def test_phillips_reference_matches_equal_depth_f_plane_closed_form():
    p=MultilayerParams(H=[500.,500.],densities=[1025.,1027.])
    F=p.f0**2/(p.reduced_gravities[0]*500);k=np.sqrt(F)*.8;l=np.sqrt(F)*.4
    U=.025;K2=k*k+l*l
    expected=k*U*np.sqrt((2*F-K2)/(2*F+K2))
    reference=phillips_reference(p,k,l,[U,-U])
    assert reference['growth_rate']==pytest.approx(expected,rel=1e-13)
    assert phillips_reference(p,2*np.sqrt(F),l,[U,-U])['growth_rate']==0.
    assert phillips_reference(p,k,l,[U,U])['growth_rate']==0.


def test_benchmark_initialization_and_growth_fit():
    g=make_grid(24,16,240e3,180e3,periodic_x=True)
    p=MultilayerParams(H=[500.,500.],densities=[1025.,1027.])
    s=phillips_initial_state(g,p,[.025,-.025],interface_amplitude=.01)
    assert interface_mode_amplitude(s['h'],g)==pytest.approx(.01,abs=1e-13)
    np.testing.assert_allclose(s['h'].sum(axis=0),1000.,atol=1e-13)
    time=np.linspace(0,1e6,100); amplitude=.01*np.exp((2e-6+3j*1e-6)*time)
    fit=fit_exponential_growth(time,amplitude,start=1e5,stop=9e5)
    assert fit['growth_rate']==pytest.approx(2e-6,rel=1e-12)
    assert fit['r_squared']==pytest.approx(1.)
