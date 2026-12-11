"""Layer-count and surface-treatment coverage independent of the movie scripts."""
import numpy as np
import pytest
from shallowwater import (MultilayerParams,make_grid,multilayer_normal_modes,modal_initial_state,
                          reference_layer_thicknesses,run_multilayer_model,multilayer_diagnostics)
from shallowwater.multilayer import linear_wave_speeds


@pytest.mark.parametrize('n',[1,2,3,5])
@pytest.mark.parametrize('boundary',['solid','reservoir'])
@pytest.mark.parametrize('rigid',[False,True])
def test_modal_vectors_reproduce_speeds_and_every_supported_mode_has_the_correct_flux(n,boundary,rigid):
    p=MultilayerParams(H=tuple(200.+100*k for k in range(n)),densities=tuple(1025.+2*k for k in range(n)),
                      lower_boundary=boundary,reservoir_density=1025.+2*n if boundary=='reservoir' else None,
                      rigid_lid=rigid,f0=0.,linear=True)
    modes=multilayer_normal_modes(p);count=n-int(boundary=='solid' and rigid)
    assert len(modes['speeds'])==count
    np.testing.assert_allclose(modes['speeds'],linear_wave_speeds(p),rtol=1e-12)
    np.testing.assert_allclose(np.asarray(p.H)[:,None]*modes['velocity'],modes['thickness']*modes['speeds'])
    if boundary=='solid' and rigid:np.testing.assert_allclose(modes['thickness'].sum(axis=0),0.,atol=1e-13)
    g=make_grid(16,3,400e3,200e3,periodic_x=True)
    for mode in range(count):
        s=modal_initial_state(g,p,mode)
        assert s['h'].min()>0
        assert multilayer_diagnostics(s,g,p)['total_energy']>0


@pytest.mark.parametrize('n',[2,3,5])
@pytest.mark.parametrize('boundary',['solid','reservoir'])
@pytest.mark.parametrize('rigid',[False,True])
def test_nonlinear_wind_and_interfacial_drag_work_for_the_configuration_matrix(n,boundary,rigid):
    g=make_grid(8,6,400e3,300e3,periodic_x=True)
    p=MultilayerParams(H=(300.,)*n,densities=tuple(1025.+2*k for k in range(n)),
        lower_boundary=boundary,reservoir_density=1025.+2*n if boundary=='reservoir' else None,
        rigid_lid=rigid,interfacial_drag=(.001,)*(n-1),Ah=2.)
    def initial(g,p):
        h=reference_layer_thicknesses(p,g);a=.1*np.cos(2*np.pi*g.x_c/g.Lx)[None,:]
        h[0]-=a;h[-1]+=a
        return dict(h=h,u=np.zeros((n,g.Ny,g.Nx+1)),v=np.zeros((n,g.Ny+1,g.Nx)))
    out=run_multilayer_model(100.,10.,g,p,lambda t,g,p:{'taux_u':.02},initial,save_every=5)
    np.testing.assert_allclose(out['h'][-1].sum(axis=(1,2)),initial(g,p)['h'].sum(axis=(1,2)),rtol=1e-13)
    assert abs(out['u'][-1,0]).max()>0 and out['h'].min()>0
