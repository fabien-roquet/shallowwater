"""Well-prepared free-surface counterpart of the rigid-lid instability."""
from dataclasses import replace
from pathlib import Path
import runpy
import numpy as np
from shallowwater import MultilayerParams,make_grid
from shallowwater.multilayer import hydrostatic_potential,layer_elevations

EXP=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/compare_multilayer_surfaces.py'))


def test_matched_initializations_retain_internal_interface_and_velocity_and_balance_surface_slope():
    g=make_grid(24,18,230e3,170e3,periodic_x=True)
    p=MultilayerParams(H=(500.,500.),densities=(1025.,1027.))
    lid=EXP['comparison_initial'](g,p)
    free_params=replace(p,rigid_lid=False);free=EXP['comparison_initial'](g,free_params)
    np.testing.assert_array_equal(lid['h'][1],free['h'][1])
    for key in ('u','v'):np.testing.assert_array_equal(lid[key],free[key])
    phi=hydrostatic_potential(free['h'],free_params)
    for k,U in enumerate(EXP['U']):
        np.testing.assert_allclose(np.diff(phi[k].mean(axis=-1))/g.dy,-p.f0*U,rtol=2e-11,atol=1e-16)
    eta=layer_elevations(free['h'],free_params)[0]
    assert 0<abs(eta).max()<.05
    assert abs(eta.mean())<1e-12
    np.testing.assert_array_equal(layer_elevations(lid['h'],p)[0],0.)
