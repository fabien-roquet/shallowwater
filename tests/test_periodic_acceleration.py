"""Compiled periodic kernels reproduce the original NumPy stencils at every face."""
import numpy as np
import pytest
from shallowwater import channel


@pytest.mark.parametrize('shape',[(1,1),(4,7),(9,13)])
def test_compiled_periodic_curl_and_diffusion_match_numpy_including_seams_and_walls(shape):
    pytest.importorskip('numba')
    from shallowwater.operators_numba import periodic_laplacian_nb,curl_periodic_on_center_nb
    ny,nx=shape;rng=np.random.default_rng(13)
    u=rng.normal(size=(ny,nx+1));u[:,-1]=u[:,0]
    v=rng.normal(size=(ny+1,nx));dx=2.;dy=3.
    lu=channel._laplacian(u[:,:-1],dx,dy)
    np.testing.assert_allclose(periodic_laplacian_nb(u,dx,dy,True),np.c_[lu,lu[:,0]],atol=2e-15)
    np.testing.assert_allclose(periodic_laplacian_nb(v,dx,dy,False),channel._laplacian(v,dx,dy),atol=2e-15)
    dvdx=(v-np.roll(v,1,axis=1))/dx
    dudy=np.zeros((ny+1,nx));dudy[1:-1]=(u[1:,:-1]-u[:-1,:-1])/dy
    corners=dvdx-dudy
    expected=.25*(corners[:-1]+corners[1:]+np.roll(corners[:-1],-1,axis=1)+np.roll(corners[1:],-1,axis=1))
    np.testing.assert_allclose(curl_periodic_on_center_nb(u,v,dx,dy),expected,atol=2e-15)
