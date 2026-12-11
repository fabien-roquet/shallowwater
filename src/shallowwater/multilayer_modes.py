"""Resting, horizontally uniform vertical modes for every layer closure."""
import numpy as np
from .multilayer import pressure_coupling


def multilayer_normal_modes(params):
    """Return speeds and thickness/velocity vectors, slowest first.

    ``thickness[:, mode]`` has unit maximum magnitude. A right-moving,
    nonrotating C-grid plane wave has h'=amplitude*thickness*cos(k*x_c-w*t)
    and u=amplitude*velocity*cos(k*x_u-w*t). Rigid solid columns omit the
    external mode; inactive reservoirs retain N modes under either surface.
    These are flat-reference modes, not modes of topography or a sheared flow.
    """
    if getattr(params,'bottom_height',None) is not None:
        raise ValueError('Global vertical modes require horizontally uniform reference thicknesses.')
    root=np.sqrt(params.H)
    matrix=root[:,None]*pressure_coupling(params)*root[None,:]
    basis=np.eye(params.n_layers)
    if params.rigid_lid and params.lower_boundary=='solid':
        _,_,vh=np.linalg.svd(root[None],full_matrices=True);basis=vh[1:].T
    values,vectors=np.linalg.eigh(basis.T@matrix@basis)
    if np.any(values<=0):raise ValueError('Active gravity modes must have positive squared speeds.')
    speeds=np.sqrt(values)
    thickness=root[:,None]*(basis@vectors)
    if thickness.shape[1]:
        for j in range(len(speeds)):
            index=np.argmax(abs(thickness[:,j]));thickness[:,j]/=thickness[index,j]
    velocity=thickness*speeds[None,:]/np.asarray(params.H)[:,None]
    return dict(speeds=speeds,thickness=thickness,velocity=velocity)


def modal_initial_state(grid,params,mode=0,*,amplitude=.01,zonal_mode=1):
    """Small right-moving nonrotating wave; the caller sets linear/nonlinear."""
    if params.f0 or params.beta:
        raise ValueError('This plane-wave initializer requires f0=beta=0.')
    if not grid.periodic_x:raise ValueError('The plane-wave initializer requires periodic x.')
    if not isinstance(zonal_mode,(int,np.integer)) or not 1<=zonal_mode<grid.Nx/2:
        raise ValueError('zonal_mode must be a resolved positive integer.')
    if not np.isfinite(amplitude) or amplitude<=0:raise ValueError('amplitude must be finite and positive.')
    modes=multilayer_normal_modes(params)
    if not isinstance(mode,(int,np.integer)) or not 0<=mode<len(modes['speeds']):
        raise ValueError('mode must index an active gravity mode.')
    k=2*np.pi*zonal_mode/grid.Lx
    h=np.broadcast_to(np.asarray(params.H)[:,None,None],(params.n_layers,grid.Ny,grid.Nx)).copy()
    h+=amplitude*modes['thickness'][:,mode,None,None]*np.cos(k*grid.x_c)[None,None,:]
    u=np.broadcast_to(amplitude*modes['velocity'][:,mode,None,None]*np.cos(k*grid.x_u)[None,None,:],
                      (params.n_layers,grid.Ny,grid.Nx+1)).copy()
    v=np.zeros((params.n_layers,grid.Ny+1,grid.Nx))
    return dict(h=h,u=u,v=v)
