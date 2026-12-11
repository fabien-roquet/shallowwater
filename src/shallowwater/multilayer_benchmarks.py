"""Independent two-layer QG reference and balanced initial conditions.

The Phillips reference is an asymptotic small-Rossby-number comparison, not an
exact dispersion relation for the finite-Rossby-number shallow-water equations.
It uses the same periodic channel and meridional wall mode as the SW test.
"""
import numpy as np


def phillips_reference(params, k, l, velocities):
    """Two-layer QG normal mode exp(i k (x-c t)) sin(l y).

    Solve c M psi = (diag(U) M + diag(Q_y)) psi, where
    M=[[-K²-F1,F1],[F2,-K²-F2]], Q_y=(beta+F1*dU,beta-F2*dU).
    Densities/depths are the supplied reference values. Returned streamfunction
    amplitudes have arbitrary normalization; positive Im(c) means growth for k>0.
    """
    if params.n_layers != 2 or params.lower_boundary != 'solid' or not params.rigid_lid or params.bottom_height is not None:
        raise ValueError('The Phillips reference requires two flat-bottom solid-boundary rigid-lid layers.')
    if not np.isfinite(k) or k <= 0 or not np.isfinite(l) or l < 0:
        raise ValueError('Use finite k>0 and l>=0.')
    u = np.asarray(velocities,dtype=float)
    if u.shape != (2,) or not np.all(np.isfinite(u)):
        raise ValueError('Supply two finite background velocities.')
    if params.f0 == 0:
        raise ValueError('The QG reference requires nonzero f0.')
    F = params.f0**2/(params.reduced_gravities[0]*np.asarray(params.H))
    K2 = k*k+l*l
    matrix = np.array([[-K2-F[0],F[0]],[F[1],-K2-F[1]]])
    pv_gradient = params.beta + F*np.array([u[0]-u[1],u[1]-u[0]])
    c, psi = np.linalg.eig(np.linalg.solve(matrix,u[:,None]*matrix+np.diag(pv_gradient)))
    index = np.argmax(c.imag)
    mode = np.asarray(psi[:,index],dtype=complex)
    # Normalize by interface displacement, not the arbitrary eigensolver phase.
    difference = mode[1]-mode[0]
    if abs(difference) > 1.e-12:
        mode /= difference
    return dict(phase_speed=complex(c[index]), growth_rate=float(k*max(c[index].imag,0.)),
                streamfunction=mode, pv_gradients=pv_gradient, coupling=F)


def phillips_initial_state(grid, params, velocities, *, interface_amplitude=.01,
                           zonal_mode=1, meridional_mode=1):
    """Thermal-wind shear plus a small QG eigenmode, with no background spin-up.

    This initializes the full nonlinear SW solver, not a QG evolution model.
    Its normal initial rigid-lid projection supplies the admissible transport.
    """
    if not grid.periodic_x:
        raise ValueError('Use an x-periodic channel for the Phillips benchmark.')
    if zonal_mode < 1 or meridional_mode < 1 or int(zonal_mode)!=zonal_mode or int(meridional_mode)!=meridional_mode:
        raise ValueError('Use positive integer channel modes.')
    if not np.isfinite(interface_amplitude) or interface_amplitude <= 0:
        raise ValueError('interface_amplitude must be finite and positive.')
    k,l = 2*np.pi*zonal_mode/grid.Lx,np.pi*meridional_mode/grid.Ly
    reference = phillips_reference(params,k,l,velocities)
    if params.beta:
        raise ValueError('The initial thermal-wind benchmark currently requires beta=0.')
    gp = params.reduced_gravities[0]
    mode = reference['streamfunction']
    if abs(mode[1]-mode[0]) < 1.e-12:
        # With no shear/beta both QG modes are neutral; choose a baroclinic one.
        mode = np.array([-params.H[1],params.H[0]])/sum(params.H)
    psi = interface_amplitude*gp/params.f0*mode
    phase_c,phase_u = np.exp(1j*k*grid.x_c),np.exp(1j*k*grid.x_u)
    perturbation = params.f0/gp*np.real((psi[1]-psi[0])*phase_c)[None,:]*np.sin(l*grid.y_c)[:,None]
    background = params.f0*(velocities[0]-velocities[1])/gp*(grid.y_c-grid.Ly/2)[:,None]
    interface = background+perturbation
    h = np.stack((params.H[0]-interface,params.H[1]+interface))
    u = np.stack([velocities[j]-l*np.real(psi[j]*phase_u)[None,:]*np.cos(l*grid.y_u)[:,None] for j in range(2)])
    v = np.stack([np.real(1j*k*psi[j]*phase_c)[None,:]*np.sin(l*grid.y_v)[:,None] for j in range(2)])
    return dict(h=h,u=u,v=v)


def interface_mode_amplitude(h, grid, *, zonal_mode=1, meridional_mode=1):
    """Complex amplitude [m] of the two-layer interface's channel Fourier mode.

    Zonal averaging removes the background slope before projection. A pure
    A cos(kx) sin(ly) perturbation returns A (up to floating-point roundoff).
    """
    h = np.asarray(h)
    if h.shape != (2,grid.Ny,grid.Nx):
        raise ValueError('Expected two layers on the supplied grid.')
    interface = h[1]-h[1].mean(axis=-1,keepdims=True)
    meridional = np.sin(np.pi*meridional_mode*grid.y_c/grid.Ly)
    zonal = np.exp(-2j*np.pi*zonal_mode*grid.x_c/grid.Lx)
    return 2.*np.einsum('yx,y,x->',interface,meridional,zonal)/(grid.Nx*np.sum(meridional**2))


def fit_exponential_growth(time, amplitude, *, start, stop):
    """Least-squares slope of log(|amplitude|), with R² and fit window reported."""
    time, amplitude = np.asarray(time),np.asarray(amplitude)
    if time.ndim!=1 or time.shape!=amplitude.shape or not np.all(np.isfinite(time)) or not np.all(np.diff(time)>0):
        raise ValueError('Use finite increasing times and matching amplitudes.')
    use=(time>=start)&(time<=stop)
    if np.count_nonzero(use)<3 or not np.all(np.isfinite(amplitude[use])) or np.any(np.abs(amplitude[use])<=0):
        raise ValueError('The growth fit requires at least three finite nonzero samples.')
    x=time[use]-time[use][0]; y=np.log(np.abs(amplitude[use]))
    slope,intercept=np.polyfit(x,y,1)
    residual=np.sum((y-intercept-slope*x)**2); variance=np.sum((y-y.mean())**2)
    return dict(growth_rate=float(slope),r_squared=float(1.-residual/variance) if variance else 1.,
                start_time=float(time[use][0]),stop_time=float(time[use][-1]),samples=int(use.sum()))
