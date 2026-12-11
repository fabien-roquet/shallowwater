"""Discrete rigid-lid pressure: direct FFT or FFT-preconditioned conjugate gradients."""
from functools import lru_cache
import numpy as np
from . import operators,channel
from .dynamics import enforce_bcs


def pressure_gradient(field,grid):
    op=channel if grid.periodic_x else operators
    gx,gy=op.grad_x_on_u(field,grid.dx),op.grad_y_on_v(field,grid.dy)
    enforce_bcs(gx,gy,grid.periodic_x)
    return gx,gy


def depth_laplacian(field,grid,depth):
    """div(D_face grad(field)), with the same face averages as layer transports."""
    op=channel if grid.periodic_x else operators
    gx,gy=pressure_gradient(field,grid)
    if np.ndim(depth):
        gx*=op.avg_center_to_u(depth);gy*=op.avg_center_to_v(depth)
    else:
        gx*=depth;gy*=depth
    return op.divergence(gx,gy,grid.dx,grid.dy)


@lru_cache(maxsize=16)
def _inverse_laplacian(nx,ny,dx,dy,periodic_x):
    extended_x=nx if periodic_x else 2*nx;extended_y=2*ny
    kx=np.arange(extended_x//2+1);ky=np.arange(extended_y)
    eigenvalues=-4.*(np.sin(np.pi*ky[:,None]/extended_y)**2/dy**2+
                      np.sin(np.pi*kx[None,:]/extended_x)**2/dx**2)
    eigenvalues[0,0]=1.
    inverse=1./eigenvalues;inverse[0,0]=0.;inverse.setflags(write=False)
    return inverse


def _constant_solve(rhs,grid,depth):
    extended=np.concatenate((rhs,rhs[::-1]),axis=0)
    if not grid.periodic_x:extended=np.concatenate((extended,extended[:,::-1]),axis=1)
    inverse=_inverse_laplacian(grid.Nx,grid.Ny,grid.dx,grid.dy,grid.periodic_x)
    spectrum=np.fft.rfft2(extended)*inverse/depth
    pressure=np.fft.irfft2(spectrum,s=extended.shape)[:grid.Ny,:grid.Nx].copy()
    pressure-=pressure.mean()
    return pressure


def solve_lid_pressure(rhs,grid,depth,*,roundoff_tolerance=0.,rtol=1.e-11,maxiter=300,return_info=False):
    """Solve div(D grad(p))=rhs, zero gauge, impermeable/periodic boundaries.

    ``depth`` is a positive scalar or centre-grid array. Variable-depth solves
    use conjugate gradients on the mean-zero subspace, preconditioned by the
    exact constant-depth FFT inverse. No SciPy dependency or dense matrix.
    Failure, nonfinite coefficients and incompatible mean sources raise errors.
    The final residual is checked with the actual variable-coefficient operator.
    """
    rhs=np.asarray(rhs,dtype=float);depth=np.asarray(depth,dtype=float)
    if rhs.shape!=(grid.Ny,grid.Nx) or not np.all(np.isfinite(rhs)):
        raise ValueError('Pressure rhs must be finite on the centre grid.')
    if depth.shape not in ((),rhs.shape) or not np.all(np.isfinite(depth)) or np.any(depth<=0):
        raise ValueError('Pressure depth must be finite, positive and scalar or centre-grid shaped.')
    if not np.isfinite(roundoff_tolerance) or roundoff_tolerance<0:
        raise ValueError('Pressure roundoff tolerance must be finite and nonnegative.')
    if not np.isfinite(rtol) or not 0<rtol<1 or not isinstance(maxiter,(int,np.integer)) or maxiter<1:
        raise ValueError('Use 0 < pressure rtol < 1 and positive integer maxiter.')
    scale=float(np.max(abs(rhs)))
    if abs(float(rhs.mean()))>max(roundoff_tolerance,1.e-12*max(scale,np.finfo(float).tiny)):
        raise ValueError('Rigid-lid pressure rhs has an incompatible nonzero global mean.')
    iterations=0
    if not scale:
        pressure=np.zeros_like(rhs)
    elif depth.ndim==0 or np.ptp(depth)==0:
        pressure=_constant_solve(rhs,grid,float(depth.flat[0]));iterations=1
    else:
        # Normalize the rhs so very small roundoff projections do not underflow
        # in CG inner products. Removing the accepted mean is the FFT DC gauge.
        residual=-(rhs-rhs.mean())/scale
        pressure=np.zeros_like(rhs)
        z=_constant_solve(-residual,grid,float(depth.mean()))
        direction=z.copy();rz=float(np.sum(residual*z))
        converged=float(np.max(abs(residual)))<=rtol
        for iteration in range(maxiter):
            if converged:break
            applied=-depth_laplacian(direction,grid,depth)
            denominator=float(np.sum(direction*applied))
            if denominator<=0 or not np.isfinite(denominator):
                raise ValueError('Rigid-lid pressure CG lost positive definiteness.')
            alpha=rz/denominator
            pressure+=alpha*direction;residual-=alpha*applied
            residual-=residual.mean();iterations=iteration+1
            converged=float(np.max(abs(residual)))<=rtol
            if converged:break
            z=_constant_solve(-residual,grid,float(depth.mean()))
            next_rz=float(np.sum(residual*z))
            direction=z+(next_rz/rz)*direction;rz=next_rz
        if not converged:
            raise ValueError(f'Rigid-lid pressure CG did not converge in {maxiter} iterations.')
        pressure*=scale;pressure-=pressure.mean()
    residual=depth_laplacian(pressure,grid,depth)-rhs
    residual_max=float(np.max(abs(residual)))
    if not np.all(np.isfinite(pressure)) or residual_max>max(roundoff_tolerance,1.e-300,max(1.e-9,10*rtol)*scale):
        raise ValueError('Rigid-lid pressure solve failed its discrete residual tolerance.')
    info=dict(iterations=iterations,residual_max=residual_max,residual_rms=float(np.sqrt(np.mean(residual**2))))
    return (pressure,info) if return_info else pressure
