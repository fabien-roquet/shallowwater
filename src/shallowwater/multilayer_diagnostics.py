"""Physical diagnostics and measured numerical budgets for layered shallow water.

Energies use face-volume quadrature, including half weights at duplicate/wall
faces. These diagnostics do not imply exact energy or PV conservation by the
current spatial discretization; ``numerical_energy_residual`` measures the gap.
"""
import numpy as np

from .multilayer import pressure_coupling, validate_multilayer_state, reference_layer_thicknesses
from .multilayer_dynamics import _operators, _face_depths, _field, multilayer_tendencies


def _weights(grid):
    wu = np.ones((grid.Ny, grid.Nx+1)); wu[:, [0,-1]] = .5
    wv = np.ones((grid.Ny+1, grid.Nx)); wv[[0,-1], :] = .5
    return wu, wv


def multilayer_pv(state, grid, params):
    """Centre estimate of (f+zeta)/h [1/(m s)], with the model's wall stencil."""
    validate_multilayer_state(state, grid, params)
    op = _operators(grid)
    f = params.f0 + params.beta*(grid.y_c[:,None]-params.y0)
    return np.stack([(f+op.curl_on_center(u,v,grid.dx,grid.dy))/h
                     for h,u,v in zip(state['h'],state['u'],state['v'])])


def multilayer_diagnostics(state, grid, params):
    """Volume [m³], momentum [kg m/s], energies [J], PV and enstrophy integrals.

    Potential energy is relative to flat reference interfaces, using the
    symmetric pressure matrix. Zonal mean/eddy kinetic energy uses thickness-
    weighted (Favre) mean velocities. PE separates the zonal mean from eddies.
    In linear mode kinetic energy uses reference thickness for consistency with
    the linear equations; PV remains a diagnostic of the supplied actual state.
    """
    validate_multilayer_state(state, grid, params)
    h,u,v = (np.asarray(state[k]) for k in ('h','u','v'))
    hu,hv = _face_depths(h,grid,params)
    wu,wv = _weights(grid)
    factor = params.rho0*grid.dx*grid.dy
    ke_layer = .5*factor*((wu*hu*u*u).sum(axis=(1,2))+(wv*hv*v*v).sum(axis=(1,2)))
    mean_u = (wu*hu*u).sum(axis=2,keepdims=True)/(wu*hu).sum(axis=2,keepdims=True)
    mean_v = (wv*hv*v).sum(axis=2,keepdims=True)/np.maximum((wv*hv).sum(axis=2,keepdims=True),np.finfo(float).tiny)
    eke = .5*factor*((wu*hu*(u-mean_u)**2).sum()+(wv*hv*(v-mean_v)**2).sum())
    dh = h-reference_layer_thicknesses(params)
    matrix = pressure_coupling(params)
    pe = .5*factor*np.einsum('iyx,ij,jyx->',dh,matrix,dh)
    mean_h = dh.mean(axis=2)
    mean_pe = .5*factor*grid.Nx*np.einsum('iy,ij,jy->',mean_h,matrix,mean_h)
    q = multilayer_pv(state,grid,params)
    return dict(layer_volume=h.sum(axis=(1,2))*grid.dx*grid.dy,
                layer_momentum=factor*np.stack(((wu*hu*u).sum(axis=(1,2)),
                                                (wv*hv*v).sum(axis=(1,2))),axis=-1),
                layer_kinetic_energy=ke_layer, kinetic_energy=float(ke_layer.sum()),
                potential_energy=float(pe), total_energy=float(ke_layer.sum()+pe),
                mean_kinetic_energy=float(ke_layer.sum()-eke), eddy_kinetic_energy=float(eke),
                mean_potential_energy=float(mean_pe), eddy_potential_energy=float(pe-mean_pe),
                layer_pv_integral=(h*q).sum(axis=(1,2))*grid.dx*grid.dy,
                layer_potential_enstrophy=.5*(h*q*q).sum(axis=(1,2))*grid.dx*grid.dy)


def multilayer_energy_budget(state, t, grid, params, forcing_fn=None, hooks=None):
    """Instantaneous energy rate and physical power terms [W], plus their residual.

    The rate is the exact chain rule of the diagnostic energy along the model
    tendencies, not a finite difference of snapshots. The residual includes the
    spatial scheme's advection/Coriolis/pressure work errors. Viscosity work is
    reported with its actual sign; velocity Laplacian viscosity with varying
    thickness is not guaranteed to dissipate this discrete energy functional.
    """
    validate_multilayer_state(state,grid,params)
    forcing = {} if forcing_fn is None else forcing_fn(t,grid,params)
    extras = [hook(state,t,grid,params) for hook in hooks or ()]
    rhs,_ = multilayer_tendencies(state,t,grid,params,lambda *args:forcing,
                                   [lambda *args,e=e:e for e in extras])
    op = _operators(grid)
    h,u,v = (np.asarray(state[k]) for k in ('h','u','v'))
    hu,hv = _face_depths(h,grid,params)
    wu,wv = _weights(grid)
    area = grid.dx*grid.dy
    factor = params.rho0*area
    dh = h-reference_layer_thicknesses(params)
    potential = np.einsum('ij,jyx->iyx',pressure_coupling(params),dh)
    def mass_power(source):
        value = (potential*source).sum()
        if not params.linear:
            su=np.stack([op.avg_center_to_u(s) for s in source])
            sv=np.stack([op.avg_center_to_v(s) for s in source])
            value += .5*((wu*u*u*su).sum()+(wv*v*v*sv).sum())
        return factor*value
    rate = factor*((wu*hu*u*rhs['u']).sum()+(wv*hv*v*rhs['v']).sum()) + mass_power(rhs['h'])
    wind = area*((wu*u[0]*_field(forcing.get('taux_u',0.),u.shape[1:],'taux_u')).sum()
                 +(wv*v[0]*_field(forcing.get('tauy_v',0.),v.shape[1:],'tauy_v')).sum())
    drag_rate = params.r_bottom if params.lower_boundary=='solid' else params.r_reservoir
    drag = -factor*drag_rate*((wu*hu[-1]*u[-1]**2).sum()+(wv*hv[-1]*v[-1]**2).sum())
    interface = -factor*sum(c*((wu*(u[k+1]-u[k])**2).sum()+(wv*(v[k+1]-v[k])**2).sum())
                           for k,c in enumerate(params.interfacial_drag))
    viscosity = factor*params.Ah*sum((wu*hu[k]*u[k]*op.laplacian_u(u[k],grid.dx,grid.dy)).sum()
                                    +(wv*hv[k]*v[k]*op.laplacian_v(v[k],grid.dx,grid.dy)).sum()
                                    for k in range(params.n_layers)) if params.Ah else 0.
    source = mass_power(_field(forcing.get('Q',0.),h.shape,'Q'))
    hook_work = 0.
    for extra in extras:
        hook_work += mass_power(_field(extra.get('dh',0.),h.shape,'hook dh'))
        hook_work += factor*((wu*hu*u*_field(extra.get('du',0.),u.shape,'hook du')).sum()
                             +(wv*hv*v*_field(extra.get('dv',0.),v.shape,'hook dv')).sum())
    terms = dict(wind_work=float(wind), bottom_or_reservoir_drag_work=float(drag),
                 interfacial_drag_work=float(interface), viscosity_work=float(viscosity),
                 mass_source_work=float(source), hook_work=float(hook_work))
    return dict(energy_tendency=float(rate), numerical_energy_residual=float(rate-sum(terms.values())), **terms)
