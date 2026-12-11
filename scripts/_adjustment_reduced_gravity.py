"""Reduced-gravity adjustment from rest, stopped using measured core balance."""
from dataclasses import asdict, replace
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from shallowwater import compute_dt_cfl, operators, run_model, zero_forcing
from _experiment_tools import DAY, model_fingerprint


def balance_powers(eta, u, v, grid, params, mask):
    du = params.f0*operators.v_on_u(v)-params.g*operators.grad_x_on_u(eta, grid.dx)
    dv = -params.f0*operators.u_on_v(u)-params.g*operators.grad_y_on_v(eta, grid.dy)
    ax, ay = .5*(du[:, :-1]+du[:, 1:]), .5*(dv[:-1]+dv[1:])
    uc, vc = .5*(u[:, :-1]+u[:, 1:]), .5*(v[:-1]+v[1:])
    return float(np.mean((ax*ax+ay*ay)[mask])), float(params.f0**2*np.mean((uc*uc+vc*vc)[mask]))


def balance_window(times, residual, coriolis, heights, period):
    """Use a full inertial cycle rather than an instantaneous balance crossing."""
    if times[-1] < 2*period or times[-1]-times[0] < period:
        return None
    first = max(0, int(np.searchsorted(times, times[-1]-period))-1)
    h = np.asarray(heights[first:])
    misfit = float(np.sqrt(np.mean(residual[first:])/max(np.mean(coriolis[first:]), 1e-60)))
    variation = float(np.sqrt(np.mean((h-h.mean(axis=0))**2))/max(np.sqrt(np.mean(h*h)), 1e-30))
    return dict(rms_force_misfit=misfit, relative_height_variability=variation,
                evaluation_window_hours=(times[-1]-times[first])/3600)


def run_reduced_gravity(args, setup, initial, sponge_factory, arrow_grid, *, radius, f0=None, duration_seconds=None, case_name='large'):
    grid, base, _, period, _, _ = setup(args)
    reference = replace(base, H=1000., g=.01, linear=True)
    params = replace(reference, f0=reference.f0 if f0 is None else f0)
    rotating = params.f0 != 0
    automatic = rotating and duration_seconds is None and not args.smoke
    cap_days = getattr(args, 'large_max_days', 2000.)
    duration = duration_seconds if duration_seconds is not None else cap_days*DAY
    if args.smoke:
        duration = min(duration, .05*period)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('The reduced-gravity duration must be positive.')
    sample_hours = getattr(args, 'large_frame_hours', 24.)
    if sample_hours <= 0:
        raise ValueError('The large-case frame interval must be positive.')
    check_interval = min(3*3600., duration)
    checks = int(np.ceil(duration/check_interval))
    check_interval = duration/checks
    bound = min(compute_dt_cfl(grid, reference, cfl=.4), .05/abs(reference.f0), .5*args.sponge_hours*3600)
    stride = max(1, int(np.ceil(check_interval/bound)))
    dt = check_interval/stride
    plot_stride = max(1, int(round(sample_hours*3600/check_interval)))
    state = initial(grid, reference, R=radius)
    state = (state[0], np.zeros_like(state[1]), np.zeros_like(state[2]))
    source = '\n'.join(inspect.getsource(fn) for fn in (setup, initial, sponge_factory, arrow_grid))
    config = dict(parameters=asdict(params), Nx=grid.Nx, Ny=grid.Ny, Lx=grid.Lx, Ly=grid.Ly,
                  bump_radius_m=radius, reference_deformation_radius_m=np.sqrt(reference.g*reference.H)/abs(reference.f0),
                  initial_flow='zero', automatic_geostrophic_stop=automatic, maximum_duration_seconds=duration,
                  frame_interval_hours=sample_hours, check_interval_seconds=check_interval, dt=dt,
                  force_tolerance=.01, height_variability_tolerance=.001, balance_region_radius_m=3*radius,
                  sponge_width_m=args.sponge_width_km*1000, sponge_tau_seconds=args.sponge_hours*3600,
                  solver_fingerprint=model_fingerprint(),
                  setup_fingerprint=hashlib.sha256(source.encode()).hexdigest(),
                  experiment_fingerprint=hashlib.sha256(source.encode()+Path(__file__).read_bytes()).hexdigest())
    stem = f'experiment_10_3d_{case_name}_'+('rotating' if rotating else 'nonrotating')
    path = args.output_dir/(stem+'.npz'); meta = path.with_suffix('.json')
    matching = path.exists() and meta.exists() and json.loads(meta.read_text())['configuration'] == config
    if matching:
        if automatic and not json.loads(meta.read_text())['diagnostics']['geostrophic_stop_reached']:
            raise ValueError('The saved run did not converge; increase --large-max-days.')
        with np.load(path, allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        print(f'10 reduced gravity f={params.f0:g}: reuse {data["time"][-1]/DAY:.2f} days', flush=True)
        return grid, params, data
    if args.replot:
        raise ValueError('No matching reduced-gravity history; run without --replot first.')
    print(f'10 reduced gravity f={params.f0:g}: H=1000 m, g=0.01, '
          +('integrate until balanced' if automatic else f'{duration/DAY:.2f} days'), flush=True)
    sponge, _ = sponge_factory(grid, width=args.sponge_width_km*1000, tau=args.sponge_hours*3600)
    rows, cols = arrow_grid(grid)
    X, Y = np.meshgrid(grid.x_c-grid.Lx/2, grid.y_c-grid.Ly/2)
    mask = X*X+Y*Y <= (3*radius)**2
    times, eta_history, currents_u, currents_v = [], [], [], []
    def save(t, state):
        a, u, v = state
        times.append(t); eta_history.append(a.copy())
        currents_u.append((.5*(u[:, :-1]+u[:, 1:]))[np.ix_(rows, cols)])
        currents_v.append((.5*(v[:-1]+v[1:]))[np.ix_(rows, cols)])
    save(0., state)
    ring_times, ring_r, ring_c, ring_h = [], [], [], []
    diagnostic_time, misfits, variations = [], [], []
    completed = 0; settled = False; final_metrics = None
    if automatic and path.exists() and meta.exists():
        previous = json.loads(meta.read_text())
        ignore = {'maximum_duration_seconds', 'experiment_fingerprint'}
        compatible = ({k: v for k, v in previous['configuration'].items() if k not in ignore}
                      == {k: v for k, v in config.items() if k not in ignore})
        if compatible:
            with np.load(path, allow_pickle=False) as saved:
                if saved['time'][-1] < duration and np.array_equal(saved['eta'][0], state[0]):
                    times = list(saved['time']); eta_history = list(saved['eta'])
                    currents_u = list(saved['u_arrow']); currents_v = list(saved['v_arrow'])
                    state = tuple(saved['final_'+key] for key in ('eta', 'u', 'v'))
                    diagnostic_time = list(saved['balance_time']); misfits = list(saved['force_misfit'])
                    variations = list(saved['height_variability'])
                    completed = int(round(times[-1]/check_interval))
                    print(f'  resume saved day {times[-1]/DAY:.2f}', flush=True)
    while completed < checks and not settled:
        count = min(30, checks-completed)
        out = run_model(np.nextafter(count*stride*dt, 0.), dt, grid, params, zero_forcing,
                        lambda g, p: state, save_every=stride, hooks=[sponge])
        if len(out['time']) != count+1:
            raise RuntimeError('Unexpected reduced-gravity checkpoint count.')
        for i in range(1, count+1):
            index = completed+i; t = index*check_interval
            state = tuple(out[key][i] for key in ('eta', 'u', 'v'))
            if rotating:
                r, c = balance_powers(*state, grid, params, mask)
                ring_times.append(t); ring_r.append(r); ring_c.append(c)
                ring_h.append((state[0]-state[0].mean())[mask])
                while len(ring_times)>2 and ring_times[1] < t-period-check_interval:
                    for values in (ring_times, ring_r, ring_c, ring_h):
                        values.pop(0)
                final_metrics = balance_window(ring_times, ring_r, ring_c, ring_h, period)
                if final_metrics:
                    diagnostic_time.append(t); misfits.append(final_metrics['rms_force_misfit'])
                    variations.append(final_metrics['relative_height_variability'])
                    settled = automatic and final_metrics['rms_force_misfit']<.01 and final_metrics['relative_height_variability']<.001
            if index%plot_stride == 0 or settled or index == checks:
                save(t, state)
            if settled:
                break
        completed = index
        if rotating and final_metrics and (settled or completed//240 != (completed-count)//240):
            print(f'  day {t/DAY:.2f}: force misfit {final_metrics["rms_force_misfit"]:.4g}, '
                  f'height variability {final_metrics["relative_height_variability"]:.4g}', flush=True)
    data = dict(time=np.asarray(times), eta=np.asarray(eta_history),
                u_arrow=np.asarray(currents_u), v_arrow=np.asarray(currents_v), arrow_rows=rows, arrow_cols=cols,
                balance_time=np.asarray(diagnostic_time), force_misfit=np.asarray(misfits),
                height_variability=np.asarray(variations), final_eta=state[0], final_u=state[1], final_v=state[2])
    if not all(np.isfinite(data[key]).all() for key in ('eta', 'u_arrow', 'v_arrow')):
        raise RuntimeError('Non-finite reduced-gravity solution.')
    np.savez_compressed(path, **data, x=grid.x_c, y=grid.y_c)
    summary = dict(geostrophic_stop_reached=settled, final_time_days=times[-1]/DAY,
                   core_radius_km=3*radius/1000, inertial_period_hours=period/3600,
                   final_balance=final_metrics)
    meta.write_text(json.dumps(dict(configuration=config, diagnostics=summary), indent=2)+'\n')
    if automatic and not settled:
        raise RuntimeError(f'Geostrophic tolerance not reached by {duration/DAY:g} days; inspect saved diagnostics.')
    return grid, params, data
