"""Continue the displayed wind-sweep trajectory at its final, constant stress."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import numpy as np

from shallowwater import ModelParams, make_grid
from _experiment_tools import model_fingerprint
from _gyre_wind_ramp import forcing_mixing_fingerprint, render_wind_ramp
from _gyre_wind_sweep import integrate_stage, state_fingerprint

STEM = 'experiment_14_wind_extended_sweep'


def append_history(first, following):
    """Join actual saved states, retaining the original prefix and one boundary frame."""
    result = {}
    n, m = len(first['time_days']), len(following['time_days'])
    for key, value in first.items():
        value = np.asarray(value)
        if key in ('x', 'y') or value.ndim == 0 or len(value) != n:
            result[key] = value
            continue
        tail = np.asarray(following[key])
        if tail.ndim == 0:
            tail = np.full(m, float(tail))
        if len(tail) != m:
            raise ValueError(f'Inconsistent continuation field: {key}')
        if key == 'time_days':
            tail = tail+float(first[key][-1])
        result[key] = np.concatenate((value, tail[1:]), axis=0)
    return result


def endpoint(folder, name, metadata, height):
    """Find the exact staggered endpoint of the displayed sweep, not a new spin-up."""
    stage = metadata['stages'][-1]
    token = f'{stage["target"]:.3f}'.replace('.', 'p')+('_confirmation' if stage['confirmation'] else '')
    expected = metadata['continuation_parameters'][name]
    for meta in sorted(folder.rglob(f'experiment_14_wind_sweep_{name}_{token}.json')):
        config = json.loads(meta.read_text())['configuration']
        if config['parameters'] != expected or config['solver_fingerprint'] != model_fingerprint():
            continue
        if config['forcing_mixing_fingerprint'] != forcing_mixing_fingerprint():
            continue
        with np.load(meta.with_suffix('.npz'), allow_pickle=False) as saved:
            eta = saved['eta'][-1]
            if np.array_equal(eta, height):
                return (eta.copy(), saved['u'][-1].copy(), saved['v'][-1].copy()), str(meta)
    raise ValueError(f'No matching {name} velocity checkpoint for the displayed wind sweep.')


def run_wind_extension(args):
    folder = args.output_dir
    metadata = json.loads((folder/'experiment_14_wind_sweep.json').read_text())
    base_config = metadata['baseline']['configuration']
    if base_config['solver_fingerprint'] != model_fingerprint():
        raise ValueError('The saved sweep uses a different solver.')
    grid = make_grid(base_config['Nx'], base_config['Ny'], base_config['Lx'], base_config['Ly'])
    days = float(args.extend_wind_days)
    if not np.isfinite(days) or days <= 0:
        raise ValueError('Continuation days must be positive.')
    target = float(metadata['stages'][-1]['target'])
    with np.load(folder/'experiment_14_wind_sweep.npz', allow_pickle=False) as saved:
        start_day = float(saved['time_days'][-1])
    names = ('linear', 'nonlinear') if args.ramp_case == 'both' else (args.ramp_case,)
    cache = folder/'wind_step_extension'
    cache.mkdir(exist_ok=True)
    for name in names:
        with np.load(folder/'experiment_14_wind_sweep.npz', allow_pickle=False) as saved:
            history = {key: saved[key] for key in ('time_days', 'x', 'y', 'wind_stress_peak')}
            history.update({key[len(name)+1:]: saved[key] for key in saved.files if key.startswith(name+'_')})
        initial, provenance = endpoint(folder, name, metadata, history['eta'][-1])
        params = ModelParams(**metadata['continuation_parameters'][name])
        configuration = dict(source='experiment_14_wind_sweep.npz', source_end_day=start_day,
                             extension_days=days, peak_stress=target, parameters=asdict(params),
                             initial=state_fingerprint(initial), solver_fingerprint=model_fingerprint(),
                             forcing_mixing_fingerprint=forcing_mixing_fingerprint())
        completed = 0.
        chunk_index = 0
        while completed < days-1e-9:
            chunk_days = min(120., days-completed)
            chunk_index += 1
            path = cache/f'{name}_{chunk_index:03d}.npz'
            meta_path = path.with_suffix('.json')
            config = dict(**configuration, chunk_days=chunk_days, elapsed_days=completed,
                          chunk_initial=state_fingerprint(initial))
            matching = path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == config
            if matching:
                with np.load(path, allow_pickle=False) as saved:
                    chunk = {key: saved[key] for key in saved.files}
                print(f'14 {name}: reuse continuation to day {start_day+completed+chunk_days:g}', flush=True)
                initial = tuple(chunk['final_'+key] for key in ('eta', 'u', 'v'))
            else:
                print(f'14 {name}: continue day {start_day+completed:g} → '
                      f'{start_day+completed+chunk_days:g}; fixed wind {target:g} N/m²', flush=True)
                # Previous equals target: the forcing is constant even during the nominal ramp.
                ramp_days = min(1., chunk_days/2)
                chunk = integrate_stage(initial, grid, params, target, target,
                                        ramp_days=ramp_days, hold_days=chunk_days-ramp_days,
                                        frames=max(3, int(round(chunk_days/1.5))+1))
                initial = tuple(chunk[key][-1].copy() for key in ('eta', 'u', 'v'))
                for key, state in zip(('eta', 'u', 'v'), initial):
                    chunk['final_'+key] = state
                chunk.pop('u'); chunk.pop('v')
                np.savez_compressed(path, **chunk)
                meta_path.write_text(json.dumps(config, indent=2)+'\n')
            history = append_history(history, chunk)
            completed += chunk_days
        np.savez_compressed(folder/f'{STEM}_{name}.npz', **history,
                            **{'final_'+key: state for key, state in zip(('eta', 'u', 'v'), initial)})
        (folder/f'{STEM}_{name}.json').write_text(json.dumps(dict(
            configuration=configuration, endpoint_source=provenance), indent=2)+'\n')
    if args.ramp_case == 'both':
        assemble_extension(args)


def assemble_extension(args):
    folder = args.output_dir
    metadata = json.loads((folder/'experiment_14_wind_sweep.json').read_text())
    cases = {}
    configurations = {}
    for name in ('linear', 'nonlinear'):
        configurations[name] = json.loads((folder/f'{STEM}_{name}.json').read_text())['configuration']
        if configurations[name]['extension_days'] != args.extend_wind_days:
            raise ValueError('The two continuation histories must have the requested duration.')
        with np.load(folder/f'{STEM}_{name}.npz', allow_pickle=False) as saved:
            cases[name] = {key: saved[key] for key in saved.files if not key.startswith('final_')}
    np.testing.assert_array_equal(cases['linear']['time_days'], cases['nonlinear']['time_days'])
    common = ('time_days', 'x', 'y', 'wind_stress_peak')
    for key in common:
        np.testing.assert_array_equal(cases['linear'][key], cases['nonlinear'][key])
    start = configurations['linear']['source_end_day']
    stop = start+args.extend_wind_days
    if not np.isclose(cases['linear']['time_days'][-1], stop):
        raise ValueError('The continuation is incomplete.')
    np.savez_compressed(folder/(STEM+'.npz'), **{key: cases['linear'][key] for key in common},
                        **{name+'_'+key: value for name, history in cases.items()
                           for key, value in history.items() if key not in common})
    metadata['extension'] = dict(start_day=start, end_day=stop, days=args.extend_wind_days,
                                 forcing='Hold the last wind stress constant', configurations=configurations)
    metadata['movie_frame_count'] = int(round(240*stop/start))+1
    metadata['stages'].append(dict(previous=metadata['stages'][-1]['target'],
                                   target=metadata['stages'][-1]['target'], ramp_days=0.,
                                   hold_days=args.extend_wind_days, confirmation=False))
    (folder/(STEM+'.json')).write_text(json.dumps(metadata, indent=2)+'\n')
    archive = folder/'archive'
    archive.mkdir(exist_ok=True)
    source = folder/f'eta_14_wind_step.{args.format}'
    destination = archive/f'eta_14_wind_step_before_extension.{args.format}'
    if source.exists() and not destination.exists():
        shutil.copy2(source, destination)
    render_wind_ramp(args, archive_name=STEM)
