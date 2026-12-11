#!/usr/bin/env python3
"""Finite-amplitude baroclinic instability of a two-layer periodic channel.

Rigid lid, full nonlinear dynamics, thermal-wind shear and no wind forcing.
The coloured height is the INTERNAL interface, not sea level. Checkpoints allow
long integrations to resume and plotting to be revised without rerunning them.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from shallowwater import (
    MultilayerParams, make_grid, compute_multilayer_dt, run_multilayer_model,
    save_multilayer_restart, load_multilayer_restart, multilayer_diagnostics,
    multilayer_energy_budget, multilayer_pv,
)
from shallowwater.multilayer_benchmarks import (
    phillips_initial_state, phillips_reference, interface_mode_amplitude,
    fit_exponential_growth,
)

DAY=86400.


def model_fingerprint():
    digest=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py')):
        digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def setup(args):
    n=16 if args.smoke else 32 if args.quick else args.nx
    if n<12 or n%4:
        raise ValueError('Use nx >=12 divisible by four.')
    if args.display_repeats<1:raise ValueError('Use at least one display copy.')
    if min(args.days,args.frame_days,args.amplitude)<=0 or args.viscosity<0:
        raise ValueError('Use positive durations/amplitude and nonnegative viscosity.')
    params=MultilayerParams(H=(500.,500.),densities=(1025.,1027.),Ah=args.viscosity)
    ld=np.sqrt(params.reduced_gravities[0]*250)/params.f0
    waves=args.wavelengths if args.localized else 1
    if waves<1:raise ValueError('Use at least one simulated wavelength.')
    grid=make_grid(waves*n,3*n//4,waves*2*np.pi*ld/.6,np.pi*ld/.4,periodic_x=True)
    days=min(args.days,1.5) if args.smoke else args.days
    frame_days=min(args.frame_days,days/4) if args.smoke else args.frame_days
    intervals=int(round(days/frame_days))
    if intervals<2 or not np.isclose(intervals*frame_days,days):
        raise ValueError('days must be a multiple of frame-days, with at least two intervals.')
    velocities=(.025,.025) if args.case=='no-shear' else (.025,-.025)
    initial=phillips_initial_state(grid,params,velocities,interface_amplitude=args.amplitude,zonal_mode=waves)
    if args.localized:
        width=grid.Ly/6
        slope=params.f0*(velocities[0]-velocities[1])/params.reduced_gravities[0]
        initial['h'][1] += (slope*(width*np.tanh((grid.y_c-grid.Ly/2)/width)-(grid.y_c-grid.Ly/2)))[:,None]
        initial['h'][0] = sum(params.H)-initial['h'][1]
        jet=1/np.cosh((grid.y_u-grid.Ly/2)/width)**2
        for j in range(2):
            initial['u'][j] += (velocities[j]*(jet-1))[:,None]
    frame_seconds=frame_days*DAY
    stride=int(np.ceil(frame_seconds/(.65*compute_multilayer_dt(grid,params,initial))))
    dt=frame_seconds/stride
    config=dict(schema_version=1,model_fingerprint=model_fingerprint(),parameters=asdict(params),
                grid=dict(Nx=grid.Nx,Ny=grid.Ny,Lx=grid.Lx,Ly=grid.Ly,periodic_x=True),
                velocities=velocities,localized=args.localized,simulated_wavelengths=waves,interface_seed_amplitude_m=args.amplitude,
                frame_seconds=frame_seconds,dt=dt,stride=stride)
    return grid,params,initial,days,intervals,json.loads(json.dumps(config))


def integrate(args):
    grid,params,initial,days,intervals,config=setup(args)
    folder=args.output_dir/'experiment_16_checkpoints'/args.case
    folder.mkdir(parents=True,exist_ok=True)
    chunk_frames=max(1,int(round(15*DAY/config['frame_seconds'])))
    parts=[];restart=None
    for block,start in enumerate(range(0,intervals,chunk_frames)):
        count=min(chunk_frames,intervals-start)
        stem=folder/f'chunk_{block:03d}'
        history=stem.with_name(stem.name+'_history.npz')
        checkpoint=stem.with_name(stem.name+'_restart.npz')
        metadata=stem.with_suffix('.json')
        expected=dict(configuration=config,start_frame=start,intervals=count)
        compatible=(metadata.exists() and history.exists() and checkpoint.exists()
                    and json.loads(metadata.read_text())==expected)
        if compatible:
            with np.load(history,allow_pickle=False) as saved:
                part={k:saved[k] for k in saved.files}
            restart=load_multilayer_restart(checkpoint)
        else:
            if args.replot:
                raise ValueError(f'No compatible cached run for {stem}; rerun without --replot.')
            duration=count*config['frame_seconds']
            out=run_multilayer_model(duration,config['dt'],grid,params,
                                     ic_fn=(lambda g,p:initial) if restart is None else None,
                                     restart=restart,save_every=config['stride'])
            part={k:out[k] for k in ('time','h','u','v')}
            part.update(out['diagnostics'])
            if len(part['time'])!=count+1:
                # Floating point ceil must never silently change output timing.
                expected_time=(start+np.arange(count+1))*config['frame_seconds']
                selected=np.array([np.argmin(abs(part['time']-t)) for t in expected_time])
                if not np.allclose(part['time'][selected],expected_time,rtol=0.,atol=1e-7):
                    raise RuntimeError('The checkpoint clock does not match the movie clock.')
                part={k:v[selected] for k,v in part.items()}
            restart=out['restart']
            save_multilayer_restart(checkpoint,restart)
            np.savez_compressed(history,**part)
            metadata.write_text(json.dumps(expected,indent=2)+'\n')
        parts.append({k:v if block==0 else v[1:] for k,v in part.items()})
        print(f'{args.case}: t={restart["time"]/DAY:.1f} days; '
              f'minimum thickness {part["h"].min():.2f} m'
              +(' (cached)' if compatible else ''),flush=True)
    data={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    if not np.allclose(data['time'],np.arange(intervals+1)*config['frame_seconds'],rtol=0.,atol=1e-7):
        raise RuntimeError('Uneven physical movie clock.')
    return grid,params,data,config


def spectral_tail_fraction(field):
    eddy=field-field.mean(axis=-1,keepdims=True)
    reflected=np.concatenate((eddy,eddy[::-1]),axis=0)
    power=abs(np.fft.fft2(reflected))**2
    ky=np.fft.fftfreq(reflected.shape[0]);kx=np.fft.fftfreq(reflected.shape[1])
    tail=(abs(ky[:,None])>=1/3)|(abs(kx[None,:])>=1/3)
    return float(power[tail].sum()/max(power.sum(),np.finfo(float).tiny))


def diagnose(grid,params,data,config):
    series=[];budgets=[];pv=[];tails=[]
    for i,time in enumerate(data['time']):
        state={k:data[k][i] for k in ('h','u','v')}
        series.append(multilayer_diagnostics(state,grid,params))
        budgets.append(multilayer_energy_budget(state,time,grid,params))
        q=multilayer_pv(state,grid,params);pv.append(q)
        tails.append(max(spectral_tail_fraction(qj) for qj in q))
    series={k:np.asarray([row[k] for row in series]) for k in series[0]}
    budgets={k:np.asarray([row[k] for row in budgets]) for k in budgets[0]}
    work=sum(budgets[k] for k in ('wind_work','bottom_or_reservoir_drag_work','interfacial_drag_work',
                                 'viscosity_work','mass_source_work','hook_work'))
    integrated=np.r_[0.,np.cumsum(.5*(work[1:]+work[:-1])*np.diff(data['time']))]
    defect=series['total_energy']-series['total_energy'][0]-integrated
    eddy=series['eddy_kinetic_energy']+series['eddy_potential_energy']
    reference=phillips_reference(params,2*np.pi*config.get('simulated_wavelengths',1)/grid.Lx,np.pi/grid.Ly,config['velocities'])
    summary=dict(final_time_days=float(data['time'][-1]/DAY),frames=len(data['time']),
                 min_thickness_m=float(data['h'].min()),max_speed_m_s=float(np.sqrt(
                     (.5*(data['u'][...,:-1]+data['u'][...,1:]))**2+
                     (.5*(data['v'][...,:-1,:]+data['v'][...,1:,:]))**2).max()),
                 max_column_depth_error_m=float(data['column_depth_error_max'].max()),
                 max_transport_divergence_m_s=float(data['transport_divergence_max'].max()),
                 peak_eddy_energy_J=float(eddy.max()),initial_eddy_energy_J=float(eddy[0]),
                 peak_eddy_energy_gain_factor=float(eddy.max()/eddy[0]),
                 numerical_energy_defect_over_peak_eddy_energy=float(np.max(abs(defect))/eddy.max()),
                 max_pv_spectral_tail_fraction=float(max(tails)),
                 qg_reference_growth_rate_s=None if config.get('localized') else reference['growth_rate'],
                 qg_reference_applicable=not config.get('localized',False),
                 max_layer_volume_relative_error=float(np.max(abs(series['layer_volume']/series['layer_volume'][0]-1))))
    return series,budgets,np.asarray(pv),defect,np.asarray(tails),summary


def render(args,grid,params,data,config,series,pv,defect,tails,summary):
    from _baroclinic_movies import render_views
    render_views(args,grid,params,data,config,series)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--localized',action='store_true',help='Tanh interface and localized balanced jets.')
    p.add_argument('--wavelengths',type=int,default=2,help='Simulated wavelengths in the localized channel (default: two).')
    p.add_argument('--display-repeats',type=int,default=2,help='Periodic copies to draw; does not change the simulation or energies.')
    p.add_argument('--render-dir',type=Path,help='Movie destination, if different from the numerical output directory.')
    p.add_argument('--view',choices=('maps','energy','3d','all'),default='all')
    p.add_argument('--nx',type=int,default=64);p.add_argument('--days',type=float,default=180.)
    p.add_argument('--frame-days',type=float,default=.75);p.add_argument('--amplitude',type=float,default=1.)
    p.add_argument('--viscosity',type=float,default=2.);p.add_argument('--case',choices=('shear','no-shear'),default='shear')
    p.add_argument('--quick',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--replot',action='store_true')
    p.add_argument('--diagnostics-only',action='store_true',help='Run/checkpoint and diagnose without making a movie.')
    p.add_argument('--compare',action='store_true',help='Compare saved 64/32-grid shear runs and the no-shear control; no integration.')
    p.add_argument('--output-dir',type=Path,default=ROOT/'animations')
    return p


def compare_saved_runs(output_dir):
    """Check saved nonlinear/control/resolution histories and make an audit figure."""
    cases=[]
    for folder,suffix,label in ((output_dir,'','64×48 shear'),
                                 (output_dir/'experiment_16_resolution32','','32×24 shear'),
                                 (output_dir,'_no_shear','32×24 no shear')):
        report=folder/f'experiment_16{suffix}_run.json'
        if not report.exists():report=folder/f'experiment_16{suffix}.json'
        meta=json.loads(report.read_text());cfg=meta['configuration'];summary=meta['summary'].copy()
        with np.load(folder/f'experiment_16{suffix}_diagnostics.npz',allow_pickle=False) as saved:
            data={k:saved[k] for k in saved.files}
        case='no-shear' if suffix else 'shear'
        amplitudes=[];times=[]
        grid=make_grid(**cfg['grid'])
        for i,path in enumerate(sorted((folder/'experiment_16_checkpoints'/case).glob('*_history.npz'))):
            with np.load(path,allow_pickle=False) as saved:
                select=slice(None) if i==0 else slice(1,None)
                times.extend(saved['time'][select]);amplitudes.extend(interface_mode_amplitude(h,grid) for h in saved['h'][select])
        fit=fit_exponential_growth(np.asarray(times),np.asarray(amplitudes),start=10*DAY,stop=40*DAY)
        summary.update(label=label,early_growth_fit=fit)
        cases.append((cfg,summary,data))
    fine,coarse,control=cases
    keys=('parameters','velocities','interface_seed_amplitude_m','frame_seconds','model_fingerprint')
    for key in keys:
        if fine[0][key]!=coarse[0][key]:raise ValueError(f'The resolution comparison changes {key}.')
    for c in cases[1:]:
        if (fine[2]['time'].shape!=c[2]['time'].shape or
            not np.allclose(fine[2]['time'],c[2]['time'],rtol=0.,atol=1e-7)):
            raise ValueError('Comparison clocks differ.')
    growth=fine[1]['early_growth_fit']['growth_rate']/fine[1]['qg_reference_growth_rate_s']
    checks=dict(positive_layers=all(s['min_thickness_m']>250. for _,s,_ in cases),
                volume_preserved=all(s['max_layer_volume_relative_error']<1e-9 for _,s,_ in cases),
                depth_constraint=all(s['max_column_depth_error_m']<1e-8 for _,s,_ in cases),
                transport_constraint=all(s['max_transport_divergence_m_s']<1e-12 for _,s,_ in cases),
                fine_energy_error_below_two_percent=fine[1]['numerical_energy_defect_over_peak_eddy_energy']<.02,
                fine_pv_tail_below_one_percent=fine[1]['max_pv_spectral_tail_fraction']<.01,
                early_growth_matches_qg=.95<growth<1.05,
                early_growth_exponential=fine[1]['early_growth_fit']['r_squared']>.999,
                eddy_amplification=fine[1]['peak_eddy_energy_gain_factor']>10.,
                no_shear_control=control[1]['peak_eddy_energy_gain_factor']<1.1,
                peak_energy_resolution_agreement=abs(coarse[1]['peak_eddy_energy_J']/fine[1]['peak_eddy_energy_J']-1)<.1,
                energy_error_decreases_with_refinement=coarse[1]['numerical_energy_defect_over_peak_eddy_energy']>fine[1]['numerical_energy_defect_over_peak_eddy_energy'])
    result=dict(checks=checks,cases=[dict(configuration=c,summary=s) for c,s,_ in cases],
                early_growth_over_qg=growth,comparison='Integrated energies and early growth; late PV filaments are not compared pointwise.')
    (output_dir/'experiment_16_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for _,s,d in cases:
        time=d['time']/DAY;eddy=d['eddy_kinetic_energy']+d['eddy_potential_energy']
        axes[0].semilogy(time,eddy/eddy[0],label=s['label'])
        if 'no shear' not in s['label']:axes[1].plot(time,d['mean_potential_energy']/d['mean_potential_energy'][0],label=s['label'])
        axes[2].plot(time,abs(d['energy_defect'])/eddy.max(),label=s['label'])
    axes[0].set(xlabel='Time [days]',ylabel='Eddy energy / initial',title='Instability and neutral control')
    axes[1].set(xlabel='Time [days]',ylabel='Mean available PE / initial',title='Resolution comparison')
    axes[2].set(xlabel='Time [days]',ylabel='Energy defect / peak eddy energy',title='Numerical error decreases on refinement')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output_dir/'experiment_16_comparison.png',dpi=150);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
    if not all(checks.values()):raise RuntimeError('Experiment-16 comparison has failed checks; inspect experiment_16_validation.json.')
    return result


def run_experiment(args):
    args.output_dir.mkdir(parents=True,exist_ok=True)
    grid,params,data,config=integrate(args)
    series,budgets,pv,defect,tails,summary=diagnose(grid,params,data,config)
    print(json.dumps(summary,indent=2),flush=True)
    suffix='' if args.case=='shear' else '_no_shear'
    (args.output_dir/f'experiment_16{suffix}_run.json').write_text(json.dumps(dict(configuration=config,summary=summary),indent=2)+'\n')
    np.savez_compressed(args.output_dir/f'experiment_16{suffix}_diagnostics.npz',time=data['time'],pv=pv,energy_defect=defect,
                         spectral_tail=tails,**series,**{'power_'+k:v for k,v in budgets.items()})
    if not args.diagnostics_only:
        render(args,grid,params,data,config,series,pv,defect,tails,summary)
    return summary


if __name__=='__main__':
    args=parser().parse_args()
    if args.compare:compare_saved_runs(args.output_dir)
    else:run_experiment(args)
