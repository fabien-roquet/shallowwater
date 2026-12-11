#!/usr/bin/env python3
"""Reproducible small-amplitude SW/Phillips-QG growth and energy comparison.

Run from the checkout with .venv/bin/python tools/validate_multilayer.py.
Results and a diagnostic figure are written under animations/multilayer_validation.
This verifies the growing linear regime of the FULL nonlinear SW equations;
it is not the final finite-amplitude instability animation.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from shallowwater import MultilayerParams, make_grid, compute_multilayer_dt, run_multilayer_model, multilayer_diagnostics
from shallowwater.multilayer_benchmarks import phillips_reference, phillips_initial_state, interface_mode_amplitude, fit_exponential_growth


def fingerprint():
    digest=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py'))+[Path(__file__)]:
        digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def run_case(args,n,*,stable=False,amplitude=.001):
    p=MultilayerParams(H=(500.,500.),densities=(1025.,1027.))
    ld=np.sqrt(p.reduced_gravities[0]*250)/p.f0
    g=make_grid(n,3*n//4,2*np.pi*ld/.6,np.pi*ld/.4,periodic_x=True)
    velocities=[.025,.025] if stable else [.025,-.025]
    reference=phillips_reference(p,2*np.pi/g.Lx,np.pi/g.Ly,[.025,-.025])
    duration=args.e_foldings/reference['growth_rate']
    def initial(g,p):
        return phillips_initial_state(g,p,velocities,interface_amplitude=amplitude)
    dt=.6*compute_multilayer_dt(g,p,initial(g,p))
    label=f"{'stable' if stable else 'unstable'}_{n}_amplitude_{amplitude:g}".replace('.','p')
    stem=args.output_dir/label
    config=dict(schema_version=1,fingerprint=fingerprint(),parameters=asdict(p),
                grid=dict(Nx=g.Nx,Ny=g.Ny,Lx=g.Lx,Ly=g.Ly),velocities=velocities,
                amplitude=amplitude,duration=duration,dt=dt)
    # Normalize tuples to JSON lists before comparing metadata.
    config=json.loads(json.dumps(config))
    if not args.force and stem.with_suffix('.json').exists() and stem.with_suffix('.npz').exists() and json.loads(stem.with_suffix('.json').read_text())==config:
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as saved:
            data={k:saved[k] for k in saved.files}
    else:
        out=run_multilayer_model(duration,dt,g,p,ic_fn=initial,save_every=max(1,int(duration/dt/80)))
        data={k:out[k] for k in ('time','h','u','v')}
        data['amplitude']=np.array([interface_mode_amplitude(h,g) for h in out['h']])
        series=[multilayer_diagnostics({k:out[k][i] for k in ('h','u','v')},g,p) for i in range(len(out['time']))]
        for key in ('total_energy','mean_potential_energy','eddy_potential_energy','eddy_kinetic_energy','layer_volume'):
            data[key]=np.asarray([s[key] for s in series])
        data.update(out['diagnostics'])
        np.savez_compressed(stem.with_suffix('.npz'),**data)
        stem.with_suffix('.json').write_text(json.dumps(config,indent=2)+'\n')
    fit=fit_exponential_growth(data['time'],data['amplitude'],start=.5/reference['growth_rate'],stop=duration)
    energy_change=float(data['total_energy'][-1]-data['total_energy'][0])
    mean_pe_change=float(data['mean_potential_energy'][-1]-data['mean_potential_energy'][0])
    eddy_change=float((data['eddy_potential_energy'][-1]+data['eddy_kinetic_energy'][-1])-(data['eddy_potential_energy'][0]+data['eddy_kinetic_energy'][0]))
    summary=dict(label=label,Nx=g.Nx,Ny=g.Ny,stable=stable,interface_amplitude_m=amplitude,
                 reference_growth_rate_per_s=0. if stable else reference['growth_rate'],
                 reference_unstable_growth_rate_per_s=reference['growth_rate'],
                 measured_growth_rate_per_s=fit['growth_rate'],fit=fit,
                 ratio_to_unstable_reference=fit['growth_rate']/reference['growth_rate'],
                 final_time_days=duration/86400.,min_thickness_m=float(data['h'].min()),
                 max_column_depth_error_m=float(data['column_depth_error_max'].max()),
                 max_transport_divergence_m_s=float(data['transport_divergence_max'].max()),
                 relative_total_energy_change=float(data['total_energy'][-1]/data['total_energy'][0]-1),
                 total_energy_change_J=energy_change,mean_potential_energy_change_J=mean_pe_change,
                 mean_kinetic_energy_change_J=energy_change-mean_pe_change-eddy_change,
                 eddy_energy_change_J=eddy_change,
                 numerical_energy_defect_over_eddy_gain=abs(energy_change/eddy_change) if eddy_change>0 else None)
    print(json.dumps(summary),flush=True)
    return summary,data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolutions',nargs='+',type=int,default=[16,24,32])
    parser.add_argument('--e-foldings',type=float,default=2.)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'animations/multilayer_validation')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    if any(n<12 or n%4 for n in args.resolutions) or not np.isfinite(args.e_foldings) or args.e_foldings<1.5:
        parser.error('Use resolutions >=12 divisible by four, and at least 1.5 e-foldings.')
    args.resolutions=sorted(set(args.resolutions));args.output_dir.mkdir(parents=True,exist_ok=True)
    results=[run_case(args,n) for n in args.resolutions]
    stable=run_case(args,args.resolutions[0],stable=True)
    doubled=run_case(args,args.resolutions[0],amplitude=.002)
    all_results=results+[stable,doubled]
    summaries=[s for s,_ in all_results]
    errors=[abs(1-s['ratio_to_unstable_reference']) for s,_ in results]
    checks=dict(growth_within_six_percent=all(e<.06 for e in errors),
                finest_growth_within_two_percent=errors[-1]<.02,
                growth_converges_with_resolution=all(a>b for a,b in zip(errors,errors[1:])),
                exponential_fit=all(s['fit']['r_squared']>.999 for s,_ in results),
                no_shear_control=abs(stable[0]['ratio_to_unstable_reference'])<.05,
                amplitude_independence=abs(doubled[0]['measured_growth_rate_per_s']/results[0][0]['measured_growth_rate_per_s']-1)<.005,
                positive_layers=all(s['min_thickness_m']>400. for s in summaries),
                depth_constraint=all(s['max_column_depth_error_m']<1e-9 for s in summaries),
                transport_constraint=all(s['max_transport_divergence_m_s']<1e-13 for s in summaries),
                energy_from_mean_potential_energy=all(s['mean_potential_energy_change_J']<0 and s['eddy_energy_change_J']>0 for s,_ in results),
                energy_defect_converges=all(a[0]['numerical_energy_defect_over_eddy_gain']>b[0]['numerical_energy_defect_over_eddy_gain'] for a,b in zip(results,results[1:])),
                finest_energy_defect_below_one_point_one_percent=results[-1][0]['numerical_energy_defect_over_eddy_gain']<.011)
    report=dict(reference='Two-layer Phillips QG small-Rossby-number reference; not exact full-SW theory',
                source='https://www.physics.ox.ac.uk/research/group/geophysical-and-astrophysical-fluid-dynamics/tutorials/1/1-5',
                checks=checks,cases=summaries)
    (args.output_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for summary,data in all_results:
        time=data['time']/86400.
        axes[0].semilogy(time,np.abs(data['amplitude'])/abs(data['amplitude'][0]),label=summary['label'])
    finest=results[-1][1];time=finest['time']/86400.
    axes[0].semilogy(time,np.exp(results[-1][0]['reference_unstable_growth_rate_per_s']*finest['time']),'k--',label='QG prediction')
    axes[0].set(xlabel='Time [days]',ylabel='Interface mode / initial amplitude',title='Small perturbations in full nonlinear SW')
    axes[0].legend(fontsize=6)
    axes[1].plot([s['Nx'] for s,_ in results],[s['ratio_to_unstable_reference'] for s,_ in results],'o-')
    axes[1].axhline(1.,color='k',linestyle='--');axes[1].set(xlabel='Zonal grid cells',ylabel='Measured / QG growth rate',title='Resolution convergence')
    axes[2].plot(time,finest['mean_potential_energy']-finest['mean_potential_energy'][0],label='Mean PE change')
    eddy=finest['eddy_potential_energy']+finest['eddy_kinetic_energy']
    axes[2].plot(time,eddy-eddy[0],label='Eddy energy change')
    mean_ke=finest['total_energy']-finest['mean_potential_energy']-eddy
    axes[2].plot(time,mean_ke-mean_ke[0],label='Mean KE change')
    axes[2].plot(time,finest['total_energy']-finest['total_energy'][0],'k--',label='Numerical total-energy change')
    axes[2].set(xlabel='Time [days]',ylabel='Energy change [J]',title='Finest grid: energy source');axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(args.output_dir/'validation.png',dpi=150);plt.close(fig)
    print('Checks:',json.dumps(checks),flush=True)
    if not all(checks.values()):
        raise SystemExit('One or more multilayer validation checks failed; inspect summary.json.')


if __name__=='__main__':
    main()
