#!/usr/bin/env python3
"""Propagate every gravity mode for N and N+1/2 layers, both surface choices."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from shallowwater import MultilayerParams,make_grid,compute_multilayer_dt,run_multilayer_model,multilayer_diagnostics,save_multilayer_restart,load_multilayer_restart,backend_info
from shallowwater.multilayer_modes import multilayer_normal_modes,modal_initial_state


def validate_mode(folder,n,boundary,rigid,mode,nx):
    p=MultilayerParams(H=tuple(200.+100*k for k in range(n)),densities=tuple(1025.+2*k for k in range(n)),
        lower_boundary=boundary,reservoir_density=1025.+2*n if boundary=='reservoir' else None,
        rigid_lid=rigid,linear=True,f0=0.)
    g=make_grid(nx,2,400e3,200e3,periodic_x=True);modes=multilayer_normal_modes(p)
    state=modal_initial_state(g,p,mode,amplitude=.01)
    speed=modes['speeds'][mode];k=2*np.pi/g.Lx;omega=speed*2*np.sin(k*g.dx/2)/g.dx
    period=2*np.pi/omega;stride=max(1,int(np.ceil(period/40/(.7*compute_multilayer_dt(g,p,state)))))
    dt=period/(40*stride)
    name=f'{n}_{boundary}_{"lid" if rigid else "free"}_mode{mode}'
    start=time.perf_counter()
    out=run_multilayer_model(period,dt,g,p,ic_fn=lambda g,p:state,save_every=stride)
    # Orthogonal projection in energy coordinates isolates this vertical mode.
    vector=modes['thickness'][:,mode]/np.asarray(p.H)
    signal=np.einsum('tkyx,k,x->t',out['h']-np.asarray(p.H)[None,:,None,None],vector,np.exp(-1j*k*g.x_c))
    frequency=-np.polyfit(out['time'],np.unwrap(np.angle(signal)),1)[0]
    diag=[multilayer_diagnostics({v:out[v][i] for v in ('h','u','v')},g,p) for i in range(len(out['time']))]
    energy=np.array([d['total_energy'] for d in diag]);volumes=np.array([d['layer_volume'] for d in diag])
    checkpoint=folder/(name+'_restart.npz');save_multilayer_restart(checkpoint,out['restart'])
    continued=run_multilayer_model(2*dt,dt,g,p,restart=load_multilayer_restart(checkpoint),save_every=2)
    direct=run_multilayer_model(2*dt,dt,g,p,restart=out['restart'],save_every=2)
    checks=dict(frequency=abs(frequency/omega-1)<2e-4,amplitude=abs(abs(signal[-1]/signal[0])-1)<.01,
        energy=float(abs(energy/energy[0]-1).max())<.02,volume=float(abs(volumes/volumes[0]-1).max())<1e-11,
        positive=out['h'].min()>0.,restart=all(np.array_equal(continued[v],direct[v]) for v in ('h','u','v')))
    if rigid and boundary=='solid':
        checks['depth_constraint']=float(out['diagnostics']['column_depth_error_max'].max())<1e-9
        checks['transport_constraint']=float(out['diagnostics']['transport_divergence_max'].max())<1e-13
    checks={key:bool(value) for key,value in checks.items()}
    report=dict(name=name,parameters=asdict(p),grid={key:getattr(g,key) for key in ('Nx','Ny','Lx','Ly','periodic_x')},layers=n,lower_boundary=boundary,rigid_lid=rigid,mode=mode,
        speed_m_s=float(speed),measured_frequency_s=float(frequency),discrete_reference_frequency_s=float(omega),
        relative_frequency_error=float(abs(frequency/omega-1)),relative_energy_drift=float(abs(energy/energy[0]-1).max()),
        relative_layer_volume_drift=float(abs(volumes/volumes[0]-1).max()),period_seconds=float(period),dt=dt,steps=40*stride,
        wall_seconds=time.perf_counter()-start,checks=checks)
    np.savez_compressed(folder/(name+'_history.npz'),**{v:out[v] for v in ('time','h','u','v')})
    (folder/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(name,json.dumps(checks),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layers',type=int,nargs='+',default=[1,2,3,5])
    p.add_argument('--nx',type=int,default=16);p.add_argument('--output-dir',type=Path,default=ROOT/'animations/m6_validation/configurations');a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True);reports=[]
    for n in a.layers:
        for boundary in ('solid','reservoir'):
            for rigid in (True,False):
                for mode in range(n-1 if boundary=='solid' and rigid else n):
                    reports.append(validate_mode(a.output_dir,n,boundary,rigid,mode,a.nx))
    fingerprint=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py'))+[Path(__file__)]:fingerprint.update(path.read_bytes())
    result=dict(backend=backend_info(),physics_fingerprint=fingerprint.hexdigest(),nonpropagating_case='One-layer solid-bottom rigid lid: barotropic flow only, tested separately.',cases=reports,passed=all(all(r['checks'].values()) for r in reports))
    (a.output_dir/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise SystemExit('Configuration validation failed; inspect summary.json.')

if __name__=='__main__':main()
