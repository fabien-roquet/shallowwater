#!/usr/bin/env python3
"""Matched nonlinear two-layer instability with rigid lid and free surface.

Uses the original gravity/density contrast. Free-surface initialization includes
its geostrophic elevation, so switching surface treatment does not introduce
an unbalanced background current. Lid pressure is never plotted as elevation.
"""
import argparse
from dataclasses import asdict,replace
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from shallowwater import (MultilayerParams,make_grid,compute_multilayer_dt,run_multilayer_model,
    save_multilayer_restart,load_multilayer_restart,multilayer_diagnostics)
from shallowwater.multilayer import layer_elevations
from shallowwater.multilayer_dynamics import _to_transport,_to_velocity,project_initial_transport
from shallowwater.multilayer_benchmarks import phillips_initial_state,phillips_reference,interface_mode_amplitude,fit_exponential_growth
from _baroclinic_movies import _encode,repeat_field
DAY=86400.;U=(.025,-.025)


def comparison_initial(grid,params,amplitude=1.):
    lid=replace(params,rigid_lid=True)
    state=phillips_initial_state(grid,lid,U,interface_amplitude=amplitude)
    # Match the admissible lid velocities in both initial states.
    state=_to_velocity(project_initial_transport(_to_transport(state,grid,lid),grid,lid),grid,lid)
    if not params.rigid_lid:
        k,l=2*np.pi/grid.Lx,np.pi/grid.Ly
        ref=phillips_reference(lid,k,l,U)
        psi=amplitude*lid.reduced_gravities[0]/lid.f0*ref['streamfunction']
        eta=lid.f0/lid.g*(-U[0]*(grid.y_c-grid.Ly/2)[:,None]+
            np.real(psi[0]*np.exp(1j*k*grid.x_c))[None,:]*np.sin(l*grid.y_c)[:,None])
        state['h'][0]+=eta
    return state


def integrate(args,rigid):
    p=MultilayerParams(H=(500.,500.),densities=(1025.,1027.),rigid_lid=rigid,Ah=2.)
    ld=np.sqrt(p.reduced_gravities[0]*250)/p.f0
    g=make_grid(args.nx,3*args.nx//4,2*np.pi*ld/.6,np.pi*ld/.4,periodic_x=True)
    state=comparison_initial(g,p,args.amplitude)
    stride=int(np.ceil(args.frame_days*DAY/(.6*compute_multilayer_dt(g,p,state))))
    frame=args.frame_days*DAY;dt=frame/stride
    fingerprint=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py')):fingerprint.update(path.read_bytes())
    fingerprint.update(inspect.getsource(comparison_initial).encode())
    cfg=dict(parameters=asdict(p),grid={k:getattr(g,k) for k in ('Nx','Ny','Lx','Ly','periodic_x')},
             amplitude=args.amplitude,dt=dt,stride=stride,frame_seconds=frame,physics_fingerprint=fingerprint.hexdigest())
    cfg=json.loads(json.dumps(cfg));folder=args.output_dir/('rigid' if rigid else 'free');folder.mkdir(parents=True,exist_ok=True)
    frames=int(round(args.days/args.frame_days))
    if not np.isclose(frames*args.frame_days,args.days):raise ValueError('days must be a multiple of frame-days.')
    chunk=max(1,int(round(10/args.frame_days)));parts=[];restart=None;seconds=0.
    for block,start in enumerate(range(0,frames,chunk)):
        count=min(chunk,frames-start);stem=folder/f'chunk_{block:03d}';meta=stem.with_suffix('.json')
        history=stem.with_name(stem.name+'_history.npz');checkpoint=stem.with_name(stem.name+'_restart.npz')
        expected=dict(configuration=cfg,start_frame=start,intervals=count)
        if history.exists() and checkpoint.exists() and meta.exists() and json.loads(meta.read_text())['cache']==expected:
            record=json.loads(meta.read_text());seconds+=record['wall_seconds']
            with np.load(history,allow_pickle=False) as d:part={k:d[k] for k in d.files}
            restart=load_multilayer_restart(checkpoint)
        else:
            if args.replot:raise ValueError(f'No compatible cached surface comparison: {folder}, {block}.')
            begin=time.perf_counter()
            out=run_multilayer_model(count*frame,dt,g,p,ic_fn=(lambda g,p:state) if restart is None else None,
                                    restart=restart,save_every=stride)
            elapsed=time.perf_counter()-begin;seconds+=elapsed
            target=(start+np.arange(count+1))*frame
            use=np.array([np.argmin(abs(out['time']-t)) for t in target])
            if not np.allclose(out['time'][use],target,atol=1e-7,rtol=0):raise RuntimeError('Output clock mismatch.')
            part={k:out[k][use] for k in ('time','h','u','v')};restart=out['restart']
            np.savez_compressed(history,**part);save_multilayer_restart(checkpoint,restart)
            meta.write_text(json.dumps(dict(cache=expected,wall_seconds=elapsed),indent=2)+'\n')
        parts.append({k:v if block==0 else v[1:] for k,v in part.items()})
        print(('rigid' if rigid else 'free'),f'day {restart["time"]/DAY:g}',flush=True)
    data={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    amplitude=np.array([interface_mode_amplitude(h,g) for h in data['h']])
    diag=[multilayer_diagnostics({k:data[k][i] for k in ('h','u','v')},g,p) for i in range(len(data['time']))]
    series={k:np.asarray([row[k] for row in diag]) for k in diag[0]}
    surface=np.asarray([layer_elevations(h,p)[0] for h in data['h']])
    summary=dict(configuration=cfg,wall_seconds=seconds,min_thickness_m=float(data['h'].min()),
        max_surface_elevation_m=float(abs(surface).max()),max_eddy_energy_J=float((series['eddy_kinetic_energy']+series['eddy_potential_energy']).max()),
        max_layer_volume_relative_error=float(abs(series['layer_volume']/series['layer_volume'][0]-1).max()))
    if args.days>=50:summary['growth_fit']=fit_exponential_growth(data['time'],amplitude,start=10*DAY,stop=50*DAY)
    np.savez_compressed(folder/'diagnostics.npz',time=data['time'],amplitude=amplitude,surface=surface,**series)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return g,p,data,amplitude,series,surface,summary


def render(args,cases):
    g=cases[0][0];fields=[]
    for _,_,d,*_ in cases:
        h=d['h'][:,1];fields.append(repeat_field(h-h.mean(axis=-1,keepdims=True),2))
    limit=max(1.,5*np.ceil(np.percentile(abs(np.array(fields)),99.8)/5))
    fig,axes=plt.subplots(1,2,figsize=(14,4.4),layout='constrained')
    images=[];contours=[None,None];x=(np.arange(g.Nx*2)+.5)*g.dx/1e3;y=g.y_c/1e3
    extent=(0,2*g.Lx/1e3,0,g.Ly/1e3)
    for ax,field,title in zip(axes,fields,['Rigid lid: surface fixed','Free surface: evolving sea level']):
        im=ax.imshow(field[0],origin='lower',extent=extent,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='equal',interpolation='bilinear')
        images.append(im);ax.set(title=title,xlabel='x [km]',ylabel='y [km]');ax.axvline(g.Lx/1e3,color='.4',ls='--',lw=.6)
    fig.colorbar(images[0],ax=axes,label='Interface departure from zonal mean [m]',shrink=.75)
    title=fig.suptitle('TWO-LAYER INSTABILITY: RIGID LID VS FREE SURFACE',weight='bold',fontsize=15)
    def update(i):
        title.set_text(f'TWO-LAYER INSTABILITY: RIGID LID VS FREE SURFACE · day {cases[0][2]["time"][i]/DAY:g}')
        for j in range(2):
            images[j].set_data(fields[j][i])
            if contours[j] is not None:contours[j].remove()
            contours[j]=axes[j].contour(x,y,fields[j][i],levels=np.linspace(-limit,limit,11),colors='k',linewidths=.5,alpha=.4)
    _encode(fig,update,args.render_dir,'eta_20_surface_comparison',len(cases[0][2]['time']))
    metadata=dict(time_days=(cases[0][2]['time']/DAY).tolist(),fps=10,color_limits_m=[-limit,limit],
                  physical_wavelengths=1,display_copies=2,configurations=[c[-1]['configuration'] for c in cases])
    (args.render_dir/'experiment_20_surface_movie.json').write_text(json.dumps(metadata,indent=2)+'\n')


def validate(args,cases):
    a,b=cases;early=a[2]['time']<=min(60.,args.days)*DAY
    ha=a[2]['h'][:,1];hb=b[2]['h'][:,1]
    da=ha-ha.mean(axis=-1,keepdims=True);db=hb-hb.mean(axis=-1,keepdims=True)
    relative=float(np.linalg.norm((da-db)[early])/max(np.linalg.norm(da[early]),1e-300))
    checks=dict(positive_layers=all(c[-1]['min_thickness_m']>400 for c in cases),
        volume_conserved=all(c[-1]['max_layer_volume_relative_error']<1e-10 for c in cases),
        rigid_surface_fixed=bool(np.all(a[5]==0)),free_surface_moves=bool(abs(b[5]).max()>1e-6),
        early_interface_agreement=relative<.03)
    if args.days>=50:
        checks['growth_agreement']=abs(a[-1]['growth_fit']['growth_rate']/b[-1]['growth_fit']['growth_rate']-1)<.02
        checks['both_exponential']=all(c[-1]['growth_fit']['r_squared']>.999 for c in cases)
    result=dict(checks={k:bool(v) for k,v in checks.items()},cases=[c[-1] for c in cases],
                early_interface_relative_difference=relative,
                reference='Matched initial interface/shear, free surface includes geostrophic eta; both full nonlinear SW.')
    (args.output_dir/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for c,label in zip(cases,['Rigid lid','Free surface']):
        t=c[2]['time']/DAY;axes[0].semilogy(t,abs(c[3]),label=label)
        axes[1].plot(t,(c[4]['eddy_kinetic_energy']+c[4]['eddy_potential_energy'])/1e14,label=label)
    axes[2].plot(b[2]['time']/DAY,np.max(abs(b[5]),axis=(1,2))*100)
    axes[0].set(xlabel='Time [days]',ylabel='Interface mode [m]',title='Early growth and nonlinear saturation')
    axes[1].set(xlabel='Time [days]',ylabel='Eddy energy [10¹⁴ J]');axes[2].set(xlabel='Time [days]',ylabel='max |η| [cm]',title='Free-surface elevation, not lid pressure')
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend();axes[1].legend();fig.savefig(args.render_dir/'experiment_20_surface_diagnostics.png',dpi=150);plt.close(fig)
    if not args.smoke and not all(checks.values()):raise RuntimeError('Surface comparison validation failed; inspect summary.json.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('both','rigid','free'),default='both')
    p.add_argument('--nx',type=int,default=24);p.add_argument('--days',type=float,default=180.)
    p.add_argument('--frame-days',type=float,default=1.5);p.add_argument('--amplitude',type=float,default=1.)
    p.add_argument('--smoke',action='store_true');p.add_argument('--replot',action='store_true');p.add_argument('--diagnostics-only',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'animations/m6_validation/surface_comparison')
    p.add_argument('--render-dir',type=Path,default=ROOT/'animations');args=p.parse_args()
    if args.smoke:args.nx=12;args.days=3.;args.frame_days=.75
    args.output_dir.mkdir(parents=True,exist_ok=True);args.render_dir.mkdir(parents=True,exist_ok=True)
    choices=[True,False] if args.case=='both' else [args.case=='rigid']
    cases=[integrate(args,rigid) for rigid in choices]
    if len(cases)==2:
        validate(args,cases)
        if not args.diagnostics_only:render(args,cases)

if __name__=='__main__':main()
