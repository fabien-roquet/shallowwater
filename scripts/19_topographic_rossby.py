#!/usr/bin/env python3
"""Topographic Rossby waves with beta=0: flat, northward shoaling and deepening.

One active layer under a rigid lid over a solid bottom. Sea level is fixed;
transport streamfunction is plotted. Full nonlinear SW is used at small Rossby
number. The analytic beta approximation is checked against measured phase.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from shallowwater import (MultilayerParams,make_grid,reference_layer_thicknesses,column_depth,
    compute_multilayer_dt,run_multilayer_model,multilayer_diagnostics,save_multilayer_restart,channel)
from _baroclinic_movies import _encode
DAY=86400.


def topographic_setup(nx,beta_eff):
    g=make_grid(nx,3*nx//4,800e3,400e3,periodic_x=True);f=1e-4
    depth=500.*np.exp(-beta_eff*(g.y_c-g.Ly/2)/f)
    bottom=np.broadcast_to(500.-depth[:,None],(g.Ny,g.Nx)).copy()
    p=MultilayerParams(H=(500.,),densities=(1025.,),f0=f,beta=0.,bottom_height=bottom)
    x,y=np.meshgrid(g.x_u,g.y_v);stream=2e4*np.cos(2*np.pi*x/g.Lx)*np.sin(np.pi*y/g.Ly)
    h=reference_layer_thicknesses(p,g)
    state=dict(h=h,u=(-np.diff(stream,axis=0)/g.dy/channel.avg_center_to_u(h[0]))[None],
               v=(np.diff(stream,axis=1)/g.dx/channel.avg_center_to_v(h[0]))[None])
    return g,p,state


def transport_streamfunction(g,p,data):
    du=channel.avg_center_to_u(reference_layer_thicknesses(p,g)[0])
    values=[]
    for u in data['u'][:,0]:
        corners=np.vstack((np.zeros((1,g.Nx+1)),-g.dy*np.cumsum(du*u,axis=0)))
        centre=.25*(corners[:-1,:-1]+corners[1:,:-1]+corners[:-1,1:]+corners[1:,1:])
        values.append(centre-centre.mean())
    return np.asarray(values)


def integrate(a,beta_eff,label,duration):
    g,p,state=topographic_setup(a.nx,beta_eff)
    frame=duration/(a.frames-1);stride=int(np.ceil(frame/(.6*compute_multilayer_dt(g,p,state))));dt=frame/stride
    fingerprint=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py')):fingerprint.update(path.read_bytes())
    import inspect
    fingerprint.update(inspect.getsource(topographic_setup).encode())
    cfg=json.loads(json.dumps(dict(parameters=asdict(p),nx=a.nx,frames=a.frames,duration=duration,
                                   dt=dt,beta_effective=beta_eff,physics_fingerprint=fingerprint.hexdigest())))
    folder=a.output_dir/label;folder.mkdir(parents=True,exist_ok=True);meta=folder/'configuration.json';cache=folder/'history.npz'
    if meta.exists() and cache.exists() and json.loads(meta.read_text())==cfg:
        with np.load(cache,allow_pickle=False) as d:data={key:d[key] for key in d.files}
    else:
        if a.replot:raise ValueError(f'No compatible topographic cache for {label}.')
        out=run_multilayer_model(duration,dt,g,p,ic_fn=lambda g,p:state,save_every=stride)
        wanted=np.linspace(0,duration,a.frames);index=[np.argmin(abs(out['time']-t)) for t in wanted]
        data={key:out[key][index] for key in ('time','h','u','v')}
        data.update({key:v[index] for key,v in out['diagnostics'].items()})
        np.savez_compressed(cache,**data);save_multilayer_restart(folder/'restart.npz',out['restart']);meta.write_text(json.dumps(cfg,indent=2)+'\n')
    psi=transport_streamfunction(g,p,data)
    weights=np.sin(np.pi*g.y_c/g.Ly)[:,None]*np.exp(-2j*np.pi*g.x_c/g.Lx)[None,:]
    mode=np.einsum('tyx,yx->t',psi,weights)
    measured=-np.polyfit(data['time'],np.unwrap(np.angle(mode)),1)[0]
    expected=-beta_eff*(2*np.pi/g.Lx)/((2*np.pi/g.Lx)**2+(np.pi/g.Ly)**2)
    diag=[multilayer_diagnostics({key:data[key][i] for key in ('h','u','v')},g,p) for i in range(len(data['time']))]
    energy=np.array([v['total_energy'] for v in diag])
    result=dict(configuration=cfg,label=label,measured_frequency_s=float(measured),beta_approximation_frequency_s=expected,
        relative_frequency_error=float(abs(measured/expected-1)) if expected else None,
        relative_energy_drift=float(abs(energy/energy[0]-1).max()),max_transport_divergence_m_s=float(data['transport_divergence_max'].max()),
        maximum_pressure_iterations=int(data['pressure_iterations'].max()),min_thickness_m=float(data['h'].min()))
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(label,json.dumps({k:v for k,v in result.items() if k!='configuration'}),flush=True)
    return g,p,data,psi,result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--nx',type=int,default=32)
    p.add_argument('--beta-effective',type=float,default=1e-11);p.add_argument('--periods',type=float,default=1.)
    p.add_argument('--frames',type=int,default=121);p.add_argument('--replot',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'animations/m6_validation/topographic');p.add_argument('--render-dir',type=Path,default=ROOT/'animations');a=p.parse_args()
    if a.smoke:a.nx=16;a.frames=5;a.periods=.05
    if a.beta_effective<=0 or a.frames<2 or a.periods<=0:raise ValueError('Use positive beta-effective/periods and at least two frames.')
    a.output_dir.mkdir(parents=True,exist_ok=True);a.render_dir.mkdir(parents=True,exist_ok=True)
    k=2*np.pi/800e3;l=np.pi/400e3;omega=a.beta_effective*k/(k*k+l*l);duration=a.periods*2*np.pi/omega
    cases=[integrate(a,beta,label,duration) for beta,label in [(0.,'flat'),(a.beta_effective,'shoaling_north'),(-a.beta_effective,'deepening_north')]]
    checks=dict(flat_bottom_stationary=abs(cases[0][-1]['measured_frequency_s'])<.01*omega,
        shoaling_propagates_west=cases[1][-1]['measured_frequency_s']<0,
        deepening_propagates_east=cases[2][-1]['measured_frequency_s']>0,
        beta_approximation_agrees=all(c[-1]['relative_frequency_error']<.05 for c in cases[1:]),
        energy_error_below_one_percent=all(c[-1]['relative_energy_drift']<.01 for c in cases),
        transport_constraint=all(c[-1]['max_transport_divergence_m_s']<1e-12 for c in cases))
    report=dict(checks={key:bool(v) for key,v in checks.items()},cases=[c[-1] for c in cases],
                note='Planetary beta=0, flat rigid lid throughout. D(y)=H exp[-beta_eff(y-Ly/2)/f]. Both slope signs and a flat control use the same initial transport streamfunction. Nonlinear terms retained at small amplitude.')
    (a.output_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if not a.smoke and not all(checks.values()):raise RuntimeError('Topographic wave validation failed; inspect summary.json.')
    fig,axes=plt.subplots(1,3,figsize=(16,4.2),layout='constrained');images=[];contours=[None]*3
    for ax,c,title in zip(axes,cases,['Flat bottom: stationary','Shoaling north: westward wave','Deepening north: eastward wave']):
        g=c[0];im=ax.imshow(c[3][0]/2e4,origin='lower',extent=(0,g.Lx/1e3,0,g.Ly/1e3),cmap='RdBu_r',vmin=-1,vmax=1,aspect='equal',interpolation='bilinear')
        images.append(im);ax.set(title=title,xlabel='x [km]',ylabel='y [km]')
    fig.colorbar(images[0],ax=axes,label='Transport streamfunction / initial amplitude',shrink=.8)
    title=fig.suptitle('TOPOGRAPHIC ROSSBY WAVES · PLANETARY β = 0',weight='bold',fontsize=15)
    def update(i):
        title.set_text(f'TOPOGRAPHIC ROSSBY WAVES · PLANETARY β = 0 · day {cases[0][2]["time"][i]/DAY:.1f}')
        for j,c in enumerate(cases):
            images[j].set_data(c[3][i]/2e4)
            if contours[j] is not None:contours[j].remove()
            contours[j]=axes[j].contour(c[0].x_c/1e3,c[0].y_c/1e3,c[3][i]/2e4,levels=np.linspace(-1,1,11),colors='k',linewidths=.5,alpha=.4)
    _encode(fig,update,a.render_dir,'eta_19_topographic_rossby',a.frames)
    report.update(fps=10,frame_count=a.frames,color_limits=[-1,1],time_days=(cases[0][2]['time']/DAY).tolist())
    (a.render_dir/'experiment_19_topographic.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
