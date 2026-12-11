#!/usr/bin/env python3
"""Vertical-mode examples with N or N+1/2 active layers, rigid lid by default."""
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
from shallowwater import (MultilayerParams,make_grid,multilayer_normal_modes,modal_initial_state,
    compute_multilayer_dt,run_multilayer_model,multilayer_diagnostics,save_multilayer_restart)
from shallowwater.multilayer import layer_elevations
from _baroclinic_movies import _encode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layers',type=int,default=3);p.add_argument('--boundary',choices=('solid','reservoir'),default='solid')
    p.add_argument('--surface',choices=('rigid','free'),default='rigid');p.add_argument('--mode',type=int,default=0)
    p.add_argument('--linear',action='store_true');p.add_argument('--amplitude',type=float,default=3.)
    p.add_argument('--nx',type=int,default=48);p.add_argument('--frames',type=int,default=121);p.add_argument('--periods',type=float,default=1.)
    p.add_argument('--exaggeration',type=float,default=20.);p.add_argument('--replot',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'animations/m6_validation/modes');p.add_argument('--render-dir',type=Path,default=ROOT/'animations');a=p.parse_args()
    if a.smoke:a.nx=16;a.frames=5;a.periods=.05
    if a.layers<1 or a.frames<2 or a.periods<=0:raise ValueError('Use positive layers/periods and at least two frames.')
    n=a.layers;g=make_grid(a.nx,8,400e3,200e3,periodic_x=True)
    params=MultilayerParams(H=tuple(200.+100*k for k in range(n)),densities=tuple(1025.+2*k for k in range(n)),
        lower_boundary=a.boundary,reservoir_density=1025.+2*n if a.boundary=='reservoir' else None,
        rigid_lid=a.surface=='rigid',f0=0.,linear=a.linear)
    state=modal_initial_state(g,params,a.mode,amplitude=a.amplitude);modes=multilayer_normal_modes(params)
    speed=modes['speeds'][a.mode];k=2*np.pi/g.Lx;omega=speed*2*np.sin(k*g.dx/2)/g.dx
    duration=a.periods*2*np.pi/omega;stride=max(1,int(np.ceil(duration/(a.frames-1)/(.5*compute_multilayer_dt(g,params,state)))))
    dt=duration/((a.frames-1)*stride)
    stem=f'eta_18_{n}{"p5" if a.boundary=="reservoir" else ""}_layers'+('_free' if a.surface=='free' else '')
    folder=a.output_dir/stem;folder.mkdir(parents=True,exist_ok=True);a.render_dir.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py')):fingerprint.update(path.read_bytes())
    cfg=json.loads(json.dumps(dict(parameters=asdict(params),mode=a.mode,amplitude=a.amplitude,nx=a.nx,frames=a.frames,
                                  periods=a.periods,dt=dt,physics_fingerprint=fingerprint.hexdigest())))
    meta=folder/'configuration.json';cache=folder/'history.npz'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())==cfg:
        with np.load(cache,allow_pickle=False) as d:data={key:d[key] for key in d.files}
    else:
        if a.replot:raise ValueError('No matching mode cache.')
        out=run_multilayer_model(duration,dt,g,params,ic_fn=lambda g,p:state,save_every=stride)
        wanted=np.linspace(0,duration,a.frames);index=[np.argmin(abs(out['time']-t)) for t in wanted]
        data={key:out[key][index] for key in ('time','h','u','v')}
        np.savez_compressed(cache,**data);save_multilayer_restart(folder/'restart.npz',out['restart']);meta.write_text(json.dumps(cfg,indent=2)+'\n')
    z=np.asarray([layer_elevations(h,params) for h in data['h']]);ref=-np.r_[0.,np.cumsum(params.H)]
    interface=1 if n==1 else max(1,n//2)
    field=z[:,interface]-ref[interface];limit=max(.1,float(np.ceil(abs(field).max()*10)/10))
    section=ref[None,:,None]+a.exaggeration*(z[:,:,g.Ny//2]-ref[None,:,None])
    fig=plt.figure(figsize=(12,10.2),dpi=100)
    ax=fig.add_axes((.09,.45,.79,.46));cax=fig.add_axes((.90,.45,.015,.46));sx=fig.add_axes((.09,.09,.79,.25))
    im=ax.imshow(field[0],origin='lower',extent=(0,g.Lx/1e3,0,g.Ly/1e3),aspect='equal',interpolation='bilinear',cmap='RdBu_r',vmin=-limit,vmax=limit)
    fig.colorbar(im,cax=cax,label='Interface displacement [m]');ax.set(xlabel='x [km]',ylabel='y [km]',title=f'Interface {interface} displacement')
    ymin=float(min(section.min()-50.,ref[-1]-100.));ymax=max(50.,float(section.max()+30.))
    sx.set(xlim=(0,g.Lx/1e3),ylim=(ymin,ymax),xlabel='x [km]',ylabel='z [m]',title=f'Vertical section · interface relief ×{a.exaggeration:g}')
    for level in ref:sx.axhline(level,color='.7',ls=':',lw=.6)
    lines=[sx.plot(g.x_c/1e3,section[0,j],color='.15',lw=1.)[0] for j in range(n+1)];fills=[]
    title=fig.text(.09,.965,'',weight='bold',fontsize=15)
    kind=f'{n}'+('.5' if a.boundary=='reservoir' else '')
    fig.text(.09,.025,f'{kind} layers = {n} active'+(' + inactive deep reservoir' if a.boundary=='reservoir' else ' over a solid bottom')+
        f' · {a.surface} surface · '+('linear about rest' if a.linear else 'full nonlinear SW')+f' · f = 0 · c = {speed:.3f} m/s',fontsize=10)
    colors=plt.get_cmap('Blues')(np.linspace(.25,.8,n))
    def update(i):
        nonlocal fills
        title.set_text(f'{kind} LAYERS: A PROPAGATING VERTICAL MODE · day {data["time"][i]/86400:.2f}')
        im.set_data(field[i])
        for fill in fills:fill.remove()
        fills=[]
        for j in range(n):fills.append(sx.fill_between(g.x_c/1e3,section[i,j+1],section[i,j],color=colors[j]))
        fills.append(sx.fill_between(g.x_c/1e3,ymin,section[i,-1],color='.75' if a.boundary=='reservoir' else '.35'))
        for j,line in enumerate(lines):line.set_ydata(section[i,j])
    _encode(fig,update,a.render_dir,stem,len(data['time']))
    diagnostics=[multilayer_diagnostics({key:data[key][i] for key in ('h','u','v')},g,params) for i in range(len(data['time']))]
    energy=np.array([d['total_energy'] for d in diagnostics]);volume=np.array([d['layer_volume'] for d in diagnostics])
    summary=dict(configuration=cfg,speed_m_s=float(speed),max_energy_relative_drift=float(abs(energy/energy[0]-1).max()),
        max_volume_relative_drift=float(abs(volume/volume[0]-1).max()),minimum_thickness_m=float(data['h'].min()),
        color_limits_m=[-limit,limit],vertical_exaggeration=a.exaggeration,fps=10,frame_count=len(data['time']))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (a.render_dir/(stem+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(stem,json.dumps(summary),flush=True)

if __name__=='__main__':main()
