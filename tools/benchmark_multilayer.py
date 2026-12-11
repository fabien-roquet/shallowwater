#!/usr/bin/env python3
"""Reproducible layered-runner timing; excludes import/JIT warm-up."""
import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import platform
from datetime import datetime,timezone
import sys
import time
import tracemalloc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from shallowwater import MultilayerParams,make_grid,compute_multilayer_dt,run_multilayer_model,backend_info,reference_layer_thicknesses


def benchmark(n,nx,steps,repeats,profile=False,memory=False,surface='rigid',boundary='solid',relief=0.):
    g=make_grid(nx,nx//2,800e3,400e3,periodic_x=True)
    bottom=None
    if relief:
        x,y=np.meshgrid(g.x_c,g.y_c);bottom=500.*relief*np.cos(2*np.pi*x/g.Lx)*np.cos(np.pi*y/g.Ly)
    p=MultilayerParams(H=(500.,)*n,densities=tuple(1025.+2*k for k in range(n)),Ah=10.,
        rigid_lid=surface=='rigid',lower_boundary=boundary,reservoir_density=1025.+2*n if boundary=='reservoir' else None,bottom_height=bottom)
    def initial(g,p):
        x,y=np.meshgrid(g.x_c,g.y_c)
        a=np.cos(2*np.pi*x/g.Lx)*np.cos(np.pi*y/g.Ly)
        h=reference_layer_thicknesses(p,g)
        if n>1:h[0]-=a;h[-1]+=a
        u=np.zeros((n,g.Ny,g.Nx+1));v=np.zeros((n,g.Ny+1,g.Nx));u[0]=.01
        return dict(h=h,u=u,v=v)
    dt=.5*compute_multilayer_dt(g,p,initial(g,p))
    run=lambda:run_multilayer_model(steps*dt,dt,g,p,ic_fn=initial,save_every=steps)
    run_multilayer_model(dt,dt,g,p,ic_fn=initial,save_every=1)
    times=[]
    for _ in range(repeats):
        start=time.perf_counter();out=run();times.append(time.perf_counter()-start)
    result=dict(layers=n,surface=surface,lower_boundary=boundary,relief_fraction=relief,Nx=nx,Ny=g.Ny,steps=steps,dt=dt,seconds=times,median_seconds=float(np.median(times)),
                seconds_per_step=float(np.median(times)/steps),history_bytes=sum(out[k].nbytes for k in ('h','u','v')))
    if profile:
        prof=cProfile.Profile();prof.runcall(run)
        stream=io.StringIO();pstats.Stats(prof,stream=stream).sort_stats('cumulative').print_stats(30)
        result['profile']=stream.getvalue()
    if memory:
        tracemalloc.start();run();result['python_peak_bytes']=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layers',type=int,nargs='+',default=[2,5])
    p.add_argument('--nx',type=int,default=64);p.add_argument('--steps',type=int,default=200)
    p.add_argument('--surface',choices=('rigid','free'),default='rigid');p.add_argument('--boundary',choices=('solid','reservoir'),default='solid')
    p.add_argument('--relief',type=float,default=0.,help='Bottom relief amplitude / lowest reference thickness.')
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--profile',action='store_true');p.add_argument('--memory',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'animations/m6_validation/performance.json');a=p.parse_args()
    report=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),machine=platform.machine(),backend=backend_info(),numpy_version=np.__version__,python=sys.version,cases=[])
    for n in a.layers:
        r=benchmark(n,a.nx,a.steps,a.repeats,a.profile,a.memory,a.surface,a.boundary,a.relief);report['cases'].append(r)
        print(n,r['median_seconds'],flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
