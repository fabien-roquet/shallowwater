#!/usr/bin/env python3
"""Beta stabilization and wind-generated baroclinic instability in two layers.

No prescribed reference trajectory or velocity relaxation is used. Beta cases
begin in thermal-wind balance. Wind cases begin flat and motionless, with stress
applied exclusively through the model's upper-layer momentum equation.
"""
import argparse
from dataclasses import asdict,replace
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from shallowwater import (
    MultilayerParams,make_grid,compute_multilayer_dt,run_multilayer_model,
    save_multilayer_restart,load_multilayer_restart,multilayer_diagnostics,
    multilayer_energy_budget,multilayer_pv,
)
from shallowwater.multilayer_benchmarks import phillips_initial_state,phillips_reference,interface_mode_amplitude,fit_exponential_growth
from _baroclinic_movies import flow_fields,render_maps,repeat_field,_encode,mean_ape_conversion

DAY=86400.
VELOCITIES=(.025,-.025)


def flat_initial(grid,params):
    return dict(h=np.broadcast_to(np.array(params.H)[:,None,None],(2,grid.Ny,grid.Nx)).copy(),
                u=np.zeros((2,grid.Ny,grid.Nx+1)),v=np.zeros((2,grid.Ny+1,grid.Nx)))


def beta_initial(grid,params,amplitude=1.,waves=2):
    """Same seed in all beta cases, with beta-corrected basic thermal wind.

    d xi_0/dy = f(y) delta_U/g'. The quadratic correction has zero area mean,
    preserving reference layer volumes. Seed velocities are balanced using local
    f at their own faces; background velocities are unchanged across the sweep.
    """
    initial=phillips_initial_state(grid,replace(params,beta=0.),VELOCITIES,
                                   interface_amplitude=amplitude,zonal_mode=waves)
    dy=grid.y_c-params.y0
    correction=.5*params.beta*(VELOCITIES[0]-VELOCITIES[1])/params.reduced_gravities[0]*(dy**2-np.mean(dy**2))
    initial['h'][1]+=correction[:,None];initial['h'][0]-=correction[:,None]
    for k,U in enumerate(VELOCITIES):
        initial['u'][k]=U+(initial['u'][k]-U)*params.f0/(params.f0+params.beta*(grid.y_u[:,None]-params.y0))
        initial['v'][k]*=params.f0/(params.f0+params.beta*(grid.y_v[:,None]-params.y0))
    return initial


def wind_forcing(grid,spec):
    """Broad sinusoidal mean wind, smoothly ramped, with a temporary zero-zonal-mean seed."""
    k=2*np.pi*spec['waves']/grid.Lx
    # Its curl is proportional to cos(kx) sin(pi*y/Ly), the fundamental
    # meridional PV mode. A sin-y stress would seed the opposite symmetry.
    profile=np.sin(np.pi*grid.y_u/grid.Ly)[:,None]
    pattern=np.cos(k*grid.x_u)[None,:]*np.cos(np.pi*grid.y_u/grid.Ly)[:,None]
    def forcing(time,g,p):
        ramp=np.sin(.5*np.pi*np.clip(time/(spec['ramp_days']*DAY),0.,1.))**2
        pulse=np.sin(np.pi*time/(spec['seed_days']*DAY))**2 if 0.<time<spec['seed_days']*DAY else 0.
        return {'taux_u':spec['stress']*ramp*(profile+spec['seed_fraction']*pulse*pattern)}
    return forcing


def physics_fingerprint(name):
    digest=hashlib.sha256()
    for path in sorted((ROOT/'src/shallowwater').glob('*.py')):
        digest.update(path.name.encode());digest.update(path.read_bytes())
    functions=(beta_initial,) if name.startswith('beta') else (flat_initial,wind_forcing)
    for function in functions:digest.update(inspect.getsource(function).encode())
    return digest.hexdigest()


def case_setup(args,name):
    n=12 if args.smoke else args.nx
    if n<12 or n%4:raise ValueError('nx must be >=12 and divisible by four.')
    p=MultilayerParams(H=(500.,500.),densities=(1025.,1027.),Ah=args.viscosity)
    ld=np.sqrt(p.reduced_gravities[0]*250)/p.f0
    grid=make_grid(2*n,3*n//4,4*np.pi*ld/.6,np.pi*ld/.4,periodic_x=True)
    p=replace(p,y0=grid.Ly/2)
    beta_critical=p.f0**2*(VELOCITIES[0]-VELOCITIES[1])/(p.reduced_gravities[0]*500.)
    spec=None
    if name.startswith('beta'):
        factor={'beta_zero':0.,'beta_weak':.5,'beta_strong':1.5}[name]
        p=replace(p,beta=factor*beta_critical)
        initial=beta_initial(grid,p,args.amplitude)
        days=args.beta_days
    else:
        p=replace(p,Ah=args.wind_viscosity,r_bottom=1/(args.drag_days*DAY),linear=(name=='wind_linear'))
        initial=flat_initial(grid,p);days=args.wind_days
        spec=dict(stress=args.stress,ramp_days=args.ramp_days,seed_days=args.seed_days,
                  seed_fraction=args.seed_fraction,waves=2,profile="sin(pi*y/Ly)")
    days=min(days,2.) if args.smoke else days
    frame_days=min(args.frame_days,days/4) if args.smoke else args.frame_days
    intervals=int(round(days/frame_days))
    if intervals<2 or not np.isclose(intervals*frame_days,days):raise ValueError('Durations must be multiples of frame-days.')
    frame=frame_days*DAY
    stride=int(np.ceil(frame/(.6*compute_multilayer_dt(grid,p,initial))))
    config=dict(schema_version=1,physics_fingerprint=physics_fingerprint(name),case=name,parameters=asdict(p),
                grid={k:getattr(grid,k) for k in ('Nx','Ny','Lx','Ly','periodic_x')},simulated_wavelengths=2,
                velocities=VELOCITIES if name.startswith('beta') else (0.,0.),beta_critical_qg=beta_critical,
                beta_factor=p.beta/beta_critical,seed_interface_amplitude=args.amplitude if name.startswith('beta') else 0.,
                wind=spec,frame_seconds=frame,dt=frame/stride,stride=stride)
    return grid,p,initial,days,intervals,json.loads(json.dumps(config))


def background_pv_gradients(grid,params):
    """Analytic basic-state SW PV gradients, before adding the common seed."""
    y=grid.y_c-params.y0;f=params.f0+params.beta*y
    jump=VELOCITIES[0]-VELOCITIES[1];gp=params.reduced_gravities[0]
    xi=jump/gp*(params.f0*y+.5*params.beta*(y*y-np.mean(y*y)))
    h=np.array(params.H)[:,None]+np.stack((-xi,xi))
    hy=np.stack((-jump/gp*f,jump/gp*f))
    return params.beta/h-f[None,:]*hy/h**2


def integrate_case(args,name):
    grid,p,initial,days,intervals,config=case_setup(args,name)
    folder=args.output_dir/name;folder.mkdir(parents=True,exist_ok=True)
    forcing=wind_forcing(grid,config['wind']) if config['wind'] else None
    chunk=max(1,int(round(20*DAY/config['frame_seconds'])))
    pieces=[];restart=None
    for block,start in enumerate(range(0,intervals,chunk)):
        count=min(chunk,intervals-start);stem=folder/f'chunk_{block:03d}'
        history=stem.with_name(stem.name+'_history.npz');checkpoint=stem.with_name(stem.name+'_restart.npz');meta=stem.with_suffix('.json')
        expected=dict(configuration=config,start_frame=start,intervals=count)
        if history.exists() and checkpoint.exists() and meta.exists() and json.loads(meta.read_text())==expected:
            with np.load(history,allow_pickle=False) as saved:part={k:saved[k] for k in saved.files}
            restart=load_multilayer_restart(checkpoint)
        else:
            if args.replot:raise ValueError(f'No compatible numerical cache for {name}, block {block}.')
            out=run_multilayer_model(count*config['frame_seconds'],config['dt'],grid,p,forcing,
                    ic_fn=(lambda g,p:initial) if restart is None else None,restart=restart,save_every=config['stride'])
            times=(start+np.arange(count+1))*config['frame_seconds']
            selected=np.array([np.argmin(abs(out['time']-t)) for t in times])
            if not np.allclose(out['time'][selected],times,rtol=0.,atol=1e-7):raise RuntimeError('Output clock mismatch.')
            part={k:out[k][selected] for k in ('time','h','u','v')}
            part.update({k:v[selected] for k,v in out['diagnostics'].items()})
            restart=out['restart'];save_multilayer_restart(checkpoint,restart)
            np.savez_compressed(history,**part);meta.write_text(json.dumps(expected,indent=2)+'\n')
        pieces.append({k:v if block==0 else v[1:] for k,v in part.items()})
        print(f'{name}: day {restart["time"]/DAY:.1f}, min(h)={part["h"].min():.2f} m',flush=True)
    data={k:np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    diagnostics=[];budgets=[]
    for i,time in enumerate(data['time']):
        state={k:data[k][i] for k in ('h','u','v')}
        diagnostics.append(multilayer_diagnostics(state,grid,p))
        budgets.append(multilayer_energy_budget(state,time,grid,p,forcing))
    series={k:np.asarray([row[k] for row in diagnostics]) for k in diagnostics[0]}
    power={k:np.asarray([row[k] for row in budgets]) for k in budgets[0]}
    work=sum(power[k] for k in ('wind_work','bottom_or_reservoir_drag_work','interfacial_drag_work','viscosity_work','mass_source_work','hook_work'))
    cumulative=lambda a:np.r_[0.,np.cumsum(.5*(a[1:]+a[:-1])*np.diff(data['time']))]
    defect=series['total_energy']-series['total_energy'][0]-cumulative(work)
    amplitude=np.asarray([interface_mode_amplitude(h,grid,zonal_mode=2) for h in data['h']])
    eddy=series['eddy_kinetic_energy']+series['eddy_potential_energy']
    summary=dict(min_thickness_m=float(data['h'].min()),max_eddy_energy_J=float(eddy.max()),
                 initial_eddy_energy_J=float(eddy[0]),final_eddy_energy_J=float(eddy[-1]),
                 max_interface_mode_m=float(abs(amplitude).max()),initial_interface_mode_m=float(abs(amplitude[0])),
                 initial_flow_max_m_s=float(max(abs(data['u'][0]).max(),abs(data['v'][0]).max())),
                 numerical_energy_defect_over_peak_eddy_energy=float(abs(defect).max()/max(eddy.max(),1.)),
                 integrated_wind_work_J=float(cumulative(power['wind_work'])[-1]),
                 numerical_energy_defect_over_wind_work=float(abs(defect).max()/max(abs(cumulative(power['wind_work'])).max(),1.)),
                 max_transport_divergence_m_s=float(data['transport_divergence_max'].max()),
                 max_layer_volume_relative_error=float(abs(series['layer_volume']/series['layer_volume'][0]-1).max()))
    if days>=60:
        fit=fit_exponential_growth(data['time'],amplitude,start=10*DAY,stop=50*DAY) if name.startswith('beta') else None
        if fit:summary['early_growth_fit']=fit
    np.savez_compressed(folder/'diagnostics.npz',time=data['time'],amplitude=amplitude,energy_defect=defect,
                         **series,**{'power_'+k:v for k,v in power.items()})
    (folder/'summary.json').write_text(json.dumps(dict(configuration=config,summary=summary),indent=2)+'\n')
    print(name,json.dumps(summary),flush=True)
    return grid,p,data,config,series,power,summary


def render_beta(args,cases):
    grid=cases[0][0];days=cases[0][2]['time']/DAY
    fields=[]
    for _,_,data,_,_,_,_ in cases:
        interface=data['h'][:,1]-data['h'][:,1].mean(axis=-1,keepdims=True)
        fields.append(repeat_field(interface,args.display_repeats))
    limit=max(1.,5*np.ceil(np.percentile(abs(np.asarray(fields)),99.8)/5))
    fig=plt.figure(figsize=(14,9.3),dpi=100)
    fig.text(.07,.96,'BETA STABILIZATION OF BAROCLINIC INSTABILITY',weight='bold',fontsize=18)
    clock=fig.text(.925,.925,'',ha='right',fontsize=13)
    fig.text(.07,.925,'Identical vertical shear and initial seed · full nonlinear SW · interface departure from zonal mean',fontsize=10)
    images=[];axes=[];contours=[None]*3
    width=.81;height=width*14/(grid.Lx*args.display_repeats/grid.Ly)/9.3
    for j,bottom in enumerate((.66,.385,.11)):
        ax=fig.add_axes((.07,bottom,width,height));axes.append(ax)
        im=ax.imshow(fields[j][0],origin='lower',extent=(0,grid.Lx*args.display_repeats/1e3,0,grid.Ly/1e3),
                      cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='bilinear',aspect='equal');images.append(im)
        cfg=cases[j][3]
        ax.set(title=f'β / βcrit = {cfg["beta_factor"]:g}    (β = {cfg["parameters"]["beta"]:.2e} m⁻¹ s⁻¹)',ylabel='y [km]')
        if j==2:ax.set_xlabel('x [km]')
        else:ax.tick_params(labelbottom=False)
        for seam in range(1,args.display_repeats):ax.axvline(seam*grid.Lx/1e3,color='.4',ls='--',lw=.6)
    cax=fig.add_axes((.91,.20,.012,.59));fig.colorbar(images[0],cax=cax,label='Interface perturbation [m]')
    fig.text(.07,.035,'βcrit = f₀² ΔU / (g′ H), a QG reference. Two simulated wavelengths repeated twice; identical plot scale.',fontsize=10,color='.3')
    x=(np.arange(grid.Nx*args.display_repeats)+.5)*grid.dx/1e3;y=grid.y_c/1e3
    def update(i):
        clock.set_text(f't = {days[i]:.1f} days')
        for j,(im,ax) in enumerate(zip(images,axes)):
            im.set_data(fields[j][i])
            if contours[j] is not None:contours[j].remove()
            contours[j]=ax.contour(x,y,fields[j][i],levels=[-10,-5,-1,0,1,5,10],colors='k',linewidths=.5,alpha=.45)
    _encode(fig,update,args.render_dir,'eta_17_beta_stabilization',len(days))
    (args.render_dir/'experiment_17_beta_movie.json').write_text(json.dumps(dict(
        cases=[c[3] for c in cases],time_days=days.tolist(),color_limits_m=[-limit,limit],
        frame_count=len(days),fps=10,display_repeats=args.display_repeats),indent=2)+'\n')


def beta_validation(args,cases):
    grid,p=cases[0][:2];critical=cases[0][3]['beta_critical_qg']
    report=[]
    for g,params,data,cfg,series,power,summary in cases:
        reference=phillips_reference(params,4*np.pi/g.Lx,np.pi/g.Ly,VELOCITIES)
        gradient=background_pv_gradients(g,params)
        entry=dict(configuration=cfg,summary=summary,
                   qg_growth_rate_s=reference['growth_rate'],
                   initial_pv_gradient_min=gradient.min(axis=1).tolist(),initial_pv_gradient_max=gradient.max(axis=1).tolist(),
                   maximum_eddy_energy_gain=summary['max_eddy_energy_J']/summary['initial_eddy_energy_J'],
                   maximum_interface_mode_gain=summary['max_interface_mode_m']/summary['initial_interface_mode_m'])
        report.append(entry)
    checks=dict(zero_beta_grows=report[0]['maximum_eddy_energy_gain']>50.,
                weaker_beta_slows_early_growth=report[1]['summary'].get('early_growth_fit',{}).get('growth_rate',0)<report[0]['summary'].get('early_growth_fit',{}).get('growth_rate',0),
                strong_beta_bounded=report[2]['maximum_eddy_energy_gain']<5.,
                strong_beta_no_pv_gradient_reversal=min(report[2]['initial_pv_gradient_min'])>0.,
                positive_layers=all(r['summary']['min_thickness_m']>400. for r in report),
                energy_error_below_three_percent=all(r['summary']['numerical_energy_defect_over_peak_eddy_energy']<.03 for r in report))
    result=dict(beta_critical_qg=critical,checks=checks,cases=report,
                interpretation='Strong beta supports bounded propagating perturbations; stabilization does not imply a motionless field.')
    (args.render_dir/'experiment_17_beta_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    colors=['#1764ab','#d95f02','#238b45']
    for i,(_,params,data,cfg,series,_,summary) in enumerate(cases):
        eddy=series['eddy_kinetic_energy']+series['eddy_potential_energy']
        axes[0].semilogy(data['time']/DAY,eddy/eddy[0],label=f'β/βcrit={cfg["beta_factor"]:g}',color=colors[i])
        gradient=background_pv_gradients(grid,params)*1e13
        for layer,style in [(0,'-'),(1,'--')]:axes[2].plot(gradient[layer],grid.y_c/1e3,color=colors[i],ls=style)
    factors=np.linspace(0,1.8,100)
    rates=[phillips_reference(replace(p,beta=b*critical),4*np.pi/grid.Lx,np.pi/grid.Ly,VELOCITIES)['growth_rate']*DAY for b in factors]
    axes[1].plot(factors,rates,'k-',label='QG prediction')
    for entry in report[:2]:
        if 'early_growth_fit' not in entry['summary']:continue
        axes[1].plot(entry['configuration']['beta_factor'],entry['summary']['early_growth_fit']['growth_rate']*DAY,'o',color=colors[report.index(entry)],label='SW early growth' if entry is report[0] else None)
    axes[0].set(xlabel='Time [days]',ylabel='Eddy energy / initial',title='Nonlinear SW: beta stabilization');axes[0].legend(fontsize=8)
    axes[1].set(xlabel='β / βcrit',ylabel='Amplitude growth rate [day⁻¹]',title='Independent QG comparison');axes[1].legend(fontsize=8)
    axes[2].axvline(0,color='k',lw=.8);axes[2].set(xlabel='PV gradient [10⁻¹³ m⁻² s⁻¹]',ylabel='y [km]',title='Solid: upper layer; dashed: lower')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(args.render_dir/'experiment_17_beta_diagnostics.png',dpi=150);plt.close(fig)
    if not args.smoke and not all(checks.values()):raise RuntimeError('Beta comparison failed quantitative checks; inspect its validation report.')
    return result


def render_wind(args,case):
    grid,p,data,cfg,series,power,summary=case
    # Keep numerical snapshots for budgets; show a uniform three-day cadence
    # in the long spin-up movie (1.5-day default history spacing).
    stride=1 if args.smoke else 2
    indices=np.unique(np.r_[np.arange(0,len(data['time']),stride),len(data['time'])-1])
    data={k:v[indices] for k,v in data.items()}
    cfg=dict(cfg,render_snapshot_stride=stride)
    flow=flow_fields(grid,p,data)
    folder=args.output_dir/'wind_nonlinear'
    fake=argparse.Namespace(output_dir=folder,render_dir=args.render_dir,display_repeats=args.display_repeats,case='wind')
    render_maps(fake,grid,p,data,cfg,flow,stem='eta_17_wind_driven',title='WIND-DRIVEN BAROCLINIC INSTABILITY',metadata_stem='experiment_17_wind')


def spectral_tail_fraction(field):
    eddy=field-field.mean(axis=-1,keepdims=True)
    reflected=np.concatenate((eddy,eddy[::-1]),axis=0)
    power=abs(np.fft.fft2(reflected))**2
    ky=np.fft.fftfreq(reflected.shape[0]);kx=np.fft.fftfreq(reflected.shape[1])
    tail=(abs(ky[:,None])>=1/3)|(abs(kx[None,:])>=1/3)
    return float(power[tail].sum()/max(power.sum(),np.finfo(float).tiny))


def wind_validation(args,nonlinear,linear):
    g,p,data,cfg,series,power,summary=nonlinear
    conversion=mean_ape_conversion(g,p,data)
    t=data['time']/DAY
    eddy=series['eddy_kinetic_energy']+series['eddy_potential_energy']
    control=linear[4]['eddy_kinetic_energy']+linear[4]['eddy_potential_energy']
    seed_end=cfg['wind']['seed_days']
    seed=min(int(np.searchsorted(t,seed_end)),len(t)-1)
    peak=int(np.argmax(eddy))
    transfer=conversion['eddy_transport_power']
    tails=[]
    for i in range(len(t)):
        q=multilayer_pv({k:data[k][i] for k in ('h','u','v')},g,p)
        tails.append(max(spectral_tail_fraction(qj) for qj in q))
    # Relative spectral fractions are ill-conditioned for the sub-millimetre
    # forced spin-up seed; retain that raw maximum but gate resolved eddies.
    active_tail=float(np.max(np.asarray(tails)[eddy>=1e-4*max(eddy.max(),1.)])) if np.any(eddy>=1e-4*max(eddy.max(),1.)) else float(max(tails))
    ape_release=-float(np.sum(.5*(transfer[seed+1:peak+1]+transfer[seed:peak])*np.diff(data['time'][seed:peak+1]))) if peak>seed else 0.
    checks=dict(starts_flat_and_motionless=bool(np.all(data['h'][0]==500.) and summary['initial_flow_max_m_s']==0.),
        grows_after_seed_removed=bool(eddy.max()>100*max(eddy[seed],1.) and t[peak]>seed_end+50),
        exceeds_linear_control=bool(eddy.max()>100*max(control.max(),1.)),
        positive_wind_input=summary['integrated_wind_work_J']>0.,
        active_eddy_pv_spectral_tail_below_one_percent=active_tail<.01,
        eddies_extract_mean_ape=bool(ape_release>0.),
        layers_remain_positive=summary['min_thickness_m']>100.,
        wind_energy_budget_error_below_three_percent=summary['numerical_energy_defect_over_wind_work']<.03)
    report=dict(checks=checks,nonlinear=summary,linear=linear[-1],
        eddy_amplification_after_seed=float(eddy.max()/max(eddy[seed],1.)),
        peak_eddy_to_linear_control=float(eddy.max()/max(control.max(),1.)),
        peak_eddy_day=float(t[peak]),max_active_pv_spectral_tail_fraction=active_tail,active_eddy_energy_threshold_fraction=1e-4,mean_ape_released_by_eddies_until_peak_J=ape_release,max_pv_spectral_tail_fraction=float(max(tails)),
        pv_spectral_tail_at_peak_eddy_energy=float(tails[peak]),minimum_mean_ape_eddy_transport_W=float(transfer.min()),
        note='Exactly flat/resting initial state. A 1% zero-mean wind seed is switched off after ten days. Thereafter the wind is steady and zonally uniform, with a sinusoidal meridional profile. Linear means linearized about rest, not about the evolving wind-driven current. Energy is integrated over the physical domain, not its display copies. For the nearly eddy-free control use wind-work normalization for energy error.')
    (args.render_dir/'experiment_17_wind_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(args.output_dir/'wind_nonlinear'/'mean_ape_conversion.npz',time=data['time'],**conversion)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    axes[0].semilogy(t,np.maximum(eddy,1),label='Full nonlinear SW')
    axes[0].semilogy(t,np.maximum(control,1),label='Linear about rest')
    axes[0].axvline(seed_end,color='gray',ls=':',label='Wind seed ends')
    axes[0].set(xlabel='Time [days]',ylabel='Eddy energy [J]',title='Eddy growth after wind builds the jet');axes[0].legend(fontsize=8)
    for key,label in [('mean_potential_energy','Mean APE'),('eddy_potential_energy','Eddy APE'),('eddy_kinetic_energy','Eddy KE')]:
        axes[1].plot(t,series[key]/1e14,label=label)
    axes[1].set(xlabel='Time [days]',ylabel='Energy [10¹⁴ J]',title='Wind builds the energy reservoir');axes[1].legend(fontsize=8)
    axes[2].plot(t,transfer/1e7);axes[2].axhline(0,color='k',lw=.6)
    axes[2].set(xlabel='Time [days]',ylabel='Mean APE tendency [10⁷ W]',title='Eddy transport: negative releases APE')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(args.render_dir/'experiment_17_wind_diagnostics.png',dpi=150);plt.close(fig)
    if not args.smoke and not all(checks.values()):raise RuntimeError('Wind experiment failed quantitative checks; inspect its validation report.')
    return report


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('all','beta','beta_zero','beta_weak','beta_strong','wind','wind_nonlinear','wind_linear'),default='all')
    p.add_argument('--nx',type=int,default=32,help='Cells per wavelength; Ny=3*nx/4.')
    p.add_argument('--beta-days',type=float,default=180.);p.add_argument('--wind-days',type=float,default=600.)
    p.add_argument('--frame-days',type=float,default=1.5);p.add_argument('--amplitude',type=float,default=1.)
    p.add_argument('--wind-viscosity',type=float,default=50.,help='Wind-case lateral viscosity [m2/s].')
    p.add_argument('--viscosity',type=float,default=2.,help='Beta-case lateral viscosity [m2/s].');p.add_argument('--stress',type=float,default=.01)
    p.add_argument('--drag-days',type=float,default=50.);p.add_argument('--ramp-days',type=float,default=20.)
    p.add_argument('--seed-days',type=float,default=10.);p.add_argument('--seed-fraction',type=float,default=.01)
    p.add_argument('--display-repeats',type=int,default=2);p.add_argument('--smoke',action='store_true');p.add_argument('--replot',action='store_true')
    p.add_argument('--diagnostics-only',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'animations/experiment_17')
    p.add_argument('--render-dir',type=Path,default=ROOT/'animations')
    return p


def main(args):
    args.render_dir.mkdir(parents=True,exist_ok=True)
    names=(['beta_zero','beta_weak','beta_strong','wind_nonlinear','wind_linear'] if args.case=='all' else
           ['beta_zero','beta_weak','beta_strong'] if args.case=='beta' else
           ['wind_nonlinear','wind_linear'] if args.case=='wind' else [args.case])
    cases={name:integrate_case(args,name) for name in names}
    if 'wind_nonlinear' in cases and 'wind_linear' in cases:
        wind_validation(args,cases['wind_nonlinear'],cases['wind_linear'])
    if not args.diagnostics_only:
        if all(n in cases for n in ('beta_zero','beta_weak','beta_strong')):
            ordered=[cases[n] for n in ('beta_zero','beta_weak','beta_strong')]
            beta_validation(args,ordered);render_beta(args,ordered)
        if 'wind_nonlinear' in cases:render_wind(args,cases['wind_nonlinear'])
    return cases


if __name__=='__main__':main(parser().parse_args())
