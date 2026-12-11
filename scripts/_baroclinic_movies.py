"""Views of the same experiment-16 history; periodic copies are display only."""
import json
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from shallowwater import channel
from shallowwater.multilayer import pressure_coupling
from _surface_raster import paint_surface

DAY=86400.


def repeat_field(field,copies):
    """Repeat cell-centred data along x without modifying the physical history."""
    if not isinstance(copies,(int,np.integer)) or copies<1:
        raise ValueError('Use a positive integer number of display copies.')
    return np.tile(field,(1,)*(np.ndim(field)-1)+(copies,))


def flow_fields(grid,params,data):
    """Relative curl, mass-weighted barotropic streamfunction and kinetic energy.

    Corner psi satisfies u_BT=-d_y psi, v_BT=d_x psi. It is returned at cell
    centres with a zero spatial-mean gauge. The depth integral obeys the lid
    transport constraint; no independent barotropic integration is introduced.
    """
    vort=[];psi=[];kinetic=[]
    wu=np.ones((grid.Ny,grid.Nx+1));wu[:,[0,-1]]=.5
    wv=np.ones((grid.Ny+1,grid.Nx));wv[[0,-1],:]=.5
    for h,u,v in zip(data['h'],data['u'],data['v']):
        hu=np.stack([channel.avg_center_to_u(hi) for hi in h])
        hv=np.stack([channel.avg_center_to_v(hi) for hi in h])
        ub=(hu*u).sum(axis=0)/hu.sum(axis=0)
        vb=(hv*v).sum(axis=0)/hv.sum(axis=0)
        corners=np.vstack((np.zeros((1,grid.Nx+1)),-grid.dy*np.cumsum(ub,axis=0)))
        reconstruction=np.diff(corners,axis=1)/grid.dx
        if not np.allclose(reconstruction,vb,rtol=0.,atol=2e-10):
            raise ValueError('Barotropic transport does not admit the expected channel streamfunction.')
        centred=.25*(corners[:-1,:-1]+corners[1:,:-1]+corners[:-1,1:]+corners[1:,1:])
        psi.append(centred-centred.mean())
        vort.append(np.stack([channel.curl_on_center(ui,vi,grid.dx,grid.dy) for ui,vi in zip(u,v)]))
        kinetic.append(.5*params.rho0*grid.dx*grid.dy*((wu*hu.sum(axis=0)*ub**2).sum()+(wv*hv.sum(axis=0)*vb**2).sum()))
    return dict(relative_vorticity=np.asarray(vort),barotropic_streamfunction=np.asarray(psi),
                barotropic_kinetic_energy=np.asarray(kinetic))


def mean_ape_conversion(grid,params,data):
    """Exact zonal-mean PE tendency from mean and eddy meridional mass fluxes.

    No normal mass flux crosses the walls. Positive power means the zonal-mean
    interface profile is being rebuilt. Units W, integrated over the simulated
    domain only; visual repetition has no effect on these budgets.
    """
    mean=[];eddy=[]
    matrix=pressure_coupling(params)
    for h,v in zip(data['h'],data['v']):
        phi=np.einsum('ij,jy->iy',matrix,h.mean(axis=-1)-np.asarray(params.H)[:,None])
        mean_power=eddy_power=0.
        for k in range(params.n_layers):
            hf=channel.avg_center_to_v(h[k]);vm=v[k].mean(axis=-1)
            flux=(hf*v[k]).mean(axis=-1)
            mean_flux=hf.mean(axis=-1)*vm
            eddy_flux=flux-mean_flux
            mean_power-=float(np.sum(phi[k]*np.diff(mean_flux)/grid.dy))
            eddy_power-=float(np.sum(phi[k]*np.diff(eddy_flux)/grid.dy))
        factor=params.rho0*grid.Lx*grid.dy
        mean.append(mean_power*factor);eddy.append(eddy_power*factor)
    return dict(mean_transport_power=np.asarray(mean),eddy_transport_power=np.asarray(eddy),
                mean_ape_power=np.asarray(mean)+np.asarray(eddy))


def ape_rebound_report(data,series,conversion):
    minimum=int(np.argmin(series['mean_potential_energy']))
    time=data['time'][minimum:]
    integrals={}
    for key,value in conversion.items():
        value=value[minimum:]
        integrals[key]=float(np.sum(.5*(value[1:]+value[:-1])*np.diff(time)))
    report=dict(minimum_time_days=float(data['time'][minimum]/DAY),
                minimum_mean_ape_J=float(series['mean_potential_energy'][minimum]),
                final_mean_ape_J=float(series['mean_potential_energy'][-1]),
                rebound_J=float(series['mean_potential_energy'][-1]-series['mean_potential_energy'][minimum]),
                integrated_transport_powers_J=integrals,
                wall_normal_velocity_max_m_s=float(np.max(abs(data['v'][...,[0,-1],:]))),
                interpretation='Interior meridional thickness transport rebuilds the mean interface slope; this budget does not isolate wall influence on the oscillation.')
    if 'h' in data:
        contrast=data['h'][:,1,-1,:].mean(axis=-1)-data['h'][:,1,0,:].mean(axis=-1)
        report.update(initial_north_minus_south_interface_m=float(contrast[0]),
                      final_north_minus_south_interface_m=float(contrast[-1]))
    return report


class Movie:
    """Stream frames to ffmpeg; avoid retaining a whole high-resolution GIF in RAM."""
    def __init__(self,folder,stem,size):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.stem=stem;self.pending=self.folder/(stem+'_pending.gif')
        self.log=(self.folder/(stem+'_ffmpeg.log')).open('wb')
        self.process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo',
            '-pix_fmt','rgb24','-s',f'{size[0]}x{size[1]}','-r','10','-i','-',
            '-vf','split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1:dither=sierra2_4a',
            '-loop','0',str(self.pending)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.log)

    def frame(self,rgb,index,last=False):
        from PIL import Image
        if index==0:Image.fromarray(rgb).save(self.folder/(self.stem+'_initial.png'))
        if last:Image.fromarray(rgb).save(self.folder/(self.stem+'_final.png'))
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())
        if index%50==0:print(f'{self.stem}: frame {index}',flush=True)

    def close(self):
        self.process.stdin.close();status=self.process.wait();self.log.close()
        if status:raise RuntimeError(f'ffmpeg failed for {self.stem}.')
        self.pending.replace(self.folder/(self.stem+'.gif'))

    def abort(self):
        if self.process.poll() is None:self.process.kill();self.process.wait()
        self.log.close()


def _encode(fig,update,folder,stem,count):
    fig.canvas.draw();movie=Movie(folder,stem,fig.canvas.get_width_height())
    try:
        for i in range(count):
            update(i);fig.canvas.draw()
            movie.frame(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy(),i,i==count-1)
        movie.close()
    except BaseException:movie.abort();raise
    finally:plt.close(fig)


def _limit(field,step):
    return max(step,float(step*np.ceil(np.percentile(abs(field),99.8)/step)))


def _suffix(args):
    return '_no_shear' if args.case=='no-shear' else ''


def _metadata(args,grid,data,config,kind,**extra):
    return dict(view=kind,configuration=config,source_directory=str(args.output_dir.resolve()),
                simulated_wavelengths=config.get('simulated_wavelengths',1),display_repeats=args.display_repeats,
                simulated_domain_km=[grid.Lx/1e3,grid.Ly/1e3],
                display_domain_km=[grid.Lx*args.display_repeats/1e3,grid.Ly/1e3],
                time_days=(data['time']/DAY).tolist(),fps=10,frame_count=len(data['time']),
                arrows=False,energy_domain='simulated domain; display copies do not multiply energies',**extra)


def render_maps(args,grid,params,data,config,flow,*,stem=None,title='BAROCLINIC INSTABILITY',metadata_stem=None):
    folder=args.render_dir or args.output_dir;copies=args.display_repeats
    suffix=_suffix(args)
    fields=[repeat_field(data['h'][:,1]-params.H[1],copies),
            repeat_field(flow['relative_vorticity'][:,0]/params.f0,copies),
            repeat_field(flow['relative_vorticity'][:,1]/params.f0,copies),
            repeat_field(flow['barotropic_streamfunction']/1e3,copies)]
    height_limit=_limit(fields[0],1.);vort_limit=_limit(np.asarray(fields[1:3]),.005);psi_limit=_limit(fields[3],.1)
    limits=[height_limit,vort_limit,vort_limit,psi_limit]
    titles=['Internal-interface displacement','Upper-layer relative vorticity','Lower-layer relative vorticity',
            'Barotropic streamfunction — transport-weighted depth-mean flow']
    labels=['ξ [m]','ζ / f','ζ / f','ΨBT [10³ m²/s]']
    fig=plt.figure(figsize=(14,11.5),dpi=100)
    fig.text(.075,.965,title,fontsize=20,weight='bold')
    clock=fig.text(.925,.965,'',fontsize=15,ha='right')
    fig.text(.075,.935,f'{config.get("simulated_wavelengths",1)} simulated wavelengths × {copies} periodic display copies · rigid lid · full nonlinear SW',fontsize=11)
    extent=(0,grid.Lx*copies/1e3,0,grid.Ly/1e3)
    x=(np.arange(grid.Nx*copies)+.5)*grid.dx/1e3;y=grid.y_c/1e3
    ratio=extent[1]/extent[3];height=.8*14/ratio/11.5
    height=min(height,.183)
    images=[];axes=[];contours=[None]*4;levels=[]
    for j,bottom in enumerate((.72,.50,.28,.06)):
        ax=fig.add_axes((.075,bottom,.80,height));cax=fig.add_axes((.89,bottom,.012,height))
        cmap='PuOr_r' if j==3 else 'RdBu_r'
        im=ax.imshow(fields[j][0],origin='lower',extent=extent,vmin=-limits[j],vmax=limits[j],
                      cmap=cmap,interpolation='bilinear',aspect='equal')
        fig.colorbar(im,cax=cax,label=labels[j]);ax.set(title=titles[j],ylabel='y [km]')
        if j==3:ax.set_xlabel('x [km]')
        else:ax.tick_params(labelbottom=False)
        for seam in range(1,copies):ax.axvline(seam*grid.Lx/1e3,color='.3',ls='--',lw=.6,alpha=.5)
        axes.append(ax);images.append(im);levels.append(np.linspace(-limits[j],limits[j],11))
    fig.text(.075,.014,'Dashed vertical line: periodic simulation seam. Streamfunction contours show barotropic circulation. No current arrows.',fontsize=10,color='.3')
    def update(i):
        clock.set_text(f't = {data["time"][i]/DAY:.1f} days')
        for j,(ax,im,field) in enumerate(zip(axes,images,fields)):
            im.set_data(field[i])
            if contours[j] is not None:contours[j].remove()
            contours[j]=ax.contour(x,y,field[i],levels=levels[j],colors='k',linewidths=.45,alpha=.4)
    _encode(fig,update,folder,stem or 'eta_16_baroclinic_instability'+suffix,len(data['time']))
    meta=_metadata(args,grid,data,config,'maps',color_limits=dict(interface_m=[-height_limit,height_limit],
            relative_vorticity_over_f=[-vort_limit,vort_limit],barotropic_streamfunction_1e3_m2_s=[-psi_limit,psi_limit]),
            fixed_axes=True,panels=titles)
    meta_stem=metadata_stem or f'experiment_16{suffix}'
    (Path(folder)/(meta_stem+'_maps.json')).write_text(json.dumps(meta,indent=2)+'\n')
    report=Path(args.output_dir)/f'experiment_16{suffix}_run.json'
    if report.exists():meta['summary']=json.loads(report.read_text())['summary']
    (Path(folder)/(meta_stem+'.json')).write_text(json.dumps(meta,indent=2)+'\n')


def render_energy(args,grid,params,data,config,series,flow):
    folder=args.render_dir or args.output_dir;copies=args.display_repeats
    xi=repeat_field(data['h'][:,1]-params.H[1],copies);limit=_limit(xi,1.)
    days=data['time']/DAY
    fig=plt.figure(figsize=(15,4.6),dpi=100)
    h=.59*15/(grid.Lx*copies/grid.Ly)/4.6;h=min(.52,h)
    bottom=.49-h/2
    ax=fig.add_axes((.06,bottom,.59,h));cax=fig.add_axes((.667,bottom,.012,h))
    energy_ax=fig.add_axes((.75,.22,.20,.58))
    energy_ax.yaxis.set_label_position('right');energy_ax.yaxis.tick_right()
    fig.text(.06,.94,'INTERNAL INTERFACE AND ENERGY',fontsize=18,weight='bold')
    clock=fig.text(.985,.94,'',ha='right',fontsize=14)
    im=ax.imshow(xi[0],origin='lower',extent=(0,grid.Lx*copies/1e3,0,grid.Ly/1e3),
                  cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='bilinear',aspect='equal')
    fig.colorbar(im,cax=cax,label='Interface displacement ξ [m]')
    ax.set(xlabel='x [km]',ylabel='y [km]')
    for seam in range(1,copies):ax.axvline(seam*grid.Lx/1e3,color='.3',ls='--',lw=.6)
    reference=max(series['mean_potential_energy'][0],series['eddy_potential_energy'][0],1.)
    values=[series['mean_potential_energy'],series['eddy_potential_energy'],series['eddy_kinetic_energy'],flow['barotropic_kinetic_energy']]
    names=['Mean APE','Eddy APE','Eddy KE','Barotropic KE'];colors=['#1764ab','#238b45','#d95f02','#7a4098']
    lines=[energy_ax.plot([],[],label=label,color=color,lw=1.8)[0] for label,color in zip(names,colors)]
    positive=np.concatenate([a[a>0]/reference for a in values])
    energy_ax.set(xlim=(0,days[-1]),yscale='log',ylim=(max(1e-7,10**np.floor(np.log10(positive.min()))),max(2.,2*positive.max())),
                  xlabel='Time [days]',ylabel='Energy / initial APE',title='Energy in simulated domain')
    energy_ax.legend(fontsize=8,loc='best');energy_ax.grid(alpha=.2)
    fig.text(.06,.10,f'{config.get("simulated_wavelengths",1)} simulated wavelengths × {copies} visual copies. Energy is calculated once, before repetition.',fontsize=10,color='.3')
    fig.text(.06,.04,'Barotropic KE and eddy KE are overlapping diagnostics, not additive compartments.',fontsize=9,color='.3')
    cursor=energy_ax.axvline(0,color='.4',lw=.8)
    def update(i):
        clock.set_text(f't = {days[i]:.1f} days');im.set_data(xi[i])
        for line,value in zip(lines,values):line.set_data(days[:i+1],np.maximum(value[:i+1]/reference,1e-30))
        cursor.set_xdata([days[i],days[i]])
    _encode(fig,update,folder,'eta_16_displacement_energy'+_suffix(args),len(days))
    (Path(folder)/f'experiment_16_energy{_suffix(args)}.json').write_text(json.dumps(_metadata(args,grid,data,config,'energy',
                color_limits_m=[-limit,limit],energy_normalization_J=float(reference),energy_curves=names,
                kinetic_energy_decompositions_overlap=True),indent=2)+'\n')


def _smooth(field,factor=2):
    """Cubic interpolation for surface drawing only; no model data are changed."""
    result=np.asarray(field,dtype=float)
    for axis,wrap in ((1,True),(0,False)):
        n=result.shape[axis];coords=np.linspace(0,n-1,(n-1)*factor+1)
        i=np.floor(coords).astype(int);t=coords-i
        pieces=[]
        for offset in (-1,0,1,2):
            index=(i+offset)%n if wrap else np.clip(i+offset,0,n-1)
            pieces.append(np.take(result,index,axis=axis))
        shape=[1,1];shape[axis]=len(t);t=t.reshape(shape);a,b,c,d=pieces
        result=.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t)
    return result


def render_3d(args,grid,params,data,config,flow):
    folder=Path(args.render_dir or args.output_dir);copies=args.display_repeats
    bg='#071927';fg='#d6e8f4';gridcolor='#526879'
    xi=repeat_field(data['h'][:,1]-params.H[1],copies)
    vort=repeat_field(flow['relative_vorticity'][:,0]/params.f0,copies)
    psi=repeat_field(flow['barotropic_streamfunction']/1e3,copies)
    hlim=_limit(xi,1.);vlim=_limit(vort,.005);plim=_limit(psi,.1);floor=-2*hlim
    xn=np.linspace(grid.dx/2/1e3,(grid.Nx*copies-.5)*grid.dx/1e3,(grid.Nx*copies-1)*2+1)
    yn=np.linspace(grid.dy/2/1e3,(grid.Ny-.5)*grid.dy/1e3,(grid.Ny-1)*2+1)
    X,Y=np.meshgrid(xn,yn)
    fig=plt.figure(figsize=(14,6.5),dpi=100,facecolor=bg)
    ax=fig.add_axes((.02,.08,.87,.79),projection='3d',facecolor=bg)
    ax.set(xlim=(0,grid.Lx*copies/1e3),ylim=(0,grid.Ly/1e3),zlim=(floor,1.3*hlim),
            xlabel='x [km]',ylabel='y [km]',zlabel='Interface displacement [m]')
    ax.set_box_aspect((3.9,1.,.65),zoom=1.85);ax.view_init(elev=27,azim=-65);ax.set_proj_type('ortho')
    ax.set_xticks(np.linspace(0,grid.Lx*copies/1e3,5))
    ax.set_yticks([0,grid.Ly/2/1e3,grid.Ly/1e3]);ax.set_zticks([floor,0,hlim])
    ax.tick_params(colors=fg,labelsize=9,pad=1)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.label.set_color(fg);axis.set_pane_color((.025,.07,.11,1.));axis.line.set_color(gridcolor)
        axis._axinfo['grid'].update(color=(.45,.6,.7,.15),linewidth=.5)
    fig.text(.055,.94,'BAROCLINIC INSTABILITY — MOVING INTERNAL INTERFACE',fontsize=18,weight='bold',color=fg)
    fig.text(.055,.895,'Surface colour: upper-layer relative vorticity. Floor colour: barotropic streamfunction.',fontsize=11,color='#91b4c9')
    clock=fig.text(.055,.055,'',color=fg,fontsize=12)
    fig.text(.055,.018,f'Vertical relief exaggerated · smooth interpolated surface · {config.get("simulated_wavelengths",1)} simulated wavelengths × {copies} visual copies · no arrows',color='#91b4c9',fontsize=10)
    vnorm=Normalize(-vlim,vlim);pnorm=Normalize(-plim,plim);cmap=plt.get_cmap('RdBu_r');pcmap=plt.get_cmap('PuOr_r')
    for position,norm,cm,label in [((.92,.54,.012,.27),vnorm,cmap,'Upper ζ / f'),((.92,.16,.012,.27),pnorm,pcmap,'ΨBT [10³ m²/s]')]:
        cax=fig.add_axes(position);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=cax)
        cb.set_label(label,color=fg);cb.ax.tick_params(colors=fg,labelsize=9);cb.outline.set_edgecolor(gridcolor)
    fig.canvas.draw()
    def project(z):
        px,py,pz=proj3d.proj_transform(X.ravel(),Y.ravel(),z.ravel(),ax.get_proj())
        screen=ax.transData.transform(np.column_stack((px,py)))
        return np.column_stack((screen[:,0],650-screen[:,1],pz)).reshape((*X.shape,3))
    floor_points=project(np.full_like(X,floor));light=LightSource(azdeg=305,altdeg=45)
    movie=Movie(folder,'eta_16_baroclinic_instability_3d'+_suffix(args),(1400,650))
    try:
        for i in range(len(data['time'])):
            clock.set_text(f't = {data["time"][i]/DAY:.1f} days');fig.canvas.draw()
            rgb=np.asarray(fig.canvas.buffer_rgba())[...,:3].copy();depth=np.full(rgb.shape[:2],np.inf)
            height=_smooth(xi[i]);vorticity=_smooth(vort[i]);barotropic=_smooth(psi[i])
            floor_rgb=.75*pcmap(pnorm(barotropic))[...,:3]+.25*np.array([7,25,39])/255
            paint_surface(rgb,depth,floor_points,floor_rgb*255)
            colors=light.shade_rgb(cmap(vnorm(vorticity))[...,:3],height,
                    dx=float(np.mean(np.diff(xn))),dy=float(np.mean(np.diff(yn))),vert_exag=2.,blend_mode='soft')
            paint_surface(rgb,depth,project(height),colors*255)
            movie.frame(rgb,i,i==len(data['time'])-1)
        movie.close()
    except BaseException:movie.abort();raise
    finally:plt.close(fig)
    (folder/f'experiment_16_3d{_suffix(args)}.json').write_text(json.dumps(_metadata(args,grid,data,config,'3d',
        surface_geometry='internal-interface displacement [m]',surface_colour='upper-layer relative vorticity / f',
        floor_colour='transport-weighted barotropic streamfunction [1e3 m2/s]',
        colour_limits=dict(vorticity_over_f=[-vlim,vlim],barotropic_streamfunction=[-plim,plim]),
        vertical_limits_m=[floor,1.3*hlim],interpolation='cubic, drawing only',camera=[27,-65]),indent=2)+'\n')


def render_views(args,grid,params,data,config,series):
    folder=Path(args.render_dir or args.output_dir);folder.mkdir(parents=True,exist_ok=True)
    flow=flow_fields(grid,params,data);conversion=mean_ape_conversion(grid,params,data)
    np.savez_compressed(args.output_dir/f'experiment_16{_suffix(args)}_flow_diagnostics.npz',time=data['time'],**flow,**conversion)
    (folder/f'experiment_16_ape_rebound{_suffix(args)}.json').write_text(json.dumps(ape_rebound_report(data,series,conversion),indent=2)+'\n')
    if args.view in ('maps','all'):render_maps(args,grid,params,data,config,flow)
    if args.view in ('energy','all'):render_energy(args,grid,params,data,config,series,flow)
    if args.view in ('3d','all'):render_3d(args,grid,params,data,config,flow)
