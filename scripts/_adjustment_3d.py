"""3D surface rendering of experiment 10, using its saved physical heights."""
import json
from dataclasses import asdict, replace
import hashlib
import inspect
import subprocess
import shutil

from PIL import Image

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, TwoSlopeNorm
from mpl_toolkits.mplot3d import proj3d
from _surface_raster import paint_surface, paint_lines
import numpy as np

from shallowwater import run_model, zero_forcing, compute_dt_cfl
from _experiment_tools import model_fingerprint


def arrow_indices(grid):
    targets = np.linspace(1100e3, 2900e3, 10)
    rows = np.unique([np.argmin(abs(grid.y_c-y)) for y in targets])
    cols = np.unique([np.argmin(abs(grid.x_c-x)) for x in targets])
    return rows, cols


def arrow_directions(u, v, *, reference_speed=None):
    speed = np.hypot(u, v)
    peak = float(speed.max()) if reference_speed is None else reference_speed
    moving = speed > max(1e-8, .10*peak)
    return (np.divide(u, speed, out=np.zeros_like(u), where=moving),
            np.divide(v, speed, out=np.zeros_like(v), where=moving), moving)


def horizontal_segments(x, y, z, east, north, moving):
    """Draw shaft and head in the horizontal plane, with km/cm axes respected."""
    centre = np.column_stack((x[moving], y[moving], z[moving]))
    direction = np.column_stack((east[moving], north[moving], np.zeros(moving.sum())))
    sideways = np.column_stack((-north[moving], east[moving], np.zeros(moving.sum())))
    tip, tail = centre+27.5*direction, centre-27.5*direction
    left = tip-15*direction+6.5*sideways
    right = tip-15*direction-6.5*sideways
    lines = np.concatenate([np.stack([tail, tip], axis=1),
                            np.stack([tip, left], axis=1), np.stack([tip, right], axis=1)])
    return lines


BUMP_RADIUS = 200e3


def run_3d_case(args, setup, initial, sponge_factory, *, f0=None, variant="linear", duration_seconds=None):
    """Linear rotating/nonrotating adjustment with a vortex or a bump at rest."""
    if variant not in ("linear", "large", "small"):
        raise ValueError("Choose the original linear vortex, large bump, or small bump at rest.")
    if variant in ('large', 'small'):
        from _adjustment_reduced_gravity import run_reduced_gravity
        return run_reduced_gravity(args, setup, initial, sponge_factory, arrow_indices,
                                   radius=BUMP_RADIUS/2 if variant == 'small' else BUMP_RADIUS,
                                   f0=f0, duration_seconds=duration_seconds, case_name=variant)
    grid, reference, _, period, bound, _ = setup(args)
    params = replace(reference, linear=True, f0=reference.f0 if f0 is None else f0)
    state = initial(grid, reference, R=BUMP_RADIUS)
    duration = min(args.hours*3600, .05*period) if args.smoke else args.hours*3600
    intervals = max(1, int(np.ceil(duration/120.)))
    stride = max(1, int(np.ceil((duration/intervals)/bound)))
    dt = duration/(intervals*stride)
    source = '\n'.join(inspect.getsource(fn) for fn in
                       (setup, initial, sponge_factory, arrow_indices, run_3d_case))
    config = dict(variant=variant, bump_radius_m=BUMP_RADIUS,
                  reference_deformation_radius_m=float(np.sqrt(reference.g*reference.H)/abs(reference.f0)),
                  initial_flow="zero" if variant == "large" else "partial geostrophic vortex",
                  parameters=asdict(params), Nx=grid.Nx, Ny=grid.Ny,
                  Lx=grid.Lx, Ly=grid.Ly, dt=dt, duration=duration, save_every=stride,
                  initial_state_sha256=hashlib.sha256(b''.join(a.tobytes() for a in state)).hexdigest(),
                  sponge_width_m=args.sponge_width_km*1000, sponge_tau_seconds=args.sponge_hours*3600,
                  solver_fingerprint=model_fingerprint(),
                  experiment_fingerprint=hashlib.sha256(source.encode()).hexdigest())
    rotation = 'rotating' if params.f0 != 0 else 'nonrotating'
    stem = f'experiment_10_3d_{variant}_{rotation}'
    path = args.output_dir/(stem+'.npz')
    meta = path.with_suffix('.json')
    matching = path.exists() and meta.exists() and json.loads(meta.read_text())['configuration'] == config
    if args.replot and not matching:
        raise ValueError('No matching uniformly sampled 3D history; run without --replot first.')
    if matching:
        with np.load(path, allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        print(f'10 3D {variant} f={params.f0:g}: reuse saved simulation', flush=True)
    else:
        print(f'10 3D {variant} f={params.f0:g}: {duration/3600:g} h, {intervals+1} frames, '
              f'uniform spacing {stride*dt/60:.2f} min', flush=True)
        sponge, _ = sponge_factory(grid, width=args.sponge_width_km*1000, tau=args.sponge_hours*3600)
        rows, cols = arrow_indices(grid)
        heights, currents_u, currents_v = [], [], []
        def save(eta, u, v):
            heights.append(eta.copy())
            currents_u.append((.5*(u[:, :-1]+u[:, 1:]))[np.ix_(rows, cols)])
            currents_v.append((.5*(v[:-1]+v[1:]))[np.ix_(rows, cols)])
        save(*state)
        # Keep only a short chunk of full staggered velocities in memory.
        completed = 0
        while completed < intervals:
            count = min(30, intervals-completed)
            out = run_model(np.nextafter(count*stride*dt, 0.), dt, grid, params, zero_forcing,
                            lambda g, p: state, save_every=stride, hooks=[sponge])
            if len(out['time']) != count+1:
                raise RuntimeError('Unexpected frame count in adjustment chunk.')
            for fields in zip(out['eta'][1:], out['u'][1:], out['v'][1:]):
                save(*fields)
            state = tuple(out[key][-1] for key in ('eta', 'u', 'v'))
            completed += count
        data = dict(eta=np.asarray(heights), time=np.arange(intervals+1)*stride*dt,
                    u_arrow=np.asarray(currents_u), v_arrow=np.asarray(currents_v),
                    arrow_rows=rows, arrow_cols=cols)
        if not np.isfinite(data['eta']).all():
            raise RuntimeError('Non-finite 3D adjustment solution.')
        np.savez_compressed(path, **data, x=grid.x_c, y=grid.y_c)
        meta.write_text(json.dumps(dict(configuration=config), indent=2)+'\n')
    return grid, params, data


def render_3d(args, grid, params, results, *, variant="linear"):
    radius = BUMP_RADIUS/2 if variant == 'small' else BUMP_RADIUS
    rotations = ("rotating", "nonrotating")
    datasets = [results[r] for r in rotations]
    reference_speed = max(float(np.hypot(d['u_arrow'], d['v_arrow']).max()) for d in datasets)
    selected = np.arange(len(datasets[0]['time']))
    if variant in ('large', 'small') and len(selected) > args.frames:
        step = int(np.ceil((len(selected)-1)/(args.frames-1)))
        selected = np.unique(np.r_[selected[::step], selected[-1]])
        datasets = [{**d, **{key: d[key][selected] for key in ('time', 'eta', 'u_arrow', 'v_arrow')}}
                    for d in datasets]
    data = datasets[0]
    output_stem = 'eta_10_3d' if variant == 'linear' else f'eta_10_3d_{variant}'
    metadata_stem = 'experiment_10_3d' if variant == 'linear' else f'experiment_10_3d_{variant}'
    ld = np.sqrt(params.g*params.H)/abs(params.f0)
    # Keep all saved times; reduce only surface tessellation for GIF rendering.
    stride = max(1, grid.Nx//160)
    rows = np.flatnonzero((grid.y_c >= 1e6) & (grid.y_c <= 3e6))[::stride]
    cols = np.flatnonzero((grid.x_c >= 1e6) & (grid.x_c <= 3e6))[::stride]
    X, Y = np.meshgrid(grid.x_c[cols]/1e3, grid.y_c[rows]/1e3)
    for history in datasets:
        np.testing.assert_array_equal(data['time'], history['time'])
    heights = [d['eta'][:, rows][:, :, cols]*100 for d in datasets]
    arrow_rows, arrow_cols = data['arrow_rows'], data['arrow_cols']
    Xq, Yq = np.meshgrid(grid.x_c[arrow_cols]/1e3, grid.y_c[arrow_rows]/1e3)
    low, high, floor = -20., 50., -25.
    norm = TwoSlopeNorm(vmin=low, vcenter=0., vmax=high)
    cmap = plt.get_cmap('RdBu_r')
    levels = np.r_[np.linspace(low, 0., 9), np.linspace(0., high, 21)[1:]]
    background, foreground = '#081827', '#dcebf5'
    # Supersample geometry and overlays; downsample the finished frame for smooth edges.
    fig = plt.figure(figsize=(15, 7.5), dpi=180, facecolor=background)
    axes = [fig.add_subplot(1, 2, i+1, projection='3d', facecolor=background,
                            computed_zorder=False) for i in range(2)]
    fig.subplots_adjust(left=0., right=.91, bottom=.08, top=.83, wspace=.03)
    titles = ('With rotation: f = 10⁻⁴ s⁻¹', 'Without rotation: f = 0')
    for ax, title in zip(axes, titles):
        ax.set(xlim=(1000, 3000), ylim=(1000, 3000), zlim=(floor, 55),
               xlabel='x [km]', ylabel='y [km]', zlabel='Sea-level displacement [cm]')
        ax.set_box_aspect((1., 1., .48))
        ax.view_init(elev=28, azim=-55)
        ax.set_proj_type('ortho')
        ax.set_xticks([1000, 1500, 2000, 2500, 3000])
        ax.set_yticks([1500, 2000, 2500, 3000])
        ax.set_zticks([-20, -10, 0, 10, 20, 30, 40, 50])
        ax.tick_params(colors=foreground, labelsize=8, pad=1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.label.set_color(foreground)
            axis.set_pane_color((.04, .10, .15, 1.))
            axis.line.set_color('#526879')
            axis._axinfo['grid'].update(color=(.45, .6, .7, .16), linewidth=.5)
        # A dashed perimeter marks zero displacement above the projected map.
        ax.plot([1000, 3000, 3000, 1000, 1000],
                [1000, 1000, 3000, 3000, 1000], [0]*5,
                color='#8ca8b9', linewidth=.65, linestyle='--', alpha=.7)
        ax.set_title(title, color=foreground, fontsize=12, pad=2)
    fig.text(.07, .94, 'ADJUSTMENT WITH AND WITHOUT ROTATION', color=foreground,
              fontsize=19, weight='bold')
    description = ('Partially balanced initial vortex' if variant == 'linear'
                   else f'Bump at rest · g′ = {params.g:g} m/s² · R/Ld = {radius/ld:.2f}')
    fig.text(.07, .905, f'Linear SW · {description} · H = {params.H:.2f} m',
              color='#91b4c9', fontsize=11)
    clock = fig.text(.07, .06, '', color=foreground, fontsize=11)
    fig.text(.07, .025, 'Arrows: directions for speeds >10% of peak • vertical relief exaggerated • fixed scales',
              color='#91b4c9', fontsize=9)
    color_ax = fig.add_axes([.94, .25, .012, .42])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_ax,
                      ticks=[-20, -10, 0, 10, 20, 30, 40, 50], extend='both')
    cb.set_label('η [cm]', color=foreground, labelpad=10)
    cb.ax.tick_params(colors=foreground, labelsize=9)
    cb.outline.set_edgecolor('#526879')
    light = LightSource(azdeg=305, altdeg=45)
    floor_points = []
    def project(ax, xyz):
        shape = xyz.shape
        flat = xyz.reshape(-1, 3)
        px, py, pz = proj3d.proj_transform(flat[:, 0], flat[:, 1], flat[:, 2], ax.get_proj())
        screen = ax.transData.transform(np.column_stack((px, py)))
        return np.column_stack((screen[:, 0], fig.canvas.get_width_height()[1]-screen[:, 1], pz)).reshape(shape)
    fig.canvas.draw()
    for ax in axes:
        floor_points.append(project(ax, np.stack((X, Y, np.full_like(X, floor)), axis=-1)))
    def frame(i):
        clock.set_text(f't = {data["time"][i]/3600:.2f} hours')
        for ax, title, currents in zip(axes, titles, datasets):
            speed = np.hypot(currents['u_arrow'][i], currents['v_arrow'][i]).max()
            speed_label = f'{speed*1000:.2f} mm/s' if reference_speed < .01 else f'{speed*100:.1f} cm/s'
            ax.set_title(f'{title}\nPeak shown current: {speed_label}',
                          color=foreground, fontsize=11, pad=2)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        depth = np.full(rgb.shape[:2], np.inf)
        surfaces = []
        for ax, history, bottom in zip(axes, heights, floor_points):
            height = history[i]
            colors = light.shade_rgb(cmap(norm(height))[..., :3], height,
                                     dx=float(np.mean(np.diff(X[0]))),
                                     dy=float(np.mean(np.diff(Y[:, 0]))),
                                     vert_exag=5., blend_mode='soft')
            paint_surface(rgb, depth, bottom, cmap(norm(height))[..., :3]*230.)
            points = project(ax, np.stack((X, Y, height), axis=-1))
            surfaces.append((points, colors*255.))
        for points, colors in surfaces:
            paint_surface(rgb, depth, points, colors)
        for ax, currents in zip(axes, datasets):
            east, north, moving = arrow_directions(currents['u_arrow'][i], currents['v_arrow'][i],
                                                   reference_speed=reference_speed)
            z = currents['eta'][i][np.ix_(arrow_rows, arrow_cols)]*100+1.2
            segments = horizontal_segments(Xq, Yq, z, east, north, moving)
            # Each arrow pixel is compared with the surface at that screen position.
            paint_lines(rgb, depth, project(ax, segments), np.array([19, 39, 54], dtype=np.uint8), radius=1.1)
        return Image.fromarray(rgb)
    initial_frame = frame(0)
    initial_frame.save(args.output_dir/(output_stem+'_initial.png'))
    pending = args.output_dir/(output_stem+'_pending.gif')
    target_size = (1350, 675)
    command = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
               '-s', f'{target_size[0]}x{target_size[1]}', '-pix_fmt', 'rgb24', '-framerate', '10',
               '-i', 'pipe:', '-filter_complex',
               'split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1',
               '-loop', '0', str(pending)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(len(data['time'])):
            image = initial_frame if i == 0 else frame(i)
            process.stdin.write(image.resize(target_size, Image.Resampling.LANCZOS).tobytes())
            if i % 100 == 0:
                print(f'3D render: {i}/{len(data["time"])} frames', flush=True)
        image.save(args.output_dir/(output_stem+'_final.png'))
    finally:
        process.stdin.close()
        error = process.stderr.read().decode()
        result = process.wait()
        plt.close(fig)
    if result:
        raise RuntimeError(f'3D animation encoding failed: {error}')
    pending.replace(args.output_dir/(output_stem+'.gif'))
    if variant == 'small':
        shutil.copy2(args.output_dir/(output_stem+'.gif'), args.output_dir/'eta10_3d_small.gif')
    (args.output_dir/(metadata_stem+'.json')).write_text(json.dumps(dict(
        sources=[f'experiment_10_3d_{variant}_{r}.npz' for r in rotations],
        variant=variant, column_rotations=list(rotations), layout=[1, 2],
        uniform_time_spacing=True, height_units='cm', equations='linear shallow water',
        depth_m=params.H, gravity_m_s2=params.g, bump_radius_m=radius, reference_deformation_radius_m=ld,
        displayed_saved_indices=selected.tolist(),
        geostrophic_balance=json.loads((args.output_dir/f'experiment_10_3d_{variant}_rotating.json').read_text()).get('diagnostics') if variant in ('large', 'small') else None,
        radius_over_reference_deformation_radius=radius/ld,
        initial_flow='partial geostrophic vortex' if variant == 'linear' else 'zero',
        arrows='horizontal direction; speed >10% of maximum sampled speed across the rotation pair',
        arrow_reference_speed_m_s=reference_speed, arrow_speed_cutoff_m_s=.10*reference_speed,
        arrow_speed_cutoff_fraction=.10, arrow_length_km=55.,
        arrow_rows=arrow_rows.tolist(), arrow_cols=arrow_cols.tolist(),
        x_limits_km=[1000, 3000], y_limits_km=[1000, 3000],
        spatial_stride=stride, camera_elevation_deg=28, camera_azimuth_deg=-55,
        vertical_relief_exaggerated=True, colour_limits_cm=[low, high],
        surface_shading='interpolated vertex colours', arrow_occlusion='per-pixel depth buffer',
        supersampling=2,
        projected_contour_floor_cm=floor, fps=10, frame_count=len(data['time']),
        time_seconds=data['time'].tolist()), indent=2)+'\n')
