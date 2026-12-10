#!/usr/bin/env python3
"""Plot four TG vorticity snapshots as (a)--(d) in a single 2x2 figure.

Reads existing NPZ data from the supplied 3D-TG-R2 solver. No solver run is
performed. Default method: deterministic QOM-LBM. Default steps: 30 120 210 300.
Usage: python plot_tg3d_four_times.py tg3d_r2
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

def curl_3d_periodic(u, v, w, dx, dy, dz):
    """
    周期边界下三维旋度:
        omega = curl(U)
    返回:
        wx, wy, wz
    """
    dw_dy = (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) / (2.0 * dy)
    dv_dz = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2.0 * dz)

    du_dz = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dz)
    dw_dx = (np.roll(w, -1, axis=2) - np.roll(w, 1, axis=2)) / (2.0 * dx)

    dv_dx = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) / (2.0 * dx)
    du_dy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * dy)

    wx = dw_dy - dv_dz
    wy = du_dz - dw_dx
    wz = dv_dx - du_dy
    return wx, wy, wz


def paper_style():
    fonts={f.name for f in fm.fontManager.ttflist}
    plt.rcParams.update({'font.family':'Times New Roman' if 'Times New Roman' in fonts else 'DejaVu Serif',
        'mathtext.fontset':'stix','font.size':12,'axes.labelsize':14,'xtick.labelsize':11,
        'ytick.labelsize':11,'legend.fontsize':10,'axes.linewidth':1.1,'pdf.fonttype':42,
        'ps.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})


def draw_domain_box(ax, length):
    """Light-grey box, matching the original TG isosurface figure."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]) * length
    edges = ((0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6),
             (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7))
    for i, j in edges:
        ax.plot(*zip(corners[i], corners[j]), color='0.68', lw=0.75)


def vorticity_isosurface_mesh(u, v, w, dx, iso_value=0.03):
    """Extract |curl(u)|=iso_value; arrays use (z,y,x), vertices use (x,y,z).

    Both methods use the same centred periodic curl. Appending the periodic
    end planes closes the sampling box at L=N*dx. Vertex speeds are obtained
    by trilinear interpolation, then averaged over each triangular face.
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise RuntimeError('3-D isosurfaces require scikit-image. Install it with: '
                           'python -m pip install scikit-image') from exc
    from scipy.ndimage import map_coordinates

    u, v, w = (np.asarray(a, dtype=np.float64) for a in (u, v, w))
    if u.ndim != 3 or u.shape != v.shape or u.shape != w.shape or len(set(u.shape)) != 1:
        raise ValueError('Expected three matching cubic (z,y,x) velocity arrays.')
    if not all(np.isfinite(a).all() for a in (u, v, w)):
        raise ValueError('Velocity contains non-finite values.')
    if not np.isfinite(dx) or dx <= 0 or not np.isfinite(iso_value) or iso_value <= 0:
        raise ValueError('dx and iso_value must be finite and positive.')
    wx, wy, wz = curl_3d_periodic(u, v, w, dx, dx, dx)
    omega = np.sqrt(wx*wx + wy*wy + wz*wz)
    speed = np.sqrt(u*u + v*v + w*w)
    lo, hi = float(omega.min()), float(omega.max())
    if not lo < iso_value < hi:
        raise ValueError(f'Isovalue {iso_value:g} is outside the open range '
                         f'({lo:.6g}, {hi:.6g}); choose one common valid --iso value.')
    omega_periodic = np.pad(omega, ((0, 1),)*3, mode='wrap')
    speed_periodic = np.pad(speed, ((0, 1),)*3, mode='wrap')
    vertices_zyx, faces, _, _ = marching_cubes(
        omega_periodic, level=iso_value, spacing=(dx, dx, dx),
        step_size=1, allow_degenerate=False)
    vertex_speed = map_coordinates(speed_periodic, (vertices_zyx/dx).T,
                                   order=1, mode='nearest', prefilter=False)
    return dict(vertices=vertices_zyx[:, [2, 1, 0]], faces=faces,
                face_speed=vertex_speed[faces].mean(axis=1), length=u.shape[0]*dx,
                omega_min=lo, omega_max=hi, speed_max=float(speed.max()))


def draw_vorticity_isosurface(ax, mesh, speed_range=(0.0, 0.04), cmap='RdBu_r'):
    """Draw one surface with a common speed colour scale and fixed camera."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    norm = matplotlib.colors.Normalize(*speed_range, clip=False)
    colourmap = matplotlib.colormaps[cmap]
    colours = colourmap(norm(mesh['face_speed']))
    surface = Poly3DCollection(mesh['vertices'][mesh['faces']], linewidths=0.0,
                              edgecolors='none', facecolors=colours, alpha=1.0,
                              antialiaseds=False)
    # No illumination rescaling: face colours retain the shared speed scale.
    surface.set_rasterized(True)
    ax.add_collection3d(surface)
    length = mesh['length']
    draw_domain_box(ax, length)
    ax.set(xlim=(0, length), ylim=(0, length), zlim=(0, length))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24.0, azim=-55.0)
    ax.set_axis_off()
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=colourmap)


def plot_vorticity_four_times(
        run_dir, steps=(30, 120, 210, 300), iso_value=0.03,
        speed_range=(0.0, 0.04), out_dir=None, cmap='RdBu_r', dpi=300,
        method='qom'):
    """One 2x2 figure: (a)--(d) are FOUR TIMES of one selected solution.

    Read snapshot_step_XXXXXX.npz written by the supplied 3D-TG-R2 solver.
    Geometry: |curl(u)|=iso_value. Colour: |u|, preserving the original style.
    All panels share the threshold, camera, domain and colour scale.
    No time stepping or NS/QOM side-by-side pairing is performed here.
    """
    paper_style()
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f'Result directory does not exist: {run_dir}')
    snapshot_dir = run_dir/'snapshots' if (run_dir/'snapshots').is_dir() else run_dir
    output_root = snapshot_dir.parent if snapshot_dir.name == 'snapshots' else run_dir
    out_dir = Path(out_dir) if out_dir else output_root/'figures_four_times'
    raw_steps = tuple(steps)
    if (len(raw_steps) != 4 or any(not np.isfinite(s) or int(s) != s or s < 0 for s in raw_steps)):
        raise ValueError('Specify exactly four nonnegative integer snapshot steps.')
    steps = tuple(int(s) for s in raw_steps)
    if any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError('The four --steps must be distinct and increasing.')
    if method not in ('qom', 'ns'):
        raise ValueError('method must be qom or ns.')
    if (len(speed_range) != 2 or not np.isfinite(speed_range).all()
            or not 0 <= speed_range[0] < speed_range[1]):
        raise ValueError('Use --speed-range MIN MAX with 0 <= MIN < MAX.')
    if not np.isfinite(iso_value) or iso_value <= 0 or dpi < 72:
        raise ValueError('Use a positive finite --iso and --dpi >= 72.')
    matplotlib.colormaps[cmap]
    method_name = 'Deterministic QOM-LBM' if method == 'qom' else 'Reference NS'
    keys = ('u', 'v', 'w') if method == 'qom' else ('ns_u', 'ns_v', 'ns_w')
    meshes, records = [], []
    expected_shape, expected_dx = None, None
    for panel, step in zip('abcd', steps):
        path = snapshot_dir/f'snapshot_step_{step:06d}.npz'
        if not path.is_file():
            available = ', '.join(p.stem.rsplit('_', 1)[-1]
                                  for p in sorted(snapshot_dir.glob('snapshot_step_*.npz')))
            raise FileNotFoundError(f'Missing {path}. Available steps: {available or "none"}. '
                                    'Select four existing snapshots with --steps.')
        print(f'Loading ({panel}) {path.name}: {method_name}', flush=True)
        with np.load(path, allow_pickle=False) as data:
            required = (*keys, 'step', 'physical_time', 'dx')
            missing = [key for key in required if key not in data]
            if missing:
                raise ValueError(f'{path.name} lacks {missing}; use the solver NPZ snapshots.')
            stored_step = np.asarray(data['step']).item()
            dx = float(np.asarray(data['dx']).item())
            actual_time = float(np.asarray(data['physical_time']).item())
            if stored_step != step or not np.isfinite(actual_time):
                raise ValueError(f'Invalid step/time metadata in {path.name}.')
            if records and actual_time <= records[-1]['physical_time']:
                raise ValueError('Snapshot physical times must increase with the selected steps.')
            velocity = [np.asarray(data[key], dtype=np.float64) for key in keys]
            shape = velocity[0].shape
            if (expected_shape is not None and
                    (shape != expected_shape or not np.isclose(dx, expected_dx, rtol=1e-12, atol=0.))):
                raise ValueError('All four snapshots must use the same grid and spacing.')
            try:
                mesh = vorticity_isosurface_mesh(*velocity, dx, iso_value)
            except ValueError as exc:
                raise ValueError(f'{path.name}: {exc}') from exc
            expected_shape, expected_dx = shape, dx
        face_speed = mesh['face_speed']
        tolerance = 1e-10*max(1.0, speed_range[1])
        if face_speed.min() < speed_range[0]-tolerance or face_speed.max() > speed_range[1]+tolerance:
            raise ValueError(f'Step {step}: surface speed range [{face_speed.min():.6g}, '
                             f'{face_speed.max():.6g}] exceeds --speed-range. '
                             'Increase the common range for all four panels.')
        meshes.append(mesh)
        records.append(dict(panel=panel, snapshot=str(path.resolve()), step=step,
                            physical_time=actual_time, grid=list(shape), dx=dx,
                            triangles=len(mesh['faces']), omega_max=mesh['omega_max'],
                            speed_max=mesh['speed_max']))

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'TG3D_vorticity_four_times_{method.upper()}'
    fig = plt.figure(figsize=(9.4, 8.85))
    try:
        for index, (mesh, record) in enumerate(zip(meshes, records)):
            ax = fig.add_subplot(2, 2, index+1, projection='3d')
            scalar_map = draw_vorticity_isosurface(ax, mesh, speed_range, cmap)
            ax.set_title(rf'({record["panel"]}) $T={record["physical_time"]:.3f}$',
                         fontsize=16, pad=-3)
        fig.subplots_adjust(left=.005, right=.905, bottom=.015,
                            top=1.-.78/8.85, wspace=.015, hspace=.16)
        fig.suptitle(method_name + rf': $|\boldsymbol{{\omega}}|={iso_value:g}$',
                     y=.985, fontsize=16)
        colour_axis = fig.add_axes([.925, .34, .018, .30])
        colourbar = fig.colorbar(scalar_map, cax=colour_axis,
                                ticks=np.linspace(speed_range[0], speed_range[1], 5))
        colourbar.ax.set_title(r'$V_{\mathrm{abs}}$', fontsize=14, pad=9)
        colourbar.ax.tick_params(labelsize=10, length=3, width=.8)
        colourbar.outline.set_linewidth(.7)
        for ext in ('pdf', 'png'):
            fig.savefig(out_dir/f'{stem}.{ext}', dpi=dpi, facecolor='white')
    finally:
        plt.close(fig)
    settings = dict(method=method_name, layout='2x2; a,b / c,d; one time per panel',
                    isovalue=iso_value, colour='velocity magnitude', colourmap=cmap,
                    colour_range=list(speed_range), dpi=dpi,
                    camera=dict(elevation=24., azimuth=-55.),
                    curl='centred periodic finite differences; arrays (z,y,x)',
                    panels=records)
    (out_dir/f'{stem}_settings.json').write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')
    print(f'Saved {out_dir/stem}.pdf / .png', flush=True)
    return out_dir/f'{stem}.pdf'


def cli():
    parser=argparse.ArgumentParser(description='Four-time TG vorticity evolution: one time per panel (a)--(d).')
    parser.add_argument('folder',nargs='?',default='tg3d_r2',help='Solver output folder, or its snapshots folder')
    parser.add_argument('--steps',type=int,nargs=4,default=[30,120,210,300],metavar=('A','B','C','D'))
    parser.add_argument('--method',choices=('qom','ns'),default='qom')
    parser.add_argument('--iso',type=float,default=.03)
    parser.add_argument('--speed-range',type=float,nargs=2,default=(0.,.04),metavar=('MIN','MAX'))
    parser.add_argument('--cmap',default='RdBu_r')
    parser.add_argument('--dpi',type=int,default=300)
    parser.add_argument('--out',help='Figure directory; default: RESULT/figures_four_times')
    args=parser.parse_args()
    try:
        plot_vorticity_four_times(args.folder,args.steps,args.iso,args.speed_range,
                                 args.out,args.cmap,args.dpi,args.method)
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    cli()
