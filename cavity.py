#!/usr/bin/env python3
"""Plot saved outputs of 2D_lid_cavity_boundary_shots_validation.py.

Usage: python plot_lid_cavity_results.py --input cavity_validation_aer
Only NumPy and Matplotlib are required. No simulation or Qiskit is imported.
All statistics are calculated from the saved individual trajectories.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
# Copied without changes from the companion solver: Ghia et al. (1982),
# Tables I-II, Re=100. doi:10.1016/0021-9991(82)90058-4.
GY = [1,.9766,.9688,.9609,.9531,.8516,.7344,.6172,.5,.4531,.2813,.1719,.1016,.0703,.0625,.0547,0]
GU = [1,.84123,.78871,.73722,.68717,.23151,.00332,-.13641,-.20581,-.21090,-.15662,-.10150,-.06434,-.04775,-.04192,-.03717,0]
GX = [1,.9688,.9609,.9531,.9453,.9063,.8594,.8047,.5,.2344,.2266,.1563,.0938,.0781,.0703,.0625,0]
GV = [0,-.05906,-.07391,-.08864,-.10313,-.16914,-.22445,-.24533,.05454,.17527,.17507,.16077,.12317,.10890,.10091,.09233,0]
COLOURS = ['#c23b22', '#1f5aa6', '#278256', '#9256a0']
STYLES = ['--', '-.', ':', '-']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def velocity(f):
    f = np.asarray(f)
    if f.ndim != 3 or f.shape[0] != 9 or not np.isfinite(f).all():
        raise ValueError('Expected finite D2Q9 populations with shape (9, ny, nx).')
    rho = f.sum(axis=0)
    if np.any(rho <= 0):
        raise ValueError('Non-positive density in a saved field.')
    return np.einsum('q,qyx->yx', CX, f)/rho, np.einsum('q,qyx->yx', CY, f)/rho


def profiles(u, v, speed):
    ny, nx = u.shape
    uu = u[:, nx//2] if nx % 2 else u[:, nx//2-1:nx//2+1].mean(axis=1)
    vv = v[ny//2, :] if ny % 2 else v[ny//2-1:ny//2+1, :].mean(axis=0)
    # Endpoints are prescribed BC values, NOT measured wall-slip data.
    return (np.r_[0, (np.arange(ny)+.5)/ny, 1], np.r_[0, uu/speed, 1],
            np.r_[0, (np.arange(nx)+.5)/nx, 1], np.r_[0, vv/speed, 0])


def mean_sd(data):
    data = np.asarray(data, dtype=float)
    return data.mean(axis=0), data.std(axis=0, ddof=1) if len(data)>1 else np.zeros(data.shape[1:])


def style():
    plt.rcParams.update({
        'font.family':'serif', 'font.serif':['Times New Roman','Times','DejaVu Serif'],
        'font.size':11, 'mathtext.fontset':'stix', 'axes.linewidth':1.0,
        'axes.unicode_minus':False, 'axes.grid':False,
        'xtick.direction':'in', 'ytick.direction':'in', 'xtick.top':True, 'ytick.right':True,
        'legend.frameon':False, 'legend.fontsize':9, 'lines.linewidth':1.35,
        'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white',
    })


class Plotter:
    def __init__(self, args):
        self.args = args
        self.root = args.input.resolve()
        self.out = (args.output or self.root/'manuscript_figures').resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.table = self.out/'plot_data'
        self.table.mkdir(exist_ok=True)
        self.files = []
        self.notes = []
        self.figures = []
        self.provenance = {}

    def track(self, path):
        path = Path(path).resolve()
        if path not in self.files:
            self.files.append(path)
        return path

    def protocol(self, root):
        return read_json(self.track(root/'protocol.json'))

    def figure(self, nrows=1, ncols=1, field=False):
        width = (3.15 if field else 4.25)*ncols + (.45 if field else 0)
        return plt.subplots(nrows,ncols,figsize=(width,3.25*nrows),
                            squeeze=False,layout='constrained')

    def save(self, fig, name, caption, status='', limits=None):
        # Never remove provenance warnings from pilot/test/unconverged figures.
        if status:
            fig.suptitle(status,fontsize=10,color='#9c332b')
        for ext in self.args.formats:
            fig.savefig(self.out/(name+'.'+ext), dpi=self.args.dpi, bbox_inches='tight')
        plt.close(fig)
        self.figures.append(dict(name=name,caption=caption,status=status,colour_limits=limits))
        print('Saved '+name, flush=True)

    def panel(self, ax, index, title=''):
        ax.set_title('('+chr(97+index)+')'+(' '+title if title else ''),loc='left',fontsize=11)

    def field_axes(self, ax):
        ax.set(xlabel=r'$x/L$',ylabel=r'$y/L$',xlim=(0,1),ylim=(0,1),aspect='equal')
        ax.set_xticks([0,.25,.5,.75,1]); ax.set_yticks([0,.25,.5,.75,1])

    def flow(self, rows, labels, columns, speed, name, caption, status):
        # Shared symmetric colour scale across EVERY panel in this figure.
        uv = [[velocity(f) for f in row] for row in rows]
        omega = [[np.gradient(v,1/v.shape[1],axis=1,edge_order=2)/speed -
                  np.gradient(u,1/u.shape[0],axis=0,edge_order=2)/speed
                  for u,v in row] for row in uv]
        limit = max(max(float(abs(w).max()) for w in row) for row in omega)
        limit = max(limit,1e-12)
        norm = BoundaryNorm(np.linspace(-limit,limit,33),256)
        horizontal = len(rows[0]) == 1
        fig,axes = self.figure(1 if horizontal else len(rows),
                              len(rows) if horizontal else len(rows[0]),field=True)
        for i,row in enumerate(omega):
            for j,w in enumerate(row):
                ax = axes[0,i] if horizontal else axes[i,j]
                mesh = ax.imshow(w,origin='lower',extent=(0,1,0,1),interpolation='nearest',
                                 cmap='RdBu_r',norm=norm,rasterized=True)
                u,v = uv[i][j]; ny,nx = u.shape
                if np.any(u) or np.any(v):
                    ax.streamplot((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny,u,v,
                                  density=.72,color='0.25',linewidth=.45,arrowsize=.65)
                label = labels[i] + (', '+columns[j] if columns[j] else '')
                self.panel(ax,i*len(row)+j,label)
                self.field_axes(ax)
        fig.colorbar(mesh,ax=axes.ravel().tolist(),shrink=.85,pad=.025,
                     label=r'$\omega L/U_{\mathrm{lid}}$')
        self.save(fig,name,caption,status,[-limit,limit])

    def error_fields(self, errors, budgets, name, caption, status, label):
        fig,axes = self.figure(ncols=len(errors),field=True)
        limit = max(max(float(e.max()) for e in errors),1e-12)
        for k,(err,budget) in enumerate(zip(errors,budgets)):
            ax=axes[0,k]
            mesh=ax.imshow(err,origin='lower',extent=(0,1,0,1),interpolation='nearest',
                           cmap='Blues',vmin=0,vmax=limit,rasterized=True)
            self.panel(ax,k,f'{budget} shots'); self.field_axes(ax)
        fig.colorbar(mesh,ax=axes.ravel().tolist(),shrink=.85,pad=.025,label=label)
        self.save(fig,name,caption,status,[0,limit])

    def steady(self, root):
        folder=root/'steady'
        if not (folder/'steady_fields.npz').exists():
            self.notes.append('Steady stage absent: F01-F03 were not generated.'); return
        p=self.protocol(root); c=p['configuration']; speed=c['lid_velocity']
        summary=read_json(self.track(folder/'steady_summary.json'))
        fields=load_npz(self.track(folder/'steady_fields.npz'))
        names=['classical_bgk','ideal_qom']; labels=['Classical BGK','Ideal QOM']
        ok=all(summary['results'][n]['steady_criterion_met'] for n in names)
        status='SOFTWARE TEST' if p.get('quick_test') else ''
        if not ok: status+=' | STEADY CRITERION NOT MET'
        status=status.strip(' |')
        self.provenance['steady']=dict(root=str(root),converged=ok,configuration=c)
        for n in names:
            if fields[n+'_f'].shape != (9,c['ny'],c['nx']):
                raise ValueError('Steady field grid does not match protocol.')
        # One row, two columns; transpose into flow() row label convention.
        self.flow([[fields[n+'_f']] for n in names],labels,[''],speed,'F01_steady_flow',
                  'Deterministic cavity vorticity and velocity streamlines: classical BGK and ideal QOM. '
                  'Each solution is evaluated at its own recorded stopping step. '+
                  f"Re={c['reynolds']:g}; grid {c['nx']} x {c['ny']}. No finite-shot data are included.",status)
        fig,axes=self.figure(ncols=2); a,b=axes[0]; table=[]
        for n,label,colour,ls in zip(names,labels,['black','#1f5aa6'],['-','--']):
            u,v=velocity(fields[n+'_f']); y,uu,x,vv=profiles(u,v,speed)
            a.plot(uu,y,color=colour,ls=ls,label=label)
            b.plot(x,vv,color=colour,ls=ls,label=label)
            for comp,coords,values in [('u',y,uu),('v',x,vv)]:
                table.extend(dict(method=n,component=comp,coordinate_over_L=q,velocity_over_Ulid=w)
                             for q,w in zip(coords,values))
        if np.isclose(c['reynolds'],100):
            a.plot(GU,GY,'o',color='0.35',mfc='white',ms=3.5,label='Ghia et al. (1982)')
            b.plot(GX,GV,'o',color='0.35',mfc='white',ms=3.5,label='Ghia et al. (1982)')
            for comp,coords,values in [('u',GY,GU),('v',GX,GV)]:
                table.extend(dict(method='Ghia_Re100',component=comp,coordinate_over_L=q,velocity_over_Ulid=w)
                             for q,w in zip(coords,values))
        a.set(xlabel=r'$u/U_{\mathrm{lid}}$',ylabel=r'$y/L$',ylim=(0,1))
        b.set(xlabel=r'$x/L$',ylabel=r'$v/U_{\mathrm{lid}}$',xlim=(0,1))
        for k,ax in enumerate(axes[0]): self.panel(ax,k); ax.legend()
        self.save(fig,'F02_steady_centerlines',
                  'Deterministic centreline velocities; Ghia reference symbols are included only at Re=100. '
                  'Boundary endpoints are prescribed values; an even grid uses the average of the two central lines.',status)
        write_csv(self.table/'steady_centerlines.csv',table)
        residual=read_csv(self.track(folder/'steady_residual_history.csv'))
        fig,axes=self.figure(); ax=axes[0,0]
        for n,label,colour in zip(names,labels,['black','#1f5aa6']):
            rr=[r for r in residual if r['method']==n]
            value=np.array([float(r['residual_over_Ulid']) for r in rr])
            ax.semilogy([int(r['step']) for r in rr],np.where(value>0,value,np.nan),label=label,color=colour)
        ax.axhline(summary['steady_tolerance'],ls=':',color='0.5',label='Stopping tolerance')
        ax.set(xlabel='Time step',ylabel=r'$\max_{\mathbf{x},\alpha}|\Delta u_\alpha|/U_{\mathrm{lid}}$')
        ax.legend()
        self.save(fig,'F03_steady_residual',
                  'Maximum component-wise velocity change per time step. The solver requires all of the '
                  'last 100 residuals to satisfy its stopping tolerance.',status)

    def transient(self, root):
        folder=root/'transient'
        if not (folder/'transient_summary.json').exists():
            self.notes.append('Completed transient stage absent: F04-F11 were not generated.'); return
        p=self.protocol(root); c=p['configuration']; speed=float(c['lid_velocity'])
        budgets=list(c['shot_budgets']); seeds=list(p['seeds']); last=int(c['shot_steps'])
        if not seeds or len(seeds)!=len(set(seeds)) or len(budgets)!=len(set(budgets)):
            raise ValueError('Seeds/budgets must be nonempty and unique.')
        summary=read_json(self.track(folder/'transient_summary.json'))
        seed=int(summary['representative_field_seed'])
        if seed not in seeds: raise ValueError('Representative seed is absent from protocol.')
        ref=load_npz(self.track(folder/'reference_trajectory.npz'))
        shape=(last+1,c['ny'],c['nx'])
        if ref['ux'].shape!=shape or ref['uy'].shape!=shape:
            raise ValueError('Reference trajectory length/grid does not match protocol.')
        time=(np.arange(last+1)+c['spinup_steps'])*speed/c['ny']
        steps=[int(n) for n in ref['snapshot_steps'] if 0<int(n)<=last]
        if self.args.snapshot_steps is not None: steps=self.args.snapshot_steps
        if not steps or len(set(steps))!=len(steps) or any(f'f_{n}' not in ref for n in steps):
            raise ValueError('Requested snapshots are not saved in reference_trajectory.npz.')
        histories={}; snapshots={}; backends=set(); rows=[]
        for budget in budgets:
            histories[budget]=[]; snapshots[budget]=[]
            for s in seeds:
                run=folder/f'shots_{budget}_seed_{s}'
                info=read_json(self.track(run/'run_summary.json'))
                if info['completed_steps']!=last or info['shots']!=budget or info['seed']!=s:
                    raise ValueError(f'Incomplete/mismatched run: {run}')
                backends.add(info['backend'])
                h=read_csv(self.track(run/'history.csv'))
                if [int(r['step']) for r in h]!=list(range(last+1)):
                    raise ValueError(f'Missing/repeated time steps: {run}')
                if not np.allclose([float(r['t_star']) for r in h],time):
                    raise ValueError(f'Inconsistent time normalisation: {run}')
                data={k:np.array([float(r[k]) if r[k] else np.nan for r in h]) for k in h[0]}
                fields=load_npz(self.track(run/'trajectory_snapshots.npz'))
                for n in sorted(set(steps+[last])):
                    if f'f_{n}' not in fields or fields[f'f_{n}'].shape!=(9,c['ny'],c['nx']):
                        raise ValueError(f'Missing or incompatible snapshot {n}: {run}')
                histories[budget].append(data); snapshots[budget].append(fields)
        if backends!={c['sampling_backend']}:
            raise ValueError('Per-run sampling backends disagree with protocol.')
        backend=next(iter(backends)); status=[]
        if p.get('quick_test'): status.append('SOFTWARE TEST')
        if backend=='numpy': status.append('NUMPY PILOT: no executed quantum circuits')
        elif backend!='aer': status.append('UNRECOGNISED SAMPLING BACKEND: '+backend)
        status=' | '.join(status)
        self.provenance['transient']=dict(root=str(root),backend=backend,seeds=seeds,
            representative_seed=seed,configuration=c,final_t_star=float(time[-1]))
        colours={b:COLOURS[i%len(COLOURS)] for i,b in enumerate(budgets)}
        lines={b:STYLES[i%len(STYLES)] for i,b in enumerate(budgets)}
        idx=seeds.index(seed)
        representatives=[ref]+[snapshots[b][idx] for b in budgets]
        labels=['Ideal QOM']+[f'{b} shots' for b in budgets]
        context=(f"Re={c['reynolds']:g}, {c['nx']} x {c['ny']} grid; "
                 f"sampling backend={backend}; final t*={time[-1]:g}. "
                 f"Field panels use the preselected seed {seed}. ")
        uncertainty=f'Means and one sample standard deviation across {len(seeds)} seeds; not a confidence interval. '
        if len(seeds)==1: uncertainty='One seed only; no uncertainty band is estimated. '
        self.flow([[d[f'f_{last}']] for d in representatives],labels,[''],speed,
                  'F04_transient_final_flow',context+'Vorticity and velocity streamlines at the SAME time.',status)
        self.flow([[d[f'f_{n}'] for n in steps] for d in representatives],labels,
                  [rf'$t^*={time[n]:g}$' for n in steps],speed,'F05_transient_evolution',
                  context+'Time evolution, with a common vorticity scale over all rows and columns.',status)
        ru,rv=velocity(ref[f'f_{last}']); y,uu,x,vv=profiles(ru,rv,speed)
        fig,axes=self.figure(ncols=2); a,b=axes[0]
        a.plot(uu,y,'k-',label='Ideal QOM, same time'); b.plot(x,vv,'k-',label='Ideal QOM, same time')
        table=[]; errors=[]; representative_errors=[]; spatial={}
        for comp,coord,value in [('u',y,uu),('v',x,vv)]:
            table.extend(dict(method='ideal_qom',component=comp,coordinate_over_L=q,
                              mean_over_Ulid=w,sample_sd_over_Ulid=0,n_seeds=0) for q,w in zip(coord,value))
        for budget in budgets:
            pp=[]; ee=[]
            for data in snapshots[budget]:
                u,v=velocity(data[f'f_{last}']); pp.append(profiles(u,v,speed))
                ee.append(((u-ru)**2+(v-rv)**2)/speed**2)
            um,us=mean_sd([ppp[1] for ppp in pp]); vm,vs=mean_sd([ppp[3] for ppp in pp])
            a.plot(um,y,color=colours[budget],ls=lines[budget],label=f'{budget} shots')
            b.plot(x,vm,color=colours[budget],ls=lines[budget],label=f'{budget} shots')
            if len(seeds)>1:
                a.fill_betweenx(y,um-us,um+us,color=colours[budget],alpha=.17,lw=0)
                b.fill_between(x,vm-vs,vm+vs,color=colours[budget],alpha=.17,lw=0)
            for comp,coord,m,sd in [('u',y,um,us),('v',x,vm,vs)]:
                table.extend(dict(method=f'shots_{budget}',component=comp,coordinate_over_L=q,
                                  mean_over_Ulid=w,sample_sd_over_Ulid=e,n_seeds=len(seeds)) for q,w,e in zip(coord,m,sd))
            errors.append(np.sqrt(np.mean(ee,axis=0))); representative_errors.append(np.sqrt(ee[idx]))
            spatial[f'ensemble_rms_shots_{budget}']=errors[-1]
            spatial[f'representative_shots_{budget}_seed_{seed}']=representative_errors[-1]
            # Cross-check the final spatial statistics against the logged histories.
            for j,error in enumerate(ee):
                if not np.isclose(np.sqrt(error.mean()),histories[budget][j]['velocity_RMS_error_over_Ulid'][-1],rtol=1e-8,atol=1e-12):
                    raise ValueError('Final field and logged RMS error disagree.')
        a.set(xlabel=r'$u/U_{\mathrm{lid}}$',ylabel=r'$y/L$',ylim=(0,1))
        b.set(xlabel=r'$x/L$',ylabel=r'$v/U_{\mathrm{lid}}$',xlim=(0,1))
        for k,ax in enumerate(axes[0]): self.panel(ax,k); ax.legend()
        self.save(fig,'F06_transient_centerlines',context+uncertainty+
                  'Final-time centreline velocities. Prescribed boundary endpoints are not measurements. '
                  'Steady Ghia data are not a transient reference.',status)
        write_csv(self.table/'transient_centerlines.csv',table)
        np.savez_compressed(self.table/'final_error_fields.npz',**spatial)
        self.error_fields(representative_errors,budgets,'F07_transient_error_fields_seed',
                          context+'Pointwise velocity error magnitude, normalised by lid speed.',status,
                          r'$|\mathbf{u}_s-\mathbf{u}_0|/U_{\mathrm{lid}}$')
        self.error_fields(errors,budgets,'F08_transient_error_fields_ensemble',context+
                          'Pointwise root-mean-square error over seeds; this is not the error of the mean velocity.',status,
                          r'$\sqrt{\langle |\mathbf{u}_s-\mathbf{u}_0|^2\rangle_s}/U_{\mathrm{lid}}$')
        metric_keys=['relative_velocity_L2','velocity_RMS_error_over_Ulid',
            'kinetic_energy_over_Ulid2','wall_adjacent_RMS_error_over_Ulid',
            'interior_RMS_error_over_Ulid','relative_mass_drift','postselection_probability']
        stats={}
        for budget in budgets:
            stats[budget]={}
            for key in metric_keys:
                array=np.array([h[key] for h in histories[budget]])
                # Missing postselection at inactive steps is undefined, NOT zero.
                valid=np.isfinite(array).all(axis=0)
                if key!='postselection_probability' and not valid.all():
                    raise ValueError('Non-finite metric: '+key)
                m=np.full(last+1,np.nan); sd=m.copy()
                m[valid],sd[valid]=mean_sd(array[:,valid]); stats[budget][key]=(m,sd)
            for j in range(last+1):
                r=dict(shots=budget,step=j,t_star=time[j],n_seeds=len(seeds))
                for key,(m,sd) in stats[budget].items():
                    r[key+'_mean']=float(m[j]) if np.isfinite(m[j]) else ''
                    r[key+'_sample_sd']=float(sd[j]) if np.isfinite(sd[j]) and len(seeds)>1 else ''
                rows.append(r)
        write_csv(self.table/'ensemble_metrics_recomputed.csv',rows)
        write_csv(self.table/'final_metrics.csv',[r for r in rows if r['step']==last])

        def band(ax,key,log=False,percent=False):
            for budget in budgets:
                m,sd=stats[budget][key]; scale=100 if percent else 1
                m=m*scale; sd=sd*scale
                valid=np.isfinite(m)&(m>1e-12 if log else True)
                ax.plot(time,np.where(valid,m,np.nan),color=colours[budget],ls=lines[budget],label=f'{budget} shots')
                if len(seeds)>1:
                    lower=m-sd
                    if log: lower=np.maximum(lower,1e-14)
                    ax.fill_between(time,lower,m+sd,where=valid,color=colours[budget],alpha=.17,lw=0)
            if log: ax.set_yscale('log')
            ax.set_xlabel(r'$tU_{\mathrm{lid}}/L$'); ax.legend()

        fig,axes=self.figure(ncols=3)
        for k,(key,label) in enumerate([
            ('relative_velocity_L2',r'$100\|\mathbf{u}_s-\mathbf{u}_0\|_2/\|\mathbf{u}_0\|_2\ (\%)$'),
            ('velocity_RMS_error_over_Ulid',r'$E_{\mathrm{RMS}}/U_{\mathrm{lid}}$'),
            ('kinetic_energy_over_Ulid2',r'$\langle |\mathbf{u}|^2\rangle/(2U_{\mathrm{lid}}^2)$')]):
            ax=axes[0,k]; band(ax,key,log=k<2,percent=k==0)
            ax.set_ylabel(label); self.panel(ax,k)
        frozen=histories[budgets[0]][0]['frozen_initial_RMS_error_over_Ulid']
        axes[0,1].plot(time,np.where(frozen>1e-12,frozen,np.nan),'k:',label='Frozen initial field')
        axes[0,1].legend()
        axes[0,2].plot(time,ref['energy'],'k-',label='Ideal QOM'); axes[0,2].legend()
        self.save(fig,'F09_transient_errors_energy',context+uncertainty+
                  'Relative L2 velocity error, RMS error normalised by lid speed, and kinetic energy. '
                  'The frozen-initial-field error measures the magnitude of actual reference evolution. '
                  'Log plots omit means <=1e-12 and clip lower bands at 1e-14; CSV data remain unchanged. '
                  'Relative error is undefined at zero reference speed and is not plotted there.',status)
        fig,axes=self.figure(ncols=2)
        for k,key in enumerate(['wall_adjacent_RMS_error_over_Ulid','interior_RMS_error_over_Ulid']):
            ax=axes[0,k]; band(ax,key,log=True)
            self.panel(ax,k,['Wall-adjacent fluid nodes','Interior fluid nodes'][k])
            ax.set_ylabel(r'$E_{\mathrm{RMS}}/U_{\mathrm{lid}}$')
        self.save(fig,'F10_transient_wall_interior_errors',context+uncertainty+
                  'Errors in the outermost layer of fluid nodes and the remaining interior. '
                  'This is not a measurement of wall slip or an isolated boundary-operator error. '
                  'Log display uses the same omission/clipping rule as F09.',status)
        fig,axes=self.figure(ncols=2)
        for k,key in enumerate(['relative_mass_drift','postselection_probability']):
            ax=axes[0,k]; band(ax,key)
            self.panel(ax,k); ax.set_ylabel([r'$(M-M_0)/M_0$',r'$P(a=0)$'][k])
        self.save(fig,'F11_mass_postselection_diagnostics',context+uncertainty+
                  'Signed mass drift and per-step postselection probability. '
                  'No postselection value is plotted when the saved value is undefined.',status)

    def boundary(self, root):
        folder=root/'boundary'
        if not (folder/'boundary_summary.json').exists():
            self.notes.append('Boundary stage absent: F12 was not generated.'); return
        summary=read_json(self.track(folder/'boundary_summary.json'))
        self.provenance['boundary']=dict(root=str(root),summary=summary)
        if not summary.get('quantum_circuits_executed'):
            self.notes.append('Boundary circuit test was skipped: no empirical matrix can be plotted.'); return
        rows=read_csv(self.track(folder/'boundary_basis_counts.csv'))
        fig,axes=self.figure(ncols=2,field=True); table=[]
        for k,wall in enumerate(['horizontal','vertical']):
            rr=[r for r in rows if r['wall']==wall]
            if sorted(int(r['input_index']) for r in rr)!=list(range(32)):
                raise ValueError('Boundary matrix requires exactly all 32 input basis states.')
            prob=np.zeros((32,32)); expected=np.zeros(32,dtype=int)
            for r in rr:
                i=int(r['input_index']); shots=int(r['shots']); counts=json.loads(r['counts'])
                if shots<=0 or sum(counts.values())!=shots: raise ValueError('Invalid boundary counts.')
                expected[i]=int(r['expected_output'])
                for bitstring,count in counts.items():
                    j=int(bitstring.replace(' ',''),2)
                    if not 0<=j<32 or count<0: raise ValueError('Invalid boundary outcome.')
                    prob[j,i]+=count/shots
                table.append(dict(wall=wall,input_index=i,expected_output=int(expected[i]),
                                  observed_correct_probability=float(prob[expected[i],i]),shots=shots))
            ax=axes[0,k]
            mesh=ax.imshow(prob,origin='lower',vmin=0,vmax=1,cmap='Blues',interpolation='nearest',rasterized=True)
            ax.scatter(np.arange(32),expected,facecolors='none',edgecolors='#c23b22',s=11,lw=.6,label='Expected output')
            ax.axhline(15.5,color='0.6',lw=.6); ax.axvline(15.5,color='0.6',lw=.6)
            ax.set(xlabel='Input basis index',ylabel='Measured basis index',xticks=[0,8,16,24,31],yticks=[0,8,16,24,31])
            self.panel(ax,k,wall.capitalize()+' wall'); ax.legend(loc='upper left',fontsize=8)
        fig.colorbar(mesh,ax=axes.ravel().tolist(),shrink=.85,pad=.025,label='Observed probability')
        self.save(fig,'F12_boundary_basis_probabilities',
                  'Local controlled-reflection matrices sampled with Qiskit Aer; '
                  'open red markers denote the prescribed mapping. '
                  'Basis index=16*wall_flag+velocity_label. These are independent local circuit tests, '
                  'not coherent full-grid flow evolution, and do not test the affine moving-wall term. '
                  'Shots per basis state and circuit scope are recorded in plot_manifest.json.')
        write_csv(self.table/'boundary_success_probabilities.csv',table)

    def finish(self):
        hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in self.files}
        manifest=dict(figures=self.figures,notes=self.notes,provenance=self.provenance,
                      sources_sha256=hashes,numpy=np.__version__,matplotlib=matplotlib.__version__,
                      formats=self.args.formats,dpi=self.args.dpi)
        (self.out/'plot_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        caption=['# Figure captions and provenance','',
                 'Velocity streamlines are drawn from the saved u and v fields. No smoothing or fitted streamfunction is used.',
                 'Only fluid-node data enter error norms. Colour scales are shared within each figure; different figures may use different limits.','']
        for f in self.figures:
            caption.extend(['## '+f['name'],'',f['caption'],('Status: '+f['status']) if f['status'] else '', ''])
        caption.extend(['## Skipped stages / notes','']+self.notes)
        (self.out/'figure_captions.md').write_text('\n'.join(caption),encoding='utf-8')
        for note in self.notes: print('NOTE: '+note)
        print(f'Finished: {len(self.figures)} figures in {self.out}')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',type=Path,default=Path('cavity_validation_aer'),help='Solver output root, containing protocol.json.')
    parser.add_argument('--output',type=Path,help='Default: INPUT/manuscript_figures.')
    parser.add_argument('--steady-root',type=Path,help='Optional separate SOLVER OUTPUT ROOT for steady data.')
    parser.add_argument('--boundary-root',type=Path,help='Optional separate SOLVER OUTPUT ROOT for local boundary data.')
    parser.add_argument('--formats',nargs='+',choices=['pdf','png','svg'],default=['pdf','png'])
    parser.add_argument('--dpi',type=int,default=600,help='PNG and rasterised field resolution (default 600).')
    parser.add_argument('--snapshot-steps',nargs='+',type=int,help='Optional saved transient steps for F05; e.g. 160 320 640.')
    args=parser.parse_args()
    if args.dpi<72: parser.error('--dpi must be at least 72.')
    style(); plot=Plotter(args)
    if not (plot.root/'protocol.json').exists(): parser.error('--input must contain protocol.json; use the result directory, not the Python file.')
    steady_root=(args.steady_root or plot.root).resolve()
    boundary_root=(args.boundary_root or plot.root).resolve()
    if args.steady_root:
        primary=plot.protocol(plot.root)['configuration']; other=plot.protocol(steady_root)['configuration']
        for key in ['reynolds','nx','ny','lid_velocity','model','moving_lid_corners']:
            if primary[key]!=other[key]: parser.error('Separate steady run has incompatible '+key)
    try:
        plot.steady(steady_root); plot.transient(plot.root); plot.boundary(boundary_root)
        if not plot.figures: raise ValueError('No completed stages found in the selected result directories.')
        plot.finish()
    except (ValueError,KeyError,FileNotFoundError) as exc:
        raise SystemExit('PLOTTING STOPPED: '+str(exc)) from exc


if __name__=='__main__':
    main()
