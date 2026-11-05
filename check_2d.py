#!/usr/bin/env python3
"""Single-step QOM/classical population checks for the square, cavity and double shear layer.

No finite-shot sampling is run. The imported QOM collision/transport/wall
routines are unchanged. The classical MRT implementation uses unnormalised
raw moments and a numerical matrix inverse, not the QOM collision routine.
Each pair advances two independent trajectories and cross-evaluates both maps
on each trajectory's identical input at every tested step.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

# Pin before importing numpy; override explicitly if desired.
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

FILENAMES={
 'kh':'kelvin_helmholtz.py',
 'cavity':'cavity_shots.py',
 'square':'square.py',
}


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def load_source(folder,key):
    path=folder/FILENAMES[key]
    spec=importlib.util.spec_from_file_location('original_'+key,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def raw_matrix(ex,ey,case):
    """Classical raw moments, built independently from velocity polynomials."""
    e2=ex*ex+ey*ey
    common=[np.ones(9),-4+3*e2,4-10.5*e2+4.5*e2*e2]
    if case=='cavity':
        return np.array([common[0],ex,ey,common[1],common[2],
                         (3*e2-5)*ey,(3*e2-5)*ex,ex*ex-ey*ey,ex*ey])
    # These are the unnormalised raw rows returned by the KH/square sources.
    # Their q rows mix kinetic and conserved moments. Their nonequilibrium
    # relaxation is equivalent to the orthogonalised source basis because
    # equilibrium preserves density and momentum (up to floating-point error).
    return np.array([common[0],common[1],common[2],ex,(3*e2-2)*ex,
                     ey,(3*e2-2)*ey,ex*ex-ey*ey,ex*ey])


def classical_collision(f,feq,model,rates,matrix,inverse,omega):
    if model=='QSRT':
        return (1.0-omega)*f+omega*feq
    shape=f.shape
    moments=matrix@f.reshape(9,-1)
    equilibrium_moments=matrix@feq.reshape(9,-1)
    increments=inverse@(rates[:,None]*(moments-equilibrium_moments))
    return f-increments.reshape(shape)


def describe_maximum(a,b,step,trajectory):
    diff=np.abs(a-b)
    idx=np.unravel_index(int(np.argmax(diff)),diff.shape)
    return {'value':float(diff[idx]),'step':step,'input_trajectory':trajectory,
            'direction':int(idx[0]),'y':int(idx[1]),'x':int(idx[2]),
            'qom_output':float(a[idx]),'classical_output':float(b[idx])}


def setup_case(module,key,settings):
    n=settings['nx'];ny=settings['ny'];model=settings['model']
    if key=='cavity':
        config=module.ComparisonConfig(nx=n,ny=ny,reynolds=100.,lid_velocity=settings['ulid'],
                                      model='qmrt',spinup_steps=0,shot_steps=settings['steps'])
        lambdas=module.modal_eigenvalues(config.omega,'qmrt')
        rates=1-lambdas
        initial=module.rest_populations(config)
        def macro_eq(f):
            rho,u,v=module.macroscopic(f)
            return rho,u,v,module.equilibrium(rho,u,v)
        def qom(f):
            rho,u,v,feq=macro_eq(f)
            return module.qom_collision(f,rho,u,v,lambdas)[0]
        def transport(fpost,finput):
            rho,_,_=module.macroscopic(finput)
            return module.stream_with_no_slip_walls(fpost,rho,config.lid_velocity,False)
        def original_step(f):return module.exact_step(f,config,lambdas)
        def stability(f):
            try:
                rho,u,v=module.macroscopic(f)
                return bool(np.isfinite(f).all()),'completed',float(np.min(f)),float(np.max(np.hypot(u,v)))
            except ValueError as exc:return False,str(exc),float(np.min(f)),0.
        matrix=raw_matrix(module.C[:,0],module.C[:,1],'cavity')
        extra={'Re':100.,'nu_lb':config.viscosity,'tau':config.tau,'t_star_end':settings['steps']*settings['ulid']/n,
               'wall':'Original half-way bounce-back and affine moving-wall correction; stationary corner nodes.',
               'Q_orthogonality_max_abs':float(np.max(abs(module.Q_D2Q9@module.Q_D2Q9.T-np.eye(9))))}
        omega=config.omega
    elif key=='kh':
        solver=module.EffectiveQSRTQMRTD2Q9(module.QLBMParams(nx=n,ny=ny,tau=settings['tau']))
        rho,u,v,_=module.initialize_periodic_kh_double_shear(n,ny,0.,4.,0.,2.,
            u0=.075,delta=.025,perturb=.20,mode2_amp=.45,high_mode_amp=.18)
        initial=solver.initialize(rho,u,v)
        rd={k:solver.omega for k in solver.noncons_idx} if model=='QSRT' else solver.qmrt_rates
        rates=np.zeros(9)
        for k,v in rd.items():rates[k]=v
        def macro_eq(f):
            rho,u,v=solver.macro(f)
            return rho,u,v,solver.equilibrium(rho,u,v)
        def qom(f):return solver.collide_moment_space(f,rd)
        def transport(fpost,finput):return solver.stream_periodic(fpost)
        def original_step(f):
            return solver.step_qsrt(f,stabilize=False) if model=='QSRT' else solver.step_qmrt(f,stabilize=False)
        def stability(f):
            rho,u,v=solver.macro(f)
            stable,fmin,_,umax,reason=module.check_kh_stability(model,f,u,v,0,verbose=False)
            return bool(stable),reason,float(fmin),float(umax)
        matrix=raw_matrix(module.EX,module.EY,'kh')
        assert np.max(abs(matrix-module.M_RAW))<1e-14
        extra={'tau':solver.tau,'nu_lb':solver.nu_lat,'nu_physical':solver.nu_phys,
               'initial_condition':{'u0':.075,'delta':.025,'perturb':.20,'mode2_amp':.45,'high_mode_amp':.18},
               'stabilization':False,'stability_stop':'Original fmin < -1e-7 or max speed > 0.35, or nonfinite field.',
               'Q_orthogonality_max_abs':float(np.max(abs(solver.Q@solver.Q.T-np.eye(9))))}
        omega=solver.omega
    else:
        solver=module.QuantumLBMUnaryPhysMRT(module.QLBMParams(nx=n,ny=ny,tau=settings['tau'],
                                                    xmin=0.,xmax=4.,ymin=0.,ymax=2.))
        solver.set_wu_shao_mrt_rates()
        rates=np.zeros(9)
        for k,v in solver.relax_rates.items():rates[k]=v
        initial,_,_,_,solid,rectangles,_=module.initialize_periodic_square_scattering_flow(
            solver,u0=.03,v0=0.,square_size=settings['square_size'],cx=n//3,cy=ny//2)
        solver._ensure_T_mrt_cached()
        analytic=solver.Q.T@np.diag(1-rates)@solver.Q
        circuit_error=float(np.max(abs(solver._T_mrt-analytic)))
        if circuit_error>1e-11:raise AssertionError(f'Square circuit/operator mismatch: {circuit_error}')
        def macro_eq(f):
            rho,u,v=solver.f_to_macro(f)
            return rho,u,v,solver.get_equil(rho,u,v)
        def qom(f):return solver.collide_MRT_hybrid_pre_stream(f,use_quantum_collision=True)
        def transport(fpost,finput):
            return solver.apply_quantum_specular_bc_array(solver.apply_quantum_transport_array(fpost),rectangles)
        def original_step(f):
            return solver.step_qmrt_hybrid_quantum_stream_bc(f,rectangles,use_quantum_collision=True)
        def stability(f):
            rho,u,v=solver.f_to_macro(f)
            stable=bool(np.isfinite(f).all() and np.all(rho>0))
            return stable,'completed' if stable else 'nonfinite/invalid density',float(np.min(f)),float(np.max(np.hypot(u,v)))
        matrix=raw_matrix(solver.ex,solver.ey,'square')
        assert np.max(abs(matrix-solver.M_raw))<1e-14
        extra={'tau':solver.tau,'nu_lb':solver.nu,'u0':.03,'square_size':settings['square_size'],
               'square_centre':[n//3,ny//2],'circuit_vs_QtLambdaQ_max_abs':circuit_error,
               'Q_orthogonality_max_abs':float(np.max(abs(solver.Q@solver.Q.T-np.eye(9)))),
               'scope_note':'MRT branch of supplied code; NOT its default 32x16,20-step QSRT finite-shot entry point.',
               'equilibrium_positivity_floor':'Original get_equil clips below 1e-14; no change to source.'}
        omega=solver.omega
    inverse=np.linalg.inv(matrix)
    extra['rates']=rates.tolist()
    extra['raw_moment_matrix']=matrix.tolist()
    extra['raw_matrix_inverse_max_error']=float(np.max(abs(inverse@matrix-np.eye(9))))
    def classical(f):
        *_,feq=macro_eq(f)
        return classical_collision(f,feq,model,rates,matrix,inverse,omega)
    # Test the separate collision/streaming evaluation against the source step.
    rng=np.random.default_rng(48291)
    probe=initial+1e-4*rng.standard_normal(initial.shape)
    probe_q=qom(probe)
    source_error=float(np.max(abs(transport(probe_q,probe)-original_step(probe))))
    if source_error>1e-13:raise AssertionError('Audit step does not reproduce original step.')
    *_,probe_feq=macro_eq(probe)
    perturbed_rates=rates.copy()
    perturbed_rates[np.flatnonzero(rates)[0]]*=.99
    wrong=classical_collision(probe,probe_feq,model,perturbed_rates,matrix,inverse,omega*.99)
    negative_control=float(np.max(abs(probe_q-wrong)))
    if negative_control<1e-9:raise AssertionError('Perturbed reference was not detected.')
    extra['source_step_spot_check_max_abs']=source_error
    extra['negative_control_changed_rate_max_abs']=negative_control
    return initial,qom,classical,transport,stability,extra


def audit_case(module,key,settings,out,progress_every):
    name=settings['name'];folder=out/name;folder.mkdir(parents=True,exist_ok=True)
    initial,qom,classical,transport,stable,extra=setup_case(module,key,settings)
    f_q=initial.copy();f_c=initial.copy();history=[]
    zero={'value':0.,'step':0,'input_trajectory':'none','direction':0,'y':0,'x':0,
          'qom_output':0.,'classical_output':0.}
    collision_peak=zero.copy();step_peak=zero.copy();trajectory_max=0.
    first_rejected=None;first_rejected_checks=None;completed=0
    started=time.perf_counter()
    for step in range(1,settings['steps']+1):
        candidate={};local_collision=0.;local_step=0.
        collision_candidates=[];step_candidates=[]
        for tag,f in [('QOM',f_q),('classical',f_c)]:
            cq=qom(f);cc=classical(f)
            nq=transport(cq,f);nc=transport(cc,f)
            if not all(np.isfinite(v).all() for v in [cq,cc,nq,nc]):
                first_rejected=step;first_rejected_checks={'reason':'nonfinite map output'};break
            cp=describe_maximum(cq,cc,step,tag);sp=describe_maximum(nq,nc,step,tag)
            collision_candidates.append(cp);step_candidates.append(sp)
            local_collision=max(local_collision,cp['value']);local_step=max(local_step,sp['value'])
            candidate[tag]=nq if tag=='QOM' else nc
        if first_rejected is not None:break
        sq=stable(candidate['QOM']);sc=stable(candidate['classical'])
        if not sq[0] or not sc[0]:
            first_rejected=step
            first_rejected_checks={'qom':sq,'classical':sc,'same_input_collision_max':local_collision,
                                   'same_input_step_max':local_step}
            print(f'{name}: original stability criterion reached at attempted step {step}.',flush=True)
            break
        # Report only the valid trajectory interval; record the rejected step separately.
        for cp,sp in zip(collision_candidates,step_candidates):
            if cp['value']>collision_peak['value']:collision_peak=cp
            if sp['value']>step_peak['value']:step_peak=sp
        f_q=candidate['QOM'];f_c=candidate['classical'];completed=step
        tr=float(np.max(abs(f_q-f_c)));trajectory_max=max(trajectory_max,tr)
        history.append({'step':step,'same_input_collision_max_abs':local_collision,
                        'same_input_full_step_max_abs':local_step,'trajectory_population_max_abs':tr,
                        'qom_min_population':sq[2],'classical_min_population':sc[2],
                        'qom_max_speed':sq[3],'classical_max_speed':sc[3]})
        if step%progress_every==0 or step==settings['steps']:
            elapsed=time.perf_counter()-started
            print(f'{name}: {step}/{settings["steps"]}; same-input max={step_peak["value"]:.17g}; '
                  f'elapsed={elapsed:.1f}s',flush=True)
    if completed==0:raise RuntimeError(f'{name}: no valid evolution step to report')
    result={'case':key,'settings':settings,'extra':extra,'completed_valid_steps':completed,
            'first_rejected_step':first_rejected,'first_rejected_checks':first_rejected_checks,
            'same_input_collision_max_abs':collision_peak['value'],
            'same_input_full_step_max_abs':step_peak['value'],
            'collision_maximum_location':collision_peak,'full_step_maximum_location':step_peak,
            'independent_trajectory_population_max_abs':trajectory_max,
            'scope':'Both independently advanced trajectories, identical inputs to both maps, all nine populations '
                    'and all lattice nodes, every accepted time step; collision plus original shared transport/walls.',
            'elapsed_seconds':time.perf_counter()-started}
    write_csv(folder/'history.csv',history);write_json(folder/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,default=Path(__file__).resolve().parents[1]/'benchmarks')
    parser.add_argument('--output',type=Path,default=Path('results/check_2d'))
    parser.add_argument('--cases',nargs='+',choices=['square','cavity','kh'],default=['square','cavity','kh'])
    parser.add_argument('--progress-every',type=int,default=200)
    parser.add_argument('--quick',action='store_true',help='Use smaller grids and shorter trajectories.')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    hashes={key:hashlib.sha256((args.sources/name).read_bytes()).hexdigest() for key,name in FILENAMES.items()}
    manifest={'sources':hashes,'python':platform.python_version(),'numpy':np.__version__,
              'quick_test':args.quick,'cases':args.cases,
              'classical_MRT':'f - M_inverse @ [s * (M @ f - M @ feq)]',
              'classical_SRT':'(1-omega)*f + omega*feq',
              'shared_components':'Same equilibrium prescription and transport/wall routines; collision implementations separate.',
              'stopping':'KH uses the solver stability criteria; rejected output steps are excluded and separately recorded.',
              'thread_limits':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']}}
    write_json(args.output/'manifest.json',manifest)
    all_results=[]
    for key in args.cases:
        module=load_source(args.sources,key)
        configs=[]
        if key=='square':
            configs=[{'name':'square_QMRT','model':'QMRT','nx':256,'ny':128,
                      'tau':.8,'square_size':20,'steps':2000}]
        elif key=='cavity':
            configs=[{'name':f'cavity_QMRT_N{n}','model':'QMRT','nx':n,'ny':n,
                      'ulid':.1*32/n,'steps':640*(n//32)**2} for n in [32,64,128]]
        else:
            for tau in [.520,.516,.512,.510,.508,.506,.504,.502]:
                for model in ['QSRT','QMRT']:
                    configs.append({'name':f'KH_{model}_tau{tau:.3f}','model':model,
                                    'nx':256,'ny':128,'tau':tau,'steps':650})
            # Covers the grid/time setting of the submitted finite-shot script
            # with deterministic maps; does not use stochastic inputs.
            for model in ['QSRT','QMRT']:
                configs.append({'name':f'KH_{model}_64x32_tau0.502','model':model,
                                'nx':64,'ny':32,'tau':.502,'steps':181})
        for cfg in configs:
            if args.quick:
                cfg=cfg.copy();cfg.update(nx=16,ny=8 if key!='cavity' else 16,steps=8)
                if key=='square':cfg['square_size']=4
            result=audit_case(module,key,cfg,args.output,args.progress_every)
            all_results.append(result)
            write_json(args.output/'all_results.json',all_results)
    compact=[{'name':r['settings']['name'],'model':r['settings']['model'],
              'nx':r['settings']['nx'],'ny':r['settings']['ny'],
              'tau':r['extra'].get('tau'),
              'valid_steps':r['completed_valid_steps'],'requested_steps':r['settings']['steps'],
              'same_input_collision_max_abs':r['same_input_collision_max_abs'],
              'same_input_full_step_max_abs':r['same_input_full_step_max_abs'],
              'trajectory_max_abs':r['independent_trajectory_population_max_abs']}
             for r in all_results]
    write_csv(args.output/'comparison_summary.csv',compact)
    print(json.dumps(compact,indent=2),flush=True)


if __name__=='__main__':main()
