"""D2Q9 density-jump profiles and single-step QSRT/BGK equivalence."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'benchmarks' / 'density_jump.py'


def load_source():
    spec = importlib.util.spec_from_file_location('supplied_1d_qom', SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def audit(module, nx, steps, name, out):
    params = module.QLBMParams(nx=nx, ny=1, xmin=0., xmax=1., ymin=0., ymax=1., seed=2026)
    solver = module.QuantumLBMUnary(params)
    solver._aer_backend.set_options(max_parallel_threads=1, max_parallel_experiments=1)
    solver.nu = 0.08
    solver.tau = 0.5 + solver.nu / solver.cs2
    solver.omega = 1.0 / solver.tau
    solver._ensure_T_amp_cached()
    theory = solver.QT_so @ np.diag([1., 1., 1.] + [1. - solver.omega] * 6) @ solver.Q_so
    x = np.linspace(0., 1., nx, endpoint=False)
    rho = np.where(x < 0.5, 1., 0.5)[None, :]
    u = np.zeros_like(rho)
    initial = solver.get_equil(rho, u, u)
    fq, fb = initial.copy(), initial.copy()
    records = []
    result = {
        'case': name, 'nx': nx, 'ny': 1, 'velocity_set': 'D2Q9', 'steps': steps,
        'rho_left': 1., 'rho_right': 0.5, 'initial_velocity': 0.,
        'nu_lattice': solver.nu, 'tau': solver.tau,
        'boundary': 'outflow_copy, both ends, exactly as supplied',
        'qsrt': 'Aer double-precision ancilla-zero map, built from nine basis circuits; no sampling',
        'bgk': 'supplied collide_ORT: (1-omega)*f + omega*feq; no moment transform',
        'same_input_scope': 'both independently advanced trajectories, all nodes and all nine populations, each of steps 1..steps',
        'single_step_f_max_abs': 0., 'collision_f_max_abs': 0.,
        'trajectory_f_max_abs': 0., 'trajectory_rho_max_abs': 0.,
        'trajectory_velocity_component_max_abs': 0.,
        'T_circuit_vs_QtSQ_max_abs': float(np.max(np.abs(solver._T_amp - theory))),
        'population_floor_activations': 0,
        'minimum_raw_equilibrium': float('inf'), 'minimum_raw_density': float('inf'),
        'minimum_population_before_floor': float('inf'),
    }
    for n in range(1, steps + 1):
        outputs = {}
        single_max = collision_max = 0.
        for tag, f in [('QSRT', fq), ('BGK', fb)]:
            raw_rho = f.sum(axis=0)
            result['minimum_raw_density'] = min(result['minimum_raw_density'], float(raw_rho.min()))
            density, ux, uy = solver.f_to_macro(f)
            eu = solver.ex[:, None, None] * ux + solver.ey[:, None, None] * uy
            raw_eq = density * solver.w[:, None, None] * (
                1. + eu / solver.cs2 + .5 * eu**2 / solver.cs2**2
                - .5 * (ux**2 + uy**2) / solver.cs2)
            result['minimum_raw_equilibrium'] = min(result['minimum_raw_equilibrium'], float(raw_eq.min()))
            feq = solver.get_equil(density, ux, uy)
            qc = solver.collide_BGK_Tamp_deterministic(f, feq)
            bc = solver.collide_ORT(f, feq)
            collision_max = max(collision_max, float(np.max(np.abs(qc - bc))))
            # Use the supplied complete update, including its outflow boundary.
            qnext = module._advance_1d_deterministic_reference(solver, f, mode='ideal')
            bnext = module._advance_1d_deterministic_reference(solver, f, mode='classic')
            assert np.isfinite(qnext).all() and np.isfinite(bnext).all()
            delta = np.abs(qnext - bnext)
            diff = float(delta.max())
            single_max = max(single_max, diff)
            if diff > result['single_step_f_max_abs']:
                i, iy, ix = map(int, np.unravel_index(np.argmax(delta), delta.shape))
                result['single_step_f_max_abs'] = diff
                result['single_step_maximum_location'] = {
                    'step': n, 'input_trajectory': tag, 'direction': i, 'iy': iy, 'ix': ix,
                    'x': float(x[ix]), 'qsrt_value': float(qnext[i, iy, ix]),
                    'bgk_value': float(bnext[i, iy, ix]),
                }
            outputs[tag] = (qnext, bnext)
        fq, fb = outputs['QSRT'][0], outputs['BGK'][1]
        result['minimum_population_before_floor'] = min(
            result['minimum_population_before_floor'], float(fq.min()), float(fb.min()))
        result['population_floor_activations'] += int(np.count_nonzero(fq < 1.e-14) + np.count_nonzero(fb < 1.e-14))
        # Same floor as the supplied true-shots driver; verify it stays inactive.
        fq, fb = np.maximum(fq, 1.e-14), np.maximum(fb, 1.e-14)
        df = float(np.max(np.abs(fq - fb)))
        rq, uq, vq = solver.f_to_macro(fq)
        rb, ub, vb = solver.f_to_macro(fb)
        dr = float(np.max(np.abs(rq - rb)))
        du = float(max(np.max(np.abs(uq - ub)), np.max(np.abs(vq - vb))))
        result['collision_f_max_abs'] = max(result['collision_f_max_abs'], collision_max)
        result['trajectory_f_max_abs'] = max(result['trajectory_f_max_abs'], df)
        result['trajectory_rho_max_abs'] = max(result['trajectory_rho_max_abs'], dr)
        result['trajectory_velocity_component_max_abs'] = max(result['trajectory_velocity_component_max_abs'], du)
        records.append(dict(step=n, single_step_f_max_abs=single_max, collision_f_max_abs=collision_max,
                            trajectory_f_max_abs=df, trajectory_rho_max_abs=dr,
                            trajectory_velocity_component_max_abs=du))
    assert result['population_floor_activations'] == 0
    assert result['minimum_raw_equilibrium'] > 1.e-14 and result['minimum_raw_density'] > 1.e-14
    result['roundoff_check_passed'] = bool(result['single_step_f_max_abs'] < 1.e-13)
    with (out / f'{name}_history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / f'{name}_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    np.savetxt(out / f'{name}_profiles.csv',
               np.column_stack((x, rq.ravel(), rb.ravel(), uq.ravel(), ub.ravel())),
               delimiter=',', header='x,rho_qsrt,rho_bgk,ux_qsrt,ux_bgk', comments='')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout='constrained')
    for ax, qom, bgk, label in zip(axes, [rq, uq], [rb, ub], ['Density', 'Velocity']):
        ax.plot(x, qom.ravel(), label='QSRT')
        ax.plot(x, bgk.ravel(), '--', label='BGK')
        ax.set(xlabel='x', ylabel=label)
    axes[0].legend()
    fig.savefig(out / f'{name}_profiles.pdf')
    plt.close(fig)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/check_1d'))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    module = load_source()
    provenance = {
        'source_path': SOURCE.name, 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'python': sys.version,
        'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'qiskit', 'qiskit-aer')},
        'manuscript_configuration_source': 'Density jump: 400 nodes, 120 steps',
    }
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')
    audit(module, nx=400, steps=120, name='manuscript_400x1_120steps', out=out)
    audit(module, nx=16, steps=5, name='script_default_16x1_5steps', out=out)
