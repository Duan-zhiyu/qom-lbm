"""Statevector reference for the finite-shot square-obstacle QSRT solver."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver', type=Path, default=Path(__file__).resolve().parents[1] / 'variants' / 'square_aer.py')
    parser.add_argument('--nx', type=int, default=32)
    parser.add_argument('--ny', type=int, default=16)
    parser.add_argument('--square-size', type=int, default=4)
    parser.add_argument('--tau', type=float, default=0.8)
    parser.add_argument('--u0', type=float, default=0.03)
    parser.add_argument('--v0', type=float, default=0.0)
    parser.add_argument('--nsteps', type=int, default=20)
    parser.add_argument('--no-stabilize', action='store_true')
    parser.add_argument('--no-conservation-projection', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path('square_ideal'))
    args = parser.parse_args()
    for size in (args.nx, args.ny):
        if size < 2 or size & (size - 1):
            parser.error('nx and ny must be powers of two, at least 2')
    if not 0 < args.square_size < min(args.nx, args.ny):
        parser.error('square-size must be positive and smaller than nx and ny')
    if args.nsteps < 0 or args.tau <= 0.5:
        parser.error('nsteps must be nonnegative and tau must exceed 0.5')
    if not args.solver.is_file():
        parser.error(f'Solver not found: {args.solver}; use --solver PATH')

    import numpy as np
    from qiskit.quantum_info import Statevector

    spec = importlib.util.spec_from_file_location('square_true_shots_source', args.solver)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # Does not execute its __main__ shot runs.

    def exact_collision(solver, delta, fluid_mask, conservation_projection=True,
                        zero_tolerance=1.0e-14, **unused):
        delta = np.asarray(delta, dtype=float)
        result = np.zeros_like(delta)
        active = fluid_mask & (np.linalg.norm(delta, axis=0) > zero_tolerance)
        for iy, ix in np.argwhere(active):
            circuit, norm, sign = module._build_local_bgk_collision_unitary(
                solver, delta[:, iy, ix])
            state = Statevector.from_instruction(circuit).data
            # Dir occupies bits 0..8; anc=0. These are UNNORMALIZED
            # postselection amplitudes, matching the signed Hadamard tests.
            amplitudes = state[1 << np.arange(9)]
            if np.max(np.abs(amplitudes.imag)) > 1.0e-10:
                raise ValueError('Expected real collision amplitudes')
            result[:, iy, ix] = sign * norm * amplitudes.real
        if conservation_projection and np.any(active):
            moments = solver.f_to_orth(result)
            original = solver.f_to_orth(delta)
            indices = list(solver.cons_idx)
            moments[indices] = original[indices]
            result = solver.orth_to_f(moments)
        return result, None

    # Reuse the entire original step so boundary/transport/stabilization match.
    module.sample_local_collision_field_true_shots = exact_collision
    solver = module.QuantumLBMUnaryPhysMRT(module.QLBMParams(
        nx=args.nx, ny=args.ny, tau=args.tau,
        xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0))
    f, _, _, _, solid, rectangles, _ = module.initialize_periodic_square_scattering_flow(
        solver, u0=args.u0, v0=args.v0, square_size=args.square_size,
        cx=args.nx // 3, cy=args.ny // 2, density0=1.0)
    for iteration in range(1, args.nsteps + 1):
        f, _ = module.step_square_qsrt_true_shots(
            solver=solver, f=f, solid_mask=solid, rectangles=rectangles,
            shots=1, backend=None, seed=0,
            conservation_projection=not args.no_conservation_projection,
            stabilize=not args.no_stabilize)
        if not np.all(np.isfinite(f)):
            raise FloatingPointError(f'Nonfinite populations at step {iteration}')
        print(f'[ideal statevector] step {iteration}/{args.nsteps}', flush=True)

    rho, u, v = (a.copy() for a in solver.f_to_macro(f))
    rho[solid] = u[solid] = v[solid] = 0.0
    vor = module.compute_channel_vorticity_fd(
        u, v, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
    vor[solid] = 0.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'qsrt_periodic_square_ideal.dat'
    solver.export_flow_field_dat(str(output), rho=rho, u=u, v=v, vor=vor,
                                 zone_title=f'QSRT_ideal_step_{args.nsteps}')
    metadata = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    metadata['reference_method'] = 'exact local statevector; original true-shot time step'
    (args.output_dir / 'ideal_parameters.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Written: {output.resolve()}')


if __name__ == '__main__':
    main()
