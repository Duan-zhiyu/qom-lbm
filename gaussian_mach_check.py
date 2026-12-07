"""Check Gaussian amplitude sensitivity using the released BGK and NS functions.

Requires NumPy and gaussian.py. The calculation uses the
deterministic numerical functions and performs no quantum-circuit sampling.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import types
from typing import Dict, List, Optional, Tuple

import numpy as np


def load_numeric_functions(source_path):
    source = source_path.read_text(encoding='utf-8-sig')
    selected_names = {
        'square', 'D2Q9', 'QLBMParams', 'QuantumLBMUnary', 'AuditQSRT',
        'R2Config', 'PeriodicNS', 'make_r2_case', 'gaussian_pair_velocity',
        'velocity_to_vorticity_fd', 'direct_bgk_update', 'macroscopic_output',
        'rel_l2',
    }
    body = [node for node in ast.parse(source).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and node.name in selected_names]
    body.insert(0, ast.ImportFrom(module='__future__',
                                 names=[ast.alias(name='annotations')], level=0))
    module = types.ModuleType('gaussian_numeric_check')
    sys.modules[module.__name__] = module
    module.__dict__.update(
        np=np, math=math, dataclass=dataclass, asdict=asdict,
        Dict=Dict, List=List, Optional=Optional, Tuple=Tuple,
        fft2=np.fft.fft2, ifft2=np.fft.ifft2, fftshift=np.fft.fftshift,
    )
    tree = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(tree, 'gaussian.py', 'exec'), module.__dict__)
    return module, hashlib.sha256(source.encode('utf-8')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent / 'gaussian.py')
    parser.add_argument('--output', type=Path, default=Path('gaussian_mach_check.json'))
    args = parser.parse_args()
    module, source_hash = load_numeric_functions(args.source)
    rows = []
    for peak in (1.0, 0.5, 0.25):
        config = module.R2Config(nx=32, peak=peak, steps=8)
        solver, ns, populations, spectrum, metadata = module.make_r2_case(config)
        refined_spectrum = spectrum.copy()
        for _ in range(metadata['steps']):
            populations = module.direct_bgk_update(solver, populations)
            spectrum = ns.advance(spectrum, metadata['dt'], 4)
            refined_spectrum = ns.advance(refined_spectrum, metadata['dt'], 8)
        _, u, v, vorticity = module.macroscopic_output(
            solver, populations, metadata['velocity_scale_lattice_to_reference'])
        u_ns, v_ns = ns.velocity(spectrum)
        u_fine, v_fine = ns.velocity(refined_spectrum)
        vorticity_ns = module.velocity_to_vorticity_fd(
            u_ns, v_ns, 0, 2*np.pi, 0, 2*np.pi)
        row = dict(
            peak=peak, nx=32, steps=8, mach=metadata['max_initial_mach'],
            nu=ns.nu, time=metadata['final_time'],
            velocity_error=module.rel_l2(np.stack([u, v]), np.stack([u_ns, v_ns])),
            vorticity_error=module.rel_l2(vorticity, vorticity_ns),
            ns_time_check=module.rel_l2(np.stack([u_ns, v_ns]), np.stack([u_fine, v_fine])),
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    record = dict(
        scope='Classical BGK and NS deterministic functions from the released source.',
        settings='Fixed 32x32 grid, viscosity and final time; varied initial amplitude.',
        source_sha256=source_hash, numpy_version=np.__version__,
        python_version=sys.version, results=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
