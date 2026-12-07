# Quantum orthogonal-moment lattice Boltzmann benchmarks

Python implementations of the density-jump, Gaussian-vortex, square-obstacle,
lid-driven-cavity, Kelvin–Helmholtz and Taylor–Green benchmarks. Deterministic
calculations evaluate the collision map; finite-shot calculations reconstruct
local collision outputs and feed the reconstructed populations into subsequent
updates.

All Python scripts are kept in the repository root. The
[manuscript–code map](MANUSCRIPT_CODE_MAP.md) identifies the calculation,
plotting and operator-check scripts for each section and figure. Parameter
records for all cases are collected in [benchmark_settings.json](benchmark_settings.json).

## Installation

Use Python 3.12. Run these commands from the directory containing this README:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dependency pins are retained from the supplied code release. Qiskit Aer is
used for circuit sampling; scikit-image is used for the 3D isosurface plots.
Give each experiment a separate output directory. Full node-wise shot runs
can be computationally expensive.

## Main calculations

| Benchmark | Command | Calculation |
| --- | --- | --- |
| Density jump | `python density_jump.py --nx 400 --nsteps 120 --shots 256 1024 --out-dir results/density` | Deterministic references, finite-shot profiles and post-selection probability convergence. |
| Gaussian vortices | `python gaussian.py --mode all --nx 32 --steps 8 --shots 512 2048 --out results/gaussian --pdf` | Deterministic QSRT/BGK, matched-grid NS and finite-shot reconstruction. Use `--mode deterministic` to omit shot runs. |
| Square obstacle, finite shots | `python square_aer.py shots --nx 32 --ny 16 --square-size 4 --steps 20 --tau 0.8 --seed 20260913 --out results/square_shots` | QSRT on 32 × 16 nodes, a four-cell square and 512/2048 shots per measurement circuit. |
| Square obstacle, exact reference | `python square_ideal.py --nx 32 --ny 16 --square-size 4 --nsteps 20 --tau 0.8 --output-dir results/square_ideal` | Exact local statevector QSRT with the same geometry, update and safeguards as the sampled calculation. |
| Square obstacle, deterministic comparison | `python square.py deterministic --out results/square_deterministic` | QSRT/QMRT/NS on 256 × 128 nodes, a 20-cell square and 2000 steps. |
| Cavity, grid refinement | `python cavity_grid.py --stage grid --output results/cavity_grid` | Deterministic QMRT at Re = 100 on 32², 64² and 128² grids. |
| Cavity, transient sampling | `python cavity_shots.py --stage transient --sampling-backend aer --output results/cavity_shots` | QMRT from rest on 32² nodes, 640 steps, 512/2048 shots and three seeds. |
| Kelvin–Helmholtz, deterministic | `python kelvin_helmholtz.py deterministic --out results/kh_deterministic` | QSRT/QMRT relaxation-time sweep with an NS reference. |
| Kelvin–Helmholtz, sampled | `python kelvin_helmholtz.py shots --out results/kh_shots` | Ideal-probability sampling on 256 × 128 nodes, up to 650 steps, 64/128/512/2048 shots. |
| Taylor–Green vortex | `python taylor_green.py run --out results/tg` | Deterministic D3Q19 QSRT/BGK/NS on 64³ nodes for 300 steps. |

## Plotting

```sh
python gaussian_ns.py results/gaussian
python square_shots.py --file512 results/square_shots/qsrt_periodic_square_512.dat --file2048 results/square_shots/qsrt_periodic_square_2048.dat --reference results/square_ideal/qsrt_periodic_square_ideal.dat --output-dir results/square_figures
python cavity.py --input results/cavity_shots
python tg_vorticity.py results/tg --method qom
```

The Gaussian driver also writes sampled comparisons. The cavity grid and
Kelvin–Helmholtz drivers produce their associated diagnostics directly. The
Taylor–Green driver writes the integral-history comparison; `tg_vorticity.py`
draws the four vorticity isosurfaces, coloured by local speed.

For the square error plot, pass the exact reference DAT using `--reference`.
Omitting it selects a different diagnostic, the midline antisymmetry residual.
The deterministic high-resolution square fields have separate plotting scripts:
`square_deterministic.py` and `square_notebook_fields.py`.

## Operator checks and amplitude sensitivity

```sh
python check_1d.py --output results/check_1d
python check_2d.py --output results/check_2d
python taylor_green.py check
python gaussian_mach_check.py --output results/gaussian_mach_check.json
```

`check_2d.py --cases square` selects only the deterministic square QMRT/MRT
comparison. `--quick` uses reduced grids and step counts for software checks,
not manuscript results. The checks distinguish same-input single-step
discrepancies from differences accumulated along separate trajectories.
Stored 2D reference values are in `reference_2d.csv`.

The Gaussian amplitude check uses NumPy and the deterministic functions in
`gaussian.py`. On the same 32² grid and eight-step horizon, amplitude factors
1, 1/2 and 1/4 give velocity differences of 15.71%, 7.91% and 4.07%, and
vorticity differences of 9.94%, 4.17% and 2.76%. The recorded calculation is
in `gaussian_mach_check.json`.

## Readout and numerical settings

Density-jump, Gaussian and square finite-shot calculations use signed Hadamard
readout. The cavity uses joint counts for magnitudes and classically supplied
signs. The manuscript Kelvin–Helmholtz driver samples ideal readout
probabilities directly; `kh_aer.py` retains the separate 64 × 32, 181-step
Aer calculation. The Taylor–Green comparison is deterministic.

The density-jump population floor is enabled at 1e-14. Sampled square runs
restore the prescribed conserved nonequilibrium moments and clip populations
to [1e-12, 10] after collision and after transport/reflection; the exact
reference has matching settings. This stabilisation also replaces nonfinite
values. The Kelvin–Helmholtz positivity limiter is disabled. These are switch
settings, not claims that the safeguards were never activated.

## Other retained files and reproducibility

`gaussian_shots.py`, `gaussian_shots_dat.py` and `kh_aer.py` retain alternative
drivers; their default settings differ from the current manuscript. Use the
main-calculation table above for the reported comparisons.
`square_notebook_record.txt` records the earlier high-resolution deterministic
notebook diagnostic. The source inventory is `sources.json`; current file
hashes are in `manifest.sha256`.

Configuration records specify the intended calculations and do not substitute
for execution logs. Original production fields and complete original random
seed/backend histories are not bundled here. New finite-shot runs can produce
different stochastic realisations. Preserve generated DAT/NPZ, CSV and JSON
files, the seed and environment versions for any newly reported run. Packaging
and path checks do not imply that all production-scale shot ensembles were rerun.

## Licence

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 浙江大学-ARC小组-段知予.

Third-party dependencies remain subject to their respective licences.
