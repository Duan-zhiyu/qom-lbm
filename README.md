# Quantum orthogonal-moment lattice Boltzmann benchmarks

Python implementations of the density-jump, Gaussian-vortex, square-obstacle,
lid-driven-cavity, Kelvin–Helmholtz and Taylor–Green benchmarks. Deterministic
calculations evaluate the collision map; finite-shot calculations reconstruct
local collision outputs and feed the reconstructed populations into subsequent
updates.

## Repository layout

```text
QOM-LBM-code/
|-- README.md
|-- LICENSE
|-- CITATION.bib
|-- requirements.txt
|-- manifest.sha256
|-- scripts/       Calculation, plotting and verification scripts
|-- docs/          Manuscript correspondence, configurations and source inventory
`-- run_logs/      Supplied execution histories and numerical validation records
```

All Python scripts remain together in `scripts/`, preserving their local
imports. Run the commands below from the repository root, which contains
this README. New calculations write to `results/`; the supplied records
remain in `run_logs/`.

- [Manuscript–code correspondence](docs/MANUSCRIPT_CODE_MAP.md)
- [Benchmark configurations](docs/benchmark_settings.json)
- [Execution and validation records](run_logs/README.md)
- [Source inventory](docs/sources.json)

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
| Density jump | `python scripts/density_jump.py --nx 400 --nsteps 120 --shots 256 1024 --out-dir results/density` | Deterministic references, finite-shot profiles and post-selection probability convergence. |
| Gaussian vortices | `python scripts/gaussian.py --mode all --nx 32 --steps 8 --shots 512 2048 --out results/gaussian --pdf` | Deterministic QSRT/BGK, matched-grid NS and finite-shot reconstruction. Use `--mode deterministic` to omit shot runs. |
| Square obstacle, finite shots | `python scripts/square_aer.py shots --nx 32 --ny 16 --square-size 4 --steps 20 --tau 0.8 --seed 20260913 --out results/square_shots` | QSRT on 32 × 16 nodes, a four-cell square and 512/2048 shots per measurement circuit. |
| Square obstacle, exact reference | `python scripts/square_ideal.py --nx 32 --ny 16 --square-size 4 --nsteps 20 --tau 0.8 --output-dir results/square_ideal` | Exact local statevector QSRT with the same geometry, update and safeguards as the sampled calculation. |
| Square obstacle, deterministic comparison | `python scripts/square.py deterministic --out results/square_deterministic` | QSRT/QMRT/NS on 256 × 128 nodes, a 20-cell square and 2000 steps. |
| Cavity, grid refinement | `python scripts/cavity_grid.py --stage grid --output results/cavity_grid` | Deterministic QMRT at Re = 100 on 32², 64² and 128² grids. |
| Cavity, transient sampling | `python scripts/cavity_shots.py --stage transient --sampling-backend aer --output results/cavity_shots` | QMRT from rest on 32² nodes, 640 steps, 512/2048 shots and three seeds. |
| Kelvin–Helmholtz, deterministic | `python scripts/kelvin_helmholtz.py deterministic --out results/kh_deterministic` | QSRT/QMRT relaxation-time sweep with an NS reference. |
| Kelvin–Helmholtz, sampled | `python scripts/kelvin_helmholtz.py shots --out results/kh_shots` | Ideal-probability sampling on 256 × 128 nodes, up to 650 steps, 64/128/512/2048 shots. |
| Taylor–Green vortex | `python scripts/taylor_green.py run --out results/tg` | Deterministic D3Q19 QSRT/BGK/NS on 64³ nodes for 300 steps. |

## Plotting

```sh
python scripts/gaussian_ns.py results/gaussian
python scripts/square_shots.py --file512 results/square_shots/qsrt_periodic_square_512.dat --file2048 results/square_shots/qsrt_periodic_square_2048.dat --reference results/square_ideal/qsrt_periodic_square_ideal.dat --output-dir results/square_figures
python scripts/cavity.py --input results/cavity_shots
python scripts/tg_vorticity.py results/tg --method qom
```

The Gaussian driver also writes sampled comparisons. The cavity grid and
Kelvin–Helmholtz drivers produce their associated diagnostics directly. The
Taylor–Green driver writes the integral-history comparison; `scripts/tg_vorticity.py`
draws the four vorticity isosurfaces, coloured by local speed.

For the square error plot, pass the exact reference DAT using `--reference`.
Omitting it selects a different diagnostic, the midline antisymmetry residual.
The deterministic high-resolution square fields have separate plotting scripts:
`scripts/square_deterministic.py` and `scripts/square_notebook_fields.py`.

## Operator checks and amplitude sensitivity

```sh
python scripts/check_1d.py --output results/check_1d
python scripts/check_2d.py --output results/check_2d
python scripts/taylor_green.py check
python scripts/gaussian_mach_check.py --output results/gaussian_mach_check.json
```

`scripts/check_2d.py --cases square` selects only the deterministic square QMRT/MRT
comparison. `--quick` uses reduced grids and step counts for software checks,
not manuscript results. The checks distinguish same-input single-step
discrepancies from differences accumulated along separate trajectories.
Stored 2D reference values are in [run_logs/reference_2d.csv](run_logs/reference_2d.csv).

The Gaussian amplitude check uses NumPy and the deterministic functions in
`scripts/gaussian.py`. On the same 32² grid and eight-step horizon, amplitude factors
1, 1/2 and 1/4 give velocity differences of 15.71%, 7.91% and 4.07%, and
vorticity differences of 9.94%, 4.17% and 2.76%. The recorded calculation is
in [run_logs/gaussian_mach_check.json](run_logs/gaussian_mach_check.json).

## Readout and numerical settings

Density-jump, Gaussian and square finite-shot calculations use signed Hadamard
readout. The cavity uses joint counts for magnitudes and classically supplied
signs. The manuscript Kelvin–Helmholtz driver samples ideal readout
probabilities directly; `scripts/kh_aer.py` retains the separate 64 × 32, 181-step
Aer calculation. The Taylor–Green comparison is deterministic.

The density-jump population floor is enabled at 1e-14. Sampled square runs
restore the prescribed conserved nonequilibrium moments and clip populations
to [1e-12, 10] after collision and after transport/reflection; the exact
reference has matching settings. This stabilisation also replaces nonfinite
values. The Kelvin–Helmholtz positivity limiter is disabled. These are switch
settings, not claims that the safeguards were never activated.

## Other retained files and reproducibility

`scripts/gaussian_shots.py`, `scripts/gaussian_shots_dat.py` and `scripts/kh_aer.py` retain alternative
drivers; their default settings differ from the current manuscript. Use the
main-calculation table above for the reported comparisons.
[run_logs/square_notebook_record.txt](run_logs/square_notebook_record.txt) records the earlier high-resolution deterministic
notebook diagnostic. The source inventory is [docs/sources.json](docs/sources.json); current file
hashes are in `manifest.sha256`.

Configuration records specify the intended calculations. Actual supplied
execution histories and validation results are indexed in
[run_logs/README.md](run_logs/README.md). The supplied square-obstacle CSVs
record both 512- and 2048-shot trajectories through step 20, including the
seed, circuit counts and final diagnostics. They are reproduction records;
they are not relabelled as the original figure's execution log. The supplied
records do not include the corresponding DAT/NPZ fields or a full environment
and console-log archive. New finite-shot runs can produce different
stochastic realisations.

## Citation

如果本代码对你的研究有帮助，请引用我们的论文。

If this code is helpful to your research, please cite our paper:

```bibtex
@unpublished{Duan2026QOMLBM,
  author = {Duan, Zhiyu and Zhao, Wenwen and Wang, Ziteng and Xiong, Shiying and Chen, Weifang},
  title  = {Structure-preserving quantum lattice {Boltzmann} method for non-equilibrium kinetic simulations},
  year   = {2026},
  note   = {Manuscript submitted to Journal of Fluid Mechanics}
}
```

The same entry is available in [CITATION.bib](CITATION.bib). It describes the
submitted manuscript; replace it with the published bibliographic details
when they become available. Citation is requested for academic attribution
and is not an additional condition of the MIT License.

## Licence

The accompanying code is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 浙江大学-ARC小组-段知予.

Third-party dependencies remain subject to their respective licences.
