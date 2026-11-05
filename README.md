# Quantum orthogonal-moment lattice Boltzmann benchmarks

Python implementations of six QOM-LBM flow benchmarks. The deterministic runs evaluate the collision operator and advance the population field. The finite-shot runs reconstruct the local collision output at each step and stream the reconstructed populations on the lattice.

## Installation

Use a Python 3.12 virtual environment. From the repository root, run:

```sh
python -m venv .venv
# Linux or macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements list the versions used for the release checks. Finite-shot circuit execution uses the local Qiskit Aer simulator. The four-time vorticity plot uses scikit-image for surface extraction. Run the commands below from this directory and give each new experiment its own output directory.

## Start with a deterministic benchmark

```sh
python benchmarks/gaussian.py --mode deterministic --nx 32 --steps 8 --out results/gaussian --pdf
python plotting/gaussian_ns.py results/gaussian
```

The first command evolves the vortex pair to t = π/2 and writes the QSRT, BGK and spectral Navier–Stokes fields, their histories and an equivalence summary. The second draws the split vorticity field and the sectional profile. In `equivalence_summary.json`, the maximum single-step population discrepancy was 1.21e-16 on the release machine. The final relative velocity and vorticity differences from the NS reference were 0.15708 and 0.09943. They measure differences between flow solutions. The single-step check instead applies two collision implementations to the same input.

## Deterministic runs and figures

| Case | Command | Outputs |
| --- | --- | --- |
| 1D density jump | `python verification/check_1d.py --output results/check_1d` | QSRT and BGK density and velocity profiles in CSV/PDF, step histories and maximum discrepancies for 400 nodes over 120 steps, plus a 16-node check. |
| Gaussian vortex pair | First example above | Periodic 32 × 32 solution, matched-grid NS reference and a time-refinement check. |
| Square obstacle | `python benchmarks/square.py deterministic --out results/square` | QSRT, QMRT and reference fields, vorticity comparisons and histories on 256 × 128 nodes over 2000 steps. |
| Lid-driven cavity | `python benchmarks/cavity_grid.py --stage grid --output results/cavity_grid` | Deterministic QMRT at Re = 100 on 32², 64² and 128² grids. See `grid_errors.csv` and `Figures/` for relative velocity differences and centreline profiles. |
| Kelvin–Helmholtz layer | `python benchmarks/kelvin_helmholtz.py deterministic --out results/kh` | Relaxation-time sweep with QSRT and QMRT on 256 × 128 nodes and a 512 × 256 spectral NS reference. Each case records the valid comparison time. |
| 3D Taylor–Green vortex | `python benchmarks/taylor_green.py run --out results/tg` | D3Q19 QSRT, BGK and spectral NS on 64³ grids, 300 steps. Includes kinetic energy, enstrophy, peak vorticity and snapshots. |

The square-obstacle driver follows execution 20 of `2D-Square.ipynb`. It writes the QSRT, QMRT and NS fields. Execution 21 reads those three fields and excludes the obstacle from the Tecplot mesh. To regenerate its three streamwise-velocity previews, run `python plotting/square_notebook_fields.py results/square`. The default display mask is the rectangle recorded in that cell. The [run record](verification/square_notebook_record.txt) gives the final diagnostic from the notebook.

The original manuscript also compares QMRT and NS fields of streamwise velocity and vorticity, with profiles from all three solvers at x = 1.7 m. Run `python plotting/square_deterministic.py results/square` to reconstruct those six panels. This plotting script interpolates the profiles linearly in x.

For four vorticity isosurfaces at steps 30, 120, 210 and 300, run:

```sh
python plotting/tg_vorticity.py results/tg --method qom
python plotting/tg_vorticity.py results/tg --method ns
```

Each surface represents a level of vorticity magnitude. Its colour represents speed. Both figures use the same default level and colour scale.

## Operator equivalence

```sh
python benchmarks/taylor_green.py check
python verification/check_2d.py --quick --output results/check_2d_small
python verification/check_2d.py --output results/check_2d_full
```

The full 2D check pairs square and cavity QMRT with classical MRT. It checks both QSRT against BGK and QMRT against MRT in the Kelvin–Helmholtz sweep. Both maps receive identical populations at each comparison. Streaming and wall treatment are shared. The CSV distinguishes the maximum single-step discrepancy from the accumulated difference between two trajectories. For unstable states the KH check records the first rejected step. The corresponding full-run values are in [the reference table](verification/reference_2d.csv). Round-off maxima can vary with numerical libraries and hardware.

## Finite-shot runs

| Case | Measurement and feedback | Command |
| --- | --- | --- |
| Density jump | Node-wise Aer Hadamard tests for signed amplitudes. | `python benchmarks/density_jump.py --nx 400 --nsteps 120 --shots 256 1024 --out-dir results/density_shots` |
| Gaussian pair | Node-wise Aer Hadamard tests with 512 and 2048 shots per circuit. Includes the deterministic and NS comparisons. | `python benchmarks/gaussian.py --mode all --nx 32 --steps 8 --shots 512 2048 --out results/gaussian_shots --pdf` |
| Square obstacle | The distributed sampled implementation builds a **single-rate QSRT/BGK** collision circuit. Its default example is 32 × 16, 20 steps, 512 and 2048 shots. A separate deterministic branch tests QMRT. | `python variants/square_aer.py shots --out results/square_shots` |
| Lid-driven cavity | Aer joint counts give magnitudes. The local deterministic collision supplies the signs. The default transient study starts from rest and uses 32² nodes, 640 steps and three seeds at each of 512 and 2048 shots. | `python benchmarks/cavity_shots.py --stage transient --sampling-backend aer --output results/cavity_shots` |
| Kelvin–Helmholtz layer | The matched-grid run draws binomial counts directly from ideal circuit probabilities on 256 × 128 nodes for up to 650 steps. The separate Aer variant executes the circuits on 64 × 32 nodes for up to 181 steps. Both use 64, 128, 512 and 2048 shots. | `python benchmarks/kelvin_helmholtz.py shots --out results/kh_direct` or `python variants/kh_aer.py shots --out results/kh_aer` |

For the cavity field plots use `python plotting/cavity.py --input results/cavity_shots`. To run the local wall-permutation circuit checks separately use `python benchmarks/cavity_shots.py --stage boundary --output results/wall`.

For a matched statevector reference to the square QSRT shots example use the following commands. The two solvers must use the same geometry, relaxation time, number of steps, projection and stabilisation settings.

```sh
python benchmarks/square_ideal.py --output-dir results/square_ideal
python plotting/square_shots.py --file512 results/square_shots/qsrt_periodic_square_512.dat --file2048 results/square_shots/qsrt_periodic_square_2048.dat --reference results/square_ideal/qsrt_periodic_square_ideal.dat --output-dir results/square_figures
```

The manuscript describes the square finite-shot comparison as QMRT. The available sampled driver calls `build_bgk_amplitude_circuit` with one relaxation rate. The operator-level QMRT result can be reproduced separately with `verification/check_2d.py --cases square`. The notebook records deterministic fields and streamwise-velocity previews. The revised figure 9 shows sampled vorticity and a profile. Matching its three panels to a specific finite-shot solver requires the corresponding simulation outputs or run log.

The two earlier Gaussian drivers are in `variants/`. `gaussian_shots.py` defaults to 64, 512 and 2048 shots. `gaussian_shots_dat.py` exports final DAT files and defaults to 64, 256 and 2048. For the current matched-grid comparison use `benchmarks/gaussian.py`.

## Release checks

The 256 × 128 square-obstacle notebook run was repeated through all 2000 steps. All nine final pairwise field discrepancies agree with the stored diagnostic to its printed precision. The 400-node deterministic density jump and the 32² eight-step deterministic Gaussian comparison were rerun at the reported resolution. Reduced calculations exercised the 2D operator checks, the cavity refinement and boundary circuits, the KH spectral and sampled branches, the square deterministic and sampled branches, and the D3Q19 spectral solver and vorticity plots. Finite-shot tests used short trajectories; the full production shot ensembles were not rerun for this release. The source inventory and input-file hashes are in `sources.json`.
