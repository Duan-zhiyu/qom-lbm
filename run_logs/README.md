# Execution histories and validation records

The files below are supplied numerical records. Their contents are copied
unchanged; reorganising the repository does not rerun the simulations.

| File | Calculation and coverage |
| --- | --- |
| [true_shots_history.csv](true_shots_history.csv) | Square-obstacle finite-shot QSRT: one row per step and shot budget, steps 1–20, 512/2048 shots, active nodes, executed circuits, measurement counts and flow diagnostics. |
| [true_shots_summary.csv](true_shots_summary.csv) | Two final rows recording the 32 × 16 grid, four-cell square, tau = 0.8, 20 steps, seed 20260913, cumulative counts and final diagnostics. |
| [reference_2d.csv](reference_2d.csv) | Recorded deterministic QOM/classical equivalence checks. The `square_QMRT` row is the 256 × 128, 2000-step QMRT/MRT comparison. Same-input update discrepancies and separate-trajectory discrepancies have different columns. |
| [square_notebook_record.txt](square_notebook_record.txt) | Earlier 256 × 128, 2000-step deterministic notebook calculation: settings and final QSRT/QMRT/NS diagnostics. This is distinct from the QMRT/MRT equivalence record. |
| [gaussian_mach_check.json](gaussian_mach_check.json) | Deterministic Gaussian amplitude-sensitivity calculation at 32² and eight steps, including velocity/vorticity differences, Mach numbers and NS time-step checks. |
| [record_index.json](record_index.json) | Inventory and SHA-256 hashes of these supplied files, plus basic CSV consistency checks performed during packaging. |

## Square-obstacle reproduction

Both sampled trajectories reach step 20. Each uses 62,520 measurement
circuits in total; the 512- and 2048-shot trajectories use 32,010,240 and
128,040,960 backend measurement shots, respectively. The `shots` column
means shots per measurement circuit, not a total per time step.

The supplied files are reproduction records, not a recovered log of the
original manuscript figure. The two CSVs do not contain the final DAT/NPZ
fields or a full environment/console-log archive. Preserve those outputs
alongside the CSVs when archiving a new calculation.

To produce a new sampled result, run from the repository root:

```sh
python scripts/square_aer.py shots --nx 32 --ny 16 --square-size 4 --steps 20 --tau 0.8 --seed 20260913 --out results/square_shots
```

For the matched deterministic reference and plotting commands, see the
[main README](../README.md#main-calculations) and its
[plotting section](../README.md#plotting). These commands use the preserved
scripts in [scripts/](../scripts/). Newly generated results are written to
`results/`; they do not replace the supplied records in this directory.
