# File locations

Paths below are relative to the repository root.

| Previous location | Current location |
| --- | --- |
| All root-level Python scripts | `scripts/`, with the same filenames and file contents |
| `MANUSCRIPT_CODE_MAP.md` | `docs/MANUSCRIPT_CODE_MAP.md` |
| `benchmark_settings.json` | `docs/benchmark_settings.json` |
| `sources.json` | `docs/sources.json`; `file` entries use repository-relative paths |
| `reference_2d.csv` | `run_logs/reference_2d.csv` |
| `gaussian_mach_check.json` | `run_logs/gaussian_mach_check.json` |
| `square_notebook_record.txt` | `run_logs/square_notebook_record.txt` |
| Supplied `run_logs/` CSVs | `run_logs/`, with unchanged filenames and contents |

The README command examples use `python scripts/<name>.py` from the
repository root. Solvers which import another supplied script still find it
in the same directory. Numerical methods, sampling settings and default
parameters are unchanged. `manifest.sha256` lists current package hashes.

Do not keep a second set of outdated Python scripts at the repository root.
Distribute the release ZIP as a release attachment if desired; the ZIP is
not duplicated inside this source tree. Update any manuscript or response
links to the current paths after uploading, and use the resulting commit
permalink for a fixed version containing both code and records.
