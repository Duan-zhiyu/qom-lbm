"""Plot the square-cylinder 512/2048 true-shot results from Tecplot DAT files.

Run this script in the directory containing the two DAT files.  It does
not contain an assigned data directory.  By default it automatically finds
the files whose names contain 512 and 2048.

Outputs
-------
1. Vorticity half-field comparison: upper half = 512 shots, lower half =
   2048 shots.
2. Error half-field comparison.  With only the two shot files, the error is
   the normalized midline antisymmetry residual of each result.  If an ideal
   or reference DAT file is supplied with --reference, the plot instead shows
   the normalized absolute error of each shot result relative to that file.
3. Vorticity profiles at x = 1.7, including a CSV containing the plotted data.

The obstacle is drawn with a Rectangle patch rather than a contour of the
Boolean mask, so its corners remain square.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


@dataclass
class TecplotField:
    path: Path
    x: np.ndarray
    y: np.ndarray
    fields: dict[str, np.ndarray]

    def get(self, *names: str) -> np.ndarray:
        for name in names:
            key = name.lower()
            if key in self.fields:
                return self.fields[key]
        available = ", ".join(sorted(self.fields))
        raise KeyError(
            f"None of {names!r} is present in {self.path.name}. "
            f"Available fields: {available}"
        )


def parse_tecplot_dat(path: Path) -> TecplotField:
    """Read POINT-format Tecplot data written by export_flow_field_dat()."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as stream:
        title_line = stream.readline()
        variables_line = stream.readline()
        zone_line = stream.readline()

    if not title_line or not variables_line or not zone_line:
        raise ValueError(f"{path} does not contain the expected three-line header.")

    variables = re.findall(r'"([^"]+)"', variables_line)
    if len(variables) < 3:
        raise ValueError(f"Cannot parse VARIABLES line in {path}: {variables_line!r}")

    match_i = re.search(r"\bI\s*=\s*(\d+)", zone_line, flags=re.IGNORECASE)
    match_j = re.search(r"\bJ\s*=\s*(\d+)", zone_line, flags=re.IGNORECASE)
    if match_i is None or match_j is None:
        raise ValueError(f"Cannot parse I and J from ZONE line in {path}.")

    nx = int(match_i.group(1))
    ny = int(match_j.group(1))
    data = np.loadtxt(path, skiprows=3)
    data = np.atleast_2d(data)

    if data.shape != (nx * ny, len(variables)):
        raise ValueError(
            f"Unexpected data shape in {path}: got {data.shape}, "
            f"expected {(nx * ny, len(variables))}."
        )

    arrays = {
        name.lower(): data[:, column].reshape(ny, nx)
        for column, name in enumerate(variables)
    }
    x_grid = arrays.pop("x")
    y_grid = arrays.pop("y")

    return TecplotField(
        path=path,
        x=x_grid[0, :].copy(),
        y=y_grid[:, 0].copy(),
        fields=arrays,
    )


def _file_score(path: Path, shots: int) -> tuple[int, int, str]:
    name = path.name.lower()
    score = 0
    if re.search(rf"(?<!\d){shots}(?!\d)", name):
        score += 20
    if "square" in name:
        score += 8
    if "periodic" in name:
        score += 4
    if "qsrt" in name or "qstr" in name:
        score += 3
    if "history" in name or "summary" in name:
        score -= 30
    return score, -len(name), name


def find_shot_file(shots: int, supplied: str | None) -> Path:
    if supplied:
        path = Path(supplied)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    candidates = [
        path
        for path in Path.cwd().glob("*.dat")
        if re.search(rf"(?<!\d){shots}(?!\d)", path.stem)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No DAT file containing the standalone number {shots} was found "
            f"in {Path.cwd()}."
        )

    candidates.sort(key=lambda item: _file_score(item, shots), reverse=True)
    best_score = _file_score(candidates[0], shots)
    tied = [path for path in candidates if _file_score(path, shots) == best_score]
    if len(tied) > 1:
        choices = "\n  ".join(str(path) for path in tied)
        raise RuntimeError(
            f"More than one equally suitable {shots}-shot DAT file was found:\n"
            f"  {choices}\nUse --file{shots} to select one."
        )
    return candidates[0]


def verify_compatible(a: TecplotField, b: TecplotField) -> None:
    if a.x.shape != b.x.shape or a.y.shape != b.y.shape:
        raise ValueError("The two DAT files use different grid sizes.")
    if not np.allclose(a.x, b.x) or not np.allclose(a.y, b.y):
        raise ValueError("The two DAT files use different grid coordinates.")


def infer_solid_mask(data: TecplotField) -> np.ndarray:
    """Use rho=0 inside the obstacle, as written by the simulation code."""
    if "rho" in data.fields:
        rho = data.fields["rho"]
        scale = max(float(np.nanmax(np.abs(rho))), 1.0)
        mask = (~np.isfinite(rho)) | (np.abs(rho) <= 1.0e-12 * scale)
    else:
        u = data.get("u", "ux")
        v = data.get("v", "uy")
        w = data.get("vor", "vorticity", "omega")
        scale = max(
            float(np.nanmax(np.abs(u))),
            float(np.nanmax(np.abs(v))),
            float(np.nanmax(np.abs(w))),
            1.0,
        )
        mask = (
            (np.abs(u) <= 1.0e-13 * scale)
            & (np.abs(v) <= 1.0e-13 * scale)
            & (np.abs(w) <= 1.0e-13 * scale)
        )

    if not np.any(mask):
        raise ValueError(
            f"No solid nodes could be identified in {data.path.name}. "
            "The expected files set rho=0 inside the obstacle."
        )
    return mask


def coordinate_spacing(values: np.ndarray) -> float:
    diffs = np.diff(values)
    if diffs.size == 0 or not np.allclose(diffs, diffs[0]):
        raise ValueError("Only a uniform structured grid is supported.")
    return float(diffs[0])


def rectangle_geometry(
    x: np.ndarray,
    y_centered: np.ndarray,
    solid_mask: np.ndarray,
) -> tuple[float, float, float, float]:
    rows, columns = np.where(solid_mask)
    dx = coordinate_spacing(x)
    dy = coordinate_spacing(y_centered)
    left = float(x[columns.min()] - 0.5 * dx)
    bottom = float(y_centered[rows.min()] - 0.5 * dy)
    width = float((columns.max() - columns.min() + 1) * dx)
    height = float((rows.max() - rows.min() + 1) * dy)
    return left, bottom, width, height


def add_square_obstacle(
    ax: plt.Axes,
    rectangle: tuple[float, float, float, float],
) -> None:
    left, bottom, width, height = rectangle
    ax.add_patch(
        Rectangle(
            (left, bottom),
            width,
            height,
            facecolor="0.25",
            edgecolor="black",
            linewidth=0.8,
            zorder=20,
        )
    )


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_half_field(
    x: np.ndarray,
    y_centered: np.ndarray,
    upper_field: np.ndarray,
    lower_field: np.ndarray,
    display_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    levels: np.ndarray,
    cmap: str,
    colorbar_label: str,
    title: str,
    output_dir: Path,
    stem: str,
) -> None:
    X, Y = np.meshgrid(x, y_centered, indexing="xy")
    combined = np.where(Y >= 0.0, upper_field, lower_field)
    # The Rectangle patch covers the solid exactly.  Do not mask the solid in
    # contourf because quad masking removes the neighbouring corner cells and
    # creates a white rectangular halo around a small obstacle.
    plot_mask = np.asarray(display_mask, dtype=bool) & ~np.asarray(
        obstacle_mask, dtype=bool
    )
    plot_mask |= ~np.isfinite(combined)
    combined = np.ma.array(combined, mask=plot_mask)

    fig, ax = plt.subplots(figsize=(7.4, 3.7), constrained_layout=True)
    mappable = ax.contourf(
        X,
        Y,
        combined,
        levels=levels,
        cmap=cmap,
        extend="both" if levels[0] < 0.0 else "max",
        corner_mask=False,
    )
    add_square_obstacle(ax, rectangle_geometry(x, y_centered, obstacle_mask))
    ax.axhline(0.0, color="black", linewidth=0.8, zorder=21)
    ax.text(
        0.985,
        0.965,
        "512 shots",
        ha="right",
        va="top",
        transform=ax.transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.8},
    )
    ax.text(
        0.985,
        0.035,
        "2048 shots",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.8},
    )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y-y_c$")
    ax.set_title(title)
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(float(y_centered.min()), float(y_centered.max()))
    ax.set_aspect("equal", adjustable="box")
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)
    colorbar = fig.colorbar(mappable, ax=ax, pad=0.025)
    colorbar.set_label(colorbar_label)
    save_figure(fig, output_dir, stem)


def antisymmetry_error(
    vorticity: np.ndarray,
    solid_mask: np.ndarray,
    normalization: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return |w(x,y)+w(x,2yc-y)|/normalization for antisymmetric w."""
    reflected = np.flipud(vorticity)
    reflected_mask = np.flipud(solid_mask)
    error = np.abs(vorticity + reflected) / normalization
    error_mask = solid_mask | reflected_mask | (~np.isfinite(error))
    return error, error_mask


def interpolate_profile_x(
    x: np.ndarray,
    field: np.ndarray,
    target_x: float,
) -> np.ndarray:
    if target_x < float(x.min()) or target_x > float(x.max()):
        raise ValueError(
            f"Requested x={target_x} lies outside [{x.min()}, {x.max()}]."
        )
    return np.asarray([np.interp(target_x, x, row) for row in field], dtype=float)


def plot_profiles(
    y: np.ndarray,
    y_centered: np.ndarray,
    profile_512: np.ndarray,
    profile_2048: np.ndarray,
    target_x: float,
    output_dir: Path,
) -> None:
    difference = np.abs(profile_512 - profile_2048)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), constrained_layout=True)

    axes[0].plot(profile_512, y_centered, "--", color="#c23b22", linewidth=1.7, label="512 shots")
    axes[0].plot(profile_2048, y_centered, ":", color="#d18f00", linewidth=2.0, label="2048 shots")
    axes[0].axvline(0.0, color="0.55", linewidth=0.7)
    axes[0].set_xlabel(r"$\omega$")
    axes[0].set_ylabel(r"$y-y_c$")
    axes[0].set_title(rf"Vorticity at $x={target_x:g}$")
    axes[0].legend(frameon=False)

    axes[1].plot(difference, y_centered, color="black", linewidth=1.5)
    axes[1].set_xlabel(r"$|\omega_{512}-\omega_{2048}|$")
    axes[1].set_ylabel(r"$y-y_c$")
    axes[1].set_title("Absolute profile difference")

    for ax in axes:
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)

    stem_x = str(target_x).replace("-", "m").replace(".", "p")
    save_figure(
        fig,
        output_dir,
        f"square_true_shots_x{stem_x}_vorticity_profiles",
    )

    csv_path = output_dir / f"square_true_shots_x{stem_x}_vorticity_profiles.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "y",
                "y_minus_centerline",
                "vorticity_512",
                "vorticity_2048",
                "absolute_difference",
            ]
        )
        writer.writerows(
            zip(y, y_centered, profile_512, profile_2048, difference)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file512", help="Optional 512-shot DAT filename.")
    parser.add_argument("--file2048", help="Optional 2048-shot DAT filename.")
    parser.add_argument(
        "--reference",
        help=(
            "Optional ideal/reference DAT file. If omitted, the second cloud "
            "plot shows the midline antisymmetry error of each shot result."
        ),
    )
    parser.add_argument(
        "--x-profile",
        type=float,
        default=1.7,
        help="Streamwise coordinate used for the profile comparison.",
    )
    parser.add_argument(
        "--output-dir",
        default="square_true_shots_plots",
        help="Output folder created below the current directory.",
    )
    args = parser.parse_args()

    configure_matplotlib()
    path_512 = find_shot_file(512, args.file512)
    path_2048 = find_shot_file(2048, args.file2048)
    print(f"512-shot file : {path_512}")
    print(f"2048-shot file: {path_2048}")

    data_512 = parse_tecplot_dat(path_512)
    data_2048 = parse_tecplot_dat(path_2048)
    verify_compatible(data_512, data_2048)

    x = data_512.x
    y = data_512.y
    # The index-centred axis is the average of the first and last grid lines.
    # This is also the symmetry axis of an even-sized square mask constructed
    # by make_channel_square_geometry().
    y_center = 0.5 * float(y[0] + y[-1])
    y_centered = y - y_center

    w_512 = data_512.get("vor", "vorticity", "omega")
    w_2048 = data_2048.get("vor", "vorticity", "omega")
    solid_512 = infer_solid_mask(data_512)
    solid_2048 = infer_solid_mask(data_2048)
    if not np.array_equal(solid_512, solid_2048):
        raise ValueError("The obstacle masks in the two DAT files are different.")
    solid_mask = solid_512
    fluid_mask = ~solid_mask

    output_dir = Path(args.output_dir)
    vorticity_scale = max(
        float(np.nanmax(np.abs(w_512[fluid_mask]))),
        float(np.nanmax(np.abs(w_2048[fluid_mask]))),
        1.0e-14,
    )
    vorticity_levels = np.linspace(-vorticity_scale, vorticity_scale, 81)
    plot_half_field(
        x=x,
        y_centered=y_centered,
        upper_field=w_512,
        lower_field=w_2048,
        display_mask=solid_mask,
        obstacle_mask=solid_mask,
        levels=vorticity_levels,
        cmap="RdBu_r",
        colorbar_label=r"$\omega$",
        title="Vorticity comparison",
        output_dir=output_dir,
        stem="square_true_shots_vorticity_half_comparison",
    )

    if args.reference:
        reference = parse_tecplot_dat(Path(args.reference))
        verify_compatible(data_512, reference)
        w_reference = reference.get("vor", "vorticity", "omega")
        reference_scale = max(
            float(np.nanmax(np.abs(w_reference[fluid_mask]))), 1.0e-14
        )
        error_512 = np.abs(w_512 - w_reference) / reference_scale
        error_2048 = np.abs(w_2048 - w_reference) / reference_scale
        error_mask = solid_mask
        error_label = r"$|\omega_{\mathrm{shots}}-\omega_{\mathrm{ref}}|/\max|\omega_{\mathrm{ref}}|$"
        error_title = "Normalized vorticity error relative to reference"
        error_stem = "square_true_shots_reference_error_half_comparison"
    else:
        error_512, mask_512 = antisymmetry_error(
            w_512, solid_mask, vorticity_scale
        )
        error_2048, mask_2048 = antisymmetry_error(
            w_2048, solid_mask, vorticity_scale
        )
        error_mask = mask_512 | mask_2048
        error_label = r"$|\omega(x,y)+\omega(x,2y_c-y)|/\omega_{\max}$"
        error_title = "Midline antisymmetry error"
        error_stem = "square_true_shots_symmetry_error_half_comparison"

    valid_error = ~error_mask
    error_scale = max(
        float(np.nanmax(error_512[valid_error])),
        float(np.nanmax(error_2048[valid_error])),
        1.0e-14,
    )
    error_levels = np.linspace(0.0, error_scale, 81)
    plot_half_field(
        x=x,
        y_centered=y_centered,
        upper_field=error_512,
        lower_field=error_2048,
        display_mask=error_mask,
        obstacle_mask=solid_mask,
        levels=error_levels,
        cmap="magma",
        colorbar_label=error_label,
        title=error_title,
        output_dir=output_dir,
        stem=error_stem,
    )

    profile_512 = interpolate_profile_x(x, w_512, args.x_profile)
    profile_2048 = interpolate_profile_x(x, w_2048, args.x_profile)
    plot_profiles(
        y=y,
        y_centered=y_centered,
        profile_512=profile_512,
        profile_2048=profile_2048,
        target_x=args.x_profile,
        output_dir=output_dir,
    )

    print(f"Midline y_c   : {y_center:.12g}")
    print(f"Output folder : {output_dir.resolve()}")
    print("Finished.")


if __name__ == "__main__":
    main()
