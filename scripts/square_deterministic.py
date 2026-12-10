"""Replot the original deterministic square-obstacle comparison from the DAT fields."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from square_notebook_fields import build_rect_mask_from_xy, read_tecplot_point_dat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--x", type=float, default=1.7, help="Physical section coordinate")
    args = parser.parse_args()
    fields = {name: read_tecplot_point_dat(args.results / f"{name}_periodic_square.dat")[0]
              for name in ("ns", "qsrt", "qmrt")}
    grid = fields["qmrt"]
    x, y = grid["X"][0], grid["Y"][:, 0]
    if not x[0] <= args.x <= x[-1]:
        parser.error("The section lies outside the available grid.")
    for field in fields.values():
        if not all(np.array_equal(field[k], grid[k]) for k in ("X", "Y")):
            raise ValueError("All three fields must use the same grid.")
    mask = build_rect_mask_from_xy(grid, 1.15, 1.55, 0.85, 1.15)
    fig, axes = plt.subplots(3, 2, figsize=(8, 8.6), layout="constrained")
    styles = {"ns": "-", "qsrt": "--", "qmrt": ":"}
    for col, (variable, label) in enumerate([("u", "$u$"), ("vor", r"$\omega$")]):
        arrays = [np.ma.masked_where(mask, fields[name][variable]) for name in ("qmrt", "ns")]
        low, high = min(a.min() for a in arrays), max(a.max() for a in arrays)
        scale = max(abs(low), abs(high), 1e-14)
        for row, (name, arr) in enumerate(zip(("QMRT", "NS"), arrays)):
            ax = axes[row, col]
            limits = (-scale, scale) if variable == "vor" else (low, max(high, low + 1e-14))
            m = ax.pcolormesh(x, y, arr, shading="nearest", cmap="RdBu_r",
                              vmin=limits[0], vmax=limits[1])
            ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)",
                   title=f"({chr(97 + 2*row + col)}) {name}")
            fig.colorbar(m, ax=ax, label=label, shrink=.8)
        ax = axes[2, col]
        for name, field in fields.items():
            values = [np.interp(args.x, x, row) for row in field[variable]]
            ax.plot(y, values, styles[name], label=name.upper())
        ax.set(xlabel="y (m)", ylabel=label, title=f"({chr(101 + col)}) x = {args.x:g} m")
        ax.legend()
    for ext in ("pdf", "png"):
        fig.savefig(args.results / f"square_deterministic_comparison.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
