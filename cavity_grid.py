#!/usr/bin/env python3
"""D2Q9 lid-driven cavity with diffusive grid refinement, moving walls and optional Aer sampling."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qom_lid_matplotlib")
)

import numpy as np


# D2Q9 ordering used in the manuscript.
C = np.asarray(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ],
    dtype=np.int64,
)

W = np.asarray(
    [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
     1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0],
    dtype=np.float64,
)

OPPOSITE = np.asarray([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
CS2 = 1.0 / 3.0
KH_CMAP = "RdBu_r"
KH_COLOR_INTERVALS = 32
MANUSCRIPT_DPI = 600
DEFAULT_SHOT_BUDGETS = (512, 2048)


# Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, Tables I-II, Re=100.
# Coordinates are normalized by the cavity side length and velocities by
# the lid speed.  The values are embedded to make the benchmark reproducible
# without any network access at run time.
GHIA_RE100_U_Y = np.asarray(
    [
        1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344,
        0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703,
        0.0625, 0.0547, 0.0000,
    ],
    dtype=np.float64,
)
GHIA_RE100_U = np.asarray(
    [
        1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151,
        0.00332, -0.13641, -0.20581, -0.21090, -0.15662,
        -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000,
    ],
    dtype=np.float64,
)
GHIA_RE100_V_X = np.asarray(
    [
        1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594,
        0.8047, 0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781,
        0.0703, 0.0625, 0.0000,
    ],
    dtype=np.float64,
)
GHIA_RE100_V = np.asarray(
    [
        0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914,
        -0.22445, -0.24533, 0.05454, 0.17527, 0.17507, 0.16077,
        0.12317, 0.10890, 0.10091, 0.09233, 0.00000,
    ],
    dtype=np.float64,
)
GHIA_RE100_PRIMARY_VORTEX = (0.6172, 0.7344)


# Unnormalized orthogonal-moment matrix from the D2Q9 appendix.
M_D2Q9 = np.asarray(
    [
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 0, -1, 0, 1, -1, -1, 1],
        [0, 0, 1, 0, -1, 1, 1, -1, -1],
        [-4, -1, -1, -1, -1, 2, 2, 2, 2],
        [4, -2, -2, -2, -2, 1, 1, 1, 1],
        [0, 0, -2, 0, 2, 1, 1, -1, -1],
        # P6 = [3(cx^2 + cy^2) - 5] cx.  The axial entries are -2,+2.
        [0, -2, 0, 2, 0, 1, -1, -1, 1],
        [0, 1, -1, 1, -1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, -1, 1, -1],
    ],
    dtype=np.float64,
)

D_D2Q9 = np.asarray([9, 6, 6, 36, 36, 12, 12, 4, 4], dtype=np.float64)
Q_D2Q9 = M_D2Q9 / np.sqrt(D_D2Q9)[:, None]


@dataclass(frozen=True)
class CaseConfig:
    reynolds: float
    nx: int = 16
    ny: int = 16
    steps: int = 300
    lid_velocity: float = 0.1
    model: str = "qmrt"
    shots: int = 10_000
    seed: int = 12_345
    sampling_backend: str = "aer"
    physical_length_m: float = 1.0
    moving_lid_corners: bool = False
    convergence_tolerance: float = 0.0

    @property
    def cavity_length(self) -> float:
        # With halfway bounce-back, the walls lie half a lattice spacing
        # outside the first and last fluid nodes, so L = ny in lattice units.
        return float(self.ny)

    @property
    def viscosity(self) -> float:
        return self.lid_velocity * self.cavity_length / self.reynolds

    @property
    def tau(self) -> float:
        return 0.5 + self.viscosity / CS2

    @property
    def omega(self) -> float:
        return 1.0 / self.tau


@dataclass(frozen=True)
class ComparisonConfig:
    """Configuration for the manuscript comparison workflow."""

    reynolds: float = 100.0
    nx: int = 32
    ny: int = 32
    spinup_steps: int = 0
    shot_steps: int = 640
    lid_velocity: float = 0.1
    model: str = "qmrt"
    shot_budgets: tuple[int, int] = DEFAULT_SHOT_BUDGETS
    seed: int = 12_345
    sampling_backend: str = "aer"
    physical_length_m: float = 1.0
    moving_lid_corners: bool = False

    @property
    def cavity_length(self) -> float:
        return float(self.ny)

    @property
    def viscosity(self) -> float:
        return self.lid_velocity * self.cavity_length / self.reynolds

    @property
    def tau(self) -> float:
        return 0.5 + self.viscosity / CS2

    @property
    def omega(self) -> float:
        return 1.0 / self.tau


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """Return the standard second-order D2Q9 equilibrium populations."""
    cu = (
        C[:, 0, None, None] * ux[None, :, :]
        + C[:, 1, None, None] * uy[None, :, :]
    )
    u2 = ux * ux + uy * uy
    return W[:, None, None] * rho[None, :, :] * (
        1.0
        + cu / CS2
        + 0.5 * cu * cu / (CS2 * CS2)
        - 0.5 * u2[None, :, :] / CS2
    )


def macroscopic(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover density and velocity from the D2Q9 populations."""
    rho = np.sum(f, axis=0)
    invalid = (rho <= 0.0) | ~np.isfinite(rho)
    if np.any(invalid):
        y_bad, x_bad = np.argwhere(invalid)[0]
        finite_rho = rho[np.isfinite(rho)]
        rho_min = float(np.min(finite_rho)) if finite_rho.size else float("nan")
        rho_max = float(np.max(finite_rho)) if finite_rho.size else float("nan")
        raise FloatingPointError(
            "Non-positive or non-finite density encountered: "
            f"rho_min={rho_min:.6e}, rho_max={rho_max:.6e}, "
            f"first invalid node=(x={x_bad}, y={y_bad})."
        )
    ux = np.tensordot(C[:, 0], f, axes=(0, 0)) / rho
    uy = np.tensordot(C[:, 1], f, axes=(0, 0)) / rho
    return rho, ux, uy


def modal_eigenvalues(omega: float, model: str) -> np.ndarray:
    """Return the branch-selected QOM modal contraction factors."""
    model = model.lower()
    if model == "qsrt":
        relaxation_rates = np.asarray([0, 0, 0] + [omega] * 6, dtype=float)
    elif model == "qmrt":
        # Manuscript ordering:
        # [rho, jx, jy, energy, energy-square, qy, qx, pxx, pxy].
        # Stress modes use the viscosity-determined rate omega.
        relaxation_rates = np.asarray(
            [0.0, 0.0, 0.0, 1.55, 1.55, 1.90, 1.90, omega, omega],
            dtype=float,
        )
    else:
        raise ValueError("model must be 'qsrt' or 'qmrt'")

    lambdas = 1.0 - relaxation_rates
    if np.max(np.abs(lambdas)) > 1.0 + 1.0e-13:
        raise ValueError(
            "The unitary dilation requires every modal factor to satisfy |lambda| <= 1."
        )
    return lambdas


def qom_effective_collision_matrix(lambdas: np.ndarray) -> np.ndarray:
    """Return K = Q^T Lambda Q for the selected ancilla branch."""
    return Q_D2Q9.T @ np.diag(lambdas) @ Q_D2Q9


def qom_ancilla_dilation(lambdas: np.ndarray) -> np.ndarray:
    """Construct the 18 x 18 unitary dilation of the QOM collision.

    The upper-left block of U_S is Lambda.  Conjugating by Q on both
    ancilla sectors gives a full system-ancilla unitary whose ancilla-0
    branch is Q.T @ Lambda @ Q.
    """
    contraction = np.diag(lambdas)
    complement = np.diag(np.sqrt(np.maximum(0.0, 1.0 - lambdas * lambdas)))
    modal_dilation = np.block(
        [[contraction, complement], [complement, -contraction]]
    )
    q_both_branches = np.kron(np.eye(2), Q_D2Q9)
    return q_both_branches.T @ modal_dilation @ q_both_branches


def verify_qom_operators(lambdas: np.ndarray) -> dict[str, float]:
    """Check orthogonality, dilation unitarity, and selected-branch identity."""
    q_error = float(np.max(np.abs(Q_D2Q9 @ Q_D2Q9.T - np.eye(9))))
    dilation = qom_ancilla_dilation(lambdas)
    unitary_error = float(np.max(np.abs(dilation.T @ dilation - np.eye(18))))
    branch_error = float(
        np.max(
            np.abs(
                dilation[:9, :9] - qom_effective_collision_matrix(lambdas)
            )
        )
    )
    return {
        "Q_orthogonality_max_error": q_error,
        "dilation_unitarity_max_error": unitary_error,
        "selected_branch_max_error": branch_error,
    }


def qom_collision(
    f: np.ndarray,
    rho: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    lambdas: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return the deterministic selected-branch QOM collision map."""
    feq = equilibrium(rho, ux, uy)
    delta_f = f - feq
    delta_m = np.einsum("ki,iyx->kyx", Q_D2Q9, delta_f, optimize=True)
    delta_m_post = lambdas[:, None, None] * delta_m
    delta_f_post = np.einsum(
        "ik,kyx->iyx", Q_D2Q9.T, delta_m_post, optimize=True
    )
    f_post = feq + delta_f_post

    input_norm2 = np.sum(delta_f * delta_f, axis=0)
    output_norm2 = np.sum(delta_f_post * delta_f_post, axis=0)
    active = input_norm2 > 1.0e-28
    if np.any(active):
        probabilities = output_norm2[active] / input_norm2[active]
        probability_stats = {
            "postselection_probability_mean": float(np.mean(probabilities)),
            "postselection_probability_min": float(np.min(probabilities)),
            "postselection_probability_max": float(np.max(probabilities)),
        }
    else:
        probability_stats = {
            "postselection_probability_mean": 1.0,
            "postselection_probability_min": 1.0,
            "postselection_probability_max": 1.0,
        }
    return f_post, probability_stats


def finish_shot_reconstruction(
    feq: np.ndarray,
    delta_f_expected: np.ndarray,
    sampled_delta: np.ndarray,
    active: np.ndarray,
    expected_stats: dict[str, float],
    shots: int,
    postselection_successes: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Project conserved modes and assemble diagnostics for either backend."""
    active_count = int(np.count_nonzero(active))
    sampled_moments = np.einsum(
        "ki,iyx->kyx", Q_D2Q9, sampled_delta, optimize=True
    )
    conserved_leakage = (
        float(np.max(np.abs(sampled_moments[:3]))) if active_count else 0.0
    )
    sampled_moments[:3] = 0.0
    sampled_delta = np.einsum(
        "ik,kyx->iyx", Q_D2Q9.T, sampled_moments, optimize=True
    )
    squared_error = float(
        np.sum((sampled_delta[:, active] - delta_f_expected[:, active]) ** 2)
    )
    stats: dict[str, float | int] = {
        **expected_stats,
        "shots_per_active_node": shots,
        "active_nodes": active_count,
        "postselection_trials": shots * active_count,
        "postselection_successes": postselection_successes,
        "conserved_mode_leakage_before_projection_max": conserved_leakage,
        "population_reconstruction_squared_error_sum": squared_error,
        "population_reconstruction_value_count": 9 * active_count,
    }
    return feq + sampled_delta, stats


def qom_collision_numpy_shots(
    f: np.ndarray,
    rho: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    lambdas: np.ndarray,
    shots: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Estimate the post-selected QOM collision from finite-shot counts.

    For a normalized local non-equilibrium state, ``|delta_f>/||delta_f||``,
    the joint probability of observing system basis state ``i`` and ancilla
    zero is ``delta_f_post[i]**2 / ||delta_f||**2``.  The remaining probability
    is the rejected ancilla branch.  Sampling these ten outcomes is equivalent
    to computational-basis measurement of the QOM dilation, without the large
    overhead of constructing one simulator circuit for every lattice node.
    """
    f_expected, expected_stats = qom_collision(f, rho, ux, uy, lambdas)
    feq = equilibrium(rho, ux, uy)
    delta_f = f - feq
    delta_f_expected = f_expected - feq

    input_norm2 = np.sum(delta_f * delta_f, axis=0)
    active = input_norm2 > 1.0e-28
    active_indices = np.flatnonzero(active.ravel())
    sampled_delta = np.zeros_like(delta_f_expected)
    sampled_flat = sampled_delta.reshape(9, -1)
    expected_flat = delta_f_expected.reshape(9, -1)
    norm2_flat = input_norm2.ravel()
    postselection_successes = 0

    for cell_index in active_indices:
        joint_probabilities = (
            expected_flat[:, cell_index] ** 2 / norm2_flat[cell_index]
        )
        failure_probability = max(
            0.0, 1.0 - float(np.sum(joint_probabilities))
        )
        probabilities = np.append(joint_probabilities, failure_probability)
        # Remove round-off at the contraction boundary before multinomial draws.
        probabilities = np.clip(probabilities, 0.0, 1.0)
        probabilities /= np.sum(probabilities)
        counts = rng.multinomial(shots, probabilities)
        system_counts = counts[:9]
        postselection_successes += int(np.sum(system_counts))
        sampled_flat[:, cell_index] = np.sign(
            expected_flat[:, cell_index]
        ) * np.sqrt(norm2_flat[cell_index] * system_counts / shots)

    sampled_post, stats = finish_shot_reconstruction(
        feq,
        delta_f_expected,
        sampled_delta,
        active,
        expected_stats,
        shots,
        postselection_successes,
    )
    return sampled_post, f_expected, stats


def embedded_qom_dilation(lambdas: np.ndarray) -> np.ndarray:
    """Embed the 18-dimensional QOM dilation in a five-qubit unitary.

    Qubits 0--3 encode system indices 0--15 and qubit 4 is the ancilla.
    Consequently, the physical subspace occupies basis states 0--8 for
    ancilla zero and 16--24 for ancilla one.  Unused basis states are left
    unchanged.
    """
    unitary = np.eye(32, dtype=np.complex128)
    physical_indices = np.concatenate((np.arange(9), 16 + np.arange(9)))
    unitary[np.ix_(physical_indices, physical_indices)] = qom_ancilla_dilation(
        lambdas
    )
    unitarity_error = np.max(np.abs(unitary.conj().T @ unitary - np.eye(32)))
    if unitarity_error > 1.0e-12:
        raise RuntimeError(
            f"Embedded five-qubit QOM operator is not unitary: {unitarity_error:.3e}"
        )
    return unitary


def build_aer_execution_context(
    lambdas: np.ndarray,
) -> tuple[object, object, dict[str, str]]:
    """Create the AerSimulator and reusable five-qubit QOM unitary gate."""
    try:
        import qiskit
        import qiskit_aer
        from qiskit.circuit.library import UnitaryGate
        from qiskit_aer import AerSimulator
    except ImportError as error:
        raise RuntimeError(
            "The Aer shots backend requires qiskit and qiskit-aer. "
            "Install them or run with --sampling-backend numpy."
        ) from error

    backend = AerSimulator(method="statevector", max_parallel_threads=int(os.environ.get("QOM_AER_THREADS", "1")))
    gate = UnitaryGate(embedded_qom_dilation(lambdas), label="QOM")
    metadata = {
        "qiskit_version": qiskit.__version__,
        "qiskit_aer_version": qiskit_aer.__version__,
        "aer_method": "statevector",
    }
    return backend, gate, metadata


def qom_collision_aer_shots(
    f: np.ndarray,
    rho: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    lambdas: np.ndarray,
    shots: int,
    seed_simulator: int,
    backend: object,
    qom_gate: object,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Execute local QOM circuits on Aer and reconstruct from shot counts."""
    from qiskit import QuantumCircuit

    f_expected, expected_stats = qom_collision(f, rho, ux, uy, lambdas)
    feq = equilibrium(rho, ux, uy)
    delta_f = f - feq
    delta_f_expected = f_expected - feq
    input_norm2 = np.sum(delta_f * delta_f, axis=0)
    active = input_norm2 > 1.0e-28
    active_indices = np.flatnonzero(active.ravel())
    sampled_delta = np.zeros_like(delta_f_expected)

    if active_indices.size:
        delta_flat = delta_f.reshape(9, -1)
        expected_flat = delta_f_expected.reshape(9, -1)
        sampled_flat = sampled_delta.reshape(9, -1)
        norm2_flat = input_norm2.ravel()
        circuits = []

        for cell_index in active_indices:
            amplitudes = np.zeros(32, dtype=np.complex128)
            amplitudes[:9] = delta_flat[:, cell_index] / np.sqrt(
                norm2_flat[cell_index]
            )
            circuit = QuantumCircuit(5, 5, name=f"cell_{int(cell_index)}")
            circuit.initialize(amplitudes, range(5))
            circuit.append(qom_gate, range(5))
            circuit.measure(range(5), range(5))
            circuits.append(circuit)

        result = backend.run(
            circuits,
            shots=shots,
            seed_simulator=seed_simulator,
            memory=False,
        ).result()
        count_sets = result.get_counts()
        if isinstance(count_sets, dict):
            count_sets = [count_sets]

        if len(count_sets) != len(active_indices):
            raise RuntimeError("Aer returned an incomplete batch of node circuits")
        postselection_successes = 0
        for cell_index, counts in zip(active_indices, count_sets):
            if sum(counts.values()) != shots:
                raise RuntimeError("Aer count total does not match the requested shots")
            system_counts = np.zeros(9, dtype=np.int64)
            for measured_state, count in counts.items():
                bit_string = measured_state.replace(" ", "")
                basis_index = (
                    int(bit_string, 16)
                    if bit_string.startswith("0x")
                    else int(bit_string, 2)
                )
                ancilla = (basis_index >> 4) & 1
                system_index = basis_index & 0xF
                if system_index >= 9 and count:
                    raise RuntimeError("Unexpected count in an unused velocity state")
                if ancilla == 0 and system_index < 9:
                    system_counts[system_index] += count

            postselection_successes += int(np.sum(system_counts))
            sampled_flat[:, cell_index] = np.sign(
                expected_flat[:, cell_index]
            ) * np.sqrt(norm2_flat[cell_index] * system_counts / shots)
    else:
        postselection_successes = 0

    sampled_post, stats = finish_shot_reconstruction(
        feq,
        delta_f_expected,
        sampled_delta,
        active,
        expected_stats,
        shots,
        postselection_successes,
    )
    if active_indices.size:
        index = int(active_indices[0])
        stats["raw_count_probe"] = {
            "flat_node_index": index,
            "counts": {str(k): int(v) for k, v in count_sets[0].items()},
            "input_non_equilibrium_norm2": float(input_norm2.ravel()[index]),
            "shots": int(shots),
        }
    return sampled_post, f_expected, stats


def classical_bgk_collision(
    f: np.ndarray,
    rho: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    omega: float,
) -> np.ndarray:
    """Classical BGK collision used to verify the QSRT effective map."""
    feq = equilibrium(rho, ux, uy)
    return feq + (1.0 - omega) * (f - feq)


def stream_with_no_slip_walls(
    f_post: np.ndarray,
    rho_boundary: np.ndarray,
    lid_velocity: float,
    moving_lid_corners: bool,
) -> np.ndarray:
    """Push-stream populations and bounce links that intersect a wall.

    The three stationary walls use ordinary no-slip bounce-back.  At the
    top wall, the same horizontal bounce-back permutation is supplemented
    by the moving-wall correction.  Corner nodes are stationary by default.
    """
    _, ny, nx = f_post.shape
    yy, xx = np.indices((ny, nx))
    f_next = np.zeros_like(f_post)

    for i, (cx_raw, cy_raw) in enumerate(C):
        cx = int(cx_raw)
        cy = int(cy_raw)
        target_x = xx + cx
        target_y = yy + cy
        inside = (
            (target_x >= 0)
            & (target_x < nx)
            & (target_y >= 0)
            & (target_y < ny)
        )

        f_next[i, target_y[inside], target_x[inside]] = f_post[
            i, yy[inside], xx[inside]
        ]

        wall_hit = ~inside
        if not np.any(wall_hit):
            continue

        wall_ux = np.zeros((ny, nx), dtype=np.float64)
        top_hit = wall_hit & (target_y >= ny)
        if not moving_lid_corners:
            top_hit &= (xx > 0) & (xx < nx - 1)
        wall_ux[top_hit] = lid_velocity

        correction = (
            2.0
            * W[i]
            * rho_boundary
            * (cx * wall_ux)
            / CS2
        )
        opposite_i = int(OPPOSITE[i])
        f_next[opposite_i, yy[wall_hit], xx[wall_hit]] = (
            f_post[i, yy[wall_hit], xx[wall_hit]]
            - correction[wall_hit]
        )

    return f_next


def centreline_profiles(
    ux: np.ndarray, uy: np.ndarray, lid_velocity: float
) -> dict[str, np.ndarray]:
    """Return centerline profiles, averaging the two middle lines if needed."""
    ny, nx = ux.shape
    if nx % 2 == 0:
        u_vertical = 0.5 * (ux[:, nx // 2 - 1] + ux[:, nx // 2])
    else:
        u_vertical = ux[:, nx // 2]

    if ny % 2 == 0:
        v_horizontal = 0.5 * (uy[ny // 2 - 1, :] + uy[ny // 2, :])
    else:
        v_horizontal = uy[ny // 2, :]

    y_fluid = (np.arange(ny, dtype=float) + 0.5) / ny
    x_fluid = (np.arange(nx, dtype=float) + 0.5) / nx
    return {
        "vertical_y": np.concatenate(([0.0], y_fluid, [1.0])),
        "vertical_u": np.concatenate(([0.0], u_vertical, [lid_velocity])),
        "horizontal_x": np.concatenate(([0.0], x_fluid, [1.0])),
        "horizontal_v": np.concatenate(([0.0], v_horizontal, [0.0])),
    }


def write_profiles(path: Path, profiles: dict[str, np.ndarray]) -> None:
    """Write both centerline profiles to one CSV file."""
    rows = max(len(profiles["vertical_y"]), len(profiles["horizontal_x"]))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["y_over_L", "u_over_Ulid", "x_over_L", "v_over_Ulid"])
        for j in range(rows):
            y = profiles["vertical_y"][j] if j < len(profiles["vertical_y"]) else ""
            u = profiles["vertical_u"][j] if j < len(profiles["vertical_u"]) else ""
            x = profiles["horizontal_x"][j] if j < len(profiles["horizontal_x"]) else ""
            v = profiles["horizontal_v"][j] if j < len(profiles["horizontal_v"]) else ""
            writer.writerow(
                [
                    y,
                    u if u == "" else u / profiles["vertical_u"][-1],
                    x,
                    v if v == "" else v / profiles["vertical_u"][-1],
                ]
            )


def manuscript_plot_style() -> None:
    """Apply the typography and colour conventions used by the other cases."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "axes.linewidth": 1.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": MANUSCRIPT_DPI,
            "savefig.bbox": "tight",
        }
    )


def macroscopic_fields(f: np.ndarray, length_m: float) -> dict[str, np.ndarray]:
    """Return density, velocity, vorticity and an integrated streamfunction."""
    rho, ux, uy = macroscopic(f)
    ny, nx = ux.shape
    dx = length_m / nx
    dy = length_m / ny
    edge_order = 2 if min(nx, ny) >= 3 else 1
    vorticity = (
        np.gradient(uy, dx, axis=1, edge_order=edge_order)
        - np.gradient(ux, dy, axis=0, edge_order=edge_order)
    )

    # Reconstruct psi from u=dpsi/dy and v=-dpsi/dx.  The two path
    # integrations are averaged and corrected to enforce psi=0 on the
    # opposite wall, reducing the drift produced by weak compressibility
    # and finite-shot noise.
    x = (np.arange(nx, dtype=float) + 0.5) / nx
    y = (np.arange(ny, dtype=float) + 0.5) / ny
    psi_from_u = np.zeros_like(ux)
    psi_from_v = np.zeros_like(ux)
    if ny > 1:
        psi_from_u[1:] = np.cumsum(
            0.5 * (ux[1:] + ux[:-1]) * dy, axis=0
        )
        psi_from_u -= y[:, None] * psi_from_u[-1:, :]
    if nx > 1:
        psi_from_v[:, 1:] = np.cumsum(
            -0.5 * (uy[:, 1:] + uy[:, :-1]) * dx, axis=1
        )
        psi_from_v -= x[None, :] * psi_from_v[:, -1:]
    streamfunction = 0.5 * (psi_from_u + psi_from_v)
    speed = np.sqrt(ux * ux + uy * uy)
    return {
        "rho": rho,
        "ux": ux,
        "uy": uy,
        "speed": speed,
        "vorticity": vorticity,
        "streamfunction": streamfunction,
    }


def primary_vortex_diagnostic(
    streamfunction: np.ndarray,
) -> dict[str, float]:
    """Locate the clockwise primary vortex from the minimum streamfunction."""
    ny, nx = streamfunction.shape
    margin = 1 if min(nx, ny) >= 5 else 0
    interior = streamfunction[
        margin : ny - margin if margin else ny,
        margin : nx - margin if margin else nx,
    ]
    local_y, local_x = np.unravel_index(np.argmin(interior), interior.shape)
    iy = int(local_y + margin)
    ix = int(local_x + margin)
    return {
        "x_over_L": (ix + 0.5) / nx,
        "y_over_L": (iy + 0.5) / ny,
        "psi_min": float(streamfunction[iy, ix]),
        "distance_to_Ghia_Re100": float(
            np.hypot(
                (ix + 0.5) / nx - GHIA_RE100_PRIMARY_VORTEX[0],
                (iy + 0.5) / ny - GHIA_RE100_PRIMARY_VORTEX[1],
            )
        ),
    }


def relative_velocity_l2(
    fields: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> float:
    numerator = np.sqrt(
        np.sum((fields["ux"] - reference["ux"]) ** 2)
        + np.sum((fields["uy"] - reference["uy"]) ** 2)
    )
    denominator = np.sqrt(
        np.sum(reference["ux"] ** 2) + np.sum(reference["uy"] ** 2)
    )
    return float(numerator / max(denominator, 1.0e-30))


def ghia_profile_errors(
    profiles: dict[str, np.ndarray], reynolds: float
) -> dict[str, float | None]:
    """Return relative centerline errors against Ghia et al. for Re=100."""
    if not np.isclose(reynolds, 100.0):
        return {"vertical_u_relative_L2": None, "horizontal_v_relative_L2": None}
    y_order = np.argsort(GHIA_RE100_U_Y)
    x_order = np.argsort(GHIA_RE100_V_X)
    u_interp = np.interp(
        GHIA_RE100_U_Y[y_order],
        profiles["vertical_y"],
        profiles["vertical_u"] / profiles["vertical_u"][-1],
    )
    v_interp = np.interp(
        GHIA_RE100_V_X[x_order],
        profiles["horizontal_x"],
        profiles["horizontal_v"] / profiles["vertical_u"][-1],
    )
    u_ref = GHIA_RE100_U[y_order]
    v_ref = GHIA_RE100_V[x_order]
    return {
        "vertical_u_relative_L2": float(
            np.linalg.norm(u_interp - u_ref) / np.linalg.norm(u_ref)
        ),
        "horizontal_v_relative_L2": float(
            np.linalg.norm(v_interp - v_ref) / np.linalg.norm(v_ref)
        ),
    }


# Validation suite added to the supplied collision and boundary implementation.
import hashlib
import platform
import time
from dataclasses import replace
from importlib.metadata import version, PackageNotFoundError
from copy import deepcopy


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def save_npz(path, **data):
    path = Path(path)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)


def write_rows(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def face_permutation(face):
    """Permutation of velocity LABELS, not SWAPs of binary index qubits."""
    pairs = {'horizontal': [(2, 4), (5, 7), (6, 8)],
             'vertical': [(1, 3), (5, 7), (6, 8)]}[face]
    permutation = np.arange(16)
    for a, b in pairs:
        permutation[a], permutation[b] = b, a
    return permutation, pairs


def controlled_label_swap(circuit, a, b):
    """Exchange |1,a> and |1,b> using a Gray path and controlled bit flips.

    Qubits 0..3 are the velocity index; qubit 4 is a supplied boundary flag.
    Each adjacent transposition has three index controls plus the flag.
    """
    path = [a]
    for bit in range(4):
        if (a ^ b) & (1 << bit):
            path.append(path[-1] ^ (1 << bit))
    edges = list(zip(path[:-1], path[1:]))
    for first, second in edges + edges[-2::-1]:
        target = (first ^ second).bit_length() - 1
        controls = [q for q in range(4) if q != target]
        zeros = [q for q in controls if not ((first >> q) & 1)]
        for q in zeros:
            circuit.x(q)
        circuit.mcx(controls + [4], target)
        for q in reversed(zeros):
            circuit.x(q)


def wall_circuit(face):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(5, name='wall_' + face)
    _, pairs = face_permutation(face)
    for a, b in pairs:
        controlled_label_swap(qc, a, b)
    return qc


def independent_pull_boundary(f_post, rho, lid_velocity, moving_corners=False):
    """Scalar pull formulation, independent of the vectorised push routine."""
    _, ny, nx = f_post.shape
    out = np.empty_like(f_post)
    for y in range(ny):
        for x in range(nx):
            for incoming, (cx, cy) in enumerate(C):
                sx, sy = x - int(cx), y - int(cy)
                if 0 <= sx < nx and 0 <= sy < ny:
                    out[incoming, y, x] = f_post[incoming, sy, sx]
                else:
                    outgoing = next(j for j, v in enumerate(C) if np.array_equal(v, -C[incoming]))
                    wall_speed = lid_velocity if sy >= ny and (moving_corners or 0 < x < nx - 1) else 0.0
                    out[incoming, y, x] = (f_post[outgoing, y, x]
                        + 2 * W[incoming] * rho[y, x] * cx * wall_speed / CS2)
    return out


def verify_boundary_algebra():
    rng = np.random.default_rng(7081)
    f = 0.02 + rng.random((9, 7, 8))
    rho = f.sum(axis=0)
    checks = {}
    for speed in [0.0, 0.1, -0.1]:
        actual = stream_with_no_slip_walls(f, rho, speed, False)
        oracle = independent_pull_boundary(f, rho, speed)
        checks[f'pull_push_max_error_U{speed:g}'] = float(np.max(np.abs(actual - oracle)))
        checks[f'global_mass_error_U{speed:g}'] = float(abs(actual.sum() - f.sum()))
        # The affine reference-population construction is checked on outgoing top links.
        wall_eq = equilibrium(rho, np.full_like(rho, speed), np.zeros_like(rho))
        defects = []
        for i in [2, 5, 6]:
            j = int(OPPOSITE[i])
            affine = wall_eq[j, -1, 1:-1] + f[i, -1, 1:-1] - wall_eq[i, -1, 1:-1]
            defects.extend(actual[j, -1, 1:-1] - affine)
        checks[f'affine_reference_max_error_U{speed:g}'] = float(np.max(np.abs(defects)))
    rest = equilibrium(np.ones((7, 8)), np.zeros((7, 8)), np.zeros((7, 8)))
    stationary = stream_with_no_slip_walls(rest, np.ones((7, 8)), 0.0, False)
    checks['stationary_equilibrium_max_error'] = float(np.max(np.abs(stationary - rest)))
    driven = stream_with_no_slip_walls(rest, np.ones((7, 8)), 0.1, False)
    px = float(np.sum(C[:, 0, None, None] * (driven - rest)))
    expected_px = (8 - 2) * 0.1 / 3.0
    checks['moving_lid_momentum_injection_error'] = abs(px - expected_px)
    for face in ['horizontal', 'vertical']:
        perm, _ = face_permutation(face)
        normal_axis = 1 if face == 'horizontal' else 0
        for i in range(9):
            if C[i, normal_axis] != 0:
                assert np.array_equal(C[perm[i]], -C[i])
        assert np.array_equal(perm[perm], np.arange(16))
    checks['passed'] = max(checks.values()) < 1e-11
    if not checks['passed']:
        raise AssertionError(checks)
    return checks


def run_boundary_validation(folder, shots=2048, threads=1, classical_only=False):
    folder.mkdir(parents=True, exist_ok=True)
    report = {'classical_link_and_affine_checks': verify_boundary_algebra(),
              'scope': 'Local controlled velocity permutations; the boundary flag is supplied. '
                       'No position-register oracle, full-grid coherent propagation, or hardware noise is tested.'}
    if classical_only:
        report['quantum_circuits_executed'] = False
        report['status'] = 'classical checks only; circuit verification not performed'
        save_json(folder / 'boundary_summary.json', report)
        return report
    import qiskit
    import qiskit_aer
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import Operator
    from qiskit_aer import AerSimulator
    backend = AerSimulator(method='statevector', max_parallel_threads=threads)
    rows, reports = [], {}
    for face in ['horizontal', 'vertical']:
        qc = wall_circuit(face)
        perm, pairs = face_permutation(face)
        expected = np.eye(32, dtype=complex)
        expected[16:, 16:] = np.eye(16)[:, perm]
        actual = Operator(qc).data
        matrix_error = float(np.max(np.abs(actual - expected)))
        assert matrix_error < 1e-11, (face, matrix_error)
        # Exhaust all 32 basis states, including flag=0 and unused velocity codes.
        tests = []
        for state in range(32):
            test = QuantumCircuit(5, 5)
            for q in range(5):
                if (state >> q) & 1:
                    test.x(q)
            test.compose(qc, inplace=True)
            test.measure(range(5), range(5))
            tests.append(test)
        compiled = transpile(tests, backend, optimization_level=1, seed_transpiler=73)
        counts = backend.run(compiled, shots=shots, seed_simulator=83).result().get_counts()
        for state, count in enumerate(counts):
            expected_out = state if state < 16 else 16 + int(perm[state - 16])
            observed = {int(k.replace(' ', ''), 2): int(v) for k, v in count.items()}
            correct = observed.get(expected_out, 0)
            assert correct == shots, (face, state, observed)
            rows.append({'wall': face, 'input_index': state, 'flag': state >> 4,
                         'velocity_index': state & 15, 'expected_output': expected_out,
                         'correct_counts': correct, 'shots': shots,
                         'counts': json.dumps(count)})
        (folder / f'{face}_wall_circuit.txt').write_text(str(qc.draw(output='text', fold=110)), encoding='utf-8')
        reports[face] = {'label_transpositions': pairs, 'operator_max_error': matrix_error,
                         'all_32_basis_states_correct': True, 'shots_per_basis_state': shots,
                         'logical_gate_counts': {str(k): int(v) for k, v in qc.count_ops().items()},
                         'note': 'Logical MCX counts are not hardware-transpiled two-qubit gate counts.'}
    write_rows(folder / 'boundary_basis_counts.csv', rows)
    report.update(quantum_circuits_executed=True, uses_quantum_hardware=False,
                  qiskit_version=qiskit.__version__, qiskit_aer_version=qiskit_aer.__version__,
                  circuit_checks=reports, status='passed')
    save_json(folder / 'boundary_summary.json', report)
    return report


def exact_step(f, config, lambdas, kind='ideal_qom'):
    rho, ux, uy = macroscopic(f)
    post = (classical_bgk_collision(f, rho, ux, uy, config.omega) if kind == 'classical_bgk'
            else qom_collision(f, rho, ux, uy, lambdas)[0])
    return stream_with_no_slip_walls(post, rho, config.lid_velocity, config.moving_lid_corners)


def rest_populations(config):
    rho = np.ones((config.ny, config.nx))
    return equilibrium(rho, np.zeros_like(rho), np.zeros_like(rho))


def run_steady_validation(folder, config, steps, tolerance, resume=False):
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'steady_summary.json'
    if resume and result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    lambdas = modal_eigenvalues(config.omega, config.model)
    summaries, arrays, profile_rows, histories = {}, {}, [], []
    for name in ['classical_bgk', 'ideal_qom']:
        f = rest_populations(config)
        tail = []
        for step in range(1, steps + 1):
            _, old_u, old_v = macroscopic(f)
            f = exact_step(f, config, lambdas, name)
            _, ux, uy = macroscopic(f)
            residual = float(max(np.max(abs(ux-old_u)), np.max(abs(uy-old_v))) / config.lid_velocity)
            histories.append({'method': name, 'step': step, 'residual_over_Ulid': residual})
            tail.append(residual)
            tail = tail[-100:]
            if step % 2000 == 0:
                print(f'Steady {name}: {step}/{steps}, residual/U={residual:.3e}', flush=True)
            if len(tail) == 100 and max(tail) < tolerance:
                print(f'Steady {name}: criterion met at step {step}.', flush=True)
                break
        profiles = centreline_profiles(ux, uy, config.lid_velocity)
        for component, coord, val in [('u', 'vertical_y', 'vertical_u'), ('v', 'horizontal_x', 'horizontal_v')]:
            profile_rows.extend({'method': name, 'component': component, 'coordinate_over_L': float(x),
                                 'velocity_over_Ulid': float(v/config.lid_velocity)} for x,v in zip(profiles[coord], profiles[val]))
        summaries[name] = {'steps': step, 'maximum_allowed_steps': steps, 'last_residual_over_Ulid': tail[-1],
                           'max_last_100_residual_over_Ulid': max(tail),
                           'steady_criterion_met': len(tail) == 100 and max(tail) < tolerance,
                           'ghia_profile_errors': ghia_profile_errors(profiles, config.reynolds)}
        if not summaries[name]['steady_criterion_met']:
            print(f'WARNING: {name} reached the step limit without meeting the steady criterion. '
                  'Do not report this field as a converged steady solution.', flush=True)
        arrays[name+'_f'] = f
    write_rows(folder / 'steady_profiles.csv', profile_rows)
    write_rows(folder / 'steady_residual_history.csv', histories)
    save_npz(folder / 'steady_fields.npz', **arrays)
    report = {'configuration': asdict(config), 'results': summaries,
              'steady_tolerance': tolerance, 'scope': 'Deterministic steady-flow and wall-discretisation benchmark. '
              'BGK and QMRT have different kinetic relaxation rates; their difference is not sampling error.',
              'Ghia_reference': 'Ghia, Ghia & Shin (1982), doi:10.1016/0021-9991(82)90058-4'}
    save_json(result_path, report)
    return report


def prepare_transient_reference(folder, config, resume):
    path = folder / 'reference_trajectory.npz'
    if resume and path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    f = rest_populations(config)
    lambdas = modal_eigenvalues(config.omega, config.model)
    for _ in range(config.spinup_steps):
        f = exact_step(f, config, lambdas)
    initial_f = f.copy()
    u, v, energy = [], [], []
    snapshots = sorted(set([0, max(1, config.shot_steps//4), max(1, config.shot_steps//2), config.shot_steps]))
    saved = {}
    for step in range(config.shot_steps + 1):
        rho, ux, uy = macroscopic(f)
        u.append(ux.copy()); v.append(uy.copy())
        energy.append(float(0.5*np.mean(ux**2+uy**2)/config.lid_velocity**2))
        if step in snapshots:
            saved[f'f_{step}'] = f.copy()
        if step < config.shot_steps:
            f = exact_step(f, config, lambdas)
    data = dict(initial_f=initial_f, ux=np.asarray(u), uy=np.asarray(v), energy=np.asarray(energy),
                snapshot_steps=np.asarray(snapshots), **saved)
    save_npz(path, **data)
    return data


def velocity_metrics(f, ref_u, ref_v, initial_u, initial_v, config, initial_mass):
    rho, ux, uy = macroscopic(f)
    err2 = (ux-ref_u)**2 + (uy-ref_v)**2
    ref2 = ref_u**2 + ref_v**2
    denominator = float(np.sum(ref2))
    relative = float(np.sqrt(err2.sum()/denominator)) if denominator > 1e-28 else 0.0
    frozen2 = (initial_u-ref_u)**2 + (initial_v-ref_v)**2
    wall = np.zeros_like(rho, dtype=bool)
    wall[[0,-1],:] = True; wall[:,[0,-1]] = True
    return {'relative_velocity_L2': relative,
            'velocity_RMS_error_over_Ulid': float(np.sqrt(np.mean(err2))/config.lid_velocity),
            'frozen_initial_RMS_error_over_Ulid': float(np.sqrt(np.mean(frozen2))/config.lid_velocity),
            'reference_RMS_speed_over_Ulid': float(np.sqrt(np.mean(ref2))/config.lid_velocity),
            'wall_adjacent_RMS_error_over_Ulid': float(np.sqrt(np.mean(err2[wall]))/config.lid_velocity),
            'interior_RMS_error_over_Ulid': float(np.sqrt(np.mean(err2[~wall]))/config.lid_velocity),
            'kinetic_energy_over_Ulid2': float(0.5*np.mean(ux**2+uy**2)/config.lid_velocity**2),
            'relative_mass_drift': float((rho.sum()-initial_mass)/initial_mass),
            'rho_min': float(rho.min()), 'rho_max': float(rho.max()),
            'negative_population_count': int(np.count_nonzero(f < 0))}


def trajectory_record(step, f, reference, config, initial_mass, successes=0, trials=0):
    return {'step': step, 't_star': (config.spinup_steps+step)*config.lid_velocity/config.ny,
            **velocity_metrics(f, reference['ux'][step], reference['uy'][step],
                               reference['ux'][0], reference['uy'][0], config, initial_mass),
            'postselection_probability': successes/trials if trials else None,
            'circuit_executions_this_step': trials}


def run_sampled_trajectory(folder, config, shots, seed, reference, checkpoint_every, resume):
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder/'run_summary.json'
    if resume and summary_path.exists():
        return json.loads(summary_path.read_text(encoding='utf-8'))
    checkpoint = folder/'checkpoint.npz'
    lambdas = modal_eigenvalues(config.omega, config.model)
    rng = np.random.default_rng(np.random.SeedSequence([seed, shots]))
    f = reference['initial_f'].copy()
    initial_mass = float(np.sum(f))
    start, trials_total, successes_total = 0, 0, 0
    history = [trajectory_record(0, f, reference, config, initial_mass)]
    snapshots = {'f_0': f.copy()}
    probes = []
    if resume and checkpoint.exists():
        with np.load(checkpoint) as z:
            f = z['f']; state = json.loads(str(z['metadata']))
            snapshots = {k:z[k] for k in z.files if k.startswith('f_')}
        start = state['completed_step']; history = state['history']; probes = state['probes']
        trials_total = state['trials']; successes_total = state['successes']
        rng.bit_generator.state = state['rng_state']
    backend = gate = None
    metadata = {'sampling_method': 'NumPy multinomial pilot; no executed quantum circuits'}
    if config.sampling_backend == 'aer':
        backend, gate, metadata = build_aer_execution_context(lambdas)
    started = time.perf_counter()
    def persist(step):
        state = dict(completed_step=step, history=history, probes=probes, trials=trials_total,
                     successes=successes_total, rng_state=rng.bit_generator.state)
        save_npz(checkpoint, f=f, metadata=json.dumps(state, allow_nan=False), **snapshots)
        write_rows(folder/'history.csv', history)
        save_json(folder/'raw_count_probes.json', probes)
    for step in range(start+1, config.shot_steps+1):
        rng_state_before = deepcopy(rng.bit_generator.state)
        try:
            rho, ux, uy = macroscopic(f)
            if config.sampling_backend == 'aer':
                aer_seed = int(np.random.SeedSequence([seed, shots, step]).generate_state(1)[0])
                post, _, stats = qom_collision_aer_shots(f, rho, ux, uy, lambdas, shots, aer_seed, backend, gate)
            else:
                post, _, stats = qom_collision_numpy_shots(f, rho, ux, uy, lambdas, shots, rng)
            next_f = stream_with_no_slip_walls(post, rho, config.lid_velocity, config.moving_lid_corners)
            row = trajectory_record(step, next_f, reference, config, initial_mass,
                                    stats['postselection_successes'], stats['postselection_trials'])
            # Only commit a valid next state. Keep the last valid checkpoint on failure.
            if not np.isfinite(next_f).all() or not all(np.isfinite(v) for v in row.values() if v is not None):
                raise FloatingPointError('Non-finite population or diagnostic')
            f = next_f; history.append(row)
            trials_total += int(stats['postselection_trials'])
            successes_total += int(stats['postselection_successes'])
            if step in reference['snapshot_steps']:
                snapshots[f'f_{step}'] = f.copy()
            if 'raw_count_probe' in stats and (len(probes) == 0 or step % checkpoint_every == 0 or step == config.shot_steps):
                probes.append({'step':step, 'seed_simulator':aer_seed, **stats['raw_count_probe']})
        except Exception as exc:
            rng.bit_generator.state = rng_state_before
            persist(step-1)
            save_json(folder/'failure.json', {'attempted_step':step, 'last_valid_step':step-1,
                'exception':type(exc).__name__, 'message':str(exc),
                'note':'No automatic smoothing, restart from the reference, or increased shot budget was applied.'})
            raise
        if step % checkpoint_every == 0 or step == config.shot_steps:
            persist(step)
            elapsed = time.perf_counter()-started
            eta = elapsed/max(step-start,1)*(config.shot_steps-step)
            print(f'{config.sampling_backend} shots={shots} seed={seed}: {step}/{config.shot_steps}; '
                  f'Erel={row["relative_velocity_L2"]:.3e}; ETA={eta/60:.1f} min', flush=True)
    save_npz(folder/'trajectory_snapshots.npz', **snapshots)
    report = {'shots':shots, 'seed':seed, 'completed_steps':config.shot_steps,
              'backend':config.sampling_backend, 'backend_metadata':metadata,
              'postselection_trials':trials_total, 'postselection_successes':successes_total,
              'wall_update':'classical halfway bounce-back with affine moving-wall correction',
              'signs':'supplied from the ideal local map of the CURRENT sampled state; no sign tomography',
              'conservation':'classical projection onto non-conserved modes after reconstruction',
              'uses_quantum_hardware':False, 'final_metrics':history[-1]}
    save_json(summary_path, report)
    return report


def aggregate_transient(folder, config, seeds):
    metrics = ['relative_velocity_L2','velocity_RMS_error_over_Ulid','wall_adjacent_RMS_error_over_Ulid',
               'interior_RMS_error_over_Ulid','kinetic_energy_over_Ulid2','relative_mass_drift']
    rows, reports = [], {}
    for shots in config.shot_budgets:
        runs = []
        for seed in seeds:
            with (folder/f'shots_{shots}_seed_{seed}'/'history.csv').open(encoding='utf-8') as f:
                runs.append(list(csv.DictReader(f)))
        for j in range(config.shot_steps+1):
            row = {'shots':shots,'step':j,'t_star':float(runs[0][j]['t_star']),'n_seeds':len(seeds)}
            for key in metrics:
                values = np.asarray([float(run[j][key]) for run in runs])
                row[key+'_mean'] = float(values.mean())
                row[key+'_sample_sd'] = float(values.std(ddof=1)) if len(values)>1 else 0.0
            row['frozen_initial_RMS_error_over_Ulid'] = float(runs[0][j]['frozen_initial_RMS_error_over_Ulid'])
            rows.append(row)
        reports[str(shots)] = rows[-1]
    write_rows(folder/'ensemble_history.csv', rows)
    report = {'configuration':asdict(config),'seeds':seeds,'final_ensemble_metrics':reports,
              'uncertainty':'Sample standard deviation across seeds; not a confidence interval.',
              'representative_field_seed':seeds[0],
              'scope':'Finite-shot transient propagation for the recorded duration; no claim of sampled steady convergence.',
              'nondimensional_duration':config.shot_steps*config.lid_velocity/config.ny}
    save_json(folder/'transient_summary.json', report)
    return report


def plot_validation(root, config, seeds):
    manuscript_plot_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    figures = root/'Figures'; figures.mkdir(exist_ok=True)
    def finish(fig, name):
        fig.savefig(figures/(name+'.pdf'))
        fig.savefig(figures/(name+'.png'), dpi=150)
        plt.close(fig)
    steady = root/'steady'
    if (steady/'steady_fields.npz').exists():
        with np.load(steady/'steady_fields.npz') as z:
            fig, axes = plt.subplots(1,2,figsize=(8.4,3.5),constrained_layout=True)
            for method, label, colour in [('classical_bgk','Classical BGK','black'),('ideal_qom','Ideal QOM','#1f5aa6')]:
                _,ux,uy = macroscopic(z[method+'_f']); p=centreline_profiles(ux,uy,config.lid_velocity)
                axes[0].plot(p['vertical_u']/config.lid_velocity,p['vertical_y'],color=colour,label=label)
                axes[1].plot(p['horizontal_x'],p['horizontal_v']/config.lid_velocity,color=colour,label=label)
            if np.isclose(config.reynolds,100):
                axes[0].plot(GHIA_RE100_U,GHIA_RE100_U_Y,'o',mfc='none',ms=3,color='0.4',label='Ghia et al. (1982)')
                axes[1].plot(GHIA_RE100_V_X,GHIA_RE100_V,'o',mfc='none',ms=3,color='0.4',label='Ghia et al. (1982)')
            axes[0].set(xlabel=r'$u/U_{\mathrm{lid}}$',ylabel=r'$y/L$')
            axes[1].set(xlabel=r'$x/L$',ylabel=r'$v/U_{\mathrm{lid}}$')
            for ax in axes:ax.legend(frameon=False,fontsize=8)
            finish(fig,'steady_centerlines')
        with (steady/'steady_residual_history.csv').open() as f:rows=list(csv.DictReader(f))
        fig,ax=plt.subplots(figsize=(5,3.5),constrained_layout=True)
        for name in ['classical_bgk','ideal_qom']:
            rr=[r for r in rows if r['method']==name]
            ax.semilogy([int(r['step']) for r in rr],np.maximum([float(r['residual_over_Ulid']) for r in rr],1e-17),label=name.replace('_',' '))
        ax.set(xlabel='Time step',ylabel=r'$\max |\Delta \mathbf{u}|/U_{\mathrm{lid}}$');ax.legend(frameon=False)
        finish(fig,'steady_residual')
    transient=root/'transient'
    if not (transient/'transient_summary.json').exists():return
    with (transient/'ensemble_history.csv').open() as f:rows=list(csv.DictReader(f))
    with np.load(transient/'reference_trajectory.npz') as z:ref={k:z[k] for k in z.files}
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.5),constrained_layout=True)
    t=(config.spinup_steps+np.arange(config.shot_steps+1))*config.lid_velocity/config.ny
    axes[1].plot(t,ref['energy'],'k-',label='Ideal QOM')
    colours=['#c23b22','#1f5aa6']
    for shots,colour in zip(config.shot_budgets,colours):
        rr=[r for r in rows if int(r['shots'])==shots]
        for ax,key in zip(axes,['velocity_RMS_error_over_Ulid','kinetic_energy_over_Ulid2']):
            mean=np.array([float(r[key+'_mean']) for r in rr]);sd=np.array([float(r[key+'_sample_sd']) for r in rr])
            # Omit round-off-only values on logarithmic axes; raw CSV values stay unchanged.
            valid = mean > 1e-12 if key == 'velocity_RMS_error_over_Ulid' else np.ones(len(mean),dtype=bool)
            ax.plot(t,np.where(valid,mean,np.nan),color=colour,label=f'{shots} shots')
            if len(seeds)>1:ax.fill_between(t,np.maximum(mean-sd,1e-14),mean+sd,where=valid,color=colour,alpha=.15,linewidth=0)
    frozen=[float(r['frozen_initial_RMS_error_over_Ulid']) for r in rows if int(r['shots'])==config.shot_budgets[0]]
    frozen=np.asarray(frozen)
    axes[0].plot(t,np.where(frozen>0,frozen,np.nan),'k--',lw=1,label='Frozen initial field')
    axes[0].set_yscale('log')
    axes[0].set_ylabel(r'$E_{\mathrm{RMS}}/U_{\mathrm{lid}}$')
    axes[1].set_ylabel(r'$\langle |\mathbf{u}|^2\rangle/(2U_{\mathrm{lid}}^2)$')
    for ax in axes:ax.set_xlabel(r'$tU_{\mathrm{lid}}/L$');ax.legend(frameon=False,fontsize=8)
    finish(fig,'transient_error_energy')
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.5),constrained_layout=True)
    for shots,colour in zip(config.shot_budgets,colours):
        rr=[r for r in rows if int(r['shots'])==shots]
        for ax,key in zip(axes,['wall_adjacent_RMS_error_over_Ulid','interior_RMS_error_over_Ulid']):
            mean=np.asarray([float(r[key+'_mean']) for r in rr]);sd=np.asarray([float(r[key+'_sample_sd']) for r in rr]);valid=mean>1e-12
            ax.semilogy(t,np.where(valid,mean,np.nan),color=colour,label=f'{shots} shots')
            if len(seeds)>1:ax.fill_between(t,np.maximum(mean-sd,1e-14),mean+sd,where=valid,color=colour,alpha=.15,linewidth=0)
    for ax,title in zip(axes,['Wall-adjacent fluid nodes','Interior fluid nodes']):
        ax.set(title=title,xlabel=r'$tU_{\mathrm{lid}}/L$',ylabel=r'$E_{\mathrm{RMS}}/U_{\mathrm{lid}}$');ax.legend(frameon=False)
    finish(fig,'transient_wall_error_history')
    # Spatial pictures always use the first PRESELECTED seed, not the best seed.
    selected=[int(k) for k in ref['snapshot_steps'] if k>0]
    samples={}
    for shots in config.shot_budgets:
        with np.load(transient/f'shots_{shots}_seed_{seeds[0]}'/'trajectory_snapshots.npz') as z:
            samples[shots]={k:z[k] for k in z.files}
    fields=[]
    for data in [ref]+[samples[s] for s in config.shot_budgets]:
        fields.append([macroscopic_fields(data[f'f_{n}'],config.physical_length_m)['vorticity']*config.physical_length_m/config.lid_velocity for n in selected])
    limit=max(float(np.max(np.abs(w))) for row in fields for w in row)
    norm=BoundaryNorm(np.linspace(-max(limit,1e-12),max(limit,1e-12),33),256)
    fig,axes=plt.subplots(3,len(selected),figsize=(3.15*len(selected),8),squeeze=False,constrained_layout=True)
    for i,label in enumerate(['Ideal QOM']+[f'{s} shots' for s in config.shot_budgets]):
        for j,n in enumerate(selected):
            mesh=axes[i,j].imshow(fields[i][j],origin='lower',extent=(0,1,0,1),cmap=KH_CMAP,norm=norm,interpolation='nearest')
            data=ref if i==0 else samples[config.shot_budgets[i-1]]
            _,u,v=macroscopic(data[f'f_{n}'])
            axes[i,j].streamplot((np.arange(config.nx)+.5)/config.nx,
                                (np.arange(config.ny)+.5)/config.ny,u,v,
                                density=.65,color='0.25',linewidth=.45,arrowsize=.6)
            axes[i,j].set_title(f'{label}, $t^*={(config.spinup_steps+n)*config.lid_velocity/config.ny:g}$',fontsize=10)
            axes[i,j].set(xlabel=r'$x/L$',ylabel=r'$y/L$')
    fig.colorbar(mesh,ax=axes,shrink=.75,label=r'$\omega L/U_{\mathrm{lid}}$')
    finish(fig,'transient_vorticity_evolution')
    final=config.shot_steps;_,ru,rv=macroscopic(ref[f'f_{final}'])
    errors=[];ensembles=[]
    for shots in config.shot_budgets:
        ff=[];profiles=[]
        for seed in seeds:
            with np.load(transient/f'shots_{shots}_seed_{seed}'/'trajectory_snapshots.npz') as z:
                _,u,v=macroscopic(z[f'f_{final}'])
            ff.append((u-ru)**2+(v-rv)**2);profiles.append(centreline_profiles(u,v,config.lid_velocity))
        errors.append(np.sqrt(np.mean(ff,axis=0))/config.lid_velocity);ensembles.append(profiles)
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),constrained_layout=True)
    limit=max(max(float(e.max()) for e in errors),1e-12)
    for ax,shots,err in zip(axes,config.shot_budgets,errors):
        mesh=ax.imshow(err,origin='lower',extent=(0,1,0,1),vmin=0,vmax=limit,cmap='Blues',interpolation='nearest')
        ax.set(title=f'{shots} shots',xlabel=r'$x/L$',ylabel=r'$y/L$')
    fig.colorbar(mesh,ax=axes,shrink=.9,label=r'$\sqrt{\langle |\mathbf{u}_s-\mathbf{u}_0|^2\rangle}/U_{\mathrm{lid}}$')
    finish(fig,'transient_ensemble_error_fields')
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.5),constrained_layout=True)
    p=centreline_profiles(ru,rv,config.lid_velocity)
    axes[0].plot(p['vertical_u']/config.lid_velocity,p['vertical_y'],'k-',label='Ideal QOM, same time')
    axes[1].plot(p['horizontal_x'],p['horizontal_v']/config.lid_velocity,'k-',label='Ideal QOM, same time')
    for shots,pp,colour in zip(config.shot_budgets,ensembles,colours):
        u=np.array([p['vertical_u']/config.lid_velocity for p in pp]);v=np.array([p['horizontal_v']/config.lid_velocity for p in pp])
        axes[0].plot(u.mean(axis=0),p['vertical_y'],color=colour,label=f'{shots} shots')
        axes[1].plot(p['horizontal_x'],v.mean(axis=0),color=colour,label=f'{shots} shots')
        if len(seeds)>1:
            axes[0].fill_betweenx(p['vertical_y'],u.mean(axis=0)-u.std(axis=0,ddof=1),u.mean(axis=0)+u.std(axis=0,ddof=1),color=colour,alpha=.15)
            axes[1].fill_between(p['horizontal_x'],v.mean(axis=0)-v.std(axis=0,ddof=1),v.mean(axis=0)+v.std(axis=0,ddof=1),color=colour,alpha=.15)
    axes[0].set(xlabel=r'$u/U_{\mathrm{lid}}$',ylabel=r'$y/L$');axes[1].set(xlabel=r'$x/L$',ylabel=r'$v/U_{\mathrm{lid}}$')
    for ax in axes:ax.legend(frameon=False,fontsize=8)
    finish(fig,'transient_centerlines')


# R2 addition: deterministic grid refinement, separate from finite-shot runs.
# The original collision, streaming, boundary and sampling routines are reused.
GRID_SCHEMA = 1


def grid_plan(args):
    grids = sorted(set(args.grid_sizes))
    times = sorted(set(args.grid_times))
    if len(grids) < 3 or min(grids) < 8 or len(grids) != len(args.grid_sizes):
        raise ValueError('Provide at least three distinct grid sizes >= 8.')
    if not times or any(not np.isfinite(t) or t <= 0 for t in times):
        raise ValueError('Grid comparison times must be finite and positive.')
    if args.grid_base_n < 8 or not 0 < args.grid_base_lid_velocity < .2:
        raise ValueError('Use base N >= 8 and 0 < base lattice lid velocity < 0.2.')
    if not np.isfinite(args.re) or args.re <= 0 or args.grid_checkpoint_every < 1:
        raise ValueError('Re and grid checkpoint interval must be positive.')
    cases = []
    for n in grids:
        ulid = args.grid_base_lid_velocity * args.grid_base_n / n
        if ulid >= .2:
            raise ValueError('Coarsest-grid lattice lid velocity must be < 0.2.')
        exact = np.asarray(times) * n / ulid
        steps = np.rint(exact).astype(int)
        if np.any(steps < 1) or not np.allclose(steps, exact, rtol=0, atol=1e-7):
            raise ValueError('Requested times must map to integer steps on every grid.')
        config = ComparisonConfig(reynolds=args.re, nx=n, ny=n,
                                  lid_velocity=ulid, model=args.model,
                                  spinup_steps=0, shot_steps=int(steps[-1]))
        cases.append({'configuration': json.loads(json.dumps(asdict(config))),
                      'comparison_steps': steps.tolist(),
                      'nu_lb': config.viscosity, 'tau_stress': config.tau,
                      'Ma_lid': ulid / np.sqrt(CS2)})
    return {'schema': GRID_SCHEMA, 'model': args.model, 'reynolds': args.re,
            'grids': grids, 'times': times, 'cases': cases,
            'reference_grid': grids[-1],
            'scaling': 'diffusive; fixed nu_lb and all modal relaxation rates',
            'coordinates': 'cell centres (i+0.5)/N; physical walls at 0 and 1',
            'interpolation': 'bilinear fine-to-coarse on physical cell-centre coordinates',
            'scope': 'Deterministic grid sensitivity; finest grid is not an exact solution.'}


def run_grid_case(folder, case, times, resume, checkpoint_every):
    folder.mkdir(parents=True, exist_ok=True)
    config = ComparisonConfig(**case['configuration'])
    requested = set(case['comparison_steps'])
    checkpoint = folder / 'checkpoint.npz'
    final_path = folder / 'snapshots.npz'
    if resume and final_path.exists():
        with np.load(final_path, allow_pickle=False) as z:
            if json.loads(str(z['case_json'])) != case:
                raise ValueError(f'Configuration mismatch: {final_path}')
        print(f'N={config.nx}: completed results reused.', flush=True)
        return
    f = rest_populations(config)
    snapshots = {}
    start = 0
    history = []
    if resume and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as z:
            if json.loads(str(z['case_json'])) != case:
                raise ValueError(f'Configuration mismatch: {checkpoint}')
            f = z['f']; start = int(z['step'])
            snapshots = {k: z[k] for k in z.files if k.startswith('snapshot_')}
            history = json.loads(str(z['history_json']))
    lambdas = modal_eigenvalues(config.omega, config.model)
    checks = verify_qom_operators(lambdas)
    if max(checks.values()) > 1e-11:
        raise ArithmeticError(f'Operator check failed: {checks}')
    save_json(folder / 'operator_checks.json', checks)
    total = config.shot_steps
    # At most about 200 scalar records; never store every full velocity field.
    history_stride = max(1, total // 200)
    started = time.perf_counter()
    for step in range(start, total + 1):
        if step > start:
            f = exact_step(f, config, lambdas)
        if step in requested and f'snapshot_{step}' not in snapshots:
            snapshots[f'snapshot_{step}'] = f.copy()
        if step % history_stride == 0 or step in requested or step == total:
            if not history or history[-1]['step'] != step:
                rho, ux, uy = macroscopic(f)
                history.append({'step': step, 't_star': step*config.lid_velocity/config.nx,
                    'kinetic_energy_over_Ulid2': float(.5*np.mean(ux**2+uy**2)/config.lid_velocity**2),
                    'relative_mass_drift': float(abs(np.sum(rho)-config.nx**2)/config.nx**2)})
        if step > start and (step % checkpoint_every == 0 or step == total):
            if not np.isfinite(f).all():
                raise FloatingPointError(f'Non-finite populations at N={config.nx}, step={step}')
            save_npz(checkpoint, f=f, step=step, case_json=json.dumps(case),
                     history_json=json.dumps(history, allow_nan=False), **snapshots)
            elapsed = time.perf_counter()-started
            eta = elapsed/max(1, step-start)*(total-step)
            print(f'Grid N={config.nx}: {step}/{total}; ETA={eta/60:.1f} min', flush=True)
    save_npz(final_path, case_json=json.dumps(case), times=np.asarray(times),
             steps=np.asarray(case['comparison_steps']), **snapshots)
    write_rows(folder / 'history.csv', history)
    save_json(folder / 'summary.json', {'case': case, 'completed_steps': total,
        'elapsed_seconds_this_session': time.perf_counter()-started, 'last_record': history[-1]})


def read_grid_fields(root, plan):
    fields = {}
    for case in plan['cases']:
        cfg = case['configuration']; n = cfg['nx']; ulid = cfg['lid_velocity']
        path = root / f'N{n:04d}' / 'snapshots.npz'
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z['case_json'])) != case:
                raise ValueError(f'Configuration mismatch: {path}')
            for t, step in zip(plan['times'], case['comparison_steps']):
                rho, ux, uy = macroscopic(z[f'snapshot_{step}'])
                fields[(n, t)] = {'u': ux/ulid, 'v': uy/ulid,
                    'K': float(.5*np.mean(ux**2+uy**2)/ulid**2),
                    'mass_drift': float(abs(rho.sum()-n*n)/(n*n))}
    return fields


def interpolate_grid_velocity(field, target_n):
    from scipy.interpolate import RegularGridInterpolator
    source_n = field['u'].shape[0]
    if source_n < target_n:
        raise ValueError('Only fine-to-coarse interpolation is used in this study.')
    if source_n == target_n:
        return np.stack([field['u'], field['v']], axis=-1).copy()
    source = (np.arange(source_n)+.5)/source_n
    target = (np.arange(target_n)+.5)/target_n
    yy, xx = np.meshgrid(target, target, indexing='ij')
    values = np.stack([field['u'], field['v']], axis=-1)
    interp = RegularGridInterpolator((source, source), values, method='linear', bounds_error=True)
    return interp(np.stack([yy, xx], axis=-1))


def velocity_difference(a, b):
    difference = a-b
    denom = float(np.sum(b*b))
    return {'relative_L2': float(np.sqrt(np.sum(difference*difference)/denom)) if denom else None,
            'RMS_over_Ulid': float(np.sqrt(np.mean(np.sum(difference*difference, axis=-1)))),
            'Linf_vector_over_Ulid': float(np.max(np.linalg.norm(difference, axis=-1)))}


def grid_statistics(root, plan, fields):
    finest = plan['reference_grid']
    rows = []
    parameters = []
    for case in plan['cases']:
        cfg = case['configuration']; n = cfg['nx']
        for t, step in zip(plan['times'], case['comparison_steps']):
            parameters.append({'N': n, 't_star': t, 'steps': step,
                'U_lid_lb': cfg['lid_velocity'], 'nu_lb': case['nu_lb'],
                'tau_stress': case['tau_stress'], 'Ma_lid': case['Ma_lid']})
            f = fields[(n, t)]
            row = {'N': n, 't_star': t, 'reference_N': finest,
                   'relative_L2': None, 'RMS_over_Ulid': None,
                   'Linf_vector_over_Ulid': None, 'kinetic_energy_over_Ulid2': f['K'],
                   'relative_mass_drift': f['mass_drift'],
                   'role': 'finest-grid reference' if n == finest else 'comparison'}
            if n != finest:
                row.update(velocity_difference(np.stack([f['u'], f['v']], axis=-1),
                                              interpolate_grid_velocity(fields[(finest,t)], n)))
            rows.append(row)
    orders = []
    for a,b,c in zip(plan['grids'][:-2], plan['grids'][1:-1], plan['grids'][2:]):
        ratio = b/a
        for t in plan['times']:
            ka,kb,kc = (fields[(n,t)]['K'] for n in (a,b,c))
            d1,d2 = ka-kb,kb-kc
            eligible = (np.isclose(c/b,ratio) and d1*d2 > 0 and abs(d1)>abs(d2)>1e-14)
            orders.append({'N_coarse':a,'N_middle':b,'N_fine':c,'t_star':t,
                'K_coarse_minus_middle':d1,'K_middle_minus_fine':d2,
                'p_observed_K':float(np.log(abs(d1/d2))/np.log(ratio)) if eligible else None,
                'interpretation':'diagnostic only; asymptotic range not established automatically' if eligible
                                 else 'not reported: non-monotone/non-decreasing differences or unequal ratios'})
    write_rows(root/'grid_parameters.csv', parameters)
    write_rows(root/'grid_errors.csv', rows)
    write_rows(root/'grid_energy_order.csv', orders)
    save_json(root/'grid_summary.json', {'protocol':plan, 'errors':rows, 'energy_order':orders,
        'note':'Differences from a finite-grid deterministic reference; not exact NS errors or shot errors.'})
    # Self-contained table fragment: all results are generated from the saved fields.
    tex = [r'\begin{table}', r'\centering', r'\begin{tabular}{ccrr}',
           r'$N$ & $t^*$ & $E_u$ (\%) & $K/U_{\mathrm{lid}}^2$ \\', r'\hline']
    for row in rows:
        error = '---' if row['relative_L2'] is None else f"{100*row['relative_L2']:.3f}"
        tex.append(f"{row['N']} & {row['t_star']:g} & {error} & {row['kinetic_energy_over_Ulid2']:.6f}"+r' \\')
    tex.extend([r'\end{tabular}',
        r'\caption{Deterministic cavity grid refinement. $E_u$ is the relative velocity difference from the '
        +str(finest)+r'$\times$'+str(finest)+r' solution interpolated to the coarser cell centres. '
        r'The finest-grid solution is a numerical reference, not an exact solution.}',
        r'\label{tab:lid-grid-refinement}',r'\end{table}'])
    (root/'grid_table.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    return rows


def load_existing_shots(shot_root, plan, fields, root):
    """Read the original output layout. Never rerun, filter, or reset sampled data."""
    shot_root = shot_root.resolve()
    manifest = json.loads((shot_root/'protocol.json').read_text(encoding='utf-8'))
    cfg = manifest['configuration']; n = cfg['nx']; u0 = cfg['lid_velocity']
    case = next((c for c in plan['cases'] if c['configuration']['nx'] == n), None)
    if case is None:
        raise ValueError('The sampled grid must be one of the deterministic grid sizes.')
    expected = case['configuration']
    for key in ['nx','ny','model','spinup_steps','moving_lid_corners','reynolds','lid_velocity']:
        value = cfg.get(key, False if key=='moving_lid_corners' else None)
        correct = np.isclose(value, expected[key], rtol=1e-12, atol=1e-14) if isinstance(value,float) else value==expected[key]
        if not correct:
            raise ValueError(f'Sampled/grid configuration differs: {key}={value}, expected {expected[key]}')
    if manifest.get('quick_test') or cfg.get('sampling_backend') != 'aer':
        raise ValueError('For manuscript comparisons use complete Aer runs, not quick tests or NumPy pilots.')
    seeds = manifest['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('The sampled protocol must contain distinct seeds.')
    comparisons = {}; per_run = []; checks = []
    # Verify that the old ideal trajectory matches the current deterministic map.
    with np.load(shot_root/'transient'/'reference_trajectory.npz', allow_pickle=False) as z:
        for t, step in zip(plan['times'],case['comparison_steps']):
            key = f'f_{step}'
            if key not in z:
                raise ValueError(f'Old reference lacks snapshot {key}; choose matching --grid-times.')
            _,ux,uy = macroscopic(z[key]); old = np.stack([ux/u0,uy/u0],axis=-1)
            current = np.stack([fields[(n,t)]['u'],fields[(n,t)]['v']],axis=-1)
            mismatch = float(np.max(abs(old-current)))
            checks.append({'N':n,'t_star':t,'maximum_normalised_component_difference':mismatch})
            if mismatch > 1e-10:
                raise ValueError(f'Old deterministic baseline does not match: max difference {mismatch:g}.')
    for shots in cfg['shot_budgets']:
        for t,step in zip(plan['times'],case['comparison_steps']):
            samples = []
            det = np.stack([fields[(n,t)]['u'],fields[(n,t)]['v']],axis=-1)
            fine = interpolate_grid_velocity(fields[(plan['reference_grid'],t)],n)
            for seed in seeds:
                folder = shot_root/'transient'/f'shots_{shots}_seed_{seed}'
                report = json.loads((folder/'run_summary.json').read_text(encoding='utf-8'))
                if report.get('backend')!='aer' or report.get('completed_steps',-1)<step:
                    raise ValueError(f'Incomplete or non-Aer sampled result: {folder}')
                with np.load(folder/'trajectory_snapshots.npz',allow_pickle=False) as z:
                    _,ux,uy = macroscopic(z[f'f_{step}'])
                sample = np.stack([ux/u0,uy/u0],axis=-1); samples.append(sample)
                same = velocity_difference(sample,det); total = velocity_difference(sample,fine)
                per_run.append({'N':n,'shots':shots,'seed':seed,'t_star':t,
                    'sampling_relative_L2_same_grid':same['relative_L2'],
                    'total_relative_L2_fine_reference':total['relative_L2'],
                    'sampling_RMS_over_Ulid':same['RMS_over_Ulid'],
                    'total_RMS_over_Ulid':total['RMS_over_Ulid']})
            comparisons[(shots,t)] = {'N':n,'samples':np.stack(samples),'n_seeds':len(seeds)}
    ensembles = []
    for (shots,t),data in comparisons.items():
        group = [r for r in per_run if r['shots']==shots and r['t_star']==t]
        row = {'N':n,'shots':shots,'t_star':t,'n_seeds':len(seeds)}
        for key in ['sampling_relative_L2_same_grid','total_relative_L2_fine_reference',
                    'sampling_RMS_over_Ulid','total_RMS_over_Ulid']:
            values=np.array([r[key] for r in group])
            row[key+'_mean']=float(values.mean())
            row[key+'_sample_sd']=float(values.std(ddof=1)) if len(seeds)>1 else None
        ensembles.append(row)
    write_rows(root/'shots_vs_grid_per_run.csv',per_run)
    write_rows(root/'shots_vs_grid_ensemble.csv',ensembles)
    save_json(root/'shots_import_audit.json',{'source':str(shot_root),'seeds':seeds,'checks':checks,
        'note':'SD across independent runs, not SE. Sampling and discretisation error norms are not added.'})
    return comparisons


def plot_grid_results(root, plan, fields, rows, comparisons=None):
    manuscript_plot_style()
    import matplotlib.pyplot as plt
    folder=root/'Figures'; folder.mkdir(exist_ok=True)
    colors=['#1f77b4','#d95f02','#222222','#009e73','#9467bd']
    styles=['--','-.','-',':']
    def finish(fig,name):
        fig.savefig(folder/(name+'.pdf'))
        fig.savefig(folder/(name+'.png'),dpi=220)
        plt.close(fig)
    t=plan['times'][-1]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    for j,n in enumerate(plan['grids']):
        f=fields[(n,t)]; p=centreline_profiles(f['u'],f['v'],1.0)
        kw=dict(color=colors[j%len(colors)],ls=styles[j%len(styles)],lw=1.4,label=rf'${n}\times{n}$')
        axes[0].plot(p['vertical_u'],p['vertical_y'],**kw)
        axes[1].plot(p['horizontal_x'],p['horizontal_v'],**kw)
    axes[0].set(xlabel=r'$u/U_{\mathrm{lid}}$',ylabel=r'$y/L$',title=rf'(a) $t^*={t:g}$',ylim=(0,1))
    axes[1].set(xlabel=r'$x/L$',ylabel=r'$v/U_{\mathrm{lid}}$',title=rf'(b) $t^*={t:g}$',xlim=(0,1))
    for ax in axes: ax.legend(frameon=False,fontsize=9)
    finish(fig,'F01_grid_centerlines')
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    for j,n in enumerate(plan['grids']):
        with (root/f'N{n:04d}'/'history.csv').open(encoding='utf-8') as stream:
            history=list(csv.DictReader(stream))
        axes[0].plot([float(r['t_star']) for r in history],
                     [float(r['kinetic_energy_over_Ulid2']) for r in history],
                     color=colors[j%len(colors)],ls=styles[j%len(styles)],label=rf'${n}\times{n}$')
    for j,time_value in enumerate(plan['times']):
        selected=[r for r in rows if r['t_star']==time_value and r['relative_L2'] is not None]
        axes[1].plot([r['N'] for r in selected],[100*r['relative_L2'] for r in selected],
                     'o-',color=colors[j%len(colors)],label=rf'$t^*={time_value:g}$')
    axes[0].set(xlabel=r'$t^*$',ylabel=r'$K/U_{\mathrm{lid}}^2$',title='(a) Kinetic energy')
    axes[1].set(xlabel=r'$N$',ylabel=r'$E_u\ (\%)$',title='(b) Difference from finest grid')
    axes[1].set_xticks(plan['grids'][:-1])
    for ax in axes: ax.legend(frameon=False,fontsize=9)
    finish(fig,'F02_grid_energy_errors')
    if comparisons:
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
        n=next(iter(comparisons.values()))['N']; fine=plan['reference_grid']
        for ng,ls,col in [(fine,'-','black'),(n,'--','0.45')]:
            f=fields[(ng,t)]; p=centreline_profiles(f['u'],f['v'],1.)
            label=rf'Deterministic ${ng}\times{ng}$'
            axes[0].plot(p['vertical_u'],p['vertical_y'],ls=ls,color=col,label=label)
            axes[1].plot(p['horizontal_x'],p['horizontal_v'],ls=ls,color=col,label=label)
        budgets=sorted({key[0] for key in comparisons})
        for j,shots in enumerate(budgets):
            samples=comparisons[(shots,t)]['samples']; count=len(samples)
            ps=[centreline_profiles(s[...,0],s[...,1],1.) for s in samples]
            us=np.stack([p['vertical_u'] for p in ps]); vs=np.stack([p['horizontal_v'] for p in ps])
            um=us.mean(axis=0); vm=vs.mean(axis=0); col=colors[j%len(colors)]
            label=f'{shots} shots, {n}'+r'$\times$'+f'{n}'
            axes[0].plot(um,ps[0]['vertical_y'],color=col,label=label)
            axes[1].plot(ps[0]['horizontal_x'],vm,color=col,label=label)
            if count>1:
                su=us.std(axis=0,ddof=1); sv=vs.std(axis=0,ddof=1)
                axes[0].fill_betweenx(ps[0]['vertical_y'],um-su,um+su,color=col,alpha=.15)
                axes[1].fill_between(ps[0]['horizontal_x'],vm-sv,vm+sv,color=col,alpha=.15)
        axes[0].set(xlabel=r'$u/U_{\mathrm{lid}}$',ylabel=r'$y/L$',title=rf'(a) $t^*={t:g}$',ylim=(0,1))
        axes[1].set(xlabel=r'$x/L$',ylabel=r'$v/U_{\mathrm{lid}}$',title=rf'(b) $t^*={t:g}$',xlim=(0,1))
        for ax in axes:ax.legend(frameon=False,fontsize=8)
        finish(fig,'F03_existing_shots_and_grid')


def run_grid_stage(args, parser):
    root=args.output.resolve()
    manifest=root/'grid_protocol.json'
    if args.stage=='grid-plots':
        if not manifest.exists():parser.error('No grid_protocol.json. Run --stage grid first.')
        plan=json.loads(manifest.read_text(encoding='utf-8'))['plan']
    else:
        if args.quick:
            parser.error('--quick is for legacy sampling tests. For grid tests specify --grid-sizes and --grid-times.')
        try:plan=grid_plan(args)
        except ValueError as exc:parser.error(str(exc))
        root.mkdir(parents=True,exist_ok=True)
        if manifest.exists():
            old=json.loads(manifest.read_text(encoding='utf-8'))
            if old['plan']!=plan:parser.error('Grid protocol differs; use a new --output directory.')
            if not args.resume:parser.error('Grid output exists. Use --resume or a new directory.')
        elif any(root.iterdir()):parser.error('Output is nonempty; use a separate grid-result directory.')
        else:
            save_json(manifest,{'plan':plan,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               'python':platform.python_version(),'numpy':np.__version__})
        for case in plan['cases']:
            n=case['configuration']['nx']
            run_grid_case(root/f'N{n:04d}',case,plan['times'],args.resume,args.grid_checkpoint_every)
    fields=read_grid_fields(root,plan)
    rows=grid_statistics(root,plan,fields)
    comparisons=load_existing_shots(args.shot_results,plan,fields,root) if args.shot_results else None
    if not args.no_plots:plot_grid_results(root,plan,fields,rows,comparisons)
    print(f'Grid study completed: {root}',flush=True)


def build_validation_parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage',choices=['grid','grid-plots','all','boundary','steady','transient','plots'],default='grid')
    p.add_argument('--grid-sizes',type=int,nargs='+',default=[32,64,128])
    p.add_argument('--grid-times',type=float,nargs='+',default=[.5,1.,2.])
    p.add_argument('--grid-base-n',type=int,default=32)
    p.add_argument('--grid-base-lid-velocity',type=float,default=.1)
    p.add_argument('--grid-checkpoint-every',type=int,default=500)
    p.add_argument('--shot-results',type=Path,help='Existing original Aer results root containing protocol.json; read only.')
    p.add_argument('--nx',type=int,default=32);p.add_argument('--ny',type=int,default=32)
    p.add_argument('--re',type=float,default=100.0);p.add_argument('--lid-velocity',type=float,default=.1)
    p.add_argument('--model',choices=['qmrt','qsrt'],default='qmrt')
    p.add_argument('--steady-steps',type=int,default=200000,help='Maximum deterministic steps; stop earlier only when the last-100-step residual criterion is met.')
    p.add_argument('--steady-tolerance',type=float,default=1e-8,help='Max last-100-step velocity change / lid speed.')
    p.add_argument('--spinup-steps',type=int,default=0,help='Default 0: sampled startup from rest; nonzero means an explicitly labelled restart.')
    p.add_argument('--shot-steps',type=int,default=640)
    p.add_argument('--shot-budgets',type=int,nargs=2,default=[512,2048])
    p.add_argument('--seeds',type=int,nargs='+',default=[12345,22345,32345])
    p.add_argument('--sampling-backend',choices=['aer','numpy'],default='aer',help='NumPy is a labelled pilot only; no automatic fallback.')
    p.add_argument('--boundary-shots',type=int,default=2048)
    p.add_argument('--classical-boundary-only',action='store_true',help='Skip circuit tests explicitly; useful for a NumPy-only pilot.')
    p.add_argument('--aer-threads',type=int,default=1)
    p.add_argument('--checkpoint-every',type=int,default=20)
    p.add_argument('--resume',action='store_true',help='Continue matching checkpoints; never restart from the ideal field.')
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--quick',action='store_true',help='8x8, 8 sampled steps, 100 steady steps, one seed: SOFTWARE TEST ONLY.')
    p.add_argument('--output',type=Path,default=Path('lid_cavity_grid_results'))
    return p


def main():
    p=build_validation_parser();args=p.parse_args()
    if args.stage in ['grid','grid-plots']:
        run_grid_stage(args,p);return
    if args.quick:
        args.nx=args.ny=8;args.shot_steps=8;args.spinup_steps=0;args.steady_steps=100;args.seeds=args.seeds[:1]
    if args.nx!=args.ny or args.nx<8:p.error('This benchmark requires a square grid with at least 8 nodes per side.')
    if args.re<=0 or not 0<args.lid_velocity<0.2:p.error('Use Re>0 and 0<lid velocity<0.2 for this low-Mach benchmark.')
    if min(args.shot_steps,args.steady_steps,args.boundary_shots,args.checkpoint_every,args.aer_threads)<=0 or args.spinup_steps<0:p.error('Step counts and budgets must be positive; spinup may be zero.')
    if len(set(args.shot_budgets))!=2 or min(args.shot_budgets)<1:p.error('Provide two distinct positive shot budgets.')
    if len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0:p.error('Seeds must be distinct nonnegative integers.')
    if args.steady_tolerance<=0:p.error('steady tolerance must be positive.')
    config=ComparisonConfig(reynolds=args.re,nx=args.nx,ny=args.ny,spinup_steps=args.spinup_steps,
        shot_steps=args.shot_steps,lid_velocity=args.lid_velocity,model=args.model,
        shot_budgets=tuple(sorted(args.shot_budgets)),sampling_backend=args.sampling_backend)
    os.environ['QOM_AER_THREADS']=str(args.aer_threads)
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    versions={'python':platform.python_version()}
    for package in ['numpy','qiskit','qiskit-aer','matplotlib']:
        try:versions[package]=version(package)
        except PackageNotFoundError:versions[package]=None
    protocol={'configuration':asdict(config),'seeds':args.seeds,'steady_steps':args.steady_steps,
              'steady_tolerance':args.steady_tolerance,'boundary_shots':args.boundary_shots,
              'classical_boundary_only':args.classical_boundary_only,'quick_test':args.quick,
              'aer_threads':args.aer_threads,
              'runtime_versions':versions,
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    # JSON turns tuples (shot_budgets) into lists; canonicalise before comparing.
    protocol=json.loads(json.dumps(protocol,allow_nan=False))
    manifest=root/'protocol.json'
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if args.stage=='plots':
            config=ComparisonConfig(**old['configuration']);plot_validation(root,config,old['seeds']);return
        if old!=protocol:p.error('Output protocol differs. Choose a new --output directory; old results were not modified.')
        if not args.resume:p.error('Output already contains this experiment. Use --resume or a new directory.')
    elif any(root.iterdir()):p.error('Output is nonempty and has no matching protocol. Choose a new directory.')
    elif args.stage=='plots':p.error('No protocol/results to plot.')
    else:save_json(manifest,protocol)
    checks=verify_qom_operators(modal_eigenvalues(config.omega,config.model))
    if max(checks.values())>1e-11:raise AssertionError(checks)
    save_json(root/'collision_operator_checks.json',checks)
    print(f'Grid={config.nx}x{config.ny}, tau={config.tau:g}, backend={config.sampling_backend}; '
          f'transient starts at n={config.spinup_steps}, duration={config.shot_steps*config.lid_velocity/config.ny:g} L/U.',flush=True)
    if args.quick:print('Running the reduced test configuration.',flush=True)
    if args.stage in ['all','boundary']:
        run_boundary_validation(root/'boundary',args.boundary_shots,args.aer_threads,args.classical_boundary_only)
        print('Boundary checks completed.',flush=True)
    if args.stage in ['all','steady']:
        run_steady_validation(root/'steady',config,args.steady_steps,args.steady_tolerance,args.resume)
    if args.stage in ['all','transient']:
        folder=root/'transient';folder.mkdir(exist_ok=True)
        ref=prepare_transient_reference(folder,config,args.resume)
        for shots in config.shot_budgets:
            for seed in args.seeds:
                run_sampled_trajectory(folder/f'shots_{shots}_seed_{seed}',config,shots,seed,ref,args.checkpoint_every,args.resume)
        aggregate_transient(folder,config,args.seeds)
    if not args.no_plots:plot_validation(root,config,args.seeds)
    print(f'Completed. Results: {root}',flush=True)


if __name__=='__main__':
    main()
