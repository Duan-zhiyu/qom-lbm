# -*- coding: utf-8 -*-
"""Double shear layer with deterministic QSRT/QMRT and a periodic spectral reference. Finite-shot mode uses binomial draws from the ideal measurement probabilities."""

import os
import csv
import math
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter
import matplotlib.font_manager as fm
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator


# 0. Plot style

def setup_matplotlib_font(font_dir: Optional[str] = None):
    """Use Times New Roman if the font files are available; otherwise use DejaVu Serif."""
    if font_dir is not None and os.path.isdir(font_dir):
        font_paths = []
        for root, _, filenames in os.walk(font_dir):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in (".ttf", ".otf", ".ttc"):
                    font_paths.append(os.path.join(root, name))
        for fp in font_paths:
            fm.fontManager.addfont(fp)
        regular = [
            fp for fp in font_paths
            if not any(word in os.path.basename(fp).lower()
                       for word in ("bold", "italic", "oblique", "bd", "bi"))
        ]
        if regular:
            plt.rcParams["font.family"] = fm.FontProperties(fname=regular[0]).get_name()
        elif font_paths:
            plt.rcParams["font.family"] = fm.FontProperties(fname=font_paths[0]).get_name()
        else:
            print(f"[font warning] No font files found under {font_dir}; using DejaVu Serif.")
            plt.rcParams["font.family"] = "DejaVu Serif"
    else:
        plt.rcParams["font.family"] = "DejaVu Serif"

    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

    plt.rcParams["font.size"] = 15
    plt.rcParams["axes.labelsize"] = 18
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14
    plt.rcParams["legend.fontsize"] = 13
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 600
    plt.rcParams["savefig.bbox"] = "tight"


setup_matplotlib_font(os.environ.get("QOM_FONT_DIR"))


# 1. D2Q9 constants and moment basis

C = np.array(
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
    dtype=int,
)
EX = C[:, 0].astype(float)
EY = C[:, 1].astype(float)
W = np.array([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4, dtype=float)
CS2 = 1.0 / 3.0


def build_mrt_basis_from_wu_shao_d2q9() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Construct a D2Q9 MRT basis in the common order:
        [rho, e, eps, jx, qx, jy, qy, pxx, pxy]

    Returns
    -------
    M_raw : original non-normalized raw moment rows.
    Qm    : orthonormal rows obtained by Gram-Schmidt.
    row_names : physical names of rows.
    """
    ex = EX.copy()
    ey = EY.copy()
    e2 = ex**2 + ey**2

    raw_rows = [
        np.ones(9, dtype=float),                         # rho
        -4.0 + 3.0 * e2,                                 # e
        4.0 - 10.5 * e2 + 4.5 * e2**2,                   # eps
        ex.copy(),                                       # jx
        (-2.0 + 3.0 * e2) * ex,                          # qx
        ey.copy(),                                       # jy
        (-2.0 + 3.0 * e2) * ey,                          # qy
        ex**2 - ey**2,                                   # pxx
        ex * ey,                                         # pxy
    ]
    row_names = ["rho", "e", "eps", "jx", "qx", "jy", "qy", "pxx", "pxy"]

    M_raw = np.vstack(raw_rows)
    basis = []
    for vec in raw_rows:
        v = vec.astype(float).copy()
        for b in basis:
            v -= np.dot(v, b) * b
        nrm = np.linalg.norm(v)
        if nrm < 1.0e-12:
            raise RuntimeError("MRT basis became linearly dependent during orthogonalization.")
        basis.append(v / nrm)

    Qm = np.vstack(basis)
    err = np.linalg.norm(Qm @ Qm.T - np.eye(9))
    if err > 1.0e-10:
        raise RuntimeError(f"Orthogonalized MRT basis is not orthogonal: err={err:.6e}")

    return M_raw, Qm, row_names


M_RAW, Q_MRT, ROW_NAMES = build_mrt_basis_from_wu_shao_d2q9()
QT_MRT = Q_MRT.T
CONS_IDX = (0, 3, 5)             # rho, jx, jy
NONCONS_IDX = (1, 2, 4, 6, 7, 8) # e, eps, qx, qy, pxx, pxy


# 2. LBM / effective QSRT-QMRT solver

@dataclass
class QLBMParams:
    nx: int = 256
    ny: int = 128
    xmin: float = 0.0
    xmax: float = 4.0
    ymin: float = 0.0
    ymax: float = 2.0
    tau: float = 0.512


class EffectiveQSRTQMRTD2Q9:
    """
    Deterministic effective solver for QSRT/QMRT collision maps.

    QSRT:
        all nonconserved moments are contracted by lambda = 1 - omega.

    QMRT:
        stress modes pxx, pxy use s_nu = omega, hence the same physical viscosity as QSRT;
        non-hydrodynamic kinetic modes e, eps, qx, qy use standard MRT stabilization rates.
    """

    def __init__(self, params: QLBMParams):
        self.p = params
        self.nx = int(params.nx)
        self.ny = int(params.ny)
        self.xmin = float(params.xmin)
        self.xmax = float(params.xmax)
        self.ymin = float(params.ymin)
        self.ymax = float(params.ymax)
        self.Lx = self.xmax - self.xmin
        self.Ly = self.ymax - self.ymin
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny
        self.tau = float(params.tau)
        self.omega = 1.0 / self.tau
        self.nu_lat = CS2 * (self.tau - 0.5)

        # physical mapping: one lattice step corresponds to dt = dx for unit lattice speed
        self.dt_phys = self.dx
        self.nu_phys = self.nu_lat * self.dx * self.dx / self.dt_phys

        self.Q = Q_MRT
        self.QT = QT_MRT
        self.Q_so = self.Q.copy()
        if np.linalg.det(self.Q_so) < 0.0:
            self.Q_so[-1] *= -1.0
        self.row_names = ROW_NAMES
        self.cons_idx = CONS_IDX
        self.noncons_idx = NONCONS_IDX
        self._UQ_ops = None

        self.qmrt_rates = self.standard_qmrt_rates()

    def standard_qmrt_rates(self) -> Dict[int, float]:
        """
        Standard D2Q9 MRT stabilization rates.

        Stress modes pxx and pxy are fixed by omega to keep the same physical viscosity.
        Non-hydrodynamic modes are assigned common MRT stabilization values.
        """
        omega = float(self.omega)
        return {
            1: 1.64,   # e
            2: 1.54,   # eps
            4: 1.90,   # qx
            6: 1.90,   # qy
            7: omega,  # pxx, stress mode
            8: omega,  # pxy, stress mode
        }

    def set_qmrt_rates(self, rates: Dict[int, float]):
        for k in self.noncons_idx:
            if k not in rates:
                raise ValueError(f"Missing relaxation rate for mode {k} ({self.row_names[k]}).")
            sk = float(rates[k])
            if not (0.0 < sk < 2.0):
                raise ValueError(f"Relaxation rate s_{k} must be in (0, 2), got {sk}.")
        self.qmrt_rates = {k: float(rates[k]) for k in self.noncons_idx}

    def f_to_orth(self, f: np.ndarray) -> np.ndarray:
        return np.einsum("ab,byx->ayx", self.Q, f, optimize=True)

    def orth_to_f(self, moments: np.ndarray) -> np.ndarray:
        return np.einsum("ab,byx->ayx", self.QT, moments, optimize=True)

    @staticmethod
    def _givens_decompose_real_orthogonal(matrix: np.ndarray):
        work = np.asarray(matrix, dtype=float).copy()
        operations = []
        for column in range(work.shape[0]):
            for row in range(work.shape[0] - 1, column, -1):
                a = work[row - 1, column]
                b = work[row, column]
                if abs(b) < 1.0e-12:
                    continue
                radius = math.hypot(a, b)
                cosine = a / radius
                sine = -b / radius
                theta = math.atan2(sine, cosine)
                operations.append((row - 1, row, theta))
                givens = np.array(
                    [[cosine, -sine], [sine, cosine]], dtype=float
                )
                work[[row - 1, row], :] = givens @ work[[row - 1, row], :]
        return operations

    @staticmethod
    def _givens_pair_real(qc, direction_register, a, b, theta):
        if abs(theta) < 1.0e-14:
            return
        cosine = math.cos(theta)
        sine = math.sin(theta)
        unitary = np.array(
            [
                [1, 0, 0, 0],
                [0, cosine, -sine, 0],
                [0, sine, cosine, 0],
                [0, 0, 0, 1],
            ],
            dtype=complex,
        )
        qc.append(UnitaryGate(unitary), [direction_register[a], direction_register[b]])

    def _apply_givens_network_real(
        self, qc: QuantumCircuit, direction_register: QuantumRegister,
        operations, inverse: bool = False,
    ):
        if not inverse:
            for i, j, theta in reversed(operations):
                self._givens_pair_real(qc, direction_register, i, j, -theta)
        else:
            for i, j, theta in operations:
                self._givens_pair_real(qc, direction_register, i, j, theta)

    def apply_UQ_real(self, qc: QuantumCircuit, inverse: bool = False):
        registers = {register.name: register for register in qc.qregs}
        direction_register = registers["Dir"]
        if self._UQ_ops is None:
            self._UQ_ops = self._givens_decompose_real_orthogonal(self.Q_so)
        self._apply_givens_network_real(
            qc, direction_register, self._UQ_ops, inverse=inverse
        )

    def build_bgk_amplitude_circuit(
        self, omega: Optional[float] = None
    ) -> QuantumCircuit:
        """Ancilla dilation of Q^T diag(1,1,1,lambda,...) Q."""
        omega = float(self.omega if omega is None else omega)
        contraction = 1.0 - omega
        if abs(contraction) > 1.0 + 1.0e-12:
            raise ValueError(
                f"Postselected BGK requires |1-omega| <= 1, got {contraction}"
            )
        angle = math.acos(min(1.0, abs(contraction)))
        direction_register = QuantumRegister(9, "Dir")
        ancilla = QuantumRegister(1, "anc")
        circuit = QuantumCircuit(direction_register, ancilla, name="BGK_amp")
        self.apply_UQ_real(circuit, inverse=False)
        for mode in self.noncons_idx:
            circuit.cry(2.0 * angle, direction_register[mode], ancilla[0])
            if contraction < 0.0:
                circuit.z(direction_register[mode])
        self.apply_UQ_real(circuit, inverse=True)
        return circuit

    def equilibrium(self, rho: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        feq = np.zeros((9, self.ny, self.nx), dtype=float)
        usq = u * u + v * v
        for i in range(9):
            eu = EX[i] * u + EY[i] * v
            feq[i] = W[i] * rho * (
                1.0 + eu / CS2 + 0.5 * eu * eu / (CS2 * CS2) - 0.5 * usq / CS2
            )
        return feq

    def macro(self, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rho = np.sum(f, axis=0)
        rho_safe = np.where(np.abs(rho) < 1.0e-14, 1.0e-14, rho)
        u = np.sum(f * EX[:, None, None], axis=0) / rho_safe
        v = np.sum(f * EY[:, None, None], axis=0) / rho_safe
        return rho, u, v

    def initialize(self, rho: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self.equilibrium(rho, u, v)

    def stream_periodic(self, f: np.ndarray) -> np.ndarray:
        fout = np.empty_like(f)
        for i in range(9):
            tmp = np.roll(f[i], shift=int(EY[i]), axis=0)
            tmp = np.roll(tmp, shift=int(EX[i]), axis=1)
            fout[i] = tmp
        return fout

    def collide_moment_space(self, f: np.ndarray, relax_rates: Dict[int, float]) -> np.ndarray:
        rho, u, v = self.macro(f)
        feq = self.equilibrium(rho, u, v)
        delta = f - feq
        dtilde = np.einsum("ab,byx->ayx", self.Q, delta, optimize=True)

        # Conserved modes are kept unchanged; nonconserved modes are contracted by lambda_k = 1 - s_k.
        for k in self.noncons_idx:
            dtilde[k] *= (1.0 - float(relax_rates[k]))

        delta_star = np.einsum("ab,byx->ayx", self.QT, dtilde, optimize=True)
        return feq + delta_star

    def step_qsrt(self, f: np.ndarray, stabilize: bool = False) -> np.ndarray:
        rates = {k: float(self.omega) for k in self.noncons_idx}
        f_coll = self.collide_moment_space(f, rates)
        if stabilize:
            f_coll = stabilize_populations(f_coll)
        f_next = self.stream_periodic(f_coll)
        if stabilize:
            f_next = stabilize_populations(f_next)
        return f_next

    def step_qmrt(self, f: np.ndarray, stabilize: bool = False) -> np.ndarray:
        f_coll = self.collide_moment_space(f, self.qmrt_rates)
        if stabilize:
            f_coll = stabilize_populations(f_coll)
        f_next = self.stream_periodic(f_coll)
        if stabilize:
            f_next = stabilize_populations(f_next)
        return f_next


def stabilize_populations(f: np.ndarray, floor: float = 1.0e-12, ceil: float = 10.0) -> np.ndarray:
    f = np.nan_to_num(f, nan=floor, posinf=ceil, neginf=floor)
    return np.clip(f, floor, ceil)


def conservative_positivity_limiter(
    solver: EffectiveQSRTQMRTD2Q9,
    f: np.ndarray,
    floor: float = 1.0e-12,
) -> np.ndarray:
    """Restore population positivity by blending toward local equilibrium.

    At each node this applies ``feq + theta * (f-feq)``, with the largest
    0 <= theta <= 1 that keeps every D2Q9 population above ``floor``.  Since
    ``feq`` is constructed from the macroscopic moments of ``f``, the blend
    preserves the node's density and momentum up to floating-point roundoff.
    This is less intrusive than component-wise clipping.
    """
    f = np.asarray(f, dtype=float)
    if not np.isfinite(f).all():
        raise FloatingPointError(
            "NaN/Inf reached the conservative positivity limiter"
        )
    if float(np.min(f)) >= float(floor):
        return f

    rho, u, v = solver.macro(f)
    equilibrium = solver.equilibrium(rho, u, v)
    theta = np.ones((solver.ny, solver.nx), dtype=float)
    for direction in range(9):
        negative = f[direction] < float(floor)
        denominator = equilibrium[direction] - f[direction]
        valid = (
            negative
            & (denominator > 0.0)
            & (equilibrium[direction] > float(floor))
        )
        admissible = np.zeros_like(theta)
        admissible[valid] = (
            (equilibrium[direction][valid] - float(floor))
            / denominator[valid]
        )
        theta[valid] = np.minimum(theta[valid], admissible[valid])
        theta[negative & ~valid] = 0.0

    theta = np.clip(theta, 0.0, 1.0)
    # A tiny safety contraction avoids crossing the floor through roundoff.
    theta = np.where(theta < 1.0, theta * (1.0 - 1.0e-12), theta)
    limited = equilibrium + theta[None, :, :] * (f - equilibrium)
    return limited


# 3. KH initialization and diagnostics

def initialize_periodic_kh_double_shear(
    nx: int,
    ny: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    u0: float = 0.075,
    delta: float = 0.025,
    perturb: float = 0.18,
    mode2_amp: float = 0.35,
    high_mode_amp: float = 0.12,
    phase2: float = 0.37 * np.pi,
    density0: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Periodic double-shear KH initial condition.

    The double shear layer is used instead of a single tanh layer because it is consistent
    with the periodic boundary condition in both directions.
    """
    Lx = xmax - xmin
    Ly = ymax - ymin
    x = np.linspace(xmin, xmax, nx, endpoint=False)
    y = np.linspace(ymin, ymax, ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    y1 = ymin + 0.25 * Ly
    y2 = ymin + 0.75 * Ly

    u = np.zeros((ny, nx), dtype=float)
    lower = Y <= (ymin + 0.5 * Ly)
    upper = ~lower
    u[lower] = u0 * np.tanh((Y[lower] - y1) / delta)
    u[upper] = u0 * np.tanh((y2 - Y[upper]) / delta)

    theta = 2.0 * np.pi * (X - xmin) / Lx
    v_shape = (
        np.sin(theta)
        + mode2_amp * np.sin(2.0 * theta + phase2)
        + high_mode_amp * np.sin(8.0 * theta + 0.19 * np.pi)
    )
    v_shape /= (1.0 + abs(mode2_amp) + abs(high_mode_amp))
    v = perturb * u0 * v_shape

    rho = np.full((ny, nx), float(density0), dtype=float)
    phi = 0.5 * (np.tanh((Y - y1) / delta) - np.tanh((Y - y2) / delta))
    phi = np.clip(phi, 0.0, 1.0)
    return rho, u, v, phi


def compute_periodic_vorticity_fd(u: np.ndarray, v: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> np.ndarray:
    ny, nx = u.shape
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    dvdx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * dx)
    dudy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dy)
    return dvdx - dudy


def compute_l2_error(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean(d * d)))


def high_k_vorticity_ratio(w: np.ndarray, cutoff_ratio: float = 0.60) -> float:
    """
    Ratio of high-wavenumber vorticity energy to the total vorticity energy.
    Larger values indicate stronger high-k numerical oscillations.
    """
    w = np.asarray(w, dtype=float)
    if not np.isfinite(w).all():
        return np.nan
    ny, nx = w.shape
    wh = np.fft.fft2(w)
    energy = np.abs(wh) ** 2
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX**2 + KY**2)
    kmax = np.max(K)
    mask = K >= cutoff_ratio * kmax
    return float(np.sum(energy[mask]) / (np.sum(energy) + 1.0e-30))


def check_kh_stability(
    name: str,
    f: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    it: int,
    umax_limit: float = 0.35,
    fmin_limit: float = -1.0e-7,
    verbose: bool = True,
) -> Tuple[bool, float, float, float, str]:
    """Diagnostic-only stability check. It does not modify f."""
    fmin = float(np.nanmin(f))
    fmax = float(np.nanmax(f))
    umax = float(np.nanmax(np.sqrt(u * u + v * v)))
    reason = "stable"
    stable = True

    if (not np.isfinite(f).all()) or (not np.isfinite(u).all()) or (not np.isfinite(v).all()):
        stable = False
        reason = "NaN/Inf detected"
    elif fmin < fmin_limit:
        stable = False
        reason = f"negative population: fmin={fmin:.6e}"
    elif umax > umax_limit:
        stable = False
        reason = f"velocity overflow: umax={umax:.6e}"

    if verbose and (not stable):
        print(f"[{name} unstable] it={it}, reason={reason}, fmin={fmin:.6e}, fmax={fmax:.6e}, umax={umax:.6e}")
    return stable, fmin, fmax, umax, reason


def downsample_periodic_field_mean(field_hr: np.ndarray, nx_lr: int, ny_lr: int) -> np.ndarray:
    hr_ny, hr_nx = field_hr.shape
    if hr_nx % nx_lr != 0 or hr_ny % ny_lr != 0:
        raise ValueError(f"Cannot block-average shape {field_hr.shape} to ({ny_lr}, {nx_lr}).")
    rx = hr_nx // nx_lr
    ry = hr_ny // ny_lr
    return field_hr.reshape(ny_lr, ry, nx_lr, rx).mean(axis=(1, 3))


# 4. Spectral periodic NS reference

class SpectralNS2D:
    """Periodic incompressible NS solver in vorticity-streamfunction form."""

    def __init__(self, nx: int, ny: int, xmin: float, xmax: float, ymin: float, ymax: float, nu: float):
        self.nx = int(nx)
        self.ny = int(ny)
        self.xmin = float(xmin)
        self.xmax = float(xmax)
        self.ymin = float(ymin)
        self.ymax = float(ymax)
        self.Lx = self.xmax - self.xmin
        self.Ly = self.ymax - self.ymin
        self.nu = float(nu)
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny

        kx = 2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx)
        ky = 2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy)
        self.KX, self.KY = np.meshgrid(kx, ky)
        self.K2 = self.KX * self.KX + self.KY * self.KY
        self.K2[0, 0] = 1.0

        kx_mode = np.fft.fftfreq(self.nx) * self.nx
        ky_mode = np.fft.fftfreq(self.ny) * self.ny
        KXM, KYM = np.meshgrid(kx_mode, ky_mode)
        self.dealias = (np.abs(KXM) <= self.nx / 3.0) & (np.abs(KYM) <= self.ny / 3.0)
        self.omega_hat = np.zeros((self.ny, self.nx), dtype=complex)

    def initialize_from_velocity(self, u: np.ndarray, v: np.ndarray):
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        omega_hat = 1j * self.KX * v_hat - 1j * self.KY * u_hat
        omega_hat *= self.dealias
        omega_hat[0, 0] = 0.0
        self.omega_hat = omega_hat

    def velocity_from_omega_hat(self, omega_hat: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if omega_hat is None:
            omega_hat = self.omega_hat
        # omega = -laplacian(psi) => psi_hat = omega_hat / K2
        psi_hat = omega_hat / self.K2
        psi_hat[0, 0] = 0.0
        u_hat = 1j * self.KY * psi_hat
        v_hat = -1j * self.KX * psi_hat
        return np.real(np.fft.ifft2(u_hat)), np.real(np.fft.ifft2(v_hat))

    def vorticity(self) -> np.ndarray:
        return np.real(np.fft.ifft2(self.omega_hat))

    def rhs(self, omega_hat: np.ndarray) -> np.ndarray:
        u, v = self.velocity_from_omega_hat(omega_hat)
        wx = np.real(np.fft.ifft2(1j * self.KX * omega_hat))
        wy = np.real(np.fft.ifft2(1j * self.KY * omega_hat))
        adv = u * wx + v * wy
        adv_hat = np.fft.fft2(adv)
        adv_hat *= self.dealias
        rhs_hat = -adv_hat - self.nu * self.K2 * omega_hat
        rhs_hat[0, 0] = 0.0
        return rhs_hat

    def step_rk4(self, dt: float):
        w0 = self.omega_hat
        k1 = self.rhs(w0)
        k2 = self.rhs(w0 + 0.5 * dt * k1)
        k3 = self.rhs(w0 + 0.5 * dt * k2)
        k4 = self.rhs(w0 + dt * k3)
        self.omega_hat = w0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.omega_hat *= self.dealias
        self.omega_hat[0, 0] = 0.0


# 5. IO and plotting

def write_tecplot_dat(
    filepath: str,
    x: np.ndarray,
    y: np.ndarray,
    fields: Dict[str, np.ndarray],
    zone_title: str = "FlowField",
    dataset_title: str = "KH QSRT/QMRT/NS",
):
    X, Y = np.meshgrid(x, y)
    names = ["X", "Y"] + list(fields.keys())
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f'TITLE = "{dataset_title}"\n')
        f.write("VARIABLES = " + ", ".join([f'\"{name}\"' for name in names]) + "\n")
        f.write(f'ZONE T="{zone_title}", I={len(x)}, J={len(y)}, F=POINT\n')
        for j in range(len(y)):
            for i in range(len(x)):
                row = [X[j, i], Y[j, i]]
                for key in fields:
                    row.append(fields[key][j, i])
                f.write(" ".join([f"{float(v):.12e}" for v in row]) + "\n")


def save_dict_of_lists_to_csv(data: Dict[str, list], filepath: str):
    keys = list(data.keys())
    nrow = min(len(data[k]) for k in keys) if keys else 0
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(nrow):
            writer.writerow([data[k][i] for k in keys])


def save_one_row_dict_to_csv(data: Dict[str, float], filepath: str):
    keys = list(data.keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerow([data[k] for k in keys])


def style_axes(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which="major", direction="in", length=6, width=1.2, top=True, right=True)
    ax.tick_params(which="minor", direction="in", length=3, width=1.0, top=True, right=True)


def save_vorticity_compare(x, y, w_qsrt, w_qmrt, w_ns, filepath_prefix: str):
    X, Y = np.meshgrid(x, y)
    vmax = max(np.max(np.abs(w_qsrt)), np.max(np.abs(w_qmrt)), np.max(np.abs(w_ns)), 1.0e-12)
    levels = np.linspace(-vmax, vmax, 61)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True)
    for ax, field, title in zip(axes, [w_qsrt, w_qmrt, w_ns], ["QSRT", "QMRT", "NS reference"]):
        cf = ax.contourf(X, Y, field, levels=levels, cmap="RdBu_r", extend="both")
        ax.set_title(title)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")
        style_axes(ax)
    cbar = fig.colorbar(cf, ax=axes, shrink=0.88)
    cbar.set_label(r"$\omega$")
    fig.savefig(filepath_prefix + "_vorticity_compare.png")
    fig.savefig(filepath_prefix + "_vorticity_compare.pdf")
    plt.close(fig)


def save_error_advantage_plot(x, y, w_qsrt, w_qmrt, w_ns, filepath_prefix: str):
    X, Y = np.meshgrid(x, y)
    err_qsrt = np.abs(w_qsrt - w_ns)
    err_qmrt = np.abs(w_qmrt - w_ns)
    improve = err_qsrt - err_qmrt

    vmax_err = max(np.max(err_qsrt), np.max(err_qmrt), 1.0e-12)
    vmax_imp = max(np.max(np.abs(improve)), 1.0e-12)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True)

    cf0 = axes[0].contourf(X, Y, err_qsrt, levels=50, cmap="Reds", vmin=0.0, vmax=vmax_err)
    axes[0].set_title(r"$|\omega_{\mathrm{QSRT}}-\omega_{\mathrm{NS}}|$")
    axes[0].set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$y$")
    axes[0].set_aspect("equal")
    style_axes(axes[0])
    fig.colorbar(cf0, ax=axes[0], shrink=0.88)

    cf1 = axes[1].contourf(X, Y, err_qmrt, levels=50, cmap="Reds", vmin=0.0, vmax=vmax_err)
    axes[1].set_title(r"$|\omega_{\mathrm{QMRT}}-\omega_{\mathrm{NS}}|$")
    axes[1].set_xlabel(r"$x$")
    axes[1].set_ylabel(r"$y$")
    axes[1].set_aspect("equal")
    style_axes(axes[1])
    fig.colorbar(cf1, ax=axes[1], shrink=0.88)

    cf2 = axes[2].contourf(X, Y, improve, levels=50, cmap="RdBu_r", vmin=-vmax_imp, vmax=vmax_imp)
    axes[2].set_title(r"$|\omega_{\mathrm{QSRT}}-\omega_{\mathrm{NS}}|-|\omega_{\mathrm{QMRT}}-\omega_{\mathrm{NS}}|$")
    axes[2].set_xlabel(r"$x$")
    axes[2].set_ylabel(r"$y$")
    axes[2].set_aspect("equal")
    style_axes(axes[2])
    fig.colorbar(cf2, ax=axes[2], shrink=0.88)

    fig.savefig(filepath_prefix + "_error_advantage.png")
    fig.savefig(filepath_prefix + "_error_advantage.pdf")
    plt.close(fig)


def save_highk_history_plot(history: Dict[str, list], filepath_prefix: str):
    t = np.asarray(history["time"], dtype=float)
    hq = np.asarray(history["highk_qsrt"], dtype=float)
    hm = np.asarray(history["highk_qmrt"], dtype=float)
    hn = np.asarray(history["highk_ns"], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(t, hq, color="#2f5c9f", linewidth=2.5, linestyle="-", label="QSRT")
    ax.plot(
        t, hm,
        color="#c43c39",
        linewidth=2.4,
        linestyle="-",
        marker="o",
        markersize=5.5,
        markerfacecolor="#c43c39",
        markeredgecolor="black",
        markeredgewidth=0.8,
        markevery=max(1, len(t) // 12),
        label="QMRT",
    )
    ax.plot(t, hn, color="#2c6b3f", linewidth=2.2, linestyle="--", label="NS")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("High-wavenumber vorticity ratio")
    ax.set_xlim(np.min(t), np.max(t))
    ymax = max(np.nanmax(hq), np.nanmax(hm), np.nanmax(hn))
    ymin = min(np.nanmin(hq), np.nanmin(hm), np.nanmin(hn))
    yr = ymax - ymin
    if yr <= 0:
        yr = ymax if ymax > 0 else 1.0
    ax.set_ylim(max(0.0, ymin - 0.08 * yr), ymax + 0.15 * yr)
    style_axes(ax)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.15)
    leg = ax.legend(loc="best", frameon=True, fancybox=False, framealpha=1.0, edgecolor="0.70")
    leg.get_frame().set_linewidth(1.0)
    plt.tight_layout()
    fig.savefig(filepath_prefix + "_highk_vorticity_ratio.png")
    fig.savefig(filepath_prefix + "_highk_vorticity_ratio.pdf")
    fig.savefig(filepath_prefix + "_highk_vorticity_ratio.svg")
    plt.close(fig)


def save_vorticity_error_history_plot(history: Dict[str, list], filepath_prefix: str):
    t = np.asarray(history["time"], dtype=float)
    e_q = np.asarray(history["err_w_qsrt_vs_ns"], dtype=float)
    e_m = np.asarray(history["err_w_qmrt_vs_ns"], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(t, e_q, color="#2f5c9f", linewidth=2.6, linestyle="-", label="QSRT")
    ax.plot(
        t, e_m,
        color="#c43c39",
        linewidth=2.4,
        linestyle="-",
        marker="o",
        markersize=5.8,
        markerfacecolor="#c43c39",
        markeredgecolor="black",
        markeredgewidth=0.8,
        markevery=max(1, len(t) // 12),
        label="QMRT",
    )
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$L_2$ error of vorticity")
    ax.set_xlim(np.min(t), np.max(t))
    ymax = max(np.nanmax(e_q), np.nanmax(e_m))
    ymin = min(np.nanmin(e_q), np.nanmin(e_m))
    yr = ymax - ymin
    if yr <= 0:
        yr = ymax if ymax > 0 else 1.0
    ax.set_ylim(max(0.0, ymin - 0.08 * yr), ymax + 0.12 * yr)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 3))
    ax.yaxis.set_major_formatter(formatter)
    style_axes(ax)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.15)
    leg = ax.legend(loc="best", frameon=True, fancybox=False, framealpha=1.0, edgecolor="0.70")
    leg.get_frame().set_linewidth(1.0)
    plt.tight_layout()
    fig.savefig(filepath_prefix + "_vorticity_error_history.png")
    fig.savefig(filepath_prefix + "_vorticity_error_history.pdf")
    fig.savefig(filepath_prefix + "_vorticity_error_history.svg")
    plt.close(fig)


# 6. Main NS comparison: QSRT/QMRT/NS + high-k diagnostics

def compare_kh_qsrt_qmrt_ns_highk(
    nx: int = 256,
    ny: int = 128,
    ns_nx: int = 512,
    ns_ny: int = 256,
    u0: float = 0.075,
    delta: float = 0.025,
    perturb: float = 0.20,
    tau: float = 0.512,
    mode2_amp: float = 0.45,
    high_mode_amp: float = 0.18,
    nsteps: int = 650,
    ns_dt: Optional[float] = 0.005,
    print_stride: int = 25,
    stabilize: bool = False,
    cutoff_ratio: float = 0.60,
    out_dir: str = "kh_qsrt_qmrt_ns_highk",
    tag: str = "KH_highk_MRT_adv",
):
    os.makedirs(out_dir, exist_ok=True)

    params = QLBMParams(nx=nx, ny=ny, xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0, tau=tau)
    solver = EffectiveQSRTQMRTD2Q9(params)

    xmin, xmax = solver.xmin, solver.xmax
    ymin, ymax = solver.ymin, solver.ymax
    x = np.linspace(xmin, xmax, nx, endpoint=False)
    y = np.linspace(ymin, ymax, ny, endpoint=False)

    rho0, u_init, v_init, phi0 = initialize_periodic_kh_double_shear(
        nx, ny, xmin, xmax, ymin, ymax,
        u0=u0, delta=delta, perturb=perturb,
        mode2_amp=mode2_amp, high_mode_amp=high_mode_amp,
    )
    f_qsrt = solver.initialize(rho0, u_init, v_init)
    f_qmrt = f_qsrt.copy()

    # NS reference on a refined grid, same physical viscosity.
    rho_ns, u_ns0, v_ns0, _ = initialize_periodic_kh_double_shear(
        ns_nx, ns_ny, xmin, xmax, ymin, ymax,
        u0=u0, delta=delta, perturb=perturb,
        mode2_amp=mode2_amp, high_mode_amp=high_mode_amp,
    )
    ns = SpectralNS2D(ns_nx, ns_ny, xmin, xmax, ymin, ymax, nu=solver.nu_phys)
    ns.initialize_from_velocity(u_ns0, v_ns0)

    if ns_dt is None:
        # Conservative automatic choice.
        dx_ns = (xmax - xmin) / ns_nx
        dy_ns = (ymax - ymin) / ns_ny
        dt_conv = 0.20 * min(dx_ns, dy_ns) / max(abs(u0), 1.0e-12)
        dt_diff = 0.20 * min(dx_ns * dx_ns, dy_ns * dy_ns) / max(solver.nu_phys, 1.0e-12)
        ns_dt = min(dt_conv, dt_diff, solver.dt_phys)

    history = {
        "iter": [], "time": [],
        "err_u_qsrt_vs_ns": [], "err_v_qsrt_vs_ns": [], "err_w_qsrt_vs_ns": [],
        "err_u_qmrt_vs_ns": [], "err_v_qmrt_vs_ns": [], "err_w_qmrt_vs_ns": [],
        "err_w_qmrt_vs_qsrt": [],
        "highk_qsrt": [], "highk_qmrt": [], "highk_ns": [],
        "fmin_qsrt": [], "fmin_qmrt": [], "fmax_qsrt": [], "fmax_qmrt": [],
        "umax_qsrt": [], "umax_qmrt": [], "umax_ns": [],
        "stable_qsrt": [], "stable_qmrt": [],
    }

    t_now = 0.0
    ns_done = 0

    print("====================================================")
    print("KH QSRT/QMRT/NS high-k stabilization test")
    print("====================================================")
    print(f"LBM grid     : {nx} x {ny}")
    print(f"NS grid      : {ns_nx} x {ns_ny}")
    print(f"tau          : {tau:.6f}")
    print(f"omega        : {solver.omega:.6f}")
    print(f"nu_lat       : {solver.nu_lat:.6e}")
    print(f"nu_phys      : {solver.nu_phys:.6e}")
    print(f"dt_lbm       : {solver.dt_phys:.6e}")
    print(f"ns_dt        : {ns_dt:.6e}")
    print(f"QMRT rates   : {solver.qmrt_rates}")
    print(f"stabilize    : {stabilize}")
    print("====================================================")

    final_pack = None

    for it in range(1, nsteps + 1):
        f_qsrt = solver.step_qsrt(f_qsrt, stabilize=stabilize)
        f_qmrt = solver.step_qmrt(f_qmrt, stabilize=stabilize)

        t_now += solver.dt_phys
        target_ns_steps = int(math.floor(t_now / ns_dt + 1.0e-12))
        while ns_done < target_ns_steps:
            ns.step_rk4(ns_dt)
            ns_done += 1

        if (it == 1) or (it % print_stride == 0) or (it == nsteps):
            rho_s, u_s, v_s = solver.macro(f_qsrt)
            rho_m, u_m, v_m = solver.macro(f_qmrt)

            w_s = compute_periodic_vorticity_fd(u_s, v_s, xmin, xmax, ymin, ymax)
            w_m = compute_periodic_vorticity_fd(u_m, v_m, xmin, xmax, ymin, ymax)

            u_ns_hr, v_ns_hr = ns.velocity_from_omega_hat()
            w_ns_hr = ns.vorticity()
            u_n = downsample_periodic_field_mean(u_ns_hr, nx, ny)
            v_n = downsample_periodic_field_mean(v_ns_hr, nx, ny)
            w_n = downsample_periodic_field_mean(w_ns_hr, nx, ny)

            err_u_s = compute_l2_error(u_s, u_n)
            err_v_s = compute_l2_error(v_s, v_n)
            err_w_s = compute_l2_error(w_s, w_n)
            err_u_m = compute_l2_error(u_m, u_n)
            err_v_m = compute_l2_error(v_m, v_n)
            err_w_m = compute_l2_error(w_m, w_n)
            err_w_ms = compute_l2_error(w_m, w_s)

            high_s = high_k_vorticity_ratio(w_s, cutoff_ratio=cutoff_ratio)
            high_m = high_k_vorticity_ratio(w_m, cutoff_ratio=cutoff_ratio)
            high_n = high_k_vorticity_ratio(w_n, cutoff_ratio=cutoff_ratio)

            stable_s, fmin_s, fmax_s, umax_s, reason_s = check_kh_stability("QSRT", f_qsrt, u_s, v_s, it, verbose=False)
            stable_m, fmin_m, fmax_m, umax_m, reason_m = check_kh_stability("QMRT", f_qmrt, u_m, v_m, it, verbose=False)
            umax_n = float(np.max(np.sqrt(u_n * u_n + v_n * v_n)))

            history["iter"].append(int(it))
            history["time"].append(float(t_now))
            history["err_u_qsrt_vs_ns"].append(float(err_u_s))
            history["err_v_qsrt_vs_ns"].append(float(err_v_s))
            history["err_w_qsrt_vs_ns"].append(float(err_w_s))
            history["err_u_qmrt_vs_ns"].append(float(err_u_m))
            history["err_v_qmrt_vs_ns"].append(float(err_v_m))
            history["err_w_qmrt_vs_ns"].append(float(err_w_m))
            history["err_w_qmrt_vs_qsrt"].append(float(err_w_ms))
            history["highk_qsrt"].append(float(high_s))
            history["highk_qmrt"].append(float(high_m))
            history["highk_ns"].append(float(high_n))
            history["fmin_qsrt"].append(float(fmin_s))
            history["fmin_qmrt"].append(float(fmin_m))
            history["fmax_qsrt"].append(float(fmax_s))
            history["fmax_qmrt"].append(float(fmax_m))
            history["umax_qsrt"].append(float(umax_s))
            history["umax_qmrt"].append(float(umax_m))
            history["umax_ns"].append(float(umax_n))
            history["stable_qsrt"].append(int(stable_s))
            history["stable_qmrt"].append(int(stable_m))

            print(
                f"[it={it:5d}, t={t_now:.4e}] "
                f"Err_w(QSRT/NS)={err_w_s:.4e}, Err_w(QMRT/NS)={err_w_m:.4e}, "
                f"HighK(QSRT/QMRT/NS)=({high_s:.4e}, {high_m:.4e}, {high_n:.4e}), "
                f"fmin(QSRT/QMRT)=({fmin_s:.3e}, {fmin_m:.3e}), "
                f"stable=({int(stable_s)}, {int(stable_m)})"
            )

            final_pack = (rho_s, u_s, v_s, w_s, rho_m, u_m, v_m, w_m, u_n, v_n, w_n)

    if final_pack is None:
        raise RuntimeError("No diagnostic frame was recorded.")

    rho_s, u_s, v_s, w_s, rho_m, u_m, v_m, w_m, u_n, v_n, w_n = final_pack

    prefix = os.path.join(out_dir, tag)
    save_vorticity_compare(x, y, w_s, w_m, w_n, prefix)
    save_error_advantage_plot(x, y, w_s, w_m, w_n, prefix)
    save_highk_history_plot(history, prefix)
    save_vorticity_error_history_plot(history, prefix)

    write_tecplot_dat(prefix + "_qsrt_final.dat", x, y, {"rho": rho_s, "u": u_s, "v": v_s, "vor": w_s}, "QSRT_final")
    write_tecplot_dat(prefix + "_qmrt_final.dat", x, y, {"rho": rho_m, "u": u_m, "v": v_m, "vor": w_m}, "QMRT_final")
    write_tecplot_dat(prefix + "_ns_downsampled_final.dat", x, y, {"rho": np.ones_like(u_n), "u": u_n, "v": v_n, "vor": w_n}, "NS_downsampled_final")

    history_path = prefix + "_history.csv"
    save_dict_of_lists_to_csv(history, history_path)

    final_qsrt = history["err_w_qsrt_vs_ns"][-1]
    final_qmrt = history["err_w_qmrt_vs_ns"][-1]
    mean_qsrt = float(np.mean(history["err_w_qsrt_vs_ns"]))
    mean_qmrt = float(np.mean(history["err_w_qmrt_vs_ns"]))
    mean_high_qsrt = float(np.mean(history["highk_qsrt"]))
    mean_high_qmrt = float(np.mean(history["highk_qmrt"]))

    summary = {
        "nx": nx,
        "ny": ny,
        "ns_nx": ns_nx,
        "ns_ny": ns_ny,
        "tau": tau,
        "omega": solver.omega,
        "nu_lat": solver.nu_lat,
        "nu_phys": solver.nu_phys,
        "u0": u0,
        "delta": delta,
        "perturb": perturb,
        "mode2_amp": mode2_amp,
        "high_mode_amp": high_mode_amp,
        "nsteps": nsteps,
        "ns_dt": ns_dt,
        "final_err_w_qsrt_vs_ns": final_qsrt,
        "final_err_w_qmrt_vs_ns": final_qmrt,
        "final_error_reduction_percent": (final_qsrt - final_qmrt) / (final_qsrt + 1.0e-30) * 100.0,
        "mean_err_w_qsrt_vs_ns": mean_qsrt,
        "mean_err_w_qmrt_vs_ns": mean_qmrt,
        "mean_error_reduction_percent": (mean_qsrt - mean_qmrt) / (mean_qsrt + 1.0e-30) * 100.0,
        "mean_highk_qsrt": mean_high_qsrt,
        "mean_highk_qmrt": mean_high_qmrt,
        "mean_highk_reduction_percent": (mean_high_qsrt - mean_high_qmrt) / (mean_high_qsrt + 1.0e-30) * 100.0,
    }
    summary_path = prefix + "_summary.csv"
    save_one_row_dict_to_csv(summary, summary_path)

    print("====================================================")
    print("Summary")
    print("====================================================")
    print(f"Final vorticity error: QSRT={final_qsrt:.6e}, QMRT={final_qmrt:.6e}, reduction={summary['final_error_reduction_percent']:.2f}%")
    print(f"Mean  vorticity error: QSRT={mean_qsrt:.6e}, QMRT={mean_qmrt:.6e}, reduction={summary['mean_error_reduction_percent']:.2f}%")
    print(f"Mean high-k ratio    : QSRT={mean_high_qsrt:.6e}, QMRT={mean_high_qmrt:.6e}, reduction={summary['mean_highk_reduction_percent']:.2f}%")
    print(f"Output directory     : {out_dir}")
    print("====================================================")

    return {
        "solver": solver,
        "ns": ns,
        "history": history,
        "summary": summary,
        "out_dir": out_dir,
        "history_path": history_path,
        "summary_path": summary_path,
    }


# 7. Tau stability sweep: stable range + high-k at low tau

def run_kh_tau_stability_sweep(
    tau_list: Tuple[float, ...] = (0.520, 0.516, 0.512, 0.510, 0.508, 0.506, 0.504, 0.502),
    nx: int = 256,
    ny: int = 128,
    u0: float = 0.075,
    delta: float = 0.025,
    perturb: float = 0.20,
    mode2_amp: float = 0.45,
    high_mode_amp: float = 0.18,
    nsteps: int = 650,
    record_stride: int = 25,
    stabilize: bool = False,
    cutoff_ratio: float = 0.60,
    out_dir: str = "kh_tau_stability_sweep",
    tag: str = "KH_tau_sweep",
):
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    for tau in tau_list:
        params = QLBMParams(nx=nx, ny=ny, xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0, tau=float(tau))
        solver = EffectiveQSRTQMRTD2Q9(params)
        xmin, xmax = solver.xmin, solver.xmax
        ymin, ymax = solver.ymin, solver.ymax

        rho0, u_init, v_init, _ = initialize_periodic_kh_double_shear(
            nx, ny, xmin, xmax, ymin, ymax,
            u0=u0, delta=delta, perturb=perturb,
            mode2_amp=mode2_amp, high_mode_amp=high_mode_amp,
        )
        f_qsrt = solver.initialize(rho0, u_init, v_init)
        f_qmrt = f_qsrt.copy()

        qsrt_fail_iter = None
        qmrt_fail_iter = None
        qsrt_last_highk = np.nan
        qmrt_last_highk = np.nan
        qsrt_last_umax = np.nan
        qmrt_last_umax = np.nan
        qsrt_last_fmin = np.nan
        qmrt_last_fmin = np.nan

        print("\n====================================================")
        print(f"Tau sweep: tau={tau:.6f}, omega={solver.omega:.6f}, nu_lat={solver.nu_lat:.6e}")
        print("====================================================")

        for it in range(1, nsteps + 1):
            if qsrt_fail_iter is None:
                try:
                    f_qsrt = solver.step_qsrt(f_qsrt, stabilize=stabilize)
                    _, u_s, v_s = solver.macro(f_qsrt)
                    w_s = compute_periodic_vorticity_fd(u_s, v_s, xmin, xmax, ymin, ymax)
                    stable_s, fmin_s, _, umax_s, _ = check_kh_stability("QSRT", f_qsrt, u_s, v_s, it, verbose=False)
                    qsrt_last_highk = high_k_vorticity_ratio(w_s, cutoff_ratio=cutoff_ratio)
                    qsrt_last_umax = umax_s
                    qsrt_last_fmin = fmin_s
                    if not stable_s:
                        qsrt_fail_iter = it
                except Exception as e:
                    print(f"[QSRT failed] tau={tau:.6f}, it={it}, err={e}")
                    qsrt_fail_iter = it

            if qmrt_fail_iter is None:
                try:
                    f_qmrt = solver.step_qmrt(f_qmrt, stabilize=stabilize)
                    _, u_m, v_m = solver.macro(f_qmrt)
                    w_m = compute_periodic_vorticity_fd(u_m, v_m, xmin, xmax, ymin, ymax)
                    stable_m, fmin_m, _, umax_m, _ = check_kh_stability("QMRT", f_qmrt, u_m, v_m, it, verbose=False)
                    qmrt_last_highk = high_k_vorticity_ratio(w_m, cutoff_ratio=cutoff_ratio)
                    qmrt_last_umax = umax_m
                    qmrt_last_fmin = fmin_m
                    if not stable_m:
                        qmrt_fail_iter = it
                except Exception as e:
                    print(f"[QMRT failed] tau={tau:.6f}, it={it}, err={e}")
                    qmrt_fail_iter = it

            if (it == 1) or (it % record_stride == 0) or (it == nsteps):
                print(
                    f"it={it:5d}, "
                    f"QSRT_fail={qsrt_fail_iter}, QMRT_fail={qmrt_fail_iter}, "
                    f"HighK(QSRT/QMRT)=({qsrt_last_highk:.4e}, {qmrt_last_highk:.4e}), "
                    f"fmin(QSRT/QMRT)=({qsrt_last_fmin:.3e}, {qmrt_last_fmin:.3e})"
                )

            if qsrt_fail_iter is not None and qmrt_fail_iter is not None:
                break

        qsrt_stable_steps = nsteps if qsrt_fail_iter is None else qsrt_fail_iter - 1
        qmrt_stable_steps = nsteps if qmrt_fail_iter is None else qmrt_fail_iter - 1

        rows.append(
            {
                "tau": float(tau),
                "omega": float(1.0 / tau),
                "nu_lattice": float(CS2 * (tau - 0.5)),
                "qsrt_fail_iter": -1 if qsrt_fail_iter is None else int(qsrt_fail_iter),
                "qmrt_fail_iter": -1 if qmrt_fail_iter is None else int(qmrt_fail_iter),
                "qsrt_stable_steps": int(qsrt_stable_steps),
                "qmrt_stable_steps": int(qmrt_stable_steps),
                "qsrt_final_highk": float(qsrt_last_highk),
                "qmrt_final_highk": float(qmrt_last_highk),
                "qsrt_final_umax": float(qsrt_last_umax),
                "qmrt_final_umax": float(qmrt_last_umax),
                "qsrt_final_fmin": float(qsrt_last_fmin),
                "qmrt_final_fmin": float(qmrt_last_fmin),
            }
        )

    csv_path = os.path.join(out_dir, f"{tag}_tau_stability_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_tau_stability_sweep(rows, out_dir=out_dir, tag=tag)
    print(f"[Tau sweep saved] {csv_path}")
    return rows


def plot_tau_stability_sweep(rows: List[Dict[str, float]], out_dir: str = "kh_tau_stability_sweep", tag: str = "KH_tau_sweep"):
    os.makedirs(out_dir, exist_ok=True)
    tau = np.array([r["tau"] for r in rows], dtype=float)
    qsrt_steps = np.array([r["qsrt_stable_steps"] for r in rows], dtype=float)
    qmrt_steps = np.array([r["qmrt_stable_steps"] for r in rows], dtype=float)
    qsrt_highk = np.array([r["qsrt_final_highk"] for r in rows], dtype=float)
    qmrt_highk = np.array([r["qmrt_final_highk"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(tau, qsrt_steps, color="#2f5c9f", linewidth=2.4, marker="s", markersize=6.0,
            markerfacecolor="#2f5c9f", markeredgecolor="black", label="QSRT")
    ax.plot(tau, qmrt_steps, color="#c43c39", linewidth=2.4, marker="o", markersize=6.0,
            markerfacecolor="#c43c39", markeredgecolor="black", label="QMRT")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Stable iteration count")
    ax.invert_xaxis()
    style_axes(ax)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.15)
    leg = ax.legend(frameon=True, fancybox=False, framealpha=1.0, edgecolor="0.70")
    leg.get_frame().set_linewidth(1.0)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{tag}_stable_steps_vs_tau.pdf"))
    fig.savefig(os.path.join(out_dir, f"{tag}_stable_steps_vs_tau.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(tau, qsrt_highk, color="#2f5c9f", linewidth=2.4, marker="s", markersize=6.0,
            markerfacecolor="#2f5c9f", markeredgecolor="black", label="QSRT")
    ax.plot(tau, qmrt_highk, color="#c43c39", linewidth=2.4, marker="o", markersize=6.0,
            markerfacecolor="#c43c39", markeredgecolor="black", label="QMRT")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Final high-wavenumber vorticity ratio")
    ax.invert_xaxis()
    style_axes(ax)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.15)
    leg = ax.legend(frameon=True, fancybox=False, framealpha=1.0, edgecolor="0.70")
    leg.get_frame().set_linewidth(1.0)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{tag}_highk_vs_tau.pdf"))
    fig.savefig(os.path.join(out_dir, f"{tag}_highk_vs_tau.png"))
    plt.close(fig)


# 8. Tau sweep with field output for every tau

def tau_to_str(tau: float) -> str:
    """Convert tau=0.512 into a file-system-friendly string '0p5120'."""
    return f"{float(tau):.4f}".replace(".", "p")


def save_qsrt_qmrt_vorticity_compare_for_tau(
    x: np.ndarray,
    y: np.ndarray,
    w_qsrt: np.ndarray,
    w_qmrt: np.ndarray,
    tau: float,
    filepath_prefix: str,
):
    """Save QSRT/QMRT vorticity fields for a single tau using a shared color scale."""
    X, Y = np.meshgrid(x, y)
    vmax = max(float(np.nanmax(np.abs(w_qsrt))), float(np.nanmax(np.abs(w_qmrt))), 1.0e-12)
    levels = np.linspace(-vmax, vmax, 61)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, field, title in zip(axes, [w_qsrt, w_qmrt], ["QSRT", "QMRT"]):
        cf = ax.contourf(X, Y, field, levels=levels, cmap="RdBu_r", extend="both")
        ax.set_title(rf"{title}, $\tau={tau:.4f}$")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")
        style_axes(ax)
    cbar = fig.colorbar(cf, ax=axes, shrink=0.88)
    cbar.set_label(r"$\omega$")
    fig.savefig(filepath_prefix + ".png")
    fig.savefig(filepath_prefix + ".pdf")
    fig.savefig(filepath_prefix + ".svg")
    plt.close(fig)


def save_qsrt_qmrt_highk_bar_for_tau(
    highk_qsrt: float,
    highk_qmrt: float,
    tau: float,
    filepath_prefix: str,
):
    """Save a small bar chart of high-k vorticity ratio for a single tau."""
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    labels = ["QSRT", "QMRT"]
    vals = [float(highk_qsrt), float(highk_qmrt)]
    ax.bar(labels, vals, edgecolor="black", linewidth=1.0)
    ax.set_ylabel("High-wavenumber vorticity ratio")
    ax.set_title(rf"$\tau={tau:.4f}$")
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.tick_params(which="major", direction="in", length=6, width=1.2, top=True, right=True)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    plt.tight_layout()
    fig.savefig(filepath_prefix + ".png")
    fig.savefig(filepath_prefix + ".pdf")
    fig.savefig(filepath_prefix + ".svg")
    plt.close(fig)


def run_kh_tau_sweep_with_field_output(
    tau_list=(0.520, 0.516, 0.512, 0.510, 0.508, 0.506, 0.504, 0.502),
    nx: int = 256,
    ny: int = 128,
    u0: float = 0.075,
    delta: float = 0.025,
    perturb: float = 0.20,
    mode2_amp: float = 0.45,
    high_mode_amp: float = 0.18,
    nsteps: int = 650,
    record_stride: int = 25,
    stabilize: bool = False,
    cutoff_ratio: float = 0.60,
    out_dir: str = "kh_tau_field_outputs",
    tag: str = "KH_tau_field",
):
    """
    Run QSRT/QMRT for every tau and output a field group for each tau.

    Outputs for each tau:
        tau_0p5120/<tag>_tau_0p5120_qsrt.dat
        tau_0p5120/<tag>_tau_0p5120_qmrt.dat
        tau_0p5120/<tag>_tau_0p5120_qsrt_qmrt_vorticity.pdf/png/svg
        tau_0p5120/<tag>_tau_0p5120_highk_bar.pdf/png/svg
        tau_0p5120/<tag>_tau_0p5120_summary.csv

    The saved field corresponds to the final step if stable, or to the last available
    field before the method is flagged as unstable.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    for tau in tau_list:
        tau = float(tau)
        tau_name = tau_to_str(tau)
        tau_dir = os.path.join(out_dir, f"tau_{tau_name}")
        os.makedirs(tau_dir, exist_ok=True)

        print("\n====================================================")
        print(f"[Tau field output] tau = {tau:.6f}")
        print("====================================================")

        params = QLBMParams(nx=nx, ny=ny, xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0, tau=tau)
        solver = EffectiveQSRTQMRTD2Q9(params)

        x = np.linspace(solver.xmin, solver.xmax, nx, endpoint=False)
        y = np.linspace(solver.ymin, solver.ymax, ny, endpoint=False)

        rho0, u_init, v_init, phi0 = initialize_periodic_kh_double_shear(
            nx=nx,
            ny=ny,
            xmin=solver.xmin,
            xmax=solver.xmax,
            ymin=solver.ymin,
            ymax=solver.ymax,
            u0=u0,
            delta=delta,
            perturb=perturb,
            mode2_amp=mode2_amp,
            high_mode_amp=high_mode_amp,
        )

        f_qsrt = solver.initialize(rho0, u_init, v_init)
        f_qmrt = f_qsrt.copy()

        qsrt_fail_iter = None
        qmrt_fail_iter = None

        last_qsrt = None
        last_qmrt = None

        last_highk_qsrt = np.nan
        last_highk_qmrt = np.nan

        last_fmin_qsrt = np.nan
        last_fmin_qmrt = np.nan
        last_fmax_qsrt = np.nan
        last_fmax_qmrt = np.nan
        last_umax_qsrt = np.nan
        last_umax_qmrt = np.nan
        last_reason_qsrt = "not started"
        last_reason_qmrt = "not started"

        for it in range(1, nsteps + 1):
            if qsrt_fail_iter is None:
                try:
                    f_qsrt = solver.step_qsrt(f_qsrt, stabilize=stabilize)
                    rho_s, u_s, v_s = solver.macro(f_qsrt)
                    w_s = compute_periodic_vorticity_fd(u_s, v_s, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
                    stable_s, fmin_s, fmax_s, umax_s, reason_s = check_kh_stability(
                        "QSRT", f_qsrt, u_s, v_s, it, verbose=False
                    )
                    last_qsrt = {
                        "iter": int(it),
                        "rho": rho_s.copy(),
                        "u": u_s.copy(),
                        "v": v_s.copy(),
                        "vor": w_s.copy(),
                    }
                    last_highk_qsrt = high_k_vorticity_ratio(w_s, cutoff_ratio=cutoff_ratio)
                    last_fmin_qsrt = float(fmin_s)
                    last_fmax_qsrt = float(fmax_s)
                    last_umax_qsrt = float(umax_s)
                    last_reason_qsrt = reason_s
                    if not stable_s:
                        qsrt_fail_iter = it
                        print(f"[QSRT flagged unstable] tau={tau:.6f}, it={it}, reason={reason_s}")
                except Exception as e:
                    qsrt_fail_iter = it
                    last_reason_qsrt = str(e)
                    print(f"[QSRT failed] tau={tau:.6f}, it={it}, err={e}")

            if qmrt_fail_iter is None:
                try:
                    f_qmrt = solver.step_qmrt(f_qmrt, stabilize=stabilize)
                    rho_m, u_m, v_m = solver.macro(f_qmrt)
                    w_m = compute_periodic_vorticity_fd(u_m, v_m, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
                    stable_m, fmin_m, fmax_m, umax_m, reason_m = check_kh_stability(
                        "QMRT", f_qmrt, u_m, v_m, it, verbose=False
                    )
                    last_qmrt = {
                        "iter": int(it),
                        "rho": rho_m.copy(),
                        "u": u_m.copy(),
                        "v": v_m.copy(),
                        "vor": w_m.copy(),
                    }
                    last_highk_qmrt = high_k_vorticity_ratio(w_m, cutoff_ratio=cutoff_ratio)
                    last_fmin_qmrt = float(fmin_m)
                    last_fmax_qmrt = float(fmax_m)
                    last_umax_qmrt = float(umax_m)
                    last_reason_qmrt = reason_m
                    if not stable_m:
                        qmrt_fail_iter = it
                        print(f"[QMRT flagged unstable] tau={tau:.6f}, it={it}, reason={reason_m}")
                except Exception as e:
                    qmrt_fail_iter = it
                    last_reason_qmrt = str(e)
                    print(f"[QMRT failed] tau={tau:.6f}, it={it}, err={e}")

            if (it % record_stride == 0) or (it == 1) or (it == nsteps):
                print(
                    f"it={it:5d}, "
                    f"QSRT_fail={qsrt_fail_iter}, QMRT_fail={qmrt_fail_iter}, "
                    f"HighK(QSRT/QMRT)=({last_highk_qsrt:.3e}, {last_highk_qmrt:.3e}), "
                    f"fmin(QSRT/QMRT)=({last_fmin_qsrt:.3e}, {last_fmin_qmrt:.3e})"
                )

            if qsrt_fail_iter is not None and qmrt_fail_iter is not None:
                break


        # Save fields for this tau

        if last_qsrt is not None:
            write_tecplot_dat(
                os.path.join(tau_dir, f"{tag}_tau_{tau_name}_qsrt.dat"),
                x,
                y,
                {
                    "rho": last_qsrt["rho"],
                    "u": last_qsrt["u"],
                    "v": last_qsrt["v"],
                    "vor": last_qsrt["vor"],
                },
                zone_title=f"QSRT_tau_{tau_name}_it{last_qsrt['iter']:06d}",
            )

        if last_qmrt is not None:
            write_tecplot_dat(
                os.path.join(tau_dir, f"{tag}_tau_{tau_name}_qmrt.dat"),
                x,
                y,
                {
                    "rho": last_qmrt["rho"],
                    "u": last_qmrt["u"],
                    "v": last_qmrt["v"],
                    "vor": last_qmrt["vor"],
                },
                zone_title=f"QMRT_tau_{tau_name}_it{last_qmrt['iter']:06d}",
            )

        if (last_qsrt is not None) and (last_qmrt is not None):
            save_qsrt_qmrt_vorticity_compare_for_tau(
                x,
                y,
                last_qsrt["vor"],
                last_qmrt["vor"],
                tau,
                os.path.join(tau_dir, f"{tag}_tau_{tau_name}_qsrt_qmrt_vorticity"),
            )
            save_qsrt_qmrt_highk_bar_for_tau(
                last_highk_qsrt,
                last_highk_qmrt,
                tau,
                os.path.join(tau_dir, f"{tag}_tau_{tau_name}_highk_bar"),
            )

        qsrt_stable_steps = nsteps if qsrt_fail_iter is None else qsrt_fail_iter - 1
        qmrt_stable_steps = nsteps if qmrt_fail_iter is None else qmrt_fail_iter - 1

        row = {
            "tau": tau,
            "omega": float(1.0 / tau),
            "nu_lattice": float(CS2 * (tau - 0.5)),
            "nsteps": int(nsteps),
            "qsrt_fail_iter": -1 if qsrt_fail_iter is None else int(qsrt_fail_iter),
            "qmrt_fail_iter": -1 if qmrt_fail_iter is None else int(qmrt_fail_iter),
            "qsrt_saved_iter": -1 if last_qsrt is None else int(last_qsrt["iter"]),
            "qmrt_saved_iter": -1 if last_qmrt is None else int(last_qmrt["iter"]),
            "qsrt_stable_steps": int(qsrt_stable_steps),
            "qmrt_stable_steps": int(qmrt_stable_steps),
            "qsrt_final_highk": float(last_highk_qsrt),
            "qmrt_final_highk": float(last_highk_qmrt),
            "qsrt_final_fmin": float(last_fmin_qsrt),
            "qmrt_final_fmin": float(last_fmin_qmrt),
            "qsrt_final_fmax": float(last_fmax_qsrt),
            "qmrt_final_fmax": float(last_fmax_qmrt),
            "qsrt_final_umax": float(last_umax_qsrt),
            "qmrt_final_umax": float(last_umax_qmrt),
            "qsrt_reason": last_reason_qsrt,
            "qmrt_reason": last_reason_qmrt,
        }
        rows.append(row)

        save_one_row_dict_to_csv(row, os.path.join(tau_dir, f"{tag}_tau_{tau_name}_summary.csv"))

    summary_path = os.path.join(out_dir, f"{tag}_tau_field_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n[Tau field output finished]")
    print(f"Summary saved to: {summary_path}")
    return rows


# 8. Tau sweep with QSRT/QMRT/NS field output for every tau

def save_qsrt_qmrt_ns_vorticity_compare_for_tau(x, y, w_qsrt, w_qmrt, w_ns, tau, saved_iter, filepath_prefix):
    """Save QSRT/QMRT/NS vorticity fields for one tau using a shared color scale."""
    X, Y = np.meshgrid(x, y)
    vmax = max(float(np.nanmax(np.abs(w_qsrt))), float(np.nanmax(np.abs(w_qmrt))), float(np.nanmax(np.abs(w_ns))), 1.0e-12)
    levels = np.linspace(-vmax, vmax, 61)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True)
    for ax, field, title in zip(axes, [w_qsrt, w_qmrt, w_ns], ["QSRT", "QMRT", "NS reference"]):
        cf = ax.contourf(X, Y, field, levels=levels, cmap="RdBu_r", extend="both")
        ax.set_title(rf"{title}, $\tau={tau:.4f}$")
        ax.set_xlabel(r"$X/m$")
        ax.set_ylabel(r"$Y/m$")
        ax.set_aspect("equal")
        style_axes(ax)
    cbar = fig.colorbar(cf, ax=axes, shrink=0.88)
    cbar.set_label(r"$\omega$")
    fig.suptitle(rf"$\tau={tau:.4f}$, saved iteration = {saved_iter}", y=1.04)
    fig.savefig(filepath_prefix + ".png")
    fig.savefig(filepath_prefix + ".pdf")
    fig.savefig(filepath_prefix + ".svg")
    plt.close(fig)


def save_qsrt_qmrt_ns_hvr_bar_for_tau(hvr_qsrt, hvr_qmrt, hvr_ns, tau, filepath_prefix):
    """Save one-tau logarithmic HVR bar chart for QSRT/QMRT/NS."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    labels = ["QSRT", "QMRT", "NS"]
    vals = [max(float(hvr_qsrt), 1.0e-18), max(float(hvr_qmrt), 1.0e-18), max(float(hvr_ns), 1.0e-18)]
    colors = ["#2f5c9f", "#c43c39", "#2c6b3f"]
    ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=1.0, zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("Final HVR")
    ax.set_title(rf"$\tau={tau:.4f}$")
    ax.tick_params(which="major", direction="in", length=6, width=1.2, top=True, right=True)
    ax.tick_params(which="minor", direction="in", length=3, width=1.0, top=True, right=True)
    ax.grid(True, axis="y", which="major", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(True, axis="y", which="minor", linestyle=":", linewidth=0.4, alpha=0.15)
    plt.tight_layout()
    fig.savefig(filepath_prefix + ".png")
    fig.savefig(filepath_prefix + ".pdf")
    fig.savefig(filepath_prefix + ".svg")
    plt.close(fig)


def plot_tau_hvr_bar_with_ns(rows, out_dir="kh_tau_field_outputs_with_ns", tag="KH_tau_field_NS", log_scale=True):
    """Plot grouped HVR bars for all tau values, including QSRT, QMRT and NS."""
    os.makedirs(out_dir, exist_ok=True)
    tau = np.array([float(r["tau"]) for r in rows], dtype=float)
    hq = np.array([float(r["qsrt_hvr"]) for r in rows], dtype=float)
    hm = np.array([float(r["qmrt_hvr"]) for r in rows], dtype=float)
    hn = np.array([float(r["ns_hvr"]) for r in rows], dtype=float)
    idx = np.argsort(tau)[::-1]
    tau, hq, hm, hn = tau[idx], hq[idx], hm[idx], hn[idx]
    eps = 1.0e-18
    hq, hm, hn = np.maximum(hq, eps), np.maximum(hm, eps), np.maximum(hn, eps)
    x = np.arange(len(tau))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.bar(x - width, hq, width=width, color="#2f5c9f", edgecolor="black", linewidth=0.8, label="QSRT", zorder=3)
    ax.bar(x,         hm, width=width, color="#c43c39", edgecolor="black", linewidth=0.8, label="QMRT", zorder=3)
    ax.bar(x + width, hn, width=width, color="#2c6b3f", edgecolor="black", linewidth=0.8, label="NS", zorder=3)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Final HVR")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.4f}" for v in tau])
    if log_scale:
        ax.set_yscale("log")
        all_vals = np.concatenate([hq, hm, hn])
        ax.set_ylim(np.min(all_vals) * 0.5, np.max(all_vals) * 3.0)
    else:
        ymax = max(float(np.max(hq)), float(np.max(hm)), float(np.max(hn)), 1.0e-18)
        ax.set_ylim(0.0, ymax * 1.18)
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which="major", direction="in", length=6, width=1.2, top=True, right=True)
    ax.tick_params(which="minor", direction="in", length=3, width=1.0, top=True, right=True)
    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.6, alpha=0.30)
    ax.grid(True, which="minor", axis="y", linestyle=":", linewidth=0.4, alpha=0.18)
    leg = ax.legend(loc="best", frameon=True, fancybox=False, framealpha=1.0, edgecolor="0.70")
    leg.get_frame().set_linewidth(1.0)
    plt.tight_layout()
    suffix = "log" if log_scale else "linear"
    fig.savefig(os.path.join(out_dir, f"{tag}_grouped_final_hvr_{suffix}.pdf"))
    fig.savefig(os.path.join(out_dir, f"{tag}_grouped_final_hvr_{suffix}.png"))
    fig.savefig(os.path.join(out_dir, f"{tag}_grouped_final_hvr_{suffix}.svg"))
    plt.close(fig)


def run_kh_tau_sweep_with_ns_field_output(
    tau_list=(0.520, 0.516, 0.512, 0.510, 0.508, 0.506, 0.504, 0.502),
    nx=256,
    ny=128,
    ns_nx=512,
    ns_ny=256,
    u0=0.075,
    delta=0.025,
    perturb=0.20,
    mode2_amp=0.45,
    high_mode_amp=0.18,
    nsteps=650,
    ns_dt=0.005,
    record_stride=25,
    stabilize=False,
    cutoff_ratio=0.60,
    out_dir="kh_tau_field_outputs_with_ns",
    tag="KH_tau_field_NS",
):
    """
    For each tau, run QSRT/QMRT and the spectral NS reference, then output one
    QSRT/QMRT/NS comparison group. If QSRT or QMRT becomes unstable, the saved
    field is the last common stable time.
    """
    os.makedirs(out_dir, exist_ok=True)
    if ns_nx % nx != 0 or ns_ny % ny != 0:
        raise ValueError("Require ns_nx % nx == 0 and ns_ny % ny == 0 for block averaging.")
    rows = []
    for tau in tau_list:
        tau = float(tau)
        tau_name = tau_to_str(tau)
        tau_dir = os.path.join(out_dir, f"tau_{tau_name}")
        os.makedirs(tau_dir, exist_ok=True)
        print("\n====================================================")
        print(f"[Tau QSRT/QMRT/NS field output] tau = {tau:.6f}")
        print("====================================================")
        params = QLBMParams(nx=nx, ny=ny, xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0, tau=tau)
        solver = EffectiveQSRTQMRTD2Q9(params)
        x = np.linspace(solver.xmin, solver.xmax, nx, endpoint=False)
        y = np.linspace(solver.ymin, solver.ymax, ny, endpoint=False)
        rho0, u_init, v_init, _ = initialize_periodic_kh_double_shear(
            nx=nx, ny=ny, xmin=solver.xmin, xmax=solver.xmax, ymin=solver.ymin, ymax=solver.ymax,
            u0=u0, delta=delta, perturb=perturb, mode2_amp=mode2_amp, high_mode_amp=high_mode_amp,
        )
        f_qsrt = solver.initialize(rho0, u_init, v_init)
        f_qmrt = f_qsrt.copy()
        _, u_ns0, v_ns0, _ = initialize_periodic_kh_double_shear(
            nx=ns_nx, ny=ns_ny, xmin=solver.xmin, xmax=solver.xmax, ymin=solver.ymin, ymax=solver.ymax,
            u0=u0, delta=delta, perturb=perturb, mode2_amp=mode2_amp, high_mode_amp=high_mode_amp,
        )
        ns = SpectralNS2D(ns_nx, ns_ny, solver.xmin, solver.xmax, solver.ymin, solver.ymax, nu=solver.nu_phys)
        ns.initialize_from_velocity(u_ns0, v_ns0)
        if ns_dt is None:
            dx_ns = (solver.xmax - solver.xmin) / ns_nx
            dy_ns = (solver.ymax - solver.ymin) / ns_ny
            dt_conv = 0.20 * min(dx_ns, dy_ns) / max(abs(u0), 1.0e-12)
            dt_diff = 0.20 * min(dx_ns * dx_ns, dy_ns * dy_ns) / max(solver.nu_phys, 1.0e-12)
            ns_dt_used = min(dt_conv, dt_diff, solver.dt_phys)
        else:
            ns_dt_used = float(ns_dt)
        print(f"omega      = {solver.omega:.6f}")
        print(f"nu_lattice = {solver.nu_lat:.6e}")
        print(f"nu_phys    = {solver.nu_phys:.6e}")
        print(f"dt_lbm     = {solver.dt_phys:.6e}")
        print(f"ns_dt      = {ns_dt_used:.6e}")
        print(f"QMRT rates = {solver.qmrt_rates}")
        qsrt_fail_iter = None
        qmrt_fail_iter = None
        last_common = None
        t_now = 0.0
        ns_done = 0
        last_highk_qsrt = np.nan
        last_highk_qmrt = np.nan
        last_highk_ns = np.nan
        last_fmin_qsrt = np.nan
        last_fmin_qmrt = np.nan
        last_reason_qsrt = "stable"
        last_reason_qmrt = "stable"
        for it in range(1, nsteps + 1):
            qsrt_pack = None
            if qsrt_fail_iter is None:
                try:
                    f_try = solver.step_qsrt(f_qsrt, stabilize=stabilize)
                    rho_s, u_s, v_s = solver.macro(f_try)
                    w_s = compute_periodic_vorticity_fd(u_s, v_s, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
                    stable_s, fmin_s, fmax_s, umax_s, reason_s = check_kh_stability("QSRT", f_try, u_s, v_s, it, verbose=False)
                    if stable_s:
                        f_qsrt = f_try
                        qsrt_pack = {"rho": rho_s.copy(), "u": u_s.copy(), "v": v_s.copy(), "vor": w_s.copy(),
                                     "fmin": float(fmin_s), "fmax": float(fmax_s), "umax": float(umax_s),
                                     "hvr": high_k_vorticity_ratio(w_s, cutoff_ratio=cutoff_ratio)}
                        last_highk_qsrt = float(qsrt_pack["hvr"])
                        last_fmin_qsrt = float(fmin_s)
                    else:
                        qsrt_fail_iter = it
                        last_reason_qsrt = reason_s
                        print(f"[QSRT flagged unstable] tau={tau:.6f}, it={it}, reason={reason_s}")
                except Exception as e:
                    qsrt_fail_iter = it
                    last_reason_qsrt = str(e)
                    print(f"[QSRT failed] tau={tau:.6f}, it={it}, err={e}")
            qmrt_pack = None
            if qmrt_fail_iter is None:
                try:
                    f_try = solver.step_qmrt(f_qmrt, stabilize=stabilize)
                    rho_m, u_m, v_m = solver.macro(f_try)
                    w_m = compute_periodic_vorticity_fd(u_m, v_m, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
                    stable_m, fmin_m, fmax_m, umax_m, reason_m = check_kh_stability("QMRT", f_try, u_m, v_m, it, verbose=False)
                    if stable_m:
                        f_qmrt = f_try
                        qmrt_pack = {"rho": rho_m.copy(), "u": u_m.copy(), "v": v_m.copy(), "vor": w_m.copy(),
                                     "fmin": float(fmin_m), "fmax": float(fmax_m), "umax": float(umax_m),
                                     "hvr": high_k_vorticity_ratio(w_m, cutoff_ratio=cutoff_ratio)}
                        last_highk_qmrt = float(qmrt_pack["hvr"])
                        last_fmin_qmrt = float(fmin_m)
                    else:
                        qmrt_fail_iter = it
                        last_reason_qmrt = reason_m
                        print(f"[QMRT flagged unstable] tau={tau:.6f}, it={it}, reason={reason_m}")
                except Exception as e:
                    qmrt_fail_iter = it
                    last_reason_qmrt = str(e)
                    print(f"[QMRT failed] tau={tau:.6f}, it={it}, err={e}")
            t_now += solver.dt_phys
            target_ns_steps = int(math.floor(t_now / ns_dt_used + 1.0e-12))
            while ns_done < target_ns_steps:
                ns.step_rk4(ns_dt_used)
                ns_done += 1
            u_ns_hr, v_ns_hr = ns.velocity_from_omega_hat()
            w_ns_hr = ns.vorticity()
            u_ns = downsample_periodic_field_mean(u_ns_hr, nx, ny)
            v_ns = downsample_periodic_field_mean(v_ns_hr, nx, ny)
            w_ns = downsample_periodic_field_mean(w_ns_hr, nx, ny)
            ns_pack = {"rho": np.ones_like(u_ns), "u": u_ns.copy(), "v": v_ns.copy(), "vor": w_ns.copy(),
                       "umax": float(np.max(np.sqrt(u_ns * u_ns + v_ns * v_ns))),
                       "hvr": high_k_vorticity_ratio(w_ns, cutoff_ratio=cutoff_ratio)}
            last_highk_ns = float(ns_pack["hvr"])
            if (qsrt_fail_iter is None) and (qmrt_fail_iter is None) and (qsrt_pack is not None) and (qmrt_pack is not None):
                last_common = {"iter": int(it), "time": float(t_now), "qsrt": qsrt_pack, "qmrt": qmrt_pack, "ns": ns_pack}
            if (it % record_stride == 0) or (it == 1) or (it == nsteps):
                print(f"it={it:5d}, QSRT_fail={qsrt_fail_iter}, QMRT_fail={qmrt_fail_iter}, "
                      f"HVR(QSRT/QMRT/NS)=({last_highk_qsrt:.3e}, {last_highk_qmrt:.3e}, {last_highk_ns:.3e}), "
                      f"fmin(QSRT/QMRT)=({last_fmin_qsrt:.3e}, {last_fmin_qmrt:.3e})")
            if qsrt_fail_iter is not None and qmrt_fail_iter is not None:
                break
        if last_common is None:
            print(f"[Warning] No common stable field was saved for tau={tau:.6f}. Skip export.")
            continue
        saved_iter = int(last_common["iter"])
        saved_time = float(last_common["time"])
        qsrt = last_common["qsrt"]
        qmrt = last_common["qmrt"]
        ns_pack = last_common["ns"]
        write_tecplot_dat(os.path.join(tau_dir, f"{tag}_tau_{tau_name}_qsrt.dat"), x, y,
                          {"rho": qsrt["rho"], "u": qsrt["u"], "v": qsrt["v"], "vor": qsrt["vor"]},
                          zone_title=f"QSRT_tau_{tau_name}_it{saved_iter:06d}")
        write_tecplot_dat(os.path.join(tau_dir, f"{tag}_tau_{tau_name}_qmrt.dat"), x, y,
                          {"rho": qmrt["rho"], "u": qmrt["u"], "v": qmrt["v"], "vor": qmrt["vor"]},
                          zone_title=f"QMRT_tau_{tau_name}_it{saved_iter:06d}")
        write_tecplot_dat(os.path.join(tau_dir, f"{tag}_tau_{tau_name}_ns_downsampled.dat"), x, y,
                          {"rho": ns_pack["rho"], "u": ns_pack["u"], "v": ns_pack["v"], "vor": ns_pack["vor"]},
                          zone_title=f"NS_tau_{tau_name}_it{saved_iter:06d}")
        save_qsrt_qmrt_ns_vorticity_compare_for_tau(
            x, y, qsrt["vor"], qmrt["vor"], ns_pack["vor"], tau, saved_iter,
            os.path.join(tau_dir, f"{tag}_tau_{tau_name}_qsrt_qmrt_ns_vorticity"))
        save_qsrt_qmrt_ns_hvr_bar_for_tau(qsrt["hvr"], qmrt["hvr"], ns_pack["hvr"], tau,
            os.path.join(tau_dir, f"{tag}_tau_{tau_name}_hvr_bar"))
        qsrt_stable_steps = nsteps if qsrt_fail_iter is None else qsrt_fail_iter - 1
        qmrt_stable_steps = nsteps if qmrt_fail_iter is None else qmrt_fail_iter - 1
        row = {
            "tau": float(tau), "omega": float(1.0 / tau), "nu_lattice": float(CS2 * (tau - 0.5)),
            "nu_phys": float(solver.nu_phys), "nsteps": int(nsteps), "saved_common_iter": int(saved_iter),
            "saved_common_time": float(saved_time),
            "qsrt_fail_iter": -1 if qsrt_fail_iter is None else int(qsrt_fail_iter),
            "qmrt_fail_iter": -1 if qmrt_fail_iter is None else int(qmrt_fail_iter),
            "qsrt_stable_steps": int(qsrt_stable_steps), "qmrt_stable_steps": int(qmrt_stable_steps),
            "qsrt_hvr": float(qsrt["hvr"]), "qmrt_hvr": float(qmrt["hvr"]), "ns_hvr": float(ns_pack["hvr"]),
            "qsrt_umax": float(qsrt["umax"]), "qmrt_umax": float(qmrt["umax"]), "ns_umax": float(ns_pack["umax"]),
            "qsrt_fmin": float(qsrt["fmin"]), "qmrt_fmin": float(qmrt["fmin"]),
            "qsrt_fmax": float(qsrt["fmax"]), "qmrt_fmax": float(qmrt["fmax"]),
            "qsrt_reason": last_reason_qsrt, "qmrt_reason": last_reason_qmrt,
        }
        rows.append(row)
        save_one_row_dict_to_csv(row, os.path.join(tau_dir, f"{tag}_tau_{tau_name}_summary.csv"))
    summary_path = os.path.join(out_dir, f"{tag}_tau_field_ns_summary.csv")
    if len(rows) > 0:
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        plot_tau_hvr_bar_with_ns(rows, out_dir=out_dir, tag=tag, log_scale=True)
        plot_tau_hvr_bar_with_ns(rows, out_dir=out_dir, tag=tag, log_scale=False)
    print("\n[Tau QSRT/QMRT/NS field output finished]")
    print(f"Summary saved to: {summary_path}")
    return rows


SHOT_COLORS = {
    64: "#8c2d04",
    128: "#d95f0e",
    512: "#3182bd",
    2048: "#08519c",
}
SHOT_MARKERS = {64: "o", 128: "s", 512: "^", 2048: "D"}


@dataclass
class QOMShotDiagnostics:
    """Circuit statistics for one fully reconstructed collision field."""
    postselection_probability: np.ndarray
    amplitude_standard_error: np.ndarray
    nonzero_nodes: int
    circuits_executed: int
    total_shots: int


def _prepare_real_unary_state(
    solver: EffectiveQSRTQMRTD2Q9,
    circuit: QuantumCircuit,
    direction_register: QuantumRegister,
    vector: np.ndarray,
    atol: float = 1.0e-15,
):
    """Prepare a normalized real D2Q9 vector in the unary subspace."""
    vector = np.asarray(vector, dtype=float).reshape(9)
    norm = float(np.linalg.norm(vector))
    if norm <= atol:
        return norm, 1.0, 0

    pivot = int(np.argmax(np.abs(vector)))
    global_sign = 1.0 if vector[pivot] >= 0.0 else -1.0
    target = global_sign * vector / norm
    circuit.x(direction_register[pivot])

    residual = 1.0
    for direction in range(9):
        if direction == pivot:
            continue
        value = float(target[direction])
        next_residual = math.sqrt(
            max(0.0, residual * residual - value * value)
        )
        if residual > atol:
            theta = math.atan2(
                value / residual, next_residual / residual
            )
            solver._givens_pair_real(
                circuit, direction_register, pivot, direction, theta
            )
        residual = next_residual
    return norm, global_sign, pivot


def _local_collision_unitary(
    solver: EffectiveQSRTQMRTD2Q9,
    delta_local: np.ndarray,
    omega: Optional[float] = None,
):
    """Build A so A|0> contains the postselected BGK collision amplitudes."""
    if omega is None:
        omega = float(solver.omega)
    direction_register = QuantumRegister(9, "Dir")
    ancilla = QuantumRegister(1, "anc")
    circuit = QuantumCircuit(
        direction_register, ancilla, name="A_delta_BGK"
    )
    norm, global_sign, pivot = _prepare_real_unary_state(
        solver, circuit, direction_register, delta_local
    )
    collision = solver.build_bgk_amplitude_circuit(omega=omega)
    circuit.compose(
        collision,
        qubits=list(direction_register) + list(ancilla),
        inplace=True,
    )
    return circuit, norm, global_sign, pivot


def _postselection_measurement_circuit(
    local_unitary: QuantumCircuit,
) -> QuantumCircuit:
    direction_register = QuantumRegister(9, "Dir")
    ancilla = QuantumRegister(1, "anc")
    classical = ClassicalRegister(1, "post")
    circuit = QuantumCircuit(
        direction_register, ancilla, classical, name="postselect_anc0"
    )
    circuit.compose(
        local_unitary,
        qubits=list(direction_register) + list(ancilla),
        inplace=True,
    )
    circuit.measure(ancilla[0], classical[0])
    return circuit


def _signed_amplitude_hadamard_circuit(
    local_unitary: QuantumCircuit, direction: int
) -> QuantumCircuit:
    """Estimate Re(<e_direction,anc=0|A|0>) with finite shots."""
    probe = local_unitary.copy()
    probe.x(probe.qubits[int(direction)])
    controlled_probe = probe.to_gate(label=f"V{direction}").control(1)

    hadamard_qubit = QuantumRegister(1, "h")
    direction_register = QuantumRegister(9, "Dir")
    ancilla = QuantumRegister(1, "anc")
    classical = ClassicalRegister(1, "readout")
    circuit = QuantumCircuit(
        hadamard_qubit, direction_register, ancilla, classical,
        name=f"real_amp_{direction}",
    )
    circuit.h(hadamard_qubit[0])
    circuit.append(
        controlled_probe,
        [hadamard_qubit[0]] + list(direction_register) + list(ancilla),
    )
    circuit.h(hadamard_qubit[0])
    circuit.measure(hadamard_qubit[0], classical[0])
    return circuit


def _count_probability_zero(counts: Dict[str, int], shots: int) -> float:
    return float(counts.get("0", 0)) / float(shots)


def sample_qom_bgk_collision_field_aer(
    solver: EffectiveQSRTQMRTD2Q9,
    delta: np.ndarray,
    shots: int = 2048,
    backend=None,
    seed: int = 1234,
    node_batch_size: int = 16,
    transpile_optimization_level: int = 0,
    zero_tolerance: float = 1.0e-15,
    conservation_projection: bool = False,
) -> Tuple[np.ndarray, QOMShotDiagnostics]:
    """Reconstruct the entire QOM-BGK collision field from real shot counts.

    No ideal statevector or deterministic collision output is used to recover
    amplitudes or signs.  Every active node uses one postselection circuit and
    nine signed-amplitude Hadamard-test circuits.
    """
    delta = np.asarray(delta, dtype=float)
    expected_shape = (9, solver.ny, solver.nx)
    if delta.shape != expected_shape:
        raise ValueError(
            f"delta must have shape {expected_shape}, got {delta.shape}"
        )
    if int(shots) <= 0:
        raise ValueError("shots must be a positive integer")
    if int(node_batch_size) <= 0:
        raise ValueError("node_batch_size must be positive")

    shots = int(shots)
    backend = AerSimulator() if backend is None else backend
    random_generator = np.random.default_rng(int(seed))
    delta_star = np.zeros_like(delta)
    postselection_probability = np.ones(
        (solver.ny, solver.nx), dtype=float
    )
    amplitude_standard_error = np.zeros_like(delta)
    active_nodes = [
        (iy, ix)
        for iy in range(solver.ny)
        for ix in range(solver.nx)
        if np.linalg.norm(delta[:, iy, ix]) > float(zero_tolerance)
    ]

    for batch_start in range(0, len(active_nodes), int(node_batch_size)):
        nodes = active_nodes[
            batch_start:batch_start + int(node_batch_size)
        ]
        circuits = []
        node_information = []
        for iy, ix in nodes:
            local, norm, global_sign, _ = _local_collision_unitary(
                solver, delta[:, iy, ix], omega=float(solver.omega)
            )
            first = len(circuits)
            circuits.append(_postselection_measurement_circuit(local))
            circuits.extend(
                _signed_amplitude_hadamard_circuit(local, direction)
                for direction in range(9)
            )
            node_information.append((iy, ix, norm, global_sign, first))

        compiled = transpile(
            circuits,
            backend,
            optimization_level=int(transpile_optimization_level),
        )
        run_seed = int(
            random_generator.integers(0, np.iinfo(np.int32).max)
        )
        run_options = {"shots": shots}
        if backend.__class__.__module__.startswith("qiskit_aer"):
            run_options["seed_simulator"] = run_seed
        result = backend.run(compiled, **run_options).result()

        for iy, ix, norm, global_sign, first in node_information:
            postselection_probability[iy, ix] = _count_probability_zero(
                result.get_counts(first), shots
            )
            for direction in range(9):
                p_zero = _count_probability_zero(
                    result.get_counts(first + 1 + direction), shots
                )
                amplitude = 2.0 * p_zero - 1.0
                delta_star[direction, iy, ix] = (
                    global_sign * norm * amplitude
                )
                amplitude_standard_error[direction, iy, ix] = (
                    norm * math.sqrt(
                        max(0.0, 1.0 - amplitude * amplitude) / shots
                    )
                )

    if conservation_projection:
        # Optional invariant projection; False reproduces the raw Gaussian case.
        moment_noise = solver.f_to_orth(delta_star)
        moment_noise[list(solver.cons_idx)] = 0.0
        delta_star = solver.orth_to_f(moment_noise)

    circuits_executed = 10 * len(active_nodes)
    diagnostics = QOMShotDiagnostics(
        postselection_probability=postselection_probability,
        amplitude_standard_error=amplitude_standard_error,
        nonzero_nodes=len(active_nodes),
        circuits_executed=circuits_executed,
        total_shots=circuits_executed * shots,
    )
    return delta_star, diagnostics


def sample_qom_bgk_collision_field_direct(
    solver: EffectiveQSRTQMRTD2Q9,
    delta: np.ndarray,
    shots: int = 2048,
    seed: int = 1234,
    zero_tolerance: float = 1.0e-15,
    conservation_projection: bool = False,
) -> Tuple[np.ndarray, QOMShotDiagnostics]:
    """Sample the ideal Aer circuits directly from their Bernoulli laws.

    This is statistically equivalent to ``sample_qom_bgk_collision_field_aer``
    when Aer is ideal/noiseless.  Each postselection measurement and each of
    the nine Hadamard tests is still represented by an independent binomial
    draw with exactly ``shots`` trials.  The expensive circuit construction,
    transpilation and statevector evolution are skipped.

    It is not equivalent to a noisy Aer model or real hardware.  Use
    ``sampling_mode='aer'`` for those cases.
    """
    delta = np.asarray(delta, dtype=float)
    expected_shape = (9, solver.ny, solver.nx)
    if delta.shape != expected_shape:
        raise ValueError(
            f"delta must have shape {expected_shape}, got {delta.shape}"
        )
    if int(shots) <= 0:
        raise ValueError("shots must be a positive integer")

    shots = int(shots)
    rng = np.random.default_rng(int(seed))
    local_norm = np.linalg.norm(delta, axis=0)
    active = local_norm > float(zero_tolerance)
    nonzero_nodes = int(np.count_nonzero(active))

    # Ideal postselected BGK output B @ delta, with
    # B = Q.T @ diag(1, 1, 1, 1-omega, ...) @ Q.
    ideal_delta_star = solver.f_to_orth(delta)
    for mode in solver.noncons_idx:
        ideal_delta_star[mode] *= (1.0 - float(solver.omega))
    ideal_delta_star = solver.orth_to_f(ideal_delta_star)

    postselection_probability = np.ones(
        (solver.ny, solver.nx), dtype=float
    )
    amplitude_standard_error = np.zeros_like(delta)
    sampled_delta_star = np.zeros_like(delta)

    if nonzero_nodes:
        # _prepare_real_unary_state chooses a global sign from the largest
        # component.  The Hadamard-test amplitude includes that sign, which is
        # multiplied back after sampling in the Aer implementation.
        pivots = np.argmax(np.abs(delta), axis=0)
        pivot_values = np.take_along_axis(
            delta, pivots[None, :, :], axis=0
        )[0]
        global_sign = np.where(pivot_values >= 0.0, 1.0, -1.0)

        safe_norm = np.where(active, local_norm, 1.0)
        hadamard_amplitude = (
            global_sign[None, :, :] * ideal_delta_star
            / safe_norm[None, :, :]
        )
        # Protect binomial against harmless roundoff beyond [-1, 1].
        hadamard_amplitude = np.clip(hadamard_amplitude, -1.0, 1.0)
        p_zero = np.clip(0.5 * (1.0 + hadamard_amplitude), 0.0, 1.0)

        # Only active nodes correspond to circuits in the original code.
        counts_zero = rng.binomial(
            shots, p_zero[:, active]
        )
        measured_amplitude = 2.0 * counts_zero / float(shots) - 1.0
        sampled_delta_star[:, active] = (
            global_sign[active][None, :]
            * local_norm[active][None, :]
            * measured_amplitude
        )
        amplitude_standard_error[:, active] = (
            local_norm[active][None, :]
            * np.sqrt(
                np.maximum(0.0, 1.0 - measured_amplitude**2)
                / float(shots)
            )
        )

        ideal_postselection_probability = np.sum(
            ideal_delta_star**2, axis=0
        ) / (safe_norm**2)
        ideal_postselection_probability = np.clip(
            ideal_postselection_probability, 0.0, 1.0
        )
        post_counts_zero = rng.binomial(
            shots, ideal_postselection_probability[active]
        )
        postselection_probability[active] = (
            post_counts_zero / float(shots)
        )

    if conservation_projection:
        moment_noise = solver.f_to_orth(sampled_delta_star)
        moment_noise[list(solver.cons_idx)] = 0.0
        sampled_delta_star = solver.orth_to_f(moment_noise)

    circuits_executed = 10 * nonzero_nodes
    diagnostics = QOMShotDiagnostics(
        postselection_probability=postselection_probability,
        amplitude_standard_error=amplitude_standard_error,
        nonzero_nodes=nonzero_nodes,
        circuits_executed=circuits_executed,
        total_shots=circuits_executed * shots,
    )
    return sampled_delta_star, diagnostics


def step_qsrt_finite_shots(
    solver: EffectiveQSRTQMRTD2Q9,
    f: np.ndarray,
    shots: int,
    backend=None,
    seed: int = 1234,
    node_batch_size: int = 16,
    transpile_optimization_level: int = 0,
    conservation_projection: bool = False,
    stabilize: bool = False,
    sampling_mode: str = "direct_binomial",
) -> Tuple[np.ndarray, QOMShotDiagnostics]:
    """One all-time-step QOM-LBM update with finite-shot sampling."""
    rho, u, v = solver.macro(f)
    equilibrium = solver.equilibrium(rho, u, v)
    delta = f - equilibrium
    sampling_mode = str(sampling_mode).strip().lower()
    if sampling_mode == "direct_binomial":
        delta_star, diagnostics = sample_qom_bgk_collision_field_direct(
            solver=solver,
            delta=delta,
            shots=shots,
            seed=seed,
            conservation_projection=conservation_projection,
        )
    elif sampling_mode == "aer":
        delta_star, diagnostics = sample_qom_bgk_collision_field_aer(
            solver=solver,
            delta=delta,
            shots=shots,
            backend=backend,
            seed=seed,
            node_batch_size=node_batch_size,
            transpile_optimization_level=transpile_optimization_level,
            conservation_projection=conservation_projection,
        )
    else:
        raise ValueError(
            "sampling_mode must be 'direct_binomial' or 'aer', "
            f"got {sampling_mode!r}"
        )
    collided = equilibrium + delta_star
    if stabilize:
        collided = conservative_positivity_limiter(solver, collided)
    next_state = solver.stream_periodic(collided)
    if stabilize:
        next_state = conservative_positivity_limiter(solver, next_state)
    return next_state, diagnostics


def compute_kh_metrics(
    solver: EffectiveQSRTQMRTD2Q9,
    f: np.ndarray,
    initial_peak_vorticity: float,
    initial_kinetic_energy: float,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Return flow diagnostics and the corresponding macroscopic fields.

    Definitions
    -----------
    vorticity_growth:
        max(abs(omega))/max(abs(omega_0)) - 1.
    energy_decay:
        1 - E_k/E_k(0), where E_k = <rho*(u^2+v^2)/2>.
    noneq_dissipation:
        The quadratic non-equilibrium entropy dissipated by the ideal QSRT
        contraction in one collision,
        omega*(2-omega)/2 * <sum_i (f_i-feq_i)^2/|feq_i|>.
    """
    rho, u, v = solver.macro(f)
    vorticity = compute_periodic_vorticity_fd(
        u, v, solver.xmin, solver.xmax, solver.ymin, solver.ymax
    )
    speed_sq = u * u + v * v
    kinetic_energy = 0.5 * float(np.mean(rho * speed_sq))
    peak_vorticity = float(np.max(np.abs(vorticity)))
    enstrophy = 0.5 * float(np.mean(vorticity * vorticity))

    feq = solver.equilibrium(rho, u, v)
    delta = f - feq
    denominator = np.maximum(np.abs(feq), 1.0e-14)
    noneq_density = 0.5 * np.sum(delta * delta / denominator, axis=0)
    noneq_energy = float(np.mean(noneq_density))
    dissipation_factor = max(
        0.0, float(solver.omega) * (2.0 - float(solver.omega))
    )
    noneq_dissipation_density = dissipation_factor * noneq_density
    noneq_dissipation = float(np.mean(noneq_dissipation_density))

    metrics = {
        "peak_vorticity": peak_vorticity,
        "vorticity_growth": peak_vorticity /
        (float(initial_peak_vorticity) + 1.0e-30) - 1.0,
        "enstrophy": enstrophy,
        "kinetic_energy": kinetic_energy,
        "energy_decay": 1.0 - kinetic_energy /
        (float(initial_kinetic_energy) + 1.0e-30),
        "noneq_energy": noneq_energy,
        "noneq_dissipation": noneq_dissipation,
        "mass": float(np.sum(rho)),
        "max_speed": float(np.max(np.sqrt(speed_sq))),
        "min_population": float(np.min(f)),
        "max_population": float(np.max(f)),
    }
    fields = {
        "rho": rho,
        "u": u,
        "v": v,
        "vor": vorticity,
        "noneq_dissipation_density": noneq_dissipation_density,
    }
    return metrics, fields


def save_shot_vorticity_fields(
    x: np.ndarray,
    y: np.ndarray,
    final_fields: Dict[int, Dict[str, np.ndarray]],
    last_stable_iter: Dict[int, int],
    tau: float,
    filepath_prefix: str,
    vorticity_limit: Optional[float] = None,
):
    """Save the four final/last-stable vorticity fields with one color scale."""
    shots_list = sorted(final_fields)
    X, Y = np.meshgrid(x, y)
    if vorticity_limit is None:
        vmax = max(
            max(float(np.max(np.abs(final_fields[s]["vor"]))) for s in shots_list),
            1.0e-12,
        )
    else:
        vmax = float(vorticity_limit)
        if vmax <= 0.0:
            raise ValueError("vorticity_limit must be positive")
    levels = np.linspace(-vmax, vmax, 61)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.8), constrained_layout=True)
    contour = None
    for ax, shots in zip(axes.flat, shots_list):
        contour = ax.contourf(
            X, Y, final_fields[shots]["vor"], levels=levels,
            cmap="RdBu_r", extend="both",
        )
        ax.set_title(f"shots={shots}, iter={last_stable_iter[shots]}")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")
        style_axes(ax)
    cbar = fig.colorbar(contour, ax=axes.ravel().tolist(), shrink=0.90)
    cbar.set_label(r"$\omega$")
    fig.suptitle(
        rf"KH all-time-step finite-shot vorticity fields, $\tau={tau:.3f}$"
    )
    fig.savefig(filepath_prefix + "_shots_vorticity_fields.png")
    fig.savefig(filepath_prefix + "_shots_vorticity_fields.pdf")
    fig.savefig(filepath_prefix + "_shots_vorticity_fields.svg")
    plt.close(fig)


def save_shot_diagnostic_histories(
    history: Dict[str, list],
    shots_list: Tuple[int, ...],
    tau: float,
    filepath_prefix: str,
):
    """Plot vorticity growth, energy decay and non-equilibrium dissipation."""
    time = np.asarray(history["time"], dtype=float)
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 10.0), constrained_layout=True)
    diagnostics = [
        ("vorticity_growth", r"Vorticity growth $\max|\omega|/\max|\omega_0|-1$"),
        ("energy_decay", r"Energy decay $1-E_k/E_k(0)$"),
        ("noneq_dissipation", r"Non-equilibrium dissipation $\mathcal{D}_{neq}$"),
    ]
    for ax, (key, ylabel) in zip(axes, diagnostics):
        for shots in shots_list:
            values = np.asarray(history[f"{key}_s{shots}"], dtype=float)
            ax.plot(
                time, values,
                color=SHOT_COLORS.get(shots, None),
                linewidth=2.2,
                marker=SHOT_MARKERS.get(shots, "o"),
                markersize=5.0,
                markeredgecolor="black",
                markeredgewidth=0.6,
                markevery=max(1, len(time) // 12),
                label=f"shots={shots}",
            )
        ax.set_ylabel(ylabel)
        ax.set_xlim(float(np.min(time)), float(np.max(time)))
        style_axes(ax)
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.25)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.15)
        legend = ax.legend(
            loc="best", frameon=True, fancybox=False,
            framealpha=1.0, edgecolor="0.70",
        )
        legend.get_frame().set_linewidth(1.0)
    axes[-1].set_xlabel(r"$t$")
    fig.suptitle(
        rf"KH all-time-step finite-shot diagnostics, $\tau={tau:.3f}$"
    )
    fig.savefig(filepath_prefix + "_shots_diagnostics.png")
    fig.savefig(filepath_prefix + "_shots_diagnostics.pdf")
    fig.savefig(filepath_prefix + "_shots_diagnostics.svg")
    plt.close(fig)


def run_kh_tau0502_shot_comparison(
    shots_list: Tuple[int, ...] = (64, 128, 512, 2048),
    nx: int = 256,
    ny: int = 128,
    u0: float = 0.075,
    delta: float = 0.025,
    perturb: float = 0.20,
    tau: float = 0.502,
    mode2_amp: float = 0.45,
    high_mode_amp: float = 0.18,
    nsteps: int = 650,
    record_stride: int = 25,
    backend=None,
    node_batch_size: int = 16,
    transpile_optimization_level: int = 0,
    conservation_projection: bool = False,
    stabilize: bool = False,
    sampling_mode: str = "direct_binomial",
    vorticity_limit: Optional[float] = None,
    seed: int = 20260826,
    out_dir: str = "kh_tau_0p502_shot_comparison",
    tag: str = "KH_tau_0p502_shots",
):
    """Run tau=0.502 KH with finite shots at every time step.

    Each shots case owns an independent evolving population field.  At every
    step its measured collision result is streamed and then becomes the input
    to the following step; the sampling error therefore accumulates in time in
    the same way as in the Gaussian-vortex all-time-step shots experiment.

    ``sampling_mode='direct_binomial'`` is the fast default and has the same
    count distribution as the ideal/noiseless Aer circuits.  Select ``'aer'``
    only for circuit spot-checks or when a noise model is supplied.
    """
    shots_list = tuple(sorted(set(int(s) for s in shots_list)))
    if shots_list != (64, 128, 512, 2048):
        raise ValueError(
            "This experiment requires shots_list=(64, 128, 512, 2048)"
        )
    if abs(float(tau) - 0.502) > 1.0e-12:
        raise ValueError("This experiment requires tau=0.502")
    if nsteps <= 0 or record_stride <= 0:
        raise ValueError("nsteps and record_stride must be positive")
    if int(node_batch_size) <= 0:
        raise ValueError("node_batch_size must be positive")
    sampling_mode = str(sampling_mode).strip().lower()
    if sampling_mode not in ("direct_binomial", "aer"):
        raise ValueError(
            "sampling_mode must be 'direct_binomial' or 'aer', "
            f"got {sampling_mode!r}"
        )
    os.makedirs(out_dir, exist_ok=True)
    if sampling_mode == "aer" and backend is None:
        backend = AerSimulator()

    params = QLBMParams(
        nx=nx, ny=ny, xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0, tau=tau
    )
    solver = EffectiveQSRTQMRTD2Q9(params)
    x = np.linspace(solver.xmin, solver.xmax, nx, endpoint=False)
    y = np.linspace(solver.ymin, solver.ymax, ny, endpoint=False)
    rho0, u_init, v_init, _ = initialize_periodic_kh_double_shear(
        nx, ny, solver.xmin, solver.xmax, solver.ymin, solver.ymax,
        u0=u0, delta=delta, perturb=perturb,
        mode2_amp=mode2_amp, high_mode_amp=high_mode_amp,
    )
    f0 = solver.initialize(rho0, u_init, v_init)
    initial_vorticity = compute_periodic_vorticity_fd(
        u_init, v_init, solver.xmin, solver.xmax, solver.ymin, solver.ymax
    )
    initial_peak = float(np.max(np.abs(initial_vorticity)))
    initial_energy = 0.5 * float(np.mean(rho0 * (u_init * u_init + v_init * v_init)))

    states = {shots: f0.copy() for shots in shots_list}
    final_states = {shots: f0.copy() for shots in shots_list}
    active = {shots: True for shots in shots_list}
    failure_reason = {shots: "stable" for shots in shots_list}
    last_stable_iter = {shots: 0 for shots in shots_list}
    last_sampling = {
        shots: {
            "rms_amplitude_standard_error": 0.0,
            "mean_postselection_probability": 1.0,
            "nonzero_nodes": 0,
            "circuits_executed": 0,
            "total_shots": 0,
        }
        for shots in shots_list
    }
    cumulative_circuits = {shots: 0 for shots in shots_list}
    cumulative_backend_shots = {shots: 0 for shots in shots_list}

    metric_names = (
        "peak_vorticity", "vorticity_growth", "enstrophy",
        "kinetic_energy", "energy_decay", "noneq_energy",
        "noneq_dissipation", "mass", "max_speed",
        "min_population", "max_population",
    )
    history = {"iter": [], "time": []}
    for shots in shots_list:
        for name in metric_names:
            history[f"{name}_s{shots}"] = []
        history[f"shot_rms_stderr_s{shots}"] = []
        history[f"postselection_probability_s{shots}"] = []
        history[f"nonzero_nodes_s{shots}"] = []
        history[f"equivalent_circuits_step_s{shots}"] = []
        history[f"equivalent_measurement_shots_step_s{shots}"] = []
        history[f"equivalent_circuits_cumulative_s{shots}"] = []
        history[f"equivalent_measurement_shots_cumulative_s{shots}"] = []
        history[f"stable_s{shots}"] = []

    def record(iteration: int):
        history["iter"].append(int(iteration))
        history["time"].append(float(iteration * solver.dt_phys))
        for shots in shots_list:
            if active[shots] or iteration == 0:
                metrics, _ = compute_kh_metrics(
                    solver, states[shots], initial_peak, initial_energy
                )
                for name in metric_names:
                    history[f"{name}_s{shots}"].append(float(metrics[name]))
                history[f"shot_rms_stderr_s{shots}"].append(
                    float(last_sampling[shots]["rms_amplitude_standard_error"])
                )
                history[f"postselection_probability_s{shots}"].append(
                    float(last_sampling[shots]["mean_postselection_probability"])
                )
                history[f"nonzero_nodes_s{shots}"].append(
                    int(last_sampling[shots]["nonzero_nodes"])
                )
                history[f"equivalent_circuits_step_s{shots}"].append(
                    int(last_sampling[shots]["circuits_executed"])
                )
                history[f"equivalent_measurement_shots_step_s{shots}"].append(
                    int(last_sampling[shots]["total_shots"])
                )
            else:
                for name in metric_names:
                    history[f"{name}_s{shots}"].append(np.nan)
                history[f"shot_rms_stderr_s{shots}"].append(np.nan)
                history[f"postselection_probability_s{shots}"].append(np.nan)
                history[f"nonzero_nodes_s{shots}"].append(np.nan)
                history[f"equivalent_circuits_step_s{shots}"].append(np.nan)
                history[f"equivalent_measurement_shots_step_s{shots}"].append(np.nan)
            history[f"equivalent_circuits_cumulative_s{shots}"].append(
                int(cumulative_circuits[shots])
            )
            history[f"equivalent_measurement_shots_cumulative_s{shots}"].append(
                int(cumulative_backend_shots[shots])
            )
            history[f"stable_s{shots}"].append(int(active[shots]))

    record(0)
    print("====================================================")
    print("KH tau=0.502 all-time-step finite-shot comparison")
    print("====================================================")
    print(f"grid          : {nx} x {ny}")
    print(f"tau / omega   : {tau:.6f} / {solver.omega:.6f}")
    print(f"shots         : {shots_list}")
    print(f"nsteps        : {nsteps}")
    print(f"end time      : {nsteps * solver.dt_phys:.6f}")
    print(f"record_stride : {record_stride}")
    backend_label = (
        backend.__class__.__name__
        if sampling_mode == "aer"
        else "NumPy direct Bernoulli/binomial sampling"
    )
    print(f"backend       : {backend_label}")
    print(f"node batch    : {node_batch_size}")
    print(f"transpile opt.: {transpile_optimization_level}")
    print(f"sampling mode : {sampling_mode}")
    print(f"cons. project : {conservation_projection}")
    print(f"stabilize     : {stabilize}")
    print(f"seed          : {seed}")
    print("====================================================")

    for iteration in range(1, int(nsteps) + 1):
        for shots in shots_list:
            if not active[shots]:
                continue
            try:
                candidate, diagnostics = step_qsrt_finite_shots(
                    solver=solver,
                    f=states[shots],
                    shots=shots,
                    backend=backend,
                    seed=int(seed) + 1000003 * shots + iteration,
                    node_batch_size=node_batch_size,
                    transpile_optimization_level=transpile_optimization_level,
                    conservation_projection=conservation_projection,
                    stabilize=stabilize,
                    sampling_mode=sampling_mode,
                )
                cumulative_circuits[shots] += int(
                    diagnostics.circuits_executed
                )
                cumulative_backend_shots[shots] += int(
                    diagnostics.total_shots
                )
                rho, u, v = solver.macro(candidate)
                stable, fmin, fmax, umax, reason = check_kh_stability(
                    f"shots={shots}", candidate, u, v, iteration, verbose=False
                )
                if stable:
                    states[shots] = candidate
                    final_states[shots] = candidate.copy()
                    last_sampling[shots] = {
                        "rms_amplitude_standard_error": float(
                            np.sqrt(np.mean(
                                diagnostics.amplitude_standard_error ** 2
                            ))
                        ),
                        "mean_postselection_probability": float(
                            np.mean(diagnostics.postselection_probability)
                        ),
                        "nonzero_nodes": int(diagnostics.nonzero_nodes),
                        "circuits_executed": int(
                            diagnostics.circuits_executed
                        ),
                        "total_shots": int(diagnostics.total_shots),
                    }
                    last_stable_iter[shots] = int(iteration)
                else:
                    active[shots] = False
                    failure_reason[shots] = reason
                    print(
                        f"[shots={shots} stopped] iter={iteration}, {reason}, "
                        f"fmin={fmin:.3e}, fmax={fmax:.3e}, umax={umax:.3e}"
                    )
            except (FloatingPointError, ValueError, OverflowError) as exc:
                active[shots] = False
                failure_reason[shots] = f"{type(exc).__name__}: {exc}"
                print(f"[shots={shots} stopped] iter={iteration}, {exc}")

        if (
            iteration == 1
            or iteration % int(record_stride) == 0
            or iteration == int(nsteps)
        ):
            record(iteration)
            status = ", ".join(
                f"{shots}:{last_stable_iter[shots]}" for shots in shots_list
            )
            print(f"[iter={iteration:5d}] last stable iterations = {status}")

    prefix = os.path.join(out_dir, tag)
    final_fields = {}
    final_metrics = {}
    for shots in shots_list:
        metrics, fields = compute_kh_metrics(
            solver, final_states[shots], initial_peak, initial_energy
        )
        final_metrics[shots] = metrics
        final_fields[shots] = fields
        write_tecplot_dat(
            prefix + f"_shots_{shots:04d}_final.dat",
            x, y, fields,
            zone_title=f"tau_{tau:.3f}_shots_{shots}_iter_{last_stable_iter[shots]}",
            dataset_title="KH tau=0.502 all-time-step true-shot comparison",
        )

    save_shot_vorticity_fields(
        x, y, final_fields, last_stable_iter, tau, prefix,
        vorticity_limit=vorticity_limit,
    )
    save_shot_diagnostic_histories(history, shots_list, tau, prefix)
    history_path = prefix + "_shots_history.csv"
    save_dict_of_lists_to_csv(history, history_path)

    summary = {
        "shots": [], "tau": [], "omega": [], "nx": [], "ny": [],
        "nsteps_requested": [], "last_stable_iter": [], "stable_to_end": [],
        "failure_reason": [], "seed": [], "stabilize": [],
        "true_circuit_shots_every_step": [],
        "sampling_mode": [],
        "conservation_projection": [], "node_batch_size": [],
        "transpile_optimization_level": [],
        "equivalent_circuits_total": [],
        "equivalent_measurement_shots_total": [],
        "final_vorticity_growth": [], "max_vorticity_growth": [],
        "final_energy_decay": [], "final_noneq_dissipation": [],
        "final_peak_vorticity": [], "final_enstrophy": [],
        "final_kinetic_energy": [], "final_noneq_energy": [],
    }
    for shots in shots_list:
        summary["shots"].append(shots)
        summary["tau"].append(float(tau))
        summary["omega"].append(float(solver.omega))
        summary["nx"].append(int(nx))
        summary["ny"].append(int(ny))
        summary["nsteps_requested"].append(int(nsteps))
        summary["last_stable_iter"].append(int(last_stable_iter[shots]))
        summary["stable_to_end"].append(int(last_stable_iter[shots] == nsteps))
        summary["failure_reason"].append(failure_reason[shots])
        summary["seed"].append(int(seed) + 1000003 * shots)
        summary["stabilize"].append(int(bool(stabilize)))
        summary["true_circuit_shots_every_step"].append(
            int(sampling_mode == "aer")
        )
        summary["sampling_mode"].append(sampling_mode)
        summary["conservation_projection"].append(
            int(bool(conservation_projection))
        )
        summary["node_batch_size"].append(int(node_batch_size))
        summary["transpile_optimization_level"].append(
            int(transpile_optimization_level)
        )
        summary["equivalent_circuits_total"].append(
            int(cumulative_circuits[shots])
        )
        summary["equivalent_measurement_shots_total"].append(
            int(cumulative_backend_shots[shots])
        )
        growth_values = np.asarray(history[f"vorticity_growth_s{shots}"], dtype=float)
        finite_growth = growth_values[np.isfinite(growth_values)]
        summary["final_vorticity_growth"].append(
            float(final_metrics[shots]["vorticity_growth"])
        )
        summary["max_vorticity_growth"].append(
            float(np.max(finite_growth)) if finite_growth.size else np.nan
        )
        summary["final_energy_decay"].append(
            float(final_metrics[shots]["energy_decay"])
        )
        summary["final_noneq_dissipation"].append(
            float(final_metrics[shots]["noneq_dissipation"])
        )
        summary["final_peak_vorticity"].append(
            float(final_metrics[shots]["peak_vorticity"])
        )
        summary["final_enstrophy"].append(
            float(final_metrics[shots]["enstrophy"])
        )
        summary["final_kinetic_energy"].append(
            float(final_metrics[shots]["kinetic_energy"])
        )
        summary["final_noneq_energy"].append(
            float(final_metrics[shots]["noneq_energy"])
        )
    summary_path = prefix + "_shots_summary.csv"
    save_dict_of_lists_to_csv(summary, summary_path)

    print("====================================================")
    print(f"Figures/data saved under: {out_dir}")
    print(f"History CSV            : {history_path}")
    print(f"Summary CSV            : {summary_path}")
    print("====================================================")
    return {
        "solver": solver,
        "history": history,
        "summary": summary,
        "final_fields": final_fields,
        "last_stable_iter": last_stable_iter,
        "history_path": history_path,
        "summary_path": summary_path,
        "out_dir": out_dir,
    }


# 10. Circuit workload estimate

def estimate_true_shot_workload(
    nx: int,
    ny: int,
    nsteps: int,
    shots_list: Tuple[int, ...] = (64, 128, 512, 2048),
) -> Dict[str, int]:
    """Return a conservative full-active-node circuit workload estimate."""
    # The equilibrium initial state has delta=0, so step 1 normally executes
    # no collision tomography.  All later nodes are conservatively counted.
    active_time_steps = max(0, int(nsteps) - 1)
    circuits_per_shot_case = (
        10 * int(nx) * int(ny) * active_time_steps
    )
    return {
        "active_time_steps_estimate": active_time_steps,
        "circuits_per_shot_case": circuits_per_shot_case,
        "circuits_all_shot_cases": (
            circuits_per_shot_case * len(tuple(shots_list))
        ),
        "backend_measurement_shots": (
            circuits_per_shot_case * sum(int(s) for s in shots_list)
        ),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["deterministic", "shots"])
    parser.add_argument("--nx", type=int)
    parser.add_argument("--ny", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()
    sampling = args.mode == "shots"
    nx = args.nx if args.nx is not None else (256 if sampling else 256)
    ny = args.ny if args.ny is not None else (128 if sampling else 128)
    steps = args.steps if args.steps is not None else (650 if sampling else 650)
    if min(nx, ny) < 4 or nx % 2 or ny % 2 or steps < 1:
        parser.error("Use even grid sizes of at least 4 and a positive step count.")
    if sampling:
        run_kh_tau0502_shot_comparison(
            nx=nx, ny=ny, nsteps=steps, shots_list=(64, 128, 512, 2048),
            node_batch_size=256, conservation_projection=True, stabilize=False,
            seed=20260826, record_stride=25, sampling_mode="direct_binomial", vorticity_limit=2.517,
            out_dir=args.out or "results/kh_direct", tag="KH_tau_0p502_shots_reference_matched")
    else:
        run_kh_tau_sweep_with_ns_field_output(
            nx=nx, ny=ny, ns_nx=2*nx, ns_ny=2*ny, nsteps=steps,
            out_dir=args.out or "results/kh_deterministic")

if __name__ == "__main__":
    main()
