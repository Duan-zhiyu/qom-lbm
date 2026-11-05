#!/usr/bin/env python3
"""D3Q19 Taylor-Green vortex with explicit moment-space QSRT, classical BGK and a Fourier incompressible Navier-Stokes reference."""
import os
import math
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ORIGINAL_SOURCE_SHA256 = '5e6caab296de733fa40cb041b48ad7adf8ca4a47f2908dad1b0a28198fb43466'

def safe_mkdir(path: str):
    os.makedirs(path, exist_ok=True)

def curl_3d_periodic(u, v, w, dx, dy, dz):
    """
    周期边界下三维旋度:
        omega = curl(U)
    返回:
        wx, wy, wz
    """
    dw_dy = (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1)) / (2.0 * dy)
    dv_dz = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2.0 * dz)

    du_dz = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dz)
    dw_dx = (np.roll(w, -1, axis=2) - np.roll(w, 1, axis=2)) / (2.0 * dx)

    dv_dx = (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) / (2.0 * dx)
    du_dy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * dy)

    wx = dw_dy - dv_dz
    wy = du_dz - dw_dx
    wz = dv_dx - du_dy
    return wx, wy, wz

def compute_kinetic_energy(u, v, w):
    return 0.5 * np.mean(u * u + v * v + w * w)

def compute_enstrophy(wx, wy, wz):
    return 0.5 * np.mean(wx * wx + wy * wy + wz * wz)

def save_midplane_vorticity_slices(x, y, z, omega_mag, step, out_dir):
    safe_mkdir(out_dir)

    nz, ny, nx = omega_mag.shape
    iz = nz // 2
    iy = ny // 2
    ix = nx // 2

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    # z-mid: xy plane
    cf0 = axes[0].contourf(x, y, omega_mag[iz, :, :], levels=40, cmap="RdBu_r")
    axes[0].set_title(f"xy slice (z-mid), step={step}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect("equal")

    # y-mid: xz plane
    X_xz, Z_xz = np.meshgrid(x, z)
    cf1 = axes[1].contourf(X_xz, Z_xz, omega_mag[:, iy, :], levels=40, cmap="RdBu_r")
    axes[1].set_title(f"xz slice (y-mid), step={step}")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("z")
    axes[1].set_aspect("equal")

    # x-mid: yz plane
    Y_yz, Z_yz = np.meshgrid(y, z)
    cf2 = axes[2].contourf(Y_yz, Z_yz, omega_mag[:, :, ix], levels=40, cmap="RdBu_r")
    axes[2].set_title(f"yz slice (x-mid), step={step}")
    axes[2].set_xlabel("y")
    axes[2].set_ylabel("z")
    axes[2].set_aspect("equal")

    fig.colorbar(cf0, ax=axes[0], shrink=0.85)
    fig.colorbar(cf1, ax=axes[1], shrink=0.85)
    fig.colorbar(cf2, ax=axes[2], shrink=0.85)

    plt.savefig(os.path.join(out_dir, f"midplane_vorticity_step_{step:06d}.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

def save_3d_vorticity_scatter(x, y, z, omega_mag, step, out_dir, percentile=98.5, max_points=12000):
    """
    用高涡量点的三维散点近似显示 3D 涡结构。
    不依赖额外库，稳定可跑。
    """
    safe_mkdir(out_dir)

    thresh = np.percentile(omega_mag, percentile)
    mask = omega_mag >= thresh

    Z3, Y3, X3 = np.meshgrid(z, y, x, indexing="ij")

    xs = X3[mask]
    ys = Y3[mask]
    zs = Z3[mask]
    cs = omega_mag[mask]

    if xs.size == 0:
        return

    if xs.size > max_points:
        idx = np.linspace(0, xs.size - 1, max_points).astype(int)
        xs = xs[idx]
        ys = ys[idx]
        zs = zs[idx]
        cs = cs[idx]

    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(xs, ys, zs, c=cs, s=3, cmap="plasma", alpha=0.7)

    ax.set_title(f"3D high-vorticity structure, step={step}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z)))
    fig.colorbar(sc, ax=ax, shrink=0.8, label="|omega|")

    plt.savefig(os.path.join(out_dir, f"vorticity_3d_scatter_step_{step:06d}.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

def write_tecplot_dat_3d(filepath, x, y, z, rho, u, v, w, wx=None, wy=None, wz=None, omega=None):
    """
    输出 Tecplot 3D 结构网格 dat
    """
    nz, ny, nx = rho.shape
    with open(filepath, "w", encoding="utf-8") as f:
        vars_ = ['"X"', '"Y"', '"Z"', '"rho"', '"u"', '"v"', '"w"']
        if wx is not None:
            vars_ += ['"wx"', '"wy"', '"wz"']
        if omega is not None:
            vars_ += ['"|omega|"']

        f.write('TITLE = "3D QLBM Taylor-Green"\n')
        f.write("VARIABLES = " + ", ".join(vars_) + "\n")
        f.write(f'ZONE T="TG3D", I={nx}, J={ny}, K={nz}, F=POINT\n')

        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    row = [
                        x[i], y[j], z[k],
                        rho[k, j, i], u[k, j, i], v[k, j, i], w[k, j, i]
                    ]
                    if wx is not None:
                        row += [wx[k, j, i], wy[k, j, i], wz[k, j, i]]
                    if omega is not None:
                        row += [omega[k, j, i]]
                    f.write(" ".join(f"{float(val):.12e}" for val in row) + "\n")

@dataclass
class QLBM3DParams:
    nx: int = 48
    ny: int = 48
    nz: int = 48
    xmin: float = 0.0
    xmax: float = 2.0 * np.pi
    ymin: float = 0.0
    ymax: float = 2.0 * np.pi
    zmin: float = 0.0
    zmax: float = 2.0 * np.pi
    tau: float = 0.62

class QLBM3DTG:
    """
    说明：
    这是一份用于 3D TG 涡时间演化展示的 QLBM-style 确定性代码。
    核心思路：
      - 周期 streaming
      - 碰撞作用在非平衡项 delta = f - feq 上
      - 用 BGK 形式衰减 delta
    重点是三维涡量衰减的可视化，不是全量量子线路模拟。
    """

    def __init__(self, params: QLBM3DParams):
        self.nx = params.nx
        self.ny = params.ny
        self.nz = params.nz

        self.xmin = params.xmin
        self.xmax = params.xmax
        self.ymin = params.ymin
        self.ymax = params.ymax
        self.zmin = params.zmin
        self.zmax = params.zmax

        self.Lx = self.xmax - self.xmin
        self.Ly = self.ymax - self.ymin
        self.Lz = self.zmax - self.zmin

        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny
        self.dz = self.Lz / self.nz

        self.tau = float(params.tau)
        self.omega = 1.0 / self.tau
        self.cs2 = 1.0 / 3.0
        self.nu = self.cs2 * (self.tau - 0.5)

        # D3Q19
        self.c = np.array([
            [ 0, 0, 0],
            [ 1, 0, 0], [-1, 0, 0], [ 0, 1, 0], [ 0,-1, 0], [ 0, 0, 1], [ 0, 0,-1],
            [ 1, 1, 0], [-1,-1, 0], [ 1,-1, 0], [-1, 1, 0],
            [ 1, 0, 1], [-1, 0,-1], [ 1, 0,-1], [-1, 0, 1],
            [ 0, 1, 1], [ 0,-1,-1], [ 0, 1,-1], [ 0,-1, 1]
        ], dtype=int)

        self.w = np.array([
            1/3,
            1/18, 1/18, 1/18, 1/18, 1/18, 1/18,
            1/36, 1/36, 1/36, 1/36,
            1/36, 1/36, 1/36, 1/36,
            1/36, 1/36, 1/36, 1/36
        ], dtype=float)

        self.q = 19

        self.x = np.linspace(self.xmin, self.xmax, self.nx, endpoint=False)
        self.y = np.linspace(self.ymin, self.ymax, self.ny, endpoint=False)
        self.z = np.linspace(self.zmin, self.zmax, self.nz, endpoint=False)

    def get_equilibrium(self, rho, u, v, w):
        """
        D3Q19 equilibrium
        shape: (19, nz, ny, nx)
        """
        feq = np.zeros((self.q, self.nz, self.ny, self.nx), dtype=float)
        uu = u*u + v*v + w*w

        for a in range(self.q):
            cx, cy, cz = self.c[a]
            cu = cx * u + cy * v + cz * w
            feq[a] = self.w[a] * rho * (
                1.0
                + cu / self.cs2
                + 0.5 * (cu * cu) / (self.cs2 * self.cs2)
                - 0.5 * uu / self.cs2
            )
        return feq

    def f_to_macro(self, f):
        rho = np.sum(f, axis=0)
        rho = np.maximum(rho, 1.0e-14)

        u = np.zeros_like(rho)
        v = np.zeros_like(rho)
        w = np.zeros_like(rho)

        for a in range(self.q):
            cx, cy, cz = self.c[a]
            u += cx * f[a]
            v += cy * f[a]
            w += cz * f[a]

        u /= rho
        v /= rho
        w /= rho
        return rho, u, v, w

    def collide_qbgk_style(self, f):
        """
        QLBM-style deterministic collision:
            delta = f - feq
            delta' = (1-omega) delta
            f' = feq + delta'
        """
        rho, u, v, w = self.f_to_macro(f)
        feq = self.get_equilibrium(rho, u, v, w)
        delta = f - feq
        f_post = feq + (1.0 - self.omega) * delta
        return f_post

    def stream_periodic(self, f):
        f_next = np.zeros_like(f)
        for a in range(self.q):
            cx, cy, cz = self.c[a]
            fa = f[a]
            if cx != 0:
                fa = np.roll(fa, shift=cx, axis=2)
            if cy != 0:
                fa = np.roll(fa, shift=cy, axis=1)
            if cz != 0:
                fa = np.roll(fa, shift=cz, axis=0)
            f_next[a] = fa
        return f_next

    def step(self, f):
        f_post = self.collide_qbgk_style(f)
        f_next = self.stream_periodic(f_post)
        return f_next

    def initialize_tg_3d(self, U0=0.04):
        """
        3D Taylor-Green vortex 初值：
            u = U0 sin(x) cos(y) cos(z)
            v = -U0 cos(x) sin(y) cos(z)
            w = 0
            rho = 1
        """
        Z, Y, X = np.meshgrid(self.z, self.y, self.x, indexing="ij")

        u = U0 * np.sin(X) * np.cos(Y) * np.cos(Z)
        v = -U0 * np.cos(X) * np.sin(Y) * np.cos(Z)
        w = np.zeros_like(u)
        rho = np.ones_like(u)

        f0 = self.get_equilibrium(rho, u, v, w)
        return f0, rho, u, v, w

# Operator equivalence and spectral reference.
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from scipy import fft as sfft
from scipy.signal import resample


def moment_basis(c):
    """Appendix D3Q19 polynomials, evaluated in the CODE'S velocity ordering."""
    x, y, z = np.asarray(c, dtype=float).T
    r = x*x + y*y + z*z
    rows = [np.ones_like(x), x, y, z, 19*r-30, (21*r*r-53*r+24)/2,
            (5*r-9)*x, (5*r-9)*y, (5*r-9)*z, 3*x*x-r,
            (3*r-5)*(3*x*x-r), y*y-z*z, (3*r-5)*(y*y-z*z),
            x*y, y*z, x*z, x*(y*y-z*z), y*(x*x-z*z), z*(y*y-x*x)]
    M = np.asarray(rows)
    Q = M / np.linalg.norm(M, axis=1)[:, None]
    error = float(np.max(np.abs(Q @ Q.T-np.eye(19))))
    if error > 1.e-12:
        raise ValueError(f'D3Q19 basis is not orthogonal: {error}')
    return Q, error


class AuditedD3Q19(QLBM3DTG):
    def __init__(self, params):
        super().__init__(params)
        self.Q, self.orthogonality_error = moment_basis(self.c)
        self.relax = np.array([1.]*4 + [1.-self.omega]*15)

    def qsrt_collision(self, f, feq):
        # Explicit forward transform, modal contraction, inverse transform.
        # Do NOT replace this with lambda*(f-feq) in the implementation audit.
        modes = self.Q @ (f-feq).reshape(19, -1)
        modes *= self.relax[:, None]
        return feq + (self.Q.T @ modes).reshape(f.shape)

    def bgk_collision(self, f, feq):
        # Independent population-space BGK path; no Q or modal relaxation.
        return (1.-self.omega)*f + self.omega*feq

    def paired_updates(self, f):
        rho, u, v, w = self.f_to_macro(f)
        if not np.isfinite(f).all() or np.min(np.sum(f, axis=0)) <= 0:
            raise FloatingPointError('Nonfinite populations or nonpositive density')
        feq = self.get_equilibrium(rho, u, v, w)
        qc, bc = self.qsrt_collision(f, feq), self.bgk_collision(f, feq)
        collision_error = float(np.max(np.abs(qc-bc)))
        return self.stream_periodic(qc), self.stream_periodic(bc), collision_error


def tg_velocity(n, amplitude):
    z, y, x = np.meshgrid(*([np.arange(n)*2*np.pi/n]*3), indexing='ij')
    return np.array([amplitude*np.sin(x)*np.cos(y)*np.cos(z),
                     -amplitude*np.cos(x)*np.sin(y)*np.cos(z), np.zeros_like(x)])


class SpectralNS3D:
    """Independent incompressible NS: Fourier projection, 2/3 dealiasing, RK4.

    Arrays are (component,z,y,x); FFTs use forward normalisation. This solver
    never calls an LBM equilibrium, collision or distribution-function update.
    """
    def __init__(self, n, nu, workers=2):
        self.n, self.nu, self.workers = int(n), float(nu), int(workers)
        k = np.fft.fftfreq(n)*n
        kr = np.fft.rfftfreq(n)*n
        kz, ky, kx = np.meshgrid(k, k, kr, indexing='ij')
        self.k = np.array([kx, ky, kz])
        self.k2 = np.sum(self.k*self.k, axis=0)
        self.inv_k2 = np.zeros_like(self.k2)
        np.divide(1., self.k2, out=self.inv_k2, where=self.k2 > 0)
        # Strict cutoff removes aliasing at the boundary of the 2/3 band.
        self.mask = (np.max(np.abs(self.k), axis=0) < n/3)
        self.axes = (-3, -2, -1)

    def fft(self, a):
        return sfft.rfftn(a, axes=self.axes, norm='forward', workers=self.workers)

    def ifft(self, h):
        return sfft.irfftn(h, s=(self.n,)*3, axes=self.axes,
                          norm='forward', workers=self.workers)

    def project(self, h):
        return (h-self.k*np.sum(self.k*h, axis=0)*self.inv_k2)*self.mask

    def initial(self, u):
        return self.project(self.fft(u))

    def curl_hat(self, h):
        kx, ky, kz = self.k
        return 1j*np.array([ky*h[2]-kz*h[1], kz*h[0]-kx*h[2], kx*h[1]-ky*h[0]])

    def rhs(self, h):
        u = self.ifft(h)
        w = self.ifft(self.curl_hat(h))
        cross = np.array([u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2],
                          u[0]*w[1]-u[1]*w[0]])
        return self.project(self.fft(cross))-self.nu*self.k2*h

    def advance(self, h, interval, substeps):
        dt = interval/substeps
        if dt*self.nu*float(self.k2[self.mask].max()) > 2.5:
            raise ValueError('NS viscous RK4 limit: increase --ns-substeps')
        u = self.ifft(h)
        if dt*float(np.max(np.sum(np.abs(u), axis=0)))/(2*np.pi/self.n) > 0.5:
            raise ValueError('NS advective CFL: increase --ns-substeps')
        for _ in range(substeps):
            k1 = self.rhs(h)
            k2 = self.rhs(h+0.5*dt*k1)
            k3 = self.rhs(h+0.5*dt*k2)
            k4 = self.rhs(h+dt*k3)
            h = self.project(h+dt/6*(k1+2*k2+2*k3+k4))
        return h


def on_grid(u, n):
    if u.shape[-1] == n:
        return u
    for axis in (-3, -2, -1):
        u = resample(u, n, axis=axis)
    return u.real


def diagnostics(u):
    dx = 2*np.pi/u.shape[-1]
    w = np.array(curl_3d_periodic(*u, dx, dx, dx))
    return dict(K=float(0.5*np.mean(np.sum(u*u, axis=0))),
                Z=float(0.5*np.mean(np.sum(w*w, axis=0))),
                Wmax=float(np.sqrt(np.sum(w*w, axis=0)).max()))


def rel_l2(a, b):
    return float(np.sqrt(np.sum((a-b)**2)/max(np.sum(b*b), 1.e-300)))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]


def new_directory(path):
    p = Path(path)
    if (p/'metadata.json').exists():
        raise FileExistsError(f'{p} already contains a run; choose a new --out directory')
    p.mkdir(parents=True, exist_ok=True)
    return p


def main_run(a):
    out = new_directory(a.out)
    # Diffusive grid scaling keeps the physical problem fixed when nx changes.
    # At nx=64 these values are exactly the supplied manuscript configuration.
    base_dx = 2*np.pi/64
    dx = 2*np.pi/a.nx
    dt = dx*dx/base_dx
    velocity_scale = dx/dt
    solver = AuditedD3Q19(QLBM3DParams(nx=a.nx, ny=a.nx, nz=a.nx, tau=a.tau))
    nu_ref = solver.nu*dx*dx/dt
    ns = SpectralNS3D(a.ns_nx or a.nx, nu_ref, a.workers)
    h = ns.initial(tg_velocity(ns.n, a.u0))
    f0, *_ = solver.initialize_tg_3d(a.u0/velocity_scale)
    fq, fb = f0.copy(), f0.copy()
    metadata = dict(nx=a.nx, steps=a.steps, dt=dt, final_time=a.steps*dt,
        U0_reference=a.u0, U0_lattice=a.u0/velocity_scale, tau=a.tau,
        nu_lattice=solver.nu, nu_reference=nu_ref, Re_TG=a.u0/nu_ref,
        velocity_scale=velocity_scale, ns_nx=ns.n, ns_substeps=a.ns_substeps,
        ns_dt=dt/a.ns_substeps, ns_method='Fourier incompressible NS, strict 2/3 dealiasing, velocity projection, classical RK4',
        initial_density='uniform 1, equilibrium populations',
        diagnostics='volume averages; same centred finite-difference curl on the LBM grid for all compared fields',
        same_input_scope='Both independently evolved trajectories, all nodes and 19 directions, every step',
        quantum_execution='deterministic explicit Q^T S Q; no quantum circuit execution or finite shots',
        python=sys.version, numpy=np.__version__, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_source_sha256=ORIGINAL_SOURCE_SHA256)
    write_json(out/'metadata.json', metadata)
    np.savez_compressed(out/'operator_data.npz', c=solver.c, Q=solver.Q, S=solver.relax)
    summary = dict(single_step_f_max_abs=0., trajectory_f_max_abs=0.,
                   orthogonality_max_abs=solver.orthogonality_error, minimum_population=float(f0.min()))
    rows = []
    (out/'snapshots').mkdir(exist_ok=True)
    for step in range(a.steps+1):
        single = 0.
        if step:
            qq, bq, e1 = solver.paired_updates(fq)
            qb, bb, e2 = solver.paired_updates(fb)
            # Periodic streaming is a permutation, so its infinity norm is unchanged.
            single = max(e1, e2)
            if single > summary['single_step_f_max_abs']:
                summary['single_step_f_max_abs'] = single
                diff = np.abs(qq-bq) if e1 >= e2 else np.abs(qb-bb)
                i, iz, iy, ix = map(int, np.unravel_index(np.argmax(diff), diff.shape))
                summary['single_step_maximum_location'] = dict(step=step, direction=i, ix=ix, iy=iy, iz=iz,
                    input_trajectory='QSRT' if e1 >= e2 else 'BGK')
            fq, fb = qq, bb
            del qb, bq
            h = ns.advance(h, dt, a.ns_substeps)
        rq, *qv = solver.f_to_macro(fq)
        rb, *bv = solver.f_to_macro(fb)
        uq, ub = np.array(qv)*velocity_scale, np.array(bv)*velocity_scale
        uns_native = ns.ifft(h)
        uns = on_grid(uns_native, a.nx)
        dq, db, dn = diagnostics(uq), diagnostics(ub), diagnostics(uns)
        trajectory = float(np.max(np.abs(fq-fb)))
        summary['trajectory_f_max_abs'] = max(summary['trajectory_f_max_abs'], trajectory)
        summary['minimum_population'] = min(summary['minimum_population'], float(fq.min()), float(fb.min()))
        row = dict(step=step, T=step*dt, single_step_f_max_abs=single, trajectory_f_max_abs=trajectory,
                   qsrt_ns_velocity_relative_l2=rel_l2(uq,uns))
        for prefix,d in [('qom',dq), ('bgk',db), ('ns',dn)]:
            row.update({prefix+'_'+k:v for k,v in d.items()})
        rows.append(row)
        if step % a.snapshot_stride == 0 or step == a.steps:
            np.savez_compressed(out/'snapshots'/f'snapshot_step_{step:06d}.npz',
                rho=rq, u=uq[0], v=uq[1], w=uq[2], ns_u=uns[0], ns_v=uns[1], ns_w=uns[2],
                physical_time=step*dt, step=step, dx=dx)
            if a.write_dat or a.legacy_plots:
                wx,wy,wz=curl_3d_periodic(*uq,dx,dx,dx); wm=np.sqrt(wx*wx+wy*wy+wz*wz)
                if a.write_dat:
                    write_tecplot_dat_3d(out/f'tg3d_step_{step:06d}.dat',solver.x,solver.y,solver.z,rq,*uq,wx,wy,wz,wm)
                if a.legacy_plots:
                    save_midplane_vorticity_slices(solver.x,solver.y,solver.z,wm,step,str(out/'slices'))
                    save_3d_vorticity_scatter(solver.x,solver.y,solver.z,wm,step,str(out/'scatter3d'))
            write_csv(out/'history.csv', rows)
            print(f'{step:4d}/{a.steps}: same-input={single:.3e}, trajectory={trajectory:.3e}, NS velocity={row["qsrt_ns_velocity_relative_l2"]:.3e}', flush=True)
    np.savez_compressed(out/'final_states.npz', qom=fq, bgk=fb, ns_velocity=uns_native)
    for key in ('K','Z','Wmax'):
        q0, n0 = rows[0]['qom_'+key], rows[0]['ns_'+key]
        summary['final_'+key+'_qom_normalised'] = rows[-1]['qom_'+key]/q0
        summary['final_'+key+'_ns_normalised'] = rows[-1]['ns_'+key]/n0
        summary['max_'+key+'_relative_difference_vs_ns'] = max(abs(r['qom_'+key]-r['ns_'+key])/abs(r['ns_'+key]) for r in rows)
    summary['final_velocity_relative_l2_vs_ns'] = rows[-1]['qsrt_ns_velocity_relative_l2']
    summary['maximum_velocity_relative_l2_vs_ns'] = max(r['qsrt_ns_velocity_relative_l2'] for r in rows)
    write_json(out/'summary.json', summary)
    write_csv(out/'history.csv', rows)
    print(json.dumps(summary, indent=2), flush=True)
    if not a.no_plots: plot_results(out)


def refine_run(a):
    baseline = Path(a.baseline)
    m = json.loads((baseline/'metadata.json').read_text(encoding='utf-8'))
    base_rows = read_csv(baseline/'history.csv')
    out = new_directory(a.out)
    ns = SpectralNS3D(a.ns_nx, m['nu_reference'], a.workers)
    h = ns.initial(tg_velocity(a.ns_nx,m['U0_reference']))
    write_json(out/'metadata.json', dict(baseline=str(baseline.resolve()), ns_nx=ns.n,
        ns_substeps=a.ns_substeps, dt=m['dt'], steps=m['steps'], nu_reference=m['nu_reference'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[]
    for step in range(m['steps']+1):
        if step: h=ns.advance(h,m['dt'],a.ns_substeps)
        velocity=on_grid(ns.ifft(h),m['nx'])
        d=diagnostics(velocity)
        row=dict(step=step,T=step*m['dt'],**d)
        for k in ('K','Z','Wmax'):
            row[k+'_relative_difference']=abs(d[k]-base_rows[step]['ns_'+k])/abs(base_rows[step]['ns_'+k])
        rows.append(row)
        if step%30==0 or step==m['steps']:
            print(f'NS {ns.n}^3 substeps={a.ns_substeps}: {step}/{m["steps"]}',flush=True)
    with np.load(baseline/'final_states.npz') as archive:
        old=on_grid(archive['ns_velocity'],m['nx'])
    summary=dict(final_velocity_relative_change=rel_l2(velocity,old))
    summary.update({'max_'+k+'_relative_change':max(r[k+'_relative_difference'] for r in rows) for k in ('K','Z','Wmax')})
    summary['comparison_grid']=m['nx']
    write_csv(out/'history.csv',rows); write_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


def paper_style():
    fonts={f.name for f in fm.fontManager.ttflist}
    plt.rcParams.update({'font.family':'Times New Roman' if 'Times New Roman' in fonts else 'DejaVu Serif',
        'mathtext.fontset':'stix','font.size':12,'axes.labelsize':14,'xtick.labelsize':11,
        'ytick.labelsize':11,'legend.fontsize':10,'axes.linewidth':1.1,'pdf.fonttype':42,
        'ps.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})


def plot_results(folder):
    folder=Path(folder); rows=read_csv(folder/'history.csv'); paper_style()
    t=np.array([r['T'] for r in rows]); figures=folder/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),layout='constrained')
    for ax,key,label,panel in zip(axes,('K','Z','Wmax'),
        (r'$K(T)/K(0)$',r'$\mathcal{Z}(T)/\mathcal{Z}(0)$',r'$\omega_{\max}(T)/\omega_{\max}(0)$'),'abc'):
        for prefix,color,style,name in [('qom','#2f5c9f','-','Deterministic QOM-LBM'),('ns','black','--','Independent NS')]:
            value=np.array([r[prefix+'_'+key] for r in rows]);ax.plot(t,value/value[0],style,color=color,lw=1.7,label=name)
        value=np.array([r['bgk_'+key] for r in rows]);stride=max(1,len(rows)//12)
        ax.plot(t[::stride],(value/value[0])[::stride],'o',mfc='none',mec='#c43c39',ms=4,label='Classical BGK-LBM')
        ax.set(xlabel=r'$T$',ylabel=label,xlim=(0,t[-1]));ax.text(.04,.06,f'({panel})',transform=ax.transAxes)
        ax.tick_params(which='both',top=True,right=True)
    axes[0].legend(frameon=False)
    for ext in ('pdf','png'):fig.savefig(figures/f'history_normalized_integral_quantities_NS.{ext}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained')
    for key,label,color in [('single_step_f_max_abs','Same-input update','#2f5c9f'),('trajectory_f_max_abs','Independent trajectories','#c43c39')]:
        v=np.array([r[key] for r in rows]);mask=v>0;axes[0].semilogy(t[mask],v[mask],color=color,label=label)
    axes[0].set(xlabel=r'$T$',ylabel=r'$E_{\infty}$');axes[0].legend(frameon=False)
    axes[1].plot(t,[r['qsrt_ns_velocity_relative_l2'] for r in rows],color='#2f5c9f')
    axes[1].set(xlabel=r'$T$',ylabel=r'$\|\mathbf{u}_{\mathrm{QOM}}-\mathbf{u}_{\mathrm{NS}}\|_2/\|\mathbf{u}_{\mathrm{NS}}\|_2$')
    for ax,panel in zip(axes,'ab'):
        ax.text(.45 if panel=='a' else .04,.9 if panel=='a' else .08,f'({panel})',transform=ax.transAxes);ax.tick_params(top=True,right=True)
    for ext in ('pdf','png'):fig.savefig(figures/f'TG3D_verification_errors.{ext}',dpi=220)
    plt.close(fig)


def check_solver():
    solver=AuditedD3Q19(QLBM3DParams(nx=8,ny=8,nz=8))
    f,*_=solver.initialize_tg_3d()
    for _ in range(4):f=solver.paired_updates(f)[0]
    q,b,err=solver.paired_updates(f)
    assert err<1.e-13
    # Independent analytic NS shear: nonlinear term vanishes, one exact decay rate.
    ns=SpectralNS3D(16,.01,1);coord=np.arange(16)*2*np.pi/16
    shear=np.zeros((3,16,16,16));shear[0]=.04*np.sin(coord)[None,:,None]
    h=ns.initial(shear)
    for _ in range(10):h=ns.advance(h,.1,2)
    shear_error=rel_l2(ns.ifft(h),shear*np.exp(-.01))
    assert shear_error<1.e-11,shear_error
    # Nonlinear TG: projected advection is nonzero but does no net energy work.
    u=tg_velocity(16,.04);h=ns.initial(u);rhs=ns.rhs(h);du=ns.ifft(rhs)
    omega=ns.ifft(ns.curl_hat(h));z=.5*np.mean(np.sum(omega**2,axis=0))
    balance=abs(float(np.mean(np.sum(u*du,axis=0)))+2*ns.nu*z)
    divergence=float(np.max(np.abs(np.sum(ns.k*h,axis=0))))
    nonlinear=float(np.max(np.abs(rhs+ns.nu*ns.k2*h)))
    assert balance<1.e-15 and divergence<1.e-14 and nonlinear>1.e-7
    resampling=rel_l2(on_grid(tg_velocity(24,.04),16),u)
    assert resampling<1.e-13
    # Preserve the original scalar-map dynamics in its physical subspace.
    original=solver.stream_periodic(solver.collide_qbgk_style(f))
    old_error=float(np.max(np.abs(q-original)))
    assert old_error<1.e-13
    print(json.dumps(dict(moment_orthogonality=solver.orthogonality_error,
        qsrt_bgk_same_input=err,original_scalar_map_difference=old_error,
        analytic_shear_relative_error=shear_error,NS_energy_balance_residual=balance,
        NS_divergence=divergence,NS_nonlinearity=nonlinear,spectral_resampling_error=resampling),indent=2))


def cli():
    parser=argparse.ArgumentParser(description='D3Q19 Taylor-Green vortex with a spectral NS reference')
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run')
    run.add_argument('--nx',type=int,default=64);run.add_argument('--steps',type=int,default=300)
    run.add_argument('--tau',type=float,default=.62);run.add_argument('--u0',type=float,default=.04)
    run.add_argument('--ns-nx',type=int);run.add_argument('--ns-substeps',type=int,default=2)
    run.add_argument('--workers',type=int,default=2);run.add_argument('--snapshot-stride',type=int,default=30)
    run.add_argument('--out',default='tg3d_r2');run.add_argument('--write-dat',action='store_true')
    run.add_argument('--legacy-plots',action='store_true');run.add_argument('--no-plots',action='store_true')
    ref=sub.add_parser('refine');ref.add_argument('--baseline',required=True)
    ref.add_argument('--ns-nx',type=int,required=True);ref.add_argument('--ns-substeps',type=int,required=True)
    ref.add_argument('--out',required=True);ref.add_argument('--workers',type=int,default=2)
    plot=sub.add_parser('plot');plot.add_argument('folder')
    sub.add_parser('check')
    args=parser.parse_args(sys.argv[1:] or ['run'])
    if args.command=='check':check_solver()
    elif args.command=='plot':plot_results(args.folder)
    elif args.command=='refine':
        if args.ns_nx<8 or args.ns_substeps<1:parser.error('NS grid >=8 and substeps >=1 required')
        refine_run(args)
    else:
        if args.nx<8 or args.nx%2 or args.steps<1 or args.snapshot_stride<1 or args.ns_substeps<1 or args.tau<=.5 or args.u0<=0:
            parser.error('Use an even grid >=8, positive steps/stride/substeps/U0 and tau>0.5')
        main_run(args)


if __name__=='__main__':
    cli()
