"""Periodic square obstacle with specular reflection. The deterministic comparison evolves QSRT, QMRT and a fluid reference. The finite-shot branch uses the single-rate BGK circuit and signed Aer readout."""

import numpy as np
import math
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift
import random
import os
import copy
import sys
import time
from scipy.optimize import root, fsolve
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import QFT, UnitaryGate
from qiskit_aer import AerSimulator
import pandas as pd


class square:

    def __init__(self, nx, ny, xmin=-1, xmax=1, ymin=-1, ymax=1):
        self.nx = nx# 定义网格大小
        self.ny = ny
        self.xmin = xmin# 物理范围
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.Lx = xmax - xmin
        self.Ly = ymax - ymin
        self.dx = (self.xmax - self.xmin) / nx
        self.dy = (self.ymax - self.ymin) / ny
        self.name = ''
        self.step = 1
        self.ex = []
        self.ey = []

    def __str__(self):
        return f'Square lattice with space grid: {self.nx}*{self.ny}'

    def print_vel(self, u, v, cs2):
        cs = np.sqrt(cs2)
        magnitude = np.sqrt(u ** 2 + v ** 2)
        max_magnitude = np.max(magnitude)
        print('Mach number is:', max_magnitude / np.sqrt(self.dx ** 2 + self.dy ** 2) / cs)

    def init_Gauss(self, vnx, vny, Gamma, sigma):# 初始化高斯涡速度场
        nx = self.nx
        ny = self.ny
        lx = self.xmax - self.xmin
        ly = self.ymax - self.ymin
        X = np.linspace(-1 + lx / nx, 1, nx)
        Y = np.linspace(-1 + ly / ny, 1, ny)
        x, y = np.meshgrid(X, Y)
        pi = np.pi
        x0 = vnx * lx / nx - 1 + 1.5 * lx / nx
        y0 = vny * ly / ny - 1 + 1.5 * ly / ny
        xx = x - x0
        yy = y - y0
        r = np.sqrt(xx ** 2 + yy ** 2)
        theta = np.arctan2(yy, xx)
        utheta = Gamma / 2 / pi / r * (1 - np.exp(-r ** 2 / 2 / sigma ** 2))
        v = utheta * np.cos(theta)
        u = -utheta * np.sin(theta)
        return (X, Y, u, v)

    def init_TG(self, gamma):# 初始化格林涡
        coef = gamma / 8
        ny = self.ny
        nx = self.nx
        u = np.zeros((self.ny, self.nx))
        v = np.zeros((self.ny, self.nx))
        for i in range(nx):
            for j in range(ny):
                x = self.xmin + self.Lx / self.nx * (i + 1)
                y = self.ymin + self.Ly / self.ny * (j + 1)
                u[j][i] = coef * math.sin(x) * math.cos(y)
                v[j][i] = -coef * math.sin(y) * math.cos(x)
        return (u, v)

    def Gauss_vortex(self, vnx, vny, Gamma, sigma):# 定义速度场
        ny = self.ny
        nx = self.nx
        pi = np.pi
        lx = self.xmax - self.xmin
        ly = self.ymax - self.ymin
        X = np.linspace(self.xmin + lx / nx, self.xmax, nx)
        Y = np.linspace(self.ymin + ly / ny, self.ymax, ny)
        x, y = np.meshgrid(X, Y)
        x0 = vnx * lx / nx + self.xmin + 1.5 * lx / nx
        y0 = vny * ly / ny + self.ymin + 1.5 * ly / ny
        xx = x - x0
        yy = y - y0
        r = np.sqrt(xx ** 2 + yy ** 2)
        return Gamma / 2 / pi / sigma ** 2 * np.exp(-r ** 2 / 2 / sigma ** 2)

    def cross_vortex(self, vnx, vny, amp, width):
        ny = self.ny
        nx = self.nx
        nnx = width / (self.xmax - self.xmin) * self.nx
        nny = width / (self.ymax - self.ymin) * self.ny
        vor = np.zeros((ny, nx))
        vor[:, round(vnx - 1 - nnx / 2):round(vnx - 1 + nnx / 2)] = amp
        vor[round(vny - 1 - nny / 2):round(vny - 1 + nny / 2), :] = amp
        return vor

    def vor_periodic(self, vor):
        fft_data = np.fft.fft2(vor)
        fft_data[0, 0] = 0
        return np.real(ifft2(fft_data))

    def vor_to_psi(self, vor):# 涡量转换到流线
        nx = self.nx
        ny = self.ny
        if vor.shape != (ny, nx):
            raise ValueError(f'Error: The size must be ({ny}, {nx}).')
        vor_filter = self.vor_periodic(vor)
        ny, nx = (self.ny, self.nx)
        kx = np.fft.fftfreq(nx, (self.xmax - self.xmin) / nx) * 2 * np.pi
        ky = np.fft.fftfreq(ny, (self.ymax - self.ymin) / ny) * 2 * np.pi
        kx, ky = np.meshgrid(kx, ky)
        k_squared = kx ** 2 + ky ** 2
        k_squared[0, 0] = 1
        psi_hat = fft2(vor_filter) / k_squared
        psi = np.real(ifft2(psi_hat))
        return psi

    def psi_to_vel(self, psi):# 流线到速度场
        nx = self.nx
        ny = self.ny
        dx = self.dx
        dy = self.dy
        if psi.shape != (ny, nx):
            raise ValueError(f'Error: The size must be ({ny}, {nx}).')
        u_ext = np.pad(psi, ((1, 1), (1, 1)), mode='wrap')
        v = -(u_ext[1:-1, 2:] - u_ext[1:-1, :-2]) / (2 * dx)
        u = (u_ext[2:, 1:-1] - u_ext[:-2, 1:-1]) / (2 * dy)
        return (u, v)

    def plot(self, vor, i=None, vmin=None, vmax=None, str='RdBu_r'):# 绘制云图
        nx = self.nx
        ny = self.ny
        lx = self.xmax - self.xmin
        ly = self.ymax - self.ymin
        if i is None:
            i = 0
        if vmin is None:
            vmin = np.min(vor)
        if vmax is None:
            vmax = np.max(vor)
        X = np.linspace(self.xmin + lx / nx, self.xmax, nx)
        Y = np.linspace(self.ymin + ly / ny, self.ymax, ny)
        x, y = np.meshgrid(X, Y)
        plt.figure(i)
        plt.pcolormesh(x, y, vor, cmap=str, vmin=vmin, vmax=vmax)
        plt.gca().set_aspect(1)
        plt.colorbar(label='Vorticity', shrink=0.9)
        plt.show()

    def streamline_plot(self, u, v):# 绘制流线
        nx = self.nx
        ny = self.ny
        speed = np.sqrt(u ** 2 + v ** 2)
        lx = self.xmax - self.xmin
        ly = self.ymax - self.ymin
        X = np.linspace(-1 + lx / nx, 1, nx)
        Y = np.linspace(-1 + ly / ny, 1, ny)
        x, y = np.meshgrid(X, Y)
        plt.figure()
        strm = plt.streamplot(X, Y, u, v, color=speed, cmap='viridis')
        plt.colorbar(strm.lines)
        plt.gca().set_aspect(1)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Streamline Plot')
        plt.show()

    def gaussian_filter(self, data, cutoff):
        self.plot(data)
        fft_data = np.fft.fftshift(np.fft.fft2(data))
        x = np.linspace(-0.5, 0.5, self.ny)
        y = np.linspace(-0.5, 0.5, self.nx)
        X, Y = np.meshgrid(x, y)
        d = np.sqrt(X ** 2 + Y ** 2)
        filter_ = np.exp(-d ** 2 / (2 * cutoff ** 2))
        filtered_fft_data = fft_data * filter_
        return np.real(np.fft.ifft2(np.fft.ifftshift(filtered_fft_data)))

    def poisson_solver_fft(self, w):
        ny, nx = (self.ny, self.nx)
        kx = np.fft.fftfreq(nx).reshape(1, nx)
        ky = np.fft.fftfreq(ny).reshape(ny, 1)
        kx, ky = np.meshgrid(kx, ky)
        k_squared = kx ** 2 + ky ** 2
        k_squared[0, 0] = 1
        psi_hat = fft2(w) / -k_squared
        psi_hat[0, 0] = 0
        psi = np.real(ifft2(psi_hat))
        return psi

    def vorticity(self, u, v):# 速度场
        nx = self.nx
        ny = self.ny
        dx = self.dx
        dy = self.dy
        if u.shape != (ny, nx) or v.shape != (ny, nx):
            raise ValueError(f'Error: The size of u and v must be ({ny}, {nx}). Got u: {u.shape}, v: {v.shape}')
        u_ext = np.pad(u, ((1, 1), (1, 1)), mode='wrap')
        v_ext = np.pad(v, ((1, 1), (1, 1)), mode='wrap')
        dvdx = (v_ext[:, 2:] - v_ext[:, :-2]) / (2 * dx)
        dudy = (u_ext[2:, :] - u_ext[:-2, :]) / (2 * dy)
        vorticity = dvdx[1:-1, :] - dudy[:, 1:-1]
        return vorticity


    def _get_xy_mesh(self):
        X1d = np.linspace(self.xmin + self.dx, self.xmax, self.nx)
        Y1d = np.linspace(self.ymin + self.dy, self.ymax, self.ny)
        X, Y = np.meshgrid(X1d, Y1d)
        return X, Y

    def write_tecplot_dat(self, filepath, variables_dict, zone_title=None):
        """
        通用 Tecplot ASCII dat 导出函数
        variables_dict 例如:
        {
            "rho": rho,
            "u": u,
            "v": v,
            "vor": vor
        }
        所有变量 shape 必须为 (ny, nx)
        """
        if zone_title is None:
            zone_title = "FlowField"

        X, Y = self._get_xy_mesh()

        for key, val in variables_dict.items():
            if np.asarray(val).shape != (self.ny, self.nx):
                raise ValueError(
                    f"Variable '{key}' shape must be ({self.ny}, {self.nx}), "
                    f"got {np.asarray(val).shape}"
                )

        var_names = ['X', 'Y'] + list(variables_dict.keys())

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('TITLE = "LBM / QLBM Export"\n')
            f.write('VARIABLES = ' + ', '.join([f'"{name}"' for name in var_names]) + '\n')
            f.write(f'ZONE T="{zone_title}", I={self.nx}, J={self.ny}, F=POINT\n')

            for j in range(self.ny):
                for i in range(self.nx):
                    row = [X[j, i], Y[j, i]]
                    for key in variables_dict.keys():
                        row.append(variables_dict[key][j, i])
                    f.write(' '.join([f'{float(v):.12e}' for v in row]) + '\n')

    def export_flow_field_dat(self, filepath, rho=None, u=None, v=None, vor=None, zone_title="FlowField"):
        variables = {}
        if rho is not None:
            variables["rho"] = rho
        if u is not None:
            variables["u"] = u
        if v is not None:
            variables["v"] = v
        if vor is not None:
            variables["vor"] = vor

        if len(variables) == 0:
            raise ValueError("At least one field must be provided.")

        self.write_tecplot_dat(filepath=filepath, variables_dict=variables, zone_title=zone_title)

    def write_scalar(self, vor, time, basename):
        """
        原 write_scalar 改为 Tecplot dat
        """
        name = self.name
        filename = basename + str(time) + name + '.dat'
        self.write_tecplot_dat(
            filepath=filename,
            variables_dict={"vor": vor},
            zone_title=f"{basename}_{time}"
        )

    def write_file(self, vor, rho, time, name1=None, name2=None):
        """
        原 write_file 改为 Tecplot dat
        这里把 vor 和 rho 放到同一个 dat 文件里，Tecplot 更方便读取
        """
        name = self.name
        if name1 is None:
            name1 = 'vor'
        if name2 is None:
            name2 = 'rho'

        filename = f"{name1}_{name2}_{time}{name}.dat"
        self.write_tecplot_dat(
            filepath=filename,
            variables_dict={
                "vor": vor,
                "rho": rho
            },
            zone_title=f"{name1}_{name2}_{time}"
        )


class D2Q9(square):

    def __init__(self, nx, ny, xmin=None, xmax=None, ymin=None, ymax=None):
        super().__init__(nx, ny, xmin=xmin if xmin is not None else -1, xmax=xmax if xmax is not None else 1, ymin=ymin if ymin is not None else -1, ymax=ymax if ymax is not None else 1)
        self.step = 1
        self.cs2 = 1 / 3# 格子速度
        self.Re = 10
        self.ex = [0, 1, 0, -1, 0, 1, -1, -1, 1]# x方向速度
        self.ey = [0, 0, 1, 0, -1, 1, 1, -1, -1]# y方向速度
        self.ex = np.array(self.ex, dtype=float)
        self.ey = np.array(self.ey, dtype=float)
        self.ea2 = [0, 1, 1, 1, 1, 2, 2, 2, 2]
        t0 = 4 / 9# i=0
        t1 = 1 / 9# i=1,2,3,4
        t2 = 1 / 36# i=5,6,7,8
        self.w = [t0, t1, t1, t1, t1, t2, t2, t2, t2]# 平衡态权重w
        # === 正交矩基变换 Q：用于矩空间谱分解 / 量子 Givens-去相干 BGK ===
        self.Q = self._orthogonal_Q_d2q9()  # 9x9 正交矩阵（行向量为正交基）
        self.QT = self.Q.T
        self.cons_idx = (0, 1, 2)
        self.noncons_idx = (3, 4, 5, 6, 7, 8)# 与环境纠缠的x阶矩
        # D2Q9.__init__ 末尾加上：给默认 Re 对应的 tau/omega
        self.set_viscosity(Re=self.Re)


    def set_viscosity(self, Re=None):
        """
        Keep omega / nu and MRT relax_rates synchronized.
        """
        # 调父类
        if Re is None:
            Re = self.Re if hasattr(self, "Re") else 10.0
        self.nu = 1.0 / Re
        self.tau = 0.5 + self.nu / self.cs2
        self.omega = 1.0 / self.tau
        self.tau_p = self.tau
        self.lambda_trt = 1.0 / 4.0
        self.tau_m = self.lambda_trt / (self.tau_p - 0.5) + 0.5
        self.omega_p = 1.0 / self.tau_p
        self.omega_m = 1.0 / self.tau_m

        # 关键：让 MRT 默认严格退化成 BGK
        if hasattr(self, "noncons_idx"):
            self.relax_rates = {k: float(self.omega) for k in self.noncons_idx}

        # 清缓存
        if hasattr(self, "_invalidate_mrt_cache"):
            self._invalidate_mrt_cache()
        self._T_amp = None
        self._T_amp_omega = None

    # ---------------- 正交矩基（Orthogonal Moment Basis）工具 ----------------
    @staticmethod
    def _orthogonal_Q_d2q9() -> np.ndarray:
        """D2Q9 的一组常用正交归一矩基 Q（9×9，行向量为正交基）.
        满足 Q @ Q.T = I, 因此 Q^{-1} = Q^T。
        该 Q 对应将速度基 f 映射到正交矩基 \tilde m = Q f。
        """
        Q = np.zeros((9, 9), dtype=float)

        Q[0] = (1/3)*np.array([1,1,1,1,1,1,1,1,1], dtype=float)
        Q[1] = (1/math.sqrt(6))*np.array([0,1,0,-1,0,1,-1,-1,1], dtype=float)
        Q[2] = (1/math.sqrt(6))*np.array([0,0,1,0,-1,1,1,-1,-1], dtype=float)

        Q[3] = (1/6)*np.array([-4,-1,-1,-1,-1,2,2,2,2], dtype=float)
        Q[4] = (1/6)*np.array([4,-2,-2,-2,-2,1,1,1,1], dtype=float)

        Q[5] = (1/math.sqrt(3))*np.array([0,-1,0,1,0,0.5,-0.5,-0.5,0.5], dtype=float)
        Q[6] = (1/math.sqrt(3))*np.array([0,0,-1,0,1,0.5,0.5,-0.5,-0.5], dtype=float)

        Q[7] = 0.5*np.array([0,1,-1,1,-1,0,0,0,0], dtype=float)
        Q[8] = 0.5*np.array([0,0,0,0,0,1,-1,1,-1], dtype=float)

        # 自检：确保正交
        err = np.linalg.norm(Q @ Q.T - np.eye(9))
        if err > 1e-10:
            raise RuntimeError(f"Q 非正交：||Q Q^T - I|| = {err}")
        return Q

    def f_to_orth(self, f: np.ndarray) -> np.ndarray:
        """速度基 -> 正交矩基：mtilde[a,x,y] = sum_b Q[a,b] f[b,x,y]"""
        return np.einsum('ab,bxy->axy', self.Q, f, optimize=True)

    def orth_to_f(self, mtilde: np.ndarray) -> np.ndarray:
        """正交矩基 -> 速度基：f[a,x,y] = sum_b Q^T[a,b] mtilde[b,x,y]"""
        return np.einsum('ab,bxy->axy', self.QT, mtilde, optimize=True)

    @staticmethod
    def theta_from_omega(omega: float) -> float:
        """由 BGK 松弛率 omega 得到 Givens 旋转角 θ：
        依据谱匹配 cos(2θ) = 1 - omega  =>  θ = 1/2 arccos(1-omega)。
        """
        w = max(0.0, min(2.0, float(omega)))
        return 0.5 * math.acos(1.0 - w)

    def collide_BGK_orth_classic(self, f: np.ndarray, feq: np.ndarray) -> np.ndarray:
        """经典“正交矩空间 BGK”（已用于 TG 验证）：
        仅对 delta=f-feq 的非守恒模态统一收缩 (1-omega)，守恒模态保持不变。
        """
        delta = f - feq
        dtilde = self.f_to_orth(delta)

        lam = 1.0 - self.omega
        for k in self.noncons_idx:
            dtilde[k, :, :] *= lam

        return feq + self.orth_to_f(dtilde)


    def check_array(self, a, lo=0.0, hi=1.0, eps=1e-12):
        np.clip(a, lo+eps, hi-eps, out=a)


    def get_equil(self, rho, u, v):
        feq = np.zeros((9, self.ny, self.nx))# 网格点离散分布函数
        cdot = np.zeros((9, self.ny, self.nx))# 网格点速度
        w = self.w
        ex = self.ex# x方向速度
        ey = self.ey# y方向速度
        cs2 = self.cs2
        for i in range(9):
            cdot[i, :, :] = ex[i] * u + ey[i] * v
            feq[i, :, :] = rho * w[i] * (1 + cdot[i, :, :] / cs2 + cdot[i, :, :] * cdot[i, :, :] / 2 / cs2 ** 2 - (u * u + v * v) / 2 / cs2)
            self.check_array(feq[i, :, :], lo=0.0, hi=1.0, eps=1e-12)
        return feq

    def macro_to_f_LGA(self, rho, u, v, epsilon):# LGA下的分布函数处理
        ex = self.ex
        ey = self.ey
        ea2 = self.ea2
        alpha1 = 1 / (1 - epsilon)
        gamma1 = (1 - 3 * epsilon) / 4 / epsilon ** 2 / (1 - epsilon)
        beta0 = -1 / epsilon
        beta1 = (3 * epsilon - 1) / 4 / epsilon ** 3
        d0 = rho * (1 - epsilon) ** 2
        d1 = rho / 2 * (1 - epsilon) * epsilon
        d2 = rho / 4 * epsilon ** 2
        f = np.zeros((9, self.ny, self.nx))
        cdot = np.zeros((9, self.ny, self.nx))
        # 求D2Q9的离散点分布函数
        for i in range(9):
            cdot[i, :, :] = ex[i] * u + ey[i] * v
        d = d0
        for i in range(0, 1):
            f[i, :, :] = d - d * (1 - d) * beta0 * cdot[i, :, :] - d * (1 - d) * (alpha1 + gamma1 * ea2[i]) * (u ** 2 + v ** 2) + d / 2 * (1 - d) * (1 - 2 * d) * beta0 ** 2 * cdot[i, :, :] ** 2
        d = d1
        for i in range(1, 5):
            f[i, :, :] = d - d * (1 - d) * beta0 * cdot[i, :, :] - d * (1 - d) * (alpha1 + gamma1 * ea2[i]) * (u ** 2 + v ** 2) + d / 2 * (1 - d) * (1 - 2 * d) * beta0 ** 2 * cdot[i, :, :] ** 2
        d = d2
        for i in range(5, 9):
            f[i, :, :] = d - d * (1 - d) * beta0 * cdot[i, :, :] - d * (1 - d) * (alpha1 + gamma1 * ea2[i]) * (u ** 2 + v ** 2) + d / 2 * (1 - d) * (1 - 2 * d) * beta0 ** 2 * cdot[i, :, :] ** 2
        self.check_array(f)
        return f

    def macro_to_f_exact(self, rhoall, uall, vall, epsilonall):# 基于Fermi-Dirac分布的平衡态分布
        ex = self.ex
        ey = self.ey
        ea2 = self.ea2
        nx = self.nx
        ny = self.ny
        feq = np.zeros([9, ny, nx])# 最终的平衡态分布函数
        for jy in range(ny):
            for ix in range(nx):
                # 获取当前格点的宏观量
                rho = rhoall[jy, ix]
                u = uall[jy, ix]
                v = vall[jy, ix]
                epsilon = epsilonall[jy, ix]

                def equations(vars):
                    alpha, beta, gamma = vars# 待求解的参数
                    f = np.zeros(9)# 储存当前的fi
                    for i in range(9):
                        cdot = ex[i] * u + ey[i] * v# 二维的ei*u
                        f[i] = 1 / (1 + np.exp(alpha + beta * cdot + gamma * ea2[i]))# 基于狄拉克的分布函数公式
                    # 分布函数需满足宏观方程守恒
                    eq1 = np.sum(f) - rho# 质量守恒
                    eq2 = np.dot(f, ex) - rho * u# x方向动量守恒
                    eq3 = np.dot(f, ey) - rho * v# y方向动量守恒
                    return [eq1, eq2, eq3]
                # 给予alpha beta和gamma初始猜测
                initial_guess = [1 / (1 - epsilon), -1 / epsilon, (1 - 3 * epsilon) / 4 / epsilon ** 2 / (1 - epsilon)]
                [alpha, beta, gamma] = fsolve(equations, initial_guess)
                for i in range(9):
                    cdot = ex[i] * u + ey[i] * v# 求ei*u
                    feq[i, jy, ix] = 1 / (1 + np.exp(alpha + beta * cdot + gamma * ea2[i]))# 平衡态分布函数
        return feq

    def f_to_macro_thermal(self, f):# 宏观量表达
        rho = np.sum(f, axis=0)
        u = np.zeros((self.ny, self.nx))
        v = np.zeros((self.ny, self.nx))
        epsilon = np.zeros((self.ny, self.nx))
        for i in range(9):
            u += self.ex[i] * f[i, :, :]
            v += self.ey[i] * f[i, :, :]
        u = u / rho
        v = v / rho
        for i in range(9):
            epsilon += ((self.ex[i] - u) ** 2 + (self.ey[i] - v) ** 2) * f[i, :, :] / 2# 动能量
        return (rho, u, v, epsilon)

    def f_to_macro(self, f):
        rho = np.sum(f, axis=0)
        u = np.zeros((self.ny, self.nx))
        v = np.zeros((self.ny, self.nx))
        for i in range(9):
            u += self.ex[i] * f[i, :, :]
            v += self.ey[i] * f[i, :, :]
        u = u / rho
        v = v / rho
        return (rho, u, v)

    def convect(self, f):# streaming步骤，重点
        for i in range(1, 9):# 静止粒子不迁移
            f[i, :, :] = copy.deepcopy(np.roll(f[i, :, :], shift=self.step * self.ex[i], axis=1))# 周期性边界条件？
            f[i, :, :] = copy.deepcopy(np.roll(f[i, :, :], shift=self.step * self.ey[i], axis=0))
        return f

    def collide_ORT(self, f, feq):# 碰撞步骤——单松弛时间
        ff = np.zeros((9, self.ny, self.nx))
        om_p = self.omega
        for i in range(9):
            ff[i, :, :] = (1.0 - om_p) * f[i, :, :] + om_p * feq[i, :, :]# BGK模型
        return ff

    def collide_TRT(self, f, feq):# 碰撞步骤——双松弛时间
        om_p = self.omega_p
        om_m = self.omega_m
        ns = [0, 2, 1, 4, 3, 6, 5, 8, 7]# 反向速度
        g_up = np.zeros((9, self.ny, self.nx))
        for q in range(1, 9):
            qb = ns[q]
            g_up[q, :, :] = (1.0 - 0.5 * (om_p + om_m)) * f[q, :, :] - 0.5 * (om_p - om_m) * f[qb, :, :] + 0.5 * (om_p + om_m) * feq[q, :, :] + 0.5 * (om_p - om_m) * feq[qb, :, :]
        g_up[0, :, :] = (1.0 - om_p) * f[0, :, :] + om_p * feq[0, :, :]
        return g_up


    def collide_LGA(self, f, coll_coef_list):# 各种碰撞模型
        ff = f
        i1 = 1
        i2 = 3
        i3 = 2
        i4 = 4
        t1, t2 = (x * coll_coef_list[0] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 5
        i2 = 7
        i3 = 6
        i4 = 8
        t1, t2 = (x * coll_coef_list[1] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 5
        i3 = 1
        i4 = 2
        t1, t2 = (x * coll_coef_list[2] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 6
        i3 = 2
        i4 = 3
        t1, t2 = (x * coll_coef_list[2] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 7
        i3 = 3
        i4 = 4
        t1, t2 = (x * coll_coef_list[2] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 8
        i3 = 4
        i4 = 1
        t1, t2 = (x * coll_coef_list[2] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 4
        i2 = 5
        i3 = 8
        i4 = 2
        t1, t2 = (x * coll_coef_list[3] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 1
        i2 = 6
        i3 = 5
        i4 = 3
        t1, t2 = (x * coll_coef_list[3] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 2
        i2 = 7
        i3 = 6
        i4 = 4
        t1, t2 = (x * coll_coef_list[3] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 3
        i2 = 8
        i3 = 7
        i4 = 1
        t1, t2 = (x * coll_coef_list[3] for x in self.f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        return ff

    def collide_LGA_commute(self):
        self.f[1, :, :], self.f[3, :, :], self.f[2, :, :], self.f[4, :, :] = copy.deepcopy(self.HPP_coll(self.f[1, :, :], self.f[3, :, :], self.f[2, :, :], self.f[4, :, :]))
        self.f[5, :, :], self.f[7, :, :], self.f[6, :, :], self.f[8, :, :] = copy.deepcopy(self.HPP_coll(self.f[5, :, :], self.f[7, :, :], self.f[6, :, :], self.f[8, :, :]))
        quadrant = [1, 2, 3, 4]
        random.shuffle(quadrant)
        for i in quadrant:
            self.f[0, :, :], self.f[i + 4, :, :], self.f[i, :, :], self.f[i % 4 + 1, :, :] = copy.deepcopy(self.HPP_coll(self.f[0, :, :], self.f[i + 4, :, :], self.f[i, :, :], self.f[i % 4 + 1, :, :]))
        quadrant = [1, 2, 3, 4]
        random.shuffle(quadrant)
        for i in quadrant:
            self.f[(i - 2) % 4 + 1, :, :], self.f[i + 4, :, :], self.f[i, :, :], self.f[(i - 2) % 4 + 5, :, :] = copy.deepcopy(self.HPP_coll(self.f[(i - 2) % 4 + 1, :, :], self.f[i + 4, :, :], self.f[i, :, :], self.f[(i - 2) % 4 + 5, :, :]))

    def HPP_coll(self, a, b, c, d):
        if a.shape != b.shape or b.shape != c.shape or c.shape != d.shape:
            raise ValueError(f'HPP dimension Error')
        self.check_array(a)
        self.check_array(b)
        self.check_array(c)
        self.check_array(d)
        fp = a * b * (1 - c) * (1 - d)
        fr = (1 - a) * (1 - b) * c * d
        a = a - fp + fr
        b = b - fp + fr
        c = c + fp - fr
        d = d + fp - fr
        return (a, b, c, d)

    def f_H(self, A):# Kullback-Leibler散度
        f = A.reshape(9, self.ny, self.nx)
        H = np.zeros([self.ny, self.nx])
        w = self.w
        for i in range(9):
            H = H - f[i, :, :] * np.log(f[i, :, :] / w[i])
        return H

    def f_H1(self, A):# 费米-狄拉克熵
        f = A.reshape(9, self.ny, self.nx)
        H = np.zeros([self.ny, self.nx])
        w = self.w
        for i in range(9):
            H = H - f[i, :, :] * np.log(f[i, :, :]) - (1 - f[i, :, :]) * np.log(1 - f[i, :, :])
        return H

    def config_H(self, A):# 构型熵
        config = A.reshape(512, self.ny * self.nx)
        H = np.zeros([self.ny * self.nx])
        for i in range(512):
            H = H - config[i, :] * np.log(config[i, :])
        return H


    @staticmethod
    def f_HPP(f, i1, i2, i3, i4):
        a = f[i1]
        b = f[i2]
        c = f[i3]
        d = f[i4]
        fp = a*b*(1-c)*(1-d)
        fr = (1-a)*(1-b)*c*d
        return fp, fr


# 模拟过程与QBGK参数保持一致

def plot_uv_contours(u, v, xmin=-np.pi, xmax=np.pi, ymin=-np.pi, ymax=np.pi,
                     Re=100, t_label=None, n_levels=12, cmap='cividis'):

    ny, nx = u.shape
    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    X, Y = np.meshgrid(x, y)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)

    for ax, field, title in zip(axs, (u, v), ('u-velocity', 'v-velocity')):
        # 彩色等值面
        cf = ax.contourf(X, Y, field, levels=n_levels, cmap=cmap)

        cs = ax.contour(X, Y, field, levels=n_levels, colors='k', linewidths=0.6, linestyles='dashed')
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.2f")
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.set_title(title)


        cbar = fig.colorbar(cf, ax=ax, shrink=0.9)
        cbar.set_label('magnitude')

    # 总标题
    sup = f"Taylor–Green vortex, Re={Re}"
    if t_label is not None:
        sup += f", t={t_label}"
    fig.suptitle(sup, fontsize=12, y=1.02)

    plt.show()


def build_physically_constrained_orthogonal_basis_d2q9():
    """
    基于标准 D2Q9 物理矩集合构造“有物理约束”的正交矩基。

    物理矩顺序采用：
        rho, jx, jy, e, eps, qx, qy, pxx, pxy

    返回：
        Q_phys: 9x9 正交矩阵，行向量为正交基
        row_names: 对应每一行的物理名称
    """
    # 标准 D2Q9 速度
    ex = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=float)
    ey = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=float)
    e2 = ex**2 + ey**2

    # 标准物理矩原型
    raw_rows = [
        np.array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float),          # rho
        ex.copy(),                                                   # jx
        ey.copy(),                                                   # jy
        -4.0 + 3.0 * e2,                                            # e
        4.0 - 10.5 * e2 + 4.5 * e2**2,                              # eps
        (-2.0 + 3.0 * e2) * ex,                                     # qx
        (-2.0 + 3.0 * e2) * ey,                                     # qy
        ex**2 - ey**2,                                              # pxx
        ex * ey,                                                    # pxy
    ]
    row_names = ["rho", "jx", "jy", "e", "eps", "qx", "qy", "pxx", "pxy"]

    # 先固定前三个守恒模态，再对后六个做正交化
    basis = []
    for vec in raw_rows:
        v = vec.astype(float).copy()
        for b in basis:
            v -= np.dot(v, b) * b
        nrm = np.linalg.norm(v)
        if nrm < 1.0e-12:
            raise RuntimeError("Physical moment basis became linearly dependent during orthogonalization.")
        basis.append(v / nrm)

    Q_phys = np.vstack(basis)

    # 自检
    err = np.linalg.norm(Q_phys @ Q_phys.T - np.eye(9))
    if err > 1.0e-10:
        raise RuntimeError(f"Q_phys is not orthogonal: ||Q Q^T - I|| = {err:.6e}")

    return Q_phys, row_names


@dataclass
class QLBMParams:
    nx: int = 16
    ny: int = 16
    ex: Tuple[int, ...] = (0, 1, 0, -1, 0,  1, -1, -1, 1)
    ey: Tuple[int, ...] = (0, 0, 1,  0, -1, 1,  1, -1, -1)
    tau: float = 0.8
    seed: int = 42
    xmin: float = -1.0
    xmax: float =  1.0
    ymin: float = -1.0
    ymax: float =  1.0


# 矩基构造函数
def build_mrt_basis_from_wu_shao_d2q9():
    """
    按 Wu & Shao 文献中的 MRT 矩变量顺序构造 D2Q9 矩基：
        [rho, e, eps, jx, qx, jy, qy, pxx, pxy]

    返回：
        M_raw   : 文献口径的原始矩阵（非正交）
        Qm      : 对 M_raw 的行向量按顺序 Gram-Schmidt 正交化得到的正交矩阵
        row_names
    """
    ex = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=float)
    ey = np.array([0, 0, 1,  0, -1, 1,  1, -1, -1], dtype=float)
    e2 = ex**2 + ey**2

    raw_rows = [
        np.array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float),          # rho
        -4.0 + 3.0 * e2,                                            # e
        4.0 - 10.5 * e2 + 4.5 * e2**2,                              # eps
        ex.copy(),                                                  # jx
        (-2.0 + 3.0 * e2) * ex,                                     # qx
        ey.copy(),                                                  # jy
        (-2.0 + 3.0 * e2) * ey,                                     # qy
        ex**2 - ey**2,                                              # pxx
        ex * ey,                                                    # pxy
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
            raise RuntimeError("MRT basis degenerates during orthogonalization.")
        basis.append(v / nrm)

    Qm = np.vstack(basis)

    err = np.linalg.norm(Qm @ Qm.T - np.eye(9))
    if err > 1.0e-10:
        raise RuntimeError(f"Orthogonalized MRT basis is not orthogonal: err={err:.6e}")

    return M_raw, Qm, row_names


class QuantumLBMUnary(D2Q9):
    """
    最小净化版：
    - 只保留确定性 T_amp 路线
    - 不保留 MC 采样 / enforce / 测量版 qLBM
    - 用于验证：
        1) U_Q 是否正确
        2) T_amp 是否接近 Tc = Q^T Lambda Q
        3) 用 T_amp 做确定性 BGK 算例
    """

    def __init__(self, params: QLBMParams):
        self.p = params

        self.nx = params.nx
        self.ny = params.ny
        self.nqx = int(math.log2(self.nx))
        self.nqy = int(math.log2(self.ny))
        self.xmin = params.xmin
        self.xmax = params.xmax
        self.ymin = params.ymin
        self.ymax = params.ymax

        self.Lx = self.xmax - self.xmin
        self.Ly = self.ymax - self.ymin
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny

        self.ex = np.array(params.ex, dtype=float)
        self.ey = np.array(params.ey, dtype=float)
        self.ex_int = np.array(self.ex, dtype = int)
        self.ey_int = np.array(self.ey, dtype = int)

        self.cs2 = 1.0 / 3.0
        self.tau = float(params.tau)
        self.omega = 1.0 / self.tau
        self.nu = self.cs2 * (self.tau - 0.5)

        # D2Q9 weights
        self.w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36], dtype=float)

        # orthogonal basis Q
        self.Q = self._orthogonal_Q_d2q9()
        self.Q_so = self._make_special_orthogonal(self.Q)
        self.QT = self.Q.T
        self.QT_so = self.Q_so.T

        # conserved / nonconserved mode indices
        self.cons_idx = (0, 1, 2)
        self.noncons_idx = (3, 4, 5, 6, 7, 8)

        # MRT relaxation rates: default to BGK-equivalent setting
        self.relax_rates = {k: float(self.omega) for k in self.noncons_idx}

        # caches
        self._UQ_ops = None
        self._T_amp = None
        self._T_amp_omega = None
        self._T_mrt = None
        self._T_mrt_signature = None

    # 辅助函数
    def _mcx_safe(self, qc: QuantumCircuit, controls, target):
        """
        A small wrapper for multi-controlled X.
        """
        controls = list(controls)
        if len(controls) == 0:
            qc.x(target)
        elif len(controls) == 1:
            qc.cx(controls[0], target)
        else:
            qc.mcx(controls, target)


    def _controlled_increment_register(self, qc: QuantumCircuit, ctrl, qreg):
        """
        Controlled in-place +1 on little-endian binary register qreg.
        qreg[0] is the least significant bit.
        """
        n = len(qreg)
        qc.cx(ctrl, qreg[0])
        for k in range(1, n):
            controls = [ctrl] + [qreg[j] for j in range(k)]
            self._mcx_safe(qc, controls, qreg[k])


    def _controlled_decrement_register(self, qc: QuantumCircuit, ctrl, qreg):
        """
        Controlled in-place -1 on little-endian binary register qreg.
        Uses complement trick.
        """
        for qb in qreg:
            qc.x(qb)
        self._controlled_increment_register(qc, ctrl, qreg)
        for qb in qreg:
            qc.x(qb)


    def _apply_open_control_pattern(self, qc: QuantumCircuit, qreg, value: int):
        """
        Turn a basis-state test with open controls into all-1 controls
        by flipping qubits whose target bit is 0.
        """
        for b, qb in enumerate(qreg):
            if ((value >> b) & 1) == 0:
                qc.x(qb)


    def _undo_open_control_pattern(self, qc: QuantumCircuit, qreg, value: int):
        """
        Undo _apply_open_control_pattern.
        """
        self._apply_open_control_pattern(qc, qreg, value)


    def _controlled_swap_two_dir_bits(self, qc: QuantumCircuit, controls, qA, qB):
        """
        Multi-controlled SWAP between two unary direction qubits.
        Decompose into 3 controlled-X style updates.
        """
        controls = list(controls)

        # cswap(a,b) implemented via:
        # b ^= a
        # a ^= b
        # b ^= a
        qc.cx(qA, qB)
        self._mcx_safe(qc, controls + [qB], qA)
        qc.cx(qA, qB)
        self._mcx_safe(qc, controls + [qA], qB)
        qc.cx(qA, qB)


    def _find_dir_index(self, ex_val: int, ey_val: int) -> int:
        """
        Find D2Q9 direction index i such that (ex_i, ey_i) = (ex_val, ey_val).
        """
        for i in range(9):
            if int(self.ex_int[i]) == int(ex_val) and int(self.ey_int[i]) == int(ey_val):
                return i
        raise ValueError(f"No D2Q9 direction found for (ex,ey)=({ex_val},{ey_val})")


    # Basic LBM utilities


    def check_array_positive(self, a, lo=0.0, eps=1e-14):
        """只保正，不裁剪上界。"""
        np.clip(a, lo + eps, None, out=a)

    def get_equil(self, rho: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        D2Q9 equilibrium, shape output: (9, ny, nx)
        """
        feq = np.zeros((9, self.ny, self.nx), dtype=float)
        for i in range(9):
            eu = self.ex[i] * u + self.ey[i] * v
            feq[i] = rho * self.w[i] * (
                1.0
                + eu / self.cs2
                + 0.5 * (eu * eu) / (self.cs2 * self.cs2)
                - 0.5 * (u * u + v * v) / self.cs2
            )
        self.check_array_positive(feq)
        return feq

    def f_to_macro(self, f: np.ndarray):
        rho = np.sum(f, axis=0)
        rho = np.maximum(rho, 1e-14)
        u = np.sum(f * self.ex[:, None, None], axis=0) / rho
        v = np.sum(f * self.ey[:, None, None], axis=0) / rho
        return rho, u, v

    def convect(self, f: np.ndarray, step: int = 1) -> np.ndarray:
        """
        Classical periodic streaming
        """
        f_next = f.copy()
        for i in range(1, 9):
            sx = int(step) * int(self.ex[i])
            sy = int(step) * int(self.ey[i])
            fi = f[i]
            fi = np.roll(fi, shift=sy, axis=0)
            fi = np.roll(fi, shift=sx, axis=1)
            f_next[i] = fi
        return f_next

    # 迁移函数
    def build_transport_circuit(self) -> QuantumCircuit:
        """
        Periodic quantum transport:
            |i>|x>|y> -> |i>|x+ex_i>|y+ey_i>
        where Dir is unary, X/Y are little-endian binary registers.

        Assumption:
        - nx and ny are powers of 2 for exact modulo-nx and modulo-ny
            from binary wrap-around.
        """
        qD = QuantumRegister(9, 'Dir')
        qX = QuantumRegister(self.nqx, 'X')
        qY = QuantumRegister(self.nqy, 'Y')
        qc = QuantumCircuit(qD, qX, qY, name='Transport')

        for i in range(9):
            dx = int(self.ex_int[i])
            dy = int(self.ey_int[i])

            if dx == 1:
                self._controlled_increment_register(qc, qD[i], qX)
            elif dx == -1:
                self._controlled_decrement_register(qc, qD[i], qX)

            if dy == 1:
                self._controlled_increment_register(qc, qD[i], qY)
            elif dy == -1:
                self._controlled_decrement_register(qc, qD[i], qY)

        return qc


    # Orthogonal Q basis


    @staticmethod
    def _orthogonal_Q_d2q9() -> np.ndarray:
        Q = np.zeros((9, 9), dtype=float)

        Q[0] = (1/3) * np.array([1,1,1,1,1,1,1,1,1], dtype=float)
        Q[1] = (1/math.sqrt(6)) * np.array([0,1,0,-1,0,1,-1,-1,1], dtype=float)
        Q[2] = (1/math.sqrt(6)) * np.array([0,0,1,0,-1,1,1,-1,-1], dtype=float)

        Q[3] = (1/6) * np.array([-4,-1,-1,-1,-1,2,2,2,2], dtype=float)
        Q[4] = (1/6) * np.array([4,-2,-2,-2,-2,1,1,1,1], dtype=float)

        Q[5] = (1/math.sqrt(3)) * np.array([0,-1,0,1,0,0.5,-0.5,-0.5,0.5], dtype=float)
        Q[6] = (1/math.sqrt(3)) * np.array([0,0,-1,0,1,0.5,0.5,-0.5,-0.5], dtype=float)

        Q[7] = 0.5 * np.array([0,1,-1,1,-1,0,0,0,0], dtype=float)
        Q[8] = 0.5 * np.array([0,0,0,0,0,1,-1,1,-1], dtype=float)

        err = np.linalg.norm(Q @ Q.T - np.eye(9))
        if err > 1e-10:
            raise RuntimeError(f"Q is not orthogonal: ||QQ^T-I||={err}")
        return Q

    def f_to_orth(self, f: np.ndarray) -> np.ndarray:
        return np.einsum('ab,bxy->axy', self.Q, f, optimize=True)

    def orth_to_f(self, mtilde: np.ndarray) -> np.ndarray:
        return np.einsum('ab,bxy->axy', self.QT, mtilde, optimize=True)

    def _make_special_orthogonal(self, Q: np.ndarray) -> np.ndarray:

        Qs = Q.copy().astype(float)
        detQ = np.linalg.det(Qs)
        if detQ < 0:
            Qs[-1, :] *= -1.0
        return Qs


    # Classic orthogonal BGK (reference)


    def collide_BGK_orth_classic(self, f: np.ndarray, feq: np.ndarray) -> np.ndarray:
        """
        Classic orthogonal-space BGK on delta=f-feq
        """
        delta = f - feq
        dtilde = self.f_to_orth(delta)

        lam = 1.0 - self.omega
        for k in self.noncons_idx:
            dtilde[k] *= lam

        return feq + self.orth_to_f(dtilde)

    def step_qbgk_us_stream_classical(self, f: np.ndarray) -> np.ndarray:
        """
        经典等价版本（参考解）：
        collide_BGK_orth_classic + convect
        """
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_BGK_orth_classic(f, feq)
        return self.convect(f_coll, step=1)


    # Givens decomposition for Q


    @staticmethod
    # (QR分解)
    def _givens_decompose_real_orthogonal(Q: np.ndarray):
        """
        Decompose real orthogonal matrix Q into a sequence of Givens rotations.
        Returns ops = [(i,j,theta), ...]
        """
        A = Q.copy()

        n = A.shape[0]
        ops = []

        for col in range(n):
            for row in range(n - 1, col, -1):
                a = A[row - 1, col]
                b = A[row, col]
                if abs(b) < 1e-12:
                    continue
                r = math.hypot(a, b)
                c = a / r
                s = -b / r
                theta = math.atan2(s, c)

                ops.append((row - 1, row, theta))

                G = np.array([[c, -s],
                              [s,  c]], dtype=float)
                A[[row - 1, row], :] = G @ A[[row - 1, row], :]

        return ops


    # Real Givens on unary subspace


    def _givens_pair_real(self, qc, qD, a, b, theta):

        if abs(theta) < 1e-14:
            return

        c = math.cos(theta)
        s = math.sin(theta)

        U = np.array([
            [1,0,0,0],
            [0,c,-s,0],
            [0,s,c,0],
            [0,0,0,1]
        ], dtype=complex)

        gate = UnitaryGate(U)

        qc.append(gate, [qD[a], qD[b]])


    def _apply_givens_network_real(self, qc: QuantumCircuit, qD: QuantumRegister,
                                   ops, inverse: bool = False):
        """
        Apply Givens network implementing Q or Q^T on unary subspace.

        Convention:
        - inverse=False : apply U_Q
        - inverse=True  : apply U_Q^T
        """
        if not inverse:
            for (i, j, th) in reversed(ops):
                self._givens_pair_real(qc, qD, i, j, -th)
        else:
            for (i, j, th) in ops:
                self._givens_pair_real(qc, qD, i, j, th)

    def apply_UQ_real(self, qc: QuantumCircuit, inverse: bool = False):
        regs = {qr.name: qr for qr in qc.qregs}
        qD = regs['Dir']
        if self._UQ_ops is None:
            self._UQ_ops = self._givens_decompose_real_orthogonal(self.Q_so)
        self._apply_givens_network_real(qc, qD, self._UQ_ops, inverse=inverse)


    # Deterministic BGK amplitude operator T_amp


    @staticmethod
    def _lambda_from_omega(omega: float) -> float:
        return 1.0 - float(omega)

    def build_bgk_amplitude_circuit(self, omega: Optional[float] = None) -> QuantumCircuit:
        """
        Build ancilla-dilation circuit:
            velocity basis --Q--> moment basis
            noncons modes scaled by lambda via ancilla postselect
            --Q^T--> velocity basis
        """
        if omega is None:
            omega = float(self.omega)

        lam = self._lambda_from_omega(omega)
        abs_lam = abs(lam)
        if abs_lam > 1.0:
            raise ValueError(f"|lambda| must be <= 1 for postselected amplitude map, got lambda={lam}")

        alpha = math.acos(abs_lam)  # cos(alpha)=|lambda|

        qD = QuantumRegister(9, 'Dir')
        qa = QuantumRegister(1, 'anc')
        qc = QuantumCircuit(qD, qa, name='BGK_amp')

        # velocity -> orthogonal moments
        self.apply_UQ_real(qc, inverse=False)

        # scale nonconserved modes
        for k in self.noncons_idx:
            qc.cry(2.0 * alpha, qD[k], qa[0])
            if lam < 0:
                qc.z(qD[k])

        # orthogonal moments -> velocity
        self.apply_UQ_real(qc, inverse=True)

        return qc

    def build_T_amp_statevector(self, omega: Optional[float] = None) -> np.ndarray:
        """
        Build T_amp via statevector amplitudes with anc=0 postselection:
            T[d,j] = <e_d, anc=0 | U | e_j, anc=0>
        """
        if omega is None:
            omega = float(self.omega)

        qc_base = self.build_bgk_amplitude_circuit(omega=omega)

        n = qc_base.num_qubits
        T = np.zeros((9, 9), dtype=float)

        for j in range(9):
            qD = QuantumRegister(9, 'Dir')
            qa = QuantumRegister(1, 'anc')
            qc = QuantumCircuit(qD, qa)

            # 先制备 |e_j, anc=0>
            qc.x(qD[j])

            # 再施加 BGK 电路
            qc.compose(qc_base, qubits=list(qD) + list(qa), inplace=True)

            sv = Statevector.from_instruction(qc)
            data = sv.data

            dir_pos = [qc.find_bit(q).index for q in qD]

            for d in range(9):
                idx = (1 << dir_pos[d])   # anc=0, 仅第 d 个 Dir 位为 1
                T[d, j] = float(np.real(data[idx]))


        return T

    def _ensure_T_amp_cached(self, rebuild: bool = False):
        if (self._T_amp is None) or rebuild or (self._T_amp_omega is None) or (abs(self._T_amp_omega - self.omega) > 1e-15):
            self._T_amp = self.build_T_amp_statevector(omega=float(self.omega))
            self._T_amp_omega = float(self.omega)

    def verify_bgk_amplitude_map(self, omega: Optional[float] = None, verbose: bool = True) -> Dict[str, float]:
        """
        Verify T_amp against classic Tc = Q^T Lambda Q
        """
        if omega is None:
            omega = float(self.omega)

        lam = self._lambda_from_omega(omega)
        T_amp = self.build_T_amp_statevector(omega=omega)
        Tc = self.QT_so @ np.diag([1.0, 1.0, 1.0] + [lam] * 6) @ self.Q_so

        errF = float(np.linalg.norm(T_amp - Tc))
        errInf = float(np.max(np.abs(T_amp - Tc)))
        rel = float(errF / (np.linalg.norm(Tc) + 1e-15))

        if verbose:
            print(f"[verify_bgk_amplitude_map] omega={omega:.6f}, lambda={lam:.6f}")
            print(f"  ||T_amp - Tc||_F   = {errF:.6e}")
            print(f"  ||T_amp - Tc||_inf = {errInf:.6e}")
            print(f"  relative error      = {rel:.6e}")

        return {"fro": errF, "inf": errInf, "rel": rel}


    # Deterministic collision / step using T_amp


    def collide_BGK_Tamp_deterministic(self, f: np.ndarray, feq: np.ndarray,
                                       rebuild_T: bool = False) -> np.ndarray:
        """
        IMPORTANT:
            T_amp acts on delta = f - feq, not on f directly.
        """
        self._ensure_T_amp_cached(rebuild=rebuild_T)

        delta = f - feq
        delta_p = np.einsum('ij,jxy->ixy', self._T_amp, delta, optimize=True)
        f_coll = feq + delta_p
        return f_coll

    def step_qbgk_us_stream_Tamp(self, f: np.ndarray, rebuild_T: bool = False) -> np.ndarray:
        """
        Deterministic qBGK step:
            1) macros
            2) feq
            3) collide via T_amp on delta
            4) classical streaming
        """
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_BGK_Tamp_deterministic(f, feq, rebuild_T=rebuild_T)
        f_next = self.convect(f_coll, step=1)
        return f_next

    def set_mrt_relax_rates(self, relax_rates: Dict[int, float]):
        """
        Set MRT relaxation rates s_k for nonconserved modes.
        """
        for k in self.noncons_idx:
            if k not in relax_rates:
                raise ValueError(f"Missing relaxation rate for mode k={k}")
            sk = float(relax_rates[k])
            if sk <= 0.0 or sk >= 2.0:
                raise ValueError(f"s_{k} must lie in (0,2), got {sk}")
        self.relax_rates = {k: float(relax_rates[k]) for k in self.noncons_idx}
        self._invalidate_mrt_cache()

    def _invalidate_mrt_cache(self):
        self._T_mrt = None
        self._T_mrt_signature = None

    def mrt_signature(self):
        return tuple(float(self.relax_rates[k]) for k in self.noncons_idx)

    def get_relax_diag(self) -> np.ndarray:
        diag_vals = [1.0, 1.0, 1.0]
        for k in self.noncons_idx:
            diag_vals.append(self.lambda_k(k))
        return np.array(diag_vals, dtype=float)

    def lambda_k(self, k: int) -> float:
        if k in self.cons_idx:
            return 1.0
        return 1.0 - float(self.relax_rates[k])

    def build_mrt_amplitude_circuit(self) -> QuantumCircuit:
        qD = QuantumRegister(9, 'Dir')
        qa = QuantumRegister(1, 'anc')
        qc = QuantumCircuit(qD, qa, name='MRT_amp')


        # 1) velocity basis -> orthogonal moment basis

        self.apply_UQ_real(qc, inverse=False)


        # 2) mode-wise ancilla-assisted amplitude contraction
        #    for nonconserved modes only

        for k in self.noncons_idx:
            lam_k = float(self.lambda_k(k))   # lambda_k = 1 - s_k
            abs_lam_k = abs(lam_k)

            if abs_lam_k > 1.0 + 1e-12:
                raise ValueError(
                    f"|lambda_{k}| must be <= 1 for ancilla amplitude map, got {lam_k}"
                )

            # numerical safety
            abs_lam_k = min(max(abs_lam_k, 0.0), 1.0)

            # cos(alpha_k) = |lambda_k|
            alpha_k = math.acos(abs_lam_k)

            # controlled amplitude contraction on mode k
            qc.cry(2.0 * alpha_k, qD[k], qa[0])

            # if lambda_k < 0, add a phase flip on that mode
            if lam_k < 0.0:
                qc.z(qD[k])


        # 3) orthogonal moment basis -> velocity basis

        self.apply_UQ_real(qc, inverse=True)

        return qc

# 单时间步qbgk/qmrt+feq+qconve+qbc
# QBGK/Q_MRT
    def collide_MRT_hybrid_pre_stream(
        self,
        f: np.ndarray,
        rebuild_T: bool = False,
        use_quantum_collision: bool = True,
        return_parts: bool = False
    ):

        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        delta = f - feq

        if use_quantum_collision:
            self._ensure_T_mrt_cached(rebuild=rebuild_T)
            delta_star = np.einsum('ij,jxy->ixy', self._T_mrt, delta, optimize=True)
        else:
            dtilde = self.f_to_orth(delta)
            for k in self.noncons_idx:
                dtilde[k] *= self.lambda_k(k)
            delta_star = self.orth_to_f(dtilde)

        f_coll = feq + delta_star

        if return_parts:
            return f_coll, rho, u, v, feq, delta, delta_star
        return f_coll

# Q_stream
    def apply_quantum_transport_array(self, f: np.ndarray, step: int = 1) -> np.ndarray:
        f_next = np.zeros_like(f)

        for i in range(9):
            dx = int(step) * int(self.ex_int[i])
            dy = int(step) * int(self.ey_int[i])

            # periodic modulo shift
            src = f[i]
            src = np.roll(src, shift=dy, axis=0)
            src = np.roll(src, shift=dx, axis=1)
            f_next[i] = src

        return f_next

# Q_BC
    def apply_quantum_specular_bc_array(self, f: np.ndarray, rectangles=None) -> np.ndarray:

        if rectangles is None or len(rectangles) == 0:
            return f

        f_new = f.copy()

        # vertical wall pairs: (ex,ey) -> (-ex, ey)
        vert_pairs = []
        hori_pairs = []

        seen = set()
        for i in range(9):
            exi = int(self.ex_int[i])
            eyi = int(self.ey_int[i])
            j = self._find_dir_index(-exi, eyi)
            a, b = sorted((i, j))
            if a != b and (a, b) not in seen:
                vert_pairs.append((a, b))
                seen.add((a, b))

        # horizontal wall pairs: (ex,ey) -> (ex, -ey)
        seen = set()
        for i in range(9):
            exi = int(self.ex_int[i])
            eyi = int(self.ey_int[i])
            j = self._find_dir_index(exi, -eyi)
            a, b = sorted((i, j))
            if a != b and (a, b) not in seen:
                hori_pairs.append((a, b))
                seen.add((a, b))

        for rect in rectangles:
            x0 = int(rect["x0"])
            x1 = int(rect["x1"])
            y0 = int(rect["y0"])
            y1 = int(rect["y1"])

            # left / right walls
            for y in range(y0, y1 + 1):
                for xwall in (x0, x1):
                    for a, b in vert_pairs:
                        tmp = f_new[a, y, xwall].copy()
                        f_new[a, y, xwall] = f_new[b, y, xwall]
                        f_new[b, y, xwall] = tmp

            # bottom / top walls
            for x in range(x0, x1 + 1):
                for ywall in (y0, y1):
                    for a, b in hori_pairs:
                        tmp = f_new[a, ywall, x].copy()
                        f_new[a, ywall, x] = f_new[b, ywall, x]
                        f_new[b, ywall, x] = tmp

        return f_new


    def step_qmrt_hybrid_quantum_stream_bc(
        self,
        f: np.ndarray,
        rectangles=None,
        rebuild_T: bool = False,
        use_quantum_collision: bool = True,
        return_intermediate: bool = False
    ):

        if rectangles is None:
            rectangles = []

        # collision + reconstruction before streaming
        out = self.collide_MRT_hybrid_pre_stream(
            f,
            rebuild_T=rebuild_T,
            use_quantum_collision=use_quantum_collision,
            return_parts=True
        )
        f_coll, rho, u, v, feq, delta, delta_star = out

        # quantum-encoded transport map
        f_stream = self.apply_quantum_transport_array(f_coll, step=1)

        # quantum-encoded boundary map
        f_next = self.apply_quantum_specular_bc_array(f_stream, rectangles=rectangles)

        if return_intermediate:
            return {
                "rho": rho,
                "u": u,
                "v": v,
                "feq": feq,
                "delta": delta,
                "delta_star": delta_star,
                "f_coll": f_coll,
                "f_stream": f_stream,
                "f_next": f_next,
                "use_quantum_collision": use_quantum_collision,
            }

        return f_next


    def build_T_mrt_statevector(self) -> np.ndarray:
        """
        Build effective T_mrt via anc=0 postselection.
        """
        qc_base = self.build_mrt_amplitude_circuit()
        T = np.zeros((9, 9), dtype=float)

        for j in range(9):
            qD = QuantumRegister(9, 'Dir')
            qa = QuantumRegister(1, 'anc')
            qc = QuantumCircuit(qD, qa)

            qc.x(qD[j])
            qc.compose(qc_base, qubits=list(qD) + list(qa), inplace=True)

            sv = Statevector.from_instruction(qc)
            data = sv.data
            dir_pos = [qc.find_bit(q).index for q in qD]

            for d in range(9):
                idx = (1 << dir_pos[d])
                T[d, j] = float(np.real(data[idx]))

        return T

    def build_delta_mrt_stream_bc_circuit(self, rectangles=None) -> QuantumCircuit:
        """
        Quantum circuit acting on the non-equilibrium part delta = f - feq:
            delta --(MRT amplitude map)--> delta*
                  --(transport)---------> streamed delta*
                  --(specular BC)-------> corrected delta*

        Note
        ----
        This circuit does NOT reconstruct the full post-collision distribution
            f* = feq + delta*
        by itself. In the hybrid algorithm, feq is computed classically and
        added back before streaming in the array-based time stepper.
        """
        if rectangles is None:
            rectangles = []

        qD = QuantumRegister(9, 'Dir')
        qa = QuantumRegister(1, 'anc')
        qX = QuantumRegister(self.nqx, 'X')
        qY = QuantumRegister(self.nqy, 'Y')
        qc = QuantumCircuit(qD, qa, qX, qY, name='delta_MRT_Stream_BC')

        qc_coll = self.build_mrt_amplitude_circuit()
        qc.compose(qc_coll, qubits=list(qD) + list(qa), inplace=True)

        qc_tr = self.build_transport_circuit()
        qc.compose(qc_tr, qubits=list(qD) + list(qX) + list(qY), inplace=True)

        if len(rectangles) > 0:

            qc_bc = self.build_specular_bc_circuit(rectangles)
            qc.compose(qc_bc, qubits=list(qD) + list(qX) + list(qY), inplace=True)

        return qc


    def build_one_step_mrt_stream_bc_circuit(self, rectangles=None) -> QuantumCircuit:
        """
        Backward-compatible alias.
        This returns the delta-space circuit, not a full all-quantum LBM step.
        """
        return self.build_delta_mrt_stream_bc_circuit(rectangles=rectangles)


    def _ensure_T_mrt_cached(self, rebuild: bool = False):
        sig = self.mrt_signature()
        if (self._T_mrt is None) or rebuild or (self._T_mrt_signature != sig):
            self._T_mrt = self.build_T_mrt_statevector()
            self._T_mrt_signature = sig

    def verify_mrt_amplitude_map(self, verbose: bool = True) -> Dict[str, float]:
        T_mrt = self.build_T_mrt_statevector()
        Tc = self.QT_so @ np.diag(self.get_relax_diag()) @ self.Q_so

        errF = float(np.linalg.norm(T_mrt - Tc))
        errInf = float(np.max(np.abs(T_mrt - Tc)))
        rel = float(errF / (np.linalg.norm(Tc) + 1e-15))

        if verbose:
            print("[verify_mrt_amplitude_map]")
            print("diag(Lambda) =", np.round(self.get_relax_diag(), 6))
            print(f"||T_mrt - Tc||_F   = {errF:.6e}")
            print(f"||T_mrt - Tc||_inf = {errInf:.6e}")
            print(f"relative error     = {rel:.6e}")

        return {"fro": errF, "inf": errInf, "rel": rel}

    def collide_MRT_orth_classic(self, f: np.ndarray, feq: np.ndarray) -> np.ndarray:
        """Classic orthogonal-space MRT on delta=f-feq."""
        delta = f - feq
        dtilde = self.f_to_orth(delta)
        for k in self.noncons_idx:
            dtilde[k] *= self.lambda_k(k)
        return feq + self.orth_to_f(dtilde)

    def collide_MRT_Tamp_deterministic(
        self,
        f: np.ndarray,
        feq: np.ndarray,
        rebuild_T: bool = False
    ) -> np.ndarray:
        """T_mrt acts on delta = f - feq."""
        self._ensure_T_mrt_cached(rebuild=rebuild_T)
        delta = f - feq
        delta_p = np.einsum('ij,jxy->ixy', self._T_mrt, delta, optimize=True)
        return feq + delta_p

    def step_qmrt_us_stream_classical(self, f: np.ndarray) -> np.ndarray:
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_MRT_orth_classic(f, feq)
        return self.convect(f_coll, step=1)

    def step_qmrt_us_stream_Tamp(self, f: np.ndarray, rebuild_T: bool = False) -> np.ndarray:
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_MRT_Tamp_deterministic(f, feq, rebuild_T=rebuild_T)
        return self.convect(f_coll, step=1)


    # Optional direct tests


    def test_feq_fixed_point(self, verbose: bool = True) -> Dict[str, float]:
        """
        Check whether feq is a fixed point of T_amp collision.
        """
        rho = np.ones((self.ny, self.nx), dtype=float)
        u = np.zeros((self.ny, self.nx), dtype=float)
        v = np.zeros((self.ny, self.nx), dtype=float)

        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_BGK_Tamp_deterministic(feq, feq, rebuild_T=False)

        err = float(np.linalg.norm(f_coll - feq))
        mx = float(np.max(np.abs(f_coll - feq)))

        if verbose:
            print("[test_feq_fixed_point]")
            print(f"  ||f_coll-feq||_F   = {err:.6e}")
            print(f"  ||f_coll-feq||_inf = {mx:.6e}")

        return {"fro": err, "inf": mx}

    def test_collision_conservation(self, f: np.ndarray, verbose: bool = True) -> Dict[str, float]:
        """
        Check whether deterministic T_amp collision preserves rho, jx, jy.
        """
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_BGK_Tamp_deterministic(f, feq)

        rho0, u0, v0 = self.f_to_macro(f)
        rho1, u1, v1 = self.f_to_macro(f_coll)

        jx0 = rho0 * u0
        jy0 = rho0 * v0
        jx1 = rho1 * u1
        jy1 = rho1 * v1

        drho = float(np.max(np.abs(rho1 - rho0)))
        djx = float(np.max(np.abs(jx1 - jx0)))
        djy = float(np.max(np.abs(jy1 - jy0)))

        if verbose:
            print("[test_collision_conservation]")
            print(f"  max |Δrho| = {drho:.6e}")
            print(f"  max |Δjx|  = {djx:.6e}")
            print(f"  max |Δjy|  = {djy:.6e}")

        return {"drho": drho, "djx": djx, "djy": djy}


    # 自检函数
    def verify_UQ_matrix(self, verbose=True):

        if self._UQ_ops is None:
            self._UQ_ops = self._givens_decompose_real_orthogonal(self.Q_so)

        qD = QuantumRegister(9,'Dir')
        qc = QuantumCircuit(qD)

        self._apply_givens_network_real(qc, qD, self._UQ_ops, inverse=False)

        UQ = np.zeros((9,9))

        for j in range(9):

            qD2 = QuantumRegister(9,'Dir')
            qc2 = QuantumCircuit(qD2)

            qc2.x(qD2[j])
            qc2.compose(qc, inplace=True)

            sv = Statevector.from_instruction(qc2).data

            for d in range(9):
                idx = 1 << d
                UQ[d,j] = np.real_if_close(sv[idx])

        errF = np.linalg.norm(UQ - self.Q_so)
        errInf = np.max(np.abs(UQ - self.Q_so))

        M = UQ @ self.Q_so.T

        diagM = np.diag(M)
        offdiag = M - np.diag(diagM)

        if verbose:
            print("[verify_UQ_matrix]")
            print("||UQ-Q||_F =", errF)
            print("||UQ-Q||_inf =", errInf)
            print("diag =", np.round(diagM,6))
            print("offdiag max =", np.max(np.abs(offdiag)))

        return UQ

    # 边界条件函数
    def build_specular_bc_circuit(self, rectangles) -> QuantumCircuit:
        """
        Build specular-reflection BC circuit for axis-aligned rectangular solids.

        Parameters
        ----------
        rectangles : list of dict
            Each item is
            {
                "x0": int, "x1": int,
                "y0": int, "y1": int
            }
            representing a solid rectangle occupying inclusive lattice indices
            x in [x0, x1], y in [y0, y1].

        Reflection is imposed on the first solid layer adjacent to each wall,
        in the spirit of Todorova-Steijl's specular-reflection implementation.

        Unary direction swaps:
        vertical wall   : (ex,ey) -> (-ex, ey)
        horizontal wall : (ex,ey) -> ( ex,-ey)
        """
        qD = QuantumRegister(9, 'Dir')
        qX = QuantumRegister(self.nqx, 'X')
        qY = QuantumRegister(self.nqy, 'Y')
        qc = QuantumCircuit(qD, qX, qY, name='SpecularBC')

        # D2Q9 pairing
        vert_pairs = []
        hori_pairs = []

        seen = set()
        for i in range(9):
            ei = (int(self.ex_int[i]), int(self.ey_int[i]))
            jv = self._find_dir_index(-ei[0], ei[1])   # vertical wall: flip x-normal
            jh = self._find_dir_index(ei[0], -ei[1])   # horizontal wall: flip y-normal

            a, b = sorted((i, jv))
            if a != b and (a, b) not in seen:
                vert_pairs.append((a, b))
                seen.add((a, b))

        seen = set()
        for i in range(9):
            ei = (int(self.ex_int[i]), int(self.ey_int[i]))
            jh = self._find_dir_index(ei[0], -ei[1])

            a, b = sorted((i, jh))
            if a != b and (a, b) not in seen:
                hori_pairs.append((a, b))
                seen.add((a, b))

        # Apply swaps on boundary-supporting lattice sites
        for rect in rectangles:
            x0 = int(rect["x0"])
            x1 = int(rect["x1"])
            y0 = int(rect["y0"])
            y1 = int(rect["y1"])

            if not (0 <= x0 <= x1 < self.nx and 0 <= y0 <= y1 < self.ny):
                raise ValueError(f"Invalid rectangle: {rect}")


            # left and right walls: flip x-normal

            for y in range(y0, y1 + 1):
                for xwall in (x0, x1):
                    self._apply_open_control_pattern(qc, qX, xwall)
                    self._apply_open_control_pattern(qc, qY, y)

                    controls = list(qX) + list(qY)
                    for a, b in vert_pairs:
                        self._controlled_swap_two_dir_bits(qc, controls, qD[a], qD[b])

                    self._undo_open_control_pattern(qc, qY, y)
                    self._undo_open_control_pattern(qc, qX, xwall)


            # bottom and top walls: flip y-normal

            for x in range(x0, x1 + 1):
                for ywall in (y0, y1):
                    self._apply_open_control_pattern(qc, qX, x)
                    self._apply_open_control_pattern(qc, qY, ywall)

                    controls = list(qX) + list(qY)
                    for a, b in hori_pairs:
                        self._controlled_swap_two_dir_bits(qc, controls, qD[a], qD[b])

                    self._undo_open_control_pattern(qc, qY, ywall)
                    self._undo_open_control_pattern(qc, qX, x)

        return qc


    def step_qmrt_us_stream_bc_classical(self, f: np.ndarray, rectangles=None) -> np.ndarray:
        """
        MRT collision -> periodic streaming -> specular wall BC
        """
        if rectangles is None:
            rectangles = []

        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_MRT_orth_classic(f, feq)
        f_new = self.convect(f_coll, step=1)

        if len(rectangles) == 0:
            return f_new

        vert_pairs = []
        hori_pairs = []

        seen = set()
        for i in range(9):
            exi = int(self.ex_int[i])
            eyi = int(self.ey_int[i])
            j = self._find_dir_index(-exi, eyi)
            a, b = sorted((i, j))
            if a != b and (a, b) not in seen:
                vert_pairs.append((a, b))
                seen.add((a, b))

        seen = set()
        for i in range(9):
            exi = int(self.ex_int[i])
            eyi = int(self.ey_int[i])
            j = self._find_dir_index(exi, -eyi)
            a, b = sorted((i, j))
            if a != b and (a, b) not in seen:
                hori_pairs.append((a, b))
                seen.add((a, b))

        for rect in rectangles:
            x0 = int(rect["x0"])
            x1 = int(rect["x1"])
            y0 = int(rect["y0"])
            y1 = int(rect["y1"])

            for y in range(y0, y1 + 1):
                for xwall in (x0, x1):
                    for a, b in vert_pairs:
                        tmp = f_new[a, y, xwall].copy()
                        f_new[a, y, xwall] = f_new[b, y, xwall]
                        f_new[b, y, xwall] = tmp

            for x in range(x0, x1 + 1):
                for ywall in (y0, y1):
                    for a, b in hori_pairs:
                        tmp = f_new[a, ywall, x].copy()
                        f_new[a, ywall, x] = f_new[b, ywall, x]
                        f_new[b, ywall, x] = tmp

        return f_new


def safe_nan_check(name, arr):
    if np.isnan(arr).any() or np.isinf(arr).any():
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            amin = np.min(finite)
            amax = np.max(finite)
        else:
            amin = np.nan
            amax = np.nan
        neg_count = int(np.sum(arr < 0.0))
        print(f"[bad array] {name}: min={amin}, max={amax}, neg_count={neg_count}")
        raise RuntimeError(f"{name} contains NaN/Inf.")


# 周期域单方柱散射：通用辅助函数

def compute_l2_error(a, b, mask=None):
    """
    计算两个场的 L2 误差。
    """
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    if mask is not None:
        valid = ~mask
        diff = aa[valid] - bb[valid]
    else:
        diff = aa - bb
    return float(np.sqrt(np.mean(diff * diff)))


def compute_channel_vorticity_fd(u, v, xmin, xmax, ymin, ymax):
    """
    周期/一般二维场的有限差分涡量：
        w = dv/dx - du/dy

    这里采用周期 roll 形式，适合当前周期域单方柱散射算例。
    """
    ny, nx = u.shape
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    dvdx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * dx)
    dudy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dy)
    return dvdx - dudy


def save_three_field_compare_periodic(
    x, y,
    u_qsrt, v_qsrt, w_qsrt,
    u_qmrt, v_qmrt, w_qmrt,
    u_ns,   v_ns,   w_ns,
    solid_mask,
    filepath_prefix,
):
    """
    输出三组对比图：
      1) u 等值图
      2) 涡量等值图
    """
    X, Y = np.meshgrid(x, y)

    # 障碍物区域遮罩
    uq = np.ma.array(u_qsrt, mask=solid_mask)
    um = np.ma.array(u_qmrt, mask=solid_mask)
    un = np.ma.array(u_ns,   mask=solid_mask)

    wq = np.ma.array(w_qsrt, mask=solid_mask)
    wm = np.ma.array(w_qmrt, mask=solid_mask)
    wn = np.ma.array(w_ns,   mask=solid_mask)

    # -------- u field --------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    titles = ["QSRT: u", "QMRT: u", "NS: u"]
    fields = [uq, um, un]

    vmin = min(np.min(uq), np.min(um), np.min(un))
    vmax = max(np.max(uq), np.max(um), np.max(un))

    for ax, fld, title in zip(axes, fields, titles):
        cf = ax.contourf(X, Y, fld, levels=30, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(cf, ax=axes, shrink=0.88)
    fig.savefig(filepath_prefix + "_u_compare.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------- vorticity field --------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    titles = ["QSRT: vorticity", "QMRT: vorticity", "NS: vorticity"]
    fields = [wq, wm, wn]

    vmin = min(np.min(wq), np.min(wm), np.min(wn))
    vmax = max(np.max(wq), np.max(wm), np.max(wn))

    for ax, fld, title in zip(axes, fields, titles):
        cf = ax.contourf(X, Y, fld, levels=30, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(cf, ax=axes, shrink=0.88)
    fig.savefig(filepath_prefix + "_w_compare.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# MRT-BGK模型

class QuantumLBMUnaryPhysMRT(QuantumLBMUnary):
    """
    使用 Wu & Shao 文献口径的 MRT 矩变量顺序：
        [rho, e, eps, jx, qx, jy, qy, pxx, pxy]
    其中量子实现使用该矩基的正交化版本。
    """

    def __init__(self, params: QLBMParams):
        super().__init__(params)

        M_raw, Qm, row_names = build_mrt_basis_from_wu_shao_d2q9()

        self.M_raw = M_raw.copy()        # 文献原始矩阵
        self.Q = Qm.copy()               # 量子实现用正交矩阵
        self.Q_so = self._make_special_orthogonal(self.Q)
        self.QT = self.Q.T
        self.QT_so = self.Q_so.T
        self.row_names = row_names

        # 文献顺序下的守恒 / 非守恒模态
        # rho, jx, jy 分别位于 0, 3, 5
        self.cons_idx = (0, 3, 5)
        self.noncons_idx = (1, 2, 4, 6, 7, 8)

        self._UQ_ops = None
        self._T_amp = None
        self._T_amp_omega = None
        self._T_mrt = None
        self._T_mrt_signature = None

        # 默认先退化成 SRT 等效设置
        self.relax_rates = {k: float(self.omega) for k in self.noncons_idx}

    def set_wu_shao_mrt_rates(self):
        """
        参考文献中的典型设置：
            s_e   = 1.2
            s_eps = 1.2
            s_qx  = 1.2
            s_qy  = 1.2
            s_pxx = omega
            s_pxy = omega

        文献写法中：
            s2=s3=s5=s7=1.2
            s8=s9=1/tau
        对应到当前顺序即：
            e, eps, qx, qy -> 1.2
            pxx, pxy       -> omega
        """
        rates = {
            1: 1.55,  # e
            2: 1.55,  # eps
            4: 1.90,  # qx
            6: 1.90,  # qy
            7: float(self.omega),  # pxx
            8: float(self.omega),  # pxy
        }
        self.set_mrt_relax_rates(rates)

    def stabilize_populations(self, f, floor=1.0e-12, ceil=10.0):
        f = np.nan_to_num(f, nan=floor, posinf=ceil, neginf=floor)
        np.clip(f, floor, ceil, out=f)
        return f


    def apply_quantum_channel_square_bc_array(
        self,
        f: np.ndarray,
        solid_mask: np.ndarray,
        u_max: float = 0.06,
    ) -> np.ndarray:
        """
        通道绕方柱边界条件：
          1) 方柱：基于流体-固体邻接关系的 bounce-back
          2) 上下壁：无滑移 bounce-back
          3) 左边界：Zou/He 抛物线速度入口
          4) 右边界：零梯度出口
        """
        f_new = f.copy()
        ny, nx = self.ny, self.nx

        # D2Q9 opposite directions
        opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=int)


        # 1) obstacle bounce-back on adjacent fluid nodes

        for j in range(ny):
            for i in range(nx):
                if solid_mask[j, i]:
                    continue

                for k in range(1, 9):
                    ii = i + int(self.ex_int[k])
                    jj = j + int(self.ey_int[k])

                    if 0 <= ii < nx and 0 <= jj < ny and solid_mask[jj, ii]:
                        f_new[opp[k], j, i] = f[k, j, i]

        # 固体内部清零，避免污染宏观量
        f_new[:, solid_mask] = 0.0


        # 2) top / bottom no-slip

        yb = 0
        yt = ny - 1

        # bottom wall
        f_new[2, yb, :] = f[4, yb, :]
        f_new[5, yb, :] = f[7, yb, :]
        f_new[6, yb, :] = f[8, yb, :]

        # top wall
        f_new[4, yt, :] = f[2, yt, :]
        f_new[7, yt, :] = f[5, yt, :]
        f_new[8, yt, :] = f[6, yt, :]


        # 3) inlet: Zou/He velocity BC

        x = 0
        u_in = parabolic_inlet_profile(ny, u_max)
        v_in = np.zeros(ny, dtype=float)

        rho_in = (
            f_new[0, :, x] + f_new[2, :, x] + f_new[4, :, x]
            + 2.0 * (f_new[3, :, x] + f_new[6, :, x] + f_new[7, :, x])
        ) / (1.0 - u_in + 1.0e-14)

        f_new[1, :, x] = f_new[3, :, x] + (2.0 / 3.0) * rho_in * u_in
        f_new[5, :, x] = (
            f_new[7, :, x]
            + 0.5 * (f_new[4, :, x] - f_new[2, :, x])
            + (1.0 / 6.0) * rho_in * u_in
        )
        f_new[8, :, x] = (
            f_new[6, :, x]
            + 0.5 * (f_new[2, :, x] - f_new[4, :, x])
            + (1.0 / 6.0) * rho_in * u_in
        )


        # 4) outlet: zero-gradient

        f_new[:, :, -1] = f_new[:, :, -2]

        return f_new

    def step_qlbm_bgk_channel_square(
        self,
        f: np.ndarray,
        solid_mask: np.ndarray,
        u_max: float = 0.06,
        rebuild_T: bool = False,
    ) -> np.ndarray:
        """
        QSRT: 单松弛量子 BGK 通道方柱推进
            macros -> feq -> T_amp collision -> streaming -> BC
        """
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)

        f_coll = self.collide_BGK_Tamp_deterministic(
            f,
            feq,
            rebuild_T=rebuild_T
        )
        f_coll = self.stabilize_populations(f_coll)

        f_stream = self.apply_quantum_transport_array(f_coll, step=1)
        f_next = self.apply_quantum_channel_square_bc_array(
            f_stream,
            solid_mask=solid_mask,
            u_max=u_max
        )
        f_next = self.stabilize_populations(f_next)
        return f_next

    def step_qmrt_channel_square(
        self,
        f: np.ndarray,
        solid_mask: np.ndarray,
        u_max: float = 0.06,
        rebuild_T: bool = False,
        use_quantum_collision: bool = True,
        return_intermediate: bool = False,
    ):
        """
        QMRT: 多松弛量子 MRT 通道方柱推进
            macros -> feq -> MRT collision -> streaming -> BC
        """
        out = self.collide_MRT_hybrid_pre_stream(
            f,
            rebuild_T=rebuild_T,
            use_quantum_collision=use_quantum_collision,
            return_parts=True
        )
        f_coll, rho, u, v, feq, delta, delta_star = out

        f_coll = self.stabilize_populations(f_coll)
        f_stream = self.apply_quantum_transport_array(f_coll, step=1)
        f_next = self.apply_quantum_channel_square_bc_array(
            f_stream,
            solid_mask=solid_mask,
            u_max=u_max
        )
        f_next = self.stabilize_populations(f_next)

        if return_intermediate:
            return {
                "rho": rho,
                "u": u,
                "v": v,
                "feq": feq,
                "delta": delta,
                "delta_star": delta_star,
                "f_coll": f_coll,
                "f_stream": f_stream,
                "f_next": f_next,
            }

        return f_next
    # qsrt
    def step_qsrt_hybrid_quantum_stream_bc(
        self,
        f: np.ndarray,
        rectangles=None,
        rebuild_T: bool = False,
        return_intermediate: bool = False
    ):
        """
        QSRT:
            BGK(T_amp) collision -> periodic transport -> specular BC
        """
        if rectangles is None:
            rectangles = []

        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)

        f_coll = self.collide_BGK_Tamp_deterministic(
            f,
            feq,
            rebuild_T=rebuild_T
        )
        f_coll = self.stabilize_populations(f_coll)

        f_stream = self.apply_quantum_transport_array(f_coll, step=1)
        f_next = self.apply_quantum_specular_bc_array(f_stream, rectangles=rectangles)
        f_next = self.stabilize_populations(f_next)

        if return_intermediate:
            return {
                "rho": rho,
                "u": u,
                "v": v,
                "feq": feq,
                "f_coll": f_coll,
                "f_stream": f_stream,
                "f_next": f_next,
            }

        return f_next


# 二维通道方柱建模
def make_channel_square_geometry(nx, ny, square_size=16, cx=None, cy=None):
    """
    生成二维通道绕方柱几何掩膜。
    返回：
        solid_mask: True 表示固体
        x0, x1, y0, y1: 方柱范围
    """
    if cx is None:
        cx = nx // 4
    if cy is None:
        cy = ny // 2

    half = square_size // 2
    x0 = cx - half
    x1 = cx + half - 1
    y0 = cy - half
    y1 = cy + half - 1

    solid_mask = np.zeros((ny, nx), dtype=bool)
    solid_mask[y0:y1+1, x0:x1+1] = True
    return solid_mask, x0, x1, y0, y1


def parabolic_inlet_profile(ny, u_max):
    y = np.linspace(0.0, 1.0, ny)
    return 4.0 * u_max * y * (1.0 - y)


# 周期域单方柱散射：初始化

def initialize_periodic_square_scattering_flow(
    solver,
    u0=0.03,
    v0=0.0,
    square_size=16,
    cx=None,
    cy=None,
    density0=1.0,
):
    """
    周期域单方柱散射初始条件：

    - 全域均匀背景流 (u0, v0)
    - 中间单方柱障碍
    - 障碍内部速度置零
    - 用平衡态分布函数初始化

    返回：
        f0, rho, u, v, solid_mask, rectangles, (x0,x1,y0,y1)
    """
    ny, nx = solver.ny, solver.nx
    solid_mask, x0, x1, y0, y1 = make_channel_square_geometry(
        nx, ny, square_size=square_size, cx=cx, cy=cy
    )

    u = np.full((ny, nx), float(u0), dtype=float)
    v = np.full((ny, nx), float(v0), dtype=float)
    rho = np.full((ny, nx), float(density0), dtype=float)

    # 障碍内部零速度
    u[solid_mask] = 0.0
    v[solid_mask] = 0.0

    f0 = solver.get_equil(rho, u, v)

    rectangles = [{
        "x0": int(x0),
        "x1": int(x1),
        "y0": int(y0),
        "y1": int(y1),
    }]

    return f0, rho, u, v, solid_mask, rectangles, (x0, x1, y0, y1)


# NS参考解

# 周期域单方柱散射：NS 参考解

class PeriodicSquareScatteringNS2D:
    """
    Periodic-domain NS reference for single-square scattering.

    External boundaries:
        periodic in x and y

    Internal square obstacle:
        free-slip / specular-like boundary
        to match QSRT/QMRT specular reflection more closely.
    """
    def __init__(self, nx=256, ny=128, Lx=4.0, Ly=2.0, square_size=20,
                 u0=0.03, v0=0.0, nu=1.0e-3, cx=None, cy=None):
        self.nx = nx
        self.ny = ny
        self.Lx = Lx
        self.Ly = Ly
        self.dx = Lx / nx
        self.dy = Ly / ny
        self.nu = float(nu)

        self.u0 = float(u0)
        self.v0 = float(v0)
        self.square_size = int(square_size)

        self.x = np.linspace(0.0, Lx, nx, endpoint=False)
        self.y = np.linspace(0.0, Ly, ny, endpoint=False)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='xy')

        self.u = np.full((ny, nx), self.u0, dtype=float)
        self.v = np.full((ny, nx), self.v0, dtype=float)
        self.p = np.zeros((ny, nx), dtype=float)

        self.solid_mask, self.x0, self.x1, self.y0, self.y1 = make_channel_square_geometry(
            nx, ny, square_size=square_size,
            cx=(nx // 3 if cx is None else cx),
            cy=(ny // 2 if cy is None else cy),
        )

        # obstacle interior
        self.u[self.solid_mask] = 0.0
        self.v[self.solid_mask] = 0.0

        # impose free-slip obstacle BC on surrounding fluid nodes
        self.apply_obstacle_bc()

    def _ddx(self, a):
        return (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1)) / (2.0 * self.dx)

    def _ddy(self, a):
        return (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0)) / (2.0 * self.dy)

    def _lap(self, a):
        return (
            (np.roll(a, -1, axis=1) - 2.0 * a + np.roll(a, 1, axis=1)) / (self.dx * self.dx)
            + (np.roll(a, -1, axis=0) - 2.0 * a + np.roll(a, 1, axis=0)) / (self.dy * self.dy)
        )

    def apply_obstacle_bc(self):
        """
        Free-slip / specular-like obstacle boundary:

        left/right faces:
            u = 0
            dv/dx = 0

        bottom/top faces:
            v = 0
            du/dy = 0
        """
        # obstacle interior
        self.u[self.solid_mask] = 0.0
        self.v[self.solid_mask] = 0.0

        # left face (normal x)
        if self.x0 - 1 >= 0:
            self.u[self.y0:self.y1+1, self.x0 - 1] = 0.0
            if self.x0 - 2 >= 0:
                self.v[self.y0:self.y1+1, self.x0 - 1] = self.v[self.y0:self.y1+1, self.x0 - 2]

        # right face
        if self.x1 + 1 < self.nx:
            self.u[self.y0:self.y1+1, self.x1 + 1] = 0.0
            if self.x1 + 2 < self.nx:
                self.v[self.y0:self.y1+1, self.x1 + 1] = self.v[self.y0:self.y1+1, self.x1 + 2]

        # bottom face (normal y)
        if self.y0 - 1 >= 0:
            self.v[self.y0 - 1, self.x0:self.x1+1] = 0.0
            if self.y0 - 2 >= 0:
                self.u[self.y0 - 1, self.x0:self.x1+1] = self.u[self.y0 - 2, self.x0:self.x1+1]

        # top face
        if self.y1 + 1 < self.ny:
            self.v[self.y1 + 1, self.x0:self.x1+1] = 0.0
            if self.y1 + 2 < self.ny:
                self.u[self.y1 + 1, self.x0:self.x1+1] = self.u[self.y1 + 2, self.x0:self.x1+1]

        # corner smoothing
        corner_pts = [
            (self.y0 - 1, self.x0 - 1),
            (self.y0 - 1, self.x1 + 1),
            (self.y1 + 1, self.x0 - 1),
            (self.y1 + 1, self.x1 + 1),
        ]
        for j, i in corner_pts:
            if 0 <= j < self.ny and 0 <= i < self.nx:
                vals_u = []
                vals_v = []
                for jj, ii in [(j, i-1), (j, i+1), (j-1, i), (j+1, i)]:
                    if 0 <= jj < self.ny and 0 <= ii < self.nx and (not self.solid_mask[jj, ii]):
                        vals_u.append(self.u[jj, ii])
                        vals_v.append(self.v[jj, ii])
                if len(vals_u) > 0:
                    self.u[j, i] = sum(vals_u) / len(vals_u)
                    self.v[j, i] = sum(vals_v) / len(vals_v)

    def build_rhs_pressure(self, dt):
        du_dx = self._ddx(self.u)
        dv_dy = self._ddy(self.v)
        du_dy = self._ddy(self.u)
        dv_dx = self._ddx(self.v)

        b = (
            (du_dx + dv_dy) / dt
            - du_dx**2
            - 2.0 * du_dy * dv_dx
            - dv_dy**2
        )

        b[self.solid_mask] = 0.0
        return b

    def pressure_poisson(self, b, nit=200):
        p = self.p.copy()
        dx2 = self.dx * self.dx
        dy2 = self.dy * self.dy
        coef = 1.0 / (2.0 * (dx2 + dy2))

        for _ in range(nit):
            pn = p.copy()

            p = (
                (np.roll(pn, -1, axis=1) + np.roll(pn, 1, axis=1)) * dy2
                + (np.roll(pn, -1, axis=0) + np.roll(pn, 1, axis=0)) * dx2
                - dx2 * dy2 * b
            ) * coef

            # obstacle interior pressure: neighboring-fluid average
            for j in range(self.y0, self.y1 + 1):
                for i in range(self.x0, self.x1 + 1):
                    vals = []
                    if i - 1 >= 0 and not self.solid_mask[j, i - 1]:
                        vals.append(p[j, i - 1])
                    if i + 1 < self.nx and not self.solid_mask[j, i + 1]:
                        vals.append(p[j, i + 1])
                    if j - 1 >= 0 and not self.solid_mask[j - 1, i]:
                        vals.append(p[j - 1, i])
                    if j + 1 < self.ny and not self.solid_mask[j + 1, i]:
                        vals.append(p[j + 1, i])
                    if vals:
                        p[j, i] = sum(vals) / len(vals)

        self.p = p

    def step(self, dt, poisson_iters=200):
        u = self.u.copy()
        v = self.v.copy()

        du_dx = self._ddx(u)
        du_dy = self._ddy(u)
        dv_dx = self._ddx(v)
        dv_dy = self._ddy(v)

        lap_u = self._lap(u)
        lap_v = self._lap(v)

        # predictor
        u_star = u + dt * (-(u * du_dx + v * du_dy) + self.nu * lap_u)
        v_star = v + dt * (-(u * dv_dx + v * dv_dy) + self.nu * lap_v)

        self.u = u_star
        self.v = v_star
        self.apply_obstacle_bc()

        b = self.build_rhs_pressure(dt)
        self.pressure_poisson(b, nit=poisson_iters)

        dp_dx = self._ddx(self.p)
        dp_dy = self._ddy(self.p)

        self.u = self.u - dt * dp_dx
        self.v = self.v - dt * dp_dy

        self.apply_obstacle_bc()

        if np.isnan(self.u).any() or np.isnan(self.v).any() or np.isnan(self.p).any() \
           or np.isinf(self.u).any() or np.isinf(self.v).any() or np.isinf(self.p).any():
            raise RuntimeError("PeriodicSquareScatteringNS2D blew up.")

    def vorticity(self):
        return self._ddx(self.v) - self._ddy(self.u)


def compute_channel_vorticity_fd(u, v, xmin, xmax, ymin, ymax):
    ny, nx = u.shape
    dx = (xmax - xmin) / (nx - 1)
    dy = (ymax - ymin) / (ny - 1)
    w = np.zeros_like(u)
    w[1:-1, 1:-1] = (
        (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dx)
        - (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dy)
    )
    return w


def estimate_centerline_recirculation_length(u, x0, x1, y0, y1, xmin, xmax):
    """
    在方柱中心线后方 y = cylinder center 上估计回流长度：
    找到 u<0 区域恢复为正的位置。
    """
    ny, nx = u.shape
    j = (y0 + y1) // 2
    x = np.linspace(xmin, xmax, nx)

    start = x1 + 1
    if start >= nx - 2:
        return 0.0

    uc = u[j, start:]
    idx_neg = np.where(uc < 0.0)[0]
    if len(idx_neg) == 0:
        return 0.0

    last_neg = idx_neg[-1]
    xr = x[start + last_neg] - x[x1]
    return float(max(xr, 0.0))


def square_cylinder_drag_proxy(u, v, p, solid_mask, dx, dy):
    """
    简化代理量：用 obstacle 周围压力与剪切的离散积分构造一个对比指标。
    不是严格高精度 CD，但足够比较 QMRT/BGK/NS 趋势。
    """
    ny, nx = solid_mask.shape
    boundary = np.zeros_like(solid_mask, dtype=bool)
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            if solid_mask[j, i]:
                if (not solid_mask[j+1, i]) or (not solid_mask[j-1, i]) or (not solid_mask[j, i+1]) or (not solid_mask[j, i-1]):
                    boundary[j, i] = True

    cd_proxy = 0.0
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            if boundary[j, i]:
                cd_proxy += abs(p[j, i]) * dy
                cd_proxy += (abs(u[min(j+1, ny-1), i] - u[max(j-1, 0), i]) / (2.0*dy)) * dx
    return float(cd_proxy)


def save_dataframe_to_tecplot_dat(df: pd.DataFrame, filepath: str, zone_title="Table"):
    """
    将 pandas.DataFrame 保存为 Tecplot 可读 ASCII dat 表格
    注意：Tecplot 更适合纯数值表，因此这里会尽量把值转成 float
    """
    cols = list(df.columns)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f'TITLE = "{zone_title}"\n')
        f.write('VARIABLES = ' + ', '.join([f'"{c}"' for c in cols]) + '\n')
        f.write(f'ZONE T="{zone_title}", I={len(df)}, F=POINT\n')

        for _, row in df.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                try:
                    vals.append(f"{float(v):.12e}")
                except Exception:
                    vals.append("0.000000000000e+00")
            f.write(" ".join(vals) + "\n")


def save_cavity_field_compare(
    x, y,
    uq, vq, wq,
    uc, vc, wc,
    ud, vd, wd,
    out_prefix,
    cmap="RdBu_r"
):
    """
    保存三组结果（QMRT / QBGK / NS）的场对比图

    参数
    ----
    x, y : 1D array
        网格坐标
    uq, vq, wq : 2D array
        QMRT 的 u, v, vorticity
    uc, vc, wc : 2D array
        QBGK 的 u, v, vorticity
    ud, vd, wd : 2D array
        NS 的 u, v, vorticity
    out_prefix : str
        输出前缀，例如：
        os.path.join(out_dir, "channel_square_field_compare")
    cmap : str
        颜色映射
    """
    X, Y = np.meshgrid(x, y, indexing="xy")

    fig, axes = plt.subplots(3, 3, figsize=(11.8, 10.2), constrained_layout=True)

    fields = [
        (wq, "QMRT vorticity"), (wc, "QBGK vorticity"), (wd, "NS vorticity"),
        (uq, "QMRT u"),         (uc, "QBGK u"),         (ud, "NS u"),
        (vq, "QMRT v"),         (vc, "QBGK v"),         (vd, "NS v"),
    ]

    for ax, (fld, ttl) in zip(axes.flat, fields):
        pcm = ax.contourf(X, Y, fld, levels=30, cmap=cmap)
        ax.set_title(ttl)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        plt.colorbar(pcm, ax=ax, shrink=0.82)

    fig.savefig(out_prefix + ".png", dpi=220)
    fig.savefig(out_prefix + ".pdf")
    plt.close(fig)


# 周期域单方柱散射：QSRT / QMRT / NS 三组对比

def compare_periodic_square_scattering_qsrt_qmrt_ns(
    nx=256,
    ny=128,
    u0=0.03,
    v0=0.0,
    square_size=20,
    nsteps=2000,
    ns_dt=None,
    print_stride=50,
    out_dir="periodic_square_scattering_qsrt_qmrt_ns",
    use_wu_shao_rates=True,
):
    import os
    import math
    import numpy as np
    import pandas as pd

    os.makedirs(out_dir, exist_ok=True)


    # 1) QLBM solver

    params = QLBMParams(
        nx=nx,
        ny=ny,
        xmin=0.0,
        xmax=4.0,
        ymin=0.0,
        ymax=2.0,
    )
    solver = QuantumLBMUnaryPhysMRT(params)

    xmin, xmax = solver.xmin, solver.xmax
    ymin, ymax = solver.ymin, solver.ymax
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    # LBM 使用的黏性
    nu_used = solver.nu


    # 2) initialize

    f0, rho0, u_init, v_init, solid_mask, rectangles, rect = initialize_periodic_square_scattering_flow(
        solver,
        u0=u0,
        v0=v0,
        square_size=square_size,
        cx=nx // 3,
        cy=ny // 2,
        density0=1.0,
    )

    f_qsrt = f0.copy()
    f_qmrt = f0.copy()

    if use_wu_shao_rates:
        solver.set_wu_shao_mrt_rates()


    # 3) NS solver


    nu_lat = solver.nu

    # current synchronization choice
    dt_lbm = dx

    # convert lattice viscosity to physical viscosity
    nu_phys = nu_lat * dx * dx / dt_lbm

    dt_conv = 0.25 * min(dx / max(abs(u0), 1.0e-12), dy / max(abs(u0), 1.0e-12))
    dt_diff = 0.20 * min(dx * dx, dy * dy) / max(nu_phys, 1.0e-12)

    if ns_dt is None:
        ns_dt = min(dt_conv, dt_diff)
    else:
        ns_dt = min(ns_dt, dt_conv, dt_diff)

    ns = PeriodicSquareScatteringNS2D(
        nx=nx,
        ny=ny,
        Lx=xmax - xmin,
        Ly=ymax - ymin,
        square_size=square_size,
        u0=u0,
        v0=v0,
        nu=nu_phys,
        cx=nx // 3,
        cy=ny // 2,
    )

    print("=" * 90)
    print(f"[sync setup] dx={dx:.6e}, dy={dy:.6e}")
    print(f"[sync setup] dt_lbm={dt_lbm:.6e}, ns_dt={ns_dt:.6e}")
    print(f"[viscosity ] nu_lat={nu_lat:.6e}, nu_phys={nu_phys:.6e}, tau={solver.tau:.6f}, omega={solver.omega:.6f}")
    print("=" * 90)


    t_now = 0.0
    ns_done = 0

    hist = {
        "iter": [],
        "time": [],
        "err_u_qsrt_vs_ns": [],
        "err_v_qsrt_vs_ns": [],
        "err_w_qsrt_vs_ns": [],
        "err_u_qmrt_vs_ns": [],
        "err_v_qmrt_vs_ns": [],
        "err_w_qmrt_vs_ns": [],
        "err_u_qmrt_vs_qsrt": [],
        "err_v_qmrt_vs_qsrt": [],
        "err_w_qmrt_vs_qsrt": [],
        "umax_qsrt": [],
        "umax_qmrt": [],
        "umax_ns": [],
    }


    # 4) main loop

    for it in range(1, nsteps + 1):
        f_qsrt_old = f_qsrt.copy()
        f_qmrt_old = f_qmrt.copy()

        # QSRT
        f_qsrt = solver.step_qsrt_hybrid_quantum_stream_bc(
            f_qsrt,
            rectangles=rectangles,
            rebuild_T=False,
            return_intermediate=False
        )
        safe_nan_check("f_qsrt", f_qsrt)

        # QMRT
        if use_wu_shao_rates:
            solver.set_wu_shao_mrt_rates()
        f_qmrt = solver.step_qmrt_hybrid_quantum_stream_bc(
            f_qmrt,
            rectangles=rectangles,
            rebuild_T=False,
            use_quantum_collision=True,
            return_intermediate=False
        )
        safe_nan_check("f_qmrt", f_qmrt)

        # NS 同步到同一“外层时间”
        t_now += dt_lbm
        target_ns_steps = int(math.floor(t_now / ns_dt + 1.0e-12))
        while ns_done < target_ns_steps:
            ns.step(ns_dt, poisson_iters=150)
            ns_done += 1

        if (it % print_stride == 0) or (it == 1) or (it == nsteps):
            rho_s, u_s, v_s = solver.f_to_macro(f_qsrt)
            rho_m, u_m, v_m = solver.f_to_macro(f_qmrt)

            u_n = ns.u.copy()
            v_n = ns.v.copy()

            u_s[solid_mask] = 0.0
            v_s[solid_mask] = 0.0
            u_m[solid_mask] = 0.0
            v_m[solid_mask] = 0.0
            u_n[solid_mask] = 0.0
            v_n[solid_mask] = 0.0

            w_s = compute_channel_vorticity_fd(u_s, v_s, xmin, xmax, ymin, ymax)
            w_m = compute_channel_vorticity_fd(u_m, v_m, xmin, xmax, ymin, ymax)
            w_n = ns.vorticity()
            w_n[solid_mask] = 0.0

            err_u_sn = compute_l2_error(u_s, u_n, mask=solid_mask)
            err_v_sn = compute_l2_error(v_s, v_n, mask=solid_mask)
            err_w_sn = compute_l2_error(w_s, w_n, mask=solid_mask)

            err_u_mn = compute_l2_error(u_m, u_n, mask=solid_mask)
            err_v_mn = compute_l2_error(v_m, v_n, mask=solid_mask)
            err_w_mn = compute_l2_error(w_m, w_n, mask=solid_mask)

            err_u_ms = compute_l2_error(u_m, u_s, mask=solid_mask)
            err_v_ms = compute_l2_error(v_m, v_s, mask=solid_mask)
            err_w_ms = compute_l2_error(w_m, w_s, mask=solid_mask)

            hist["iter"].append(it)
            hist["time"].append(t_now)
            hist["err_u_qsrt_vs_ns"].append(float(err_u_sn))
            hist["err_v_qsrt_vs_ns"].append(float(err_v_sn))
            hist["err_w_qsrt_vs_ns"].append(float(err_w_sn))
            hist["err_u_qmrt_vs_ns"].append(float(err_u_mn))
            hist["err_v_qmrt_vs_ns"].append(float(err_v_mn))
            hist["err_w_qmrt_vs_ns"].append(float(err_w_mn))
            hist["err_u_qmrt_vs_qsrt"].append(float(err_u_ms))
            hist["err_v_qmrt_vs_qsrt"].append(float(err_v_ms))
            hist["err_w_qmrt_vs_qsrt"].append(float(err_w_ms))
            hist["umax_qsrt"].append(float(np.max(np.abs(u_s))))
            hist["umax_qmrt"].append(float(np.max(np.abs(u_m))))
            hist["umax_ns"].append(float(np.max(np.abs(u_n))))

            ds = np.max(np.abs(f_qsrt - f_qsrt_old))
            dm = np.max(np.abs(f_qmrt - f_qmrt_old))

            print(
                f"[periodic square QSRT/QMRT/NS] "
                f"it={it:6d}, t={t_now:.6e}, ns_done={ns_done:6d}, "
                f"diff_qsrt={ds:.6e}, diff_qmrt={dm:.6e}, "
                f"Err(QSRT-NS,u/v/w)=({err_u_sn:.6e}, {err_v_sn:.6e}, {err_w_sn:.6e}), "
                f"Err(QMRT-NS,u/v/w)=({err_u_mn:.6e}, {err_v_mn:.6e}, {err_w_mn:.6e}), "
                f"Err(QMRT-QSRT,u/v/w)=({err_u_ms:.6e}, {err_v_ms:.6e}, {err_w_ms:.6e})"
            )


    # 5) final fields

    rho_s, u_s, v_s = solver.f_to_macro(f_qsrt)
    rho_m, u_m, v_m = solver.f_to_macro(f_qmrt)
    u_n = ns.u.copy()
    v_n = ns.v.copy()

    u_s[solid_mask] = 0.0
    v_s[solid_mask] = 0.0
    u_m[solid_mask] = 0.0
    v_m[solid_mask] = 0.0
    u_n[solid_mask] = 0.0
    v_n[solid_mask] = 0.0

    w_s = compute_channel_vorticity_fd(u_s, v_s, xmin, xmax, ymin, ymax)
    w_m = compute_channel_vorticity_fd(u_m, v_m, xmin, xmax, ymin, ymax)
    w_n = ns.vorticity()
    w_n[solid_mask] = 0.0

    # 导出 dat
    solver.export_flow_field_dat(
        os.path.join(out_dir, "qsrt_periodic_square.dat"),
        rho=rho_s, u=u_s, v=v_s, vor=w_s,
        zone_title="QSRT_periodic_square"
    )
    solver.export_flow_field_dat(
        os.path.join(out_dir, "qmrt_periodic_square.dat"),
        rho=rho_m, u=u_m, v=v_m, vor=w_m,
        zone_title="QMRT_periodic_square"
    )
    solver.export_flow_field_dat(
        os.path.join(out_dir, "ns_periodic_square.dat"),
        rho=np.ones_like(u_n), u=u_n, v=v_n, vor=w_n,
        zone_title="NS_periodic_square"
    )

    # 对比图
    x = np.linspace(xmin, xmax, nx, endpoint=False)
    y = np.linspace(ymin, ymax, ny, endpoint=False)
    save_three_field_compare_periodic(
        x, y,
        u_s, v_s, w_s,
        u_m, v_m, w_m,
        u_n, v_n, w_n,
        solid_mask,
        os.path.join(out_dir, "periodic_square_qsrt_qmrt_ns")
    )

    diag_df = pd.DataFrame([{
        "nx": int(nx),
        "ny": int(ny),
        "u0": float(u0),
        "v0": float(v0),
        "square_size": int(square_size),
        "tau": float(solver.tau),
        "omega": float(solver.omega),
        "nu": float(nu_used),
        "ns_dt": float(ns_dt),
        "lbm_dt": float(dt_lbm),
        "nsteps": int(nsteps),
        "err_u_qsrt_vs_ns": float(compute_l2_error(u_s, u_n, mask=solid_mask)),
        "err_v_qsrt_vs_ns": float(compute_l2_error(v_s, v_n, mask=solid_mask)),
        "err_w_qsrt_vs_ns": float(compute_l2_error(w_s, w_n, mask=solid_mask)),
        "err_u_qmrt_vs_ns": float(compute_l2_error(u_m, u_n, mask=solid_mask)),
        "err_v_qmrt_vs_ns": float(compute_l2_error(v_m, v_n, mask=solid_mask)),
        "err_w_qmrt_vs_ns": float(compute_l2_error(w_m, w_n, mask=solid_mask)),
        "err_u_qmrt_vs_qsrt": float(compute_l2_error(u_m, u_s, mask=solid_mask)),
        "err_v_qmrt_vs_qsrt": float(compute_l2_error(v_m, v_s, mask=solid_mask)),
        "err_w_qmrt_vs_qsrt": float(compute_l2_error(w_m, w_s, mask=solid_mask)),
        "umax_qsrt": float(np.max(np.abs(u_s))),
        "umax_qmrt": float(np.max(np.abs(u_m))),
        "umax_ns": float(np.max(np.abs(u_n))),
    }])

    diag_df.to_csv(
        os.path.join(out_dir, "periodic_square_scattering_qsrt_qmrt_ns_summary.csv"),
        index=False
    )
    pd.DataFrame(hist).to_csv(
        os.path.join(out_dir, "periodic_square_scattering_qsrt_qmrt_ns_history.csv"),
        index=False
    )

    return {
        "solver": solver,
        "ns": ns,
        "solid_mask": solid_mask,
        "rectangles": rectangles,
        "u_qsrt": u_s, "v_qsrt": v_s, "w_qsrt": w_s,
        "u_qmrt": u_m, "v_qmrt": v_m, "w_qmrt": w_m,
        "u_ns": u_n,   "v_ns": v_n,   "w_ns": w_n,
        "diag_df": diag_df,
        "hist": hist,
        "out_dir": out_dir,
    }


@dataclass
class TrueShotDiagnostics:
    """Sampling statistics for one full collision field."""
    nonzero_nodes: int
    circuits_executed: int
    backend_measurement_shots: int
    rms_amplitude_standard_error: float
    mean_postselection_probability: float


def _prepare_local_real_unary_state(solver, circuit, direction_register, vector, atol=1.0e-15):
    """Encode one normalized real D2Q9 vector in the unary subspace."""
    vector = np.asarray(vector, dtype=float).reshape(9)
    norm = float(np.linalg.norm(vector))
    if norm <= float(atol):
        return norm, 1.0

    pivot = int(np.argmax(np.abs(vector)))
    global_sign = 1.0 if vector[pivot] >= 0.0 else -1.0
    target = global_sign * vector / norm
    circuit.x(direction_register[pivot])
    residual = 1.0
    for direction in range(9):
        if direction == pivot:
            continue
        value = float(target[direction])
        next_residual = math.sqrt(max(0.0, residual * residual - value * value))
        if residual > float(atol):
            theta = math.atan2(value / residual, next_residual / residual)
            solver._givens_pair_real(
                circuit, direction_register, pivot, direction, theta
            )
        residual = next_residual
    return norm, global_sign


def _build_local_bgk_collision_unitary(solver, delta_local):
    """Build A such that A|0> contains the locally collided amplitudes."""
    direction_register = QuantumRegister(9, "Dir")
    ancilla = QuantumRegister(1, "anc")
    circuit = QuantumCircuit(direction_register, ancilla, name="A_delta_BGK")
    norm, global_sign = _prepare_local_real_unary_state(
        solver, circuit, direction_register, delta_local
    )
    collision = solver.build_bgk_amplitude_circuit(omega=float(solver.omega))
    circuit.compose(
        collision,
        qubits=list(direction_register) + list(ancilla),
        inplace=True,
    )
    return circuit, norm, global_sign


def _postselection_circuit(local_unitary):
    direction_register = QuantumRegister(9, "Dir")
    ancilla = QuantumRegister(1, "anc")
    classical = ClassicalRegister(1, "post")
    circuit = QuantumCircuit(direction_register, ancilla, classical)
    circuit.compose(
        local_unitary,
        qubits=list(direction_register) + list(ancilla),
        inplace=True,
    )
    circuit.measure(ancilla[0], classical[0])
    return circuit


def _signed_amplitude_circuit(local_unitary, direction):
    """Hadamard test for Re(<e_direction,anc=0|A|0>)."""
    probe = local_unitary.copy()
    probe.x(probe.qubits[int(direction)])
    controlled_probe = probe.to_gate(label=f"V{direction}").control(1)

    hadamard_qubit = QuantumRegister(1, "h")
    direction_register = QuantumRegister(9, "Dir")
    ancilla = QuantumRegister(1, "anc")
    classical = ClassicalRegister(1, "readout")
    circuit = QuantumCircuit(
        hadamard_qubit, direction_register, ancilla, classical
    )
    circuit.h(hadamard_qubit[0])
    circuit.append(
        controlled_probe,
        [hadamard_qubit[0]] + list(direction_register) + list(ancilla),
    )
    circuit.h(hadamard_qubit[0])
    circuit.measure(hadamard_qubit[0], classical[0])
    return circuit


def _probability_zero(counts, shots):
    return float(counts.get("0", 0)) / float(shots)


def sample_local_collision_field_true_shots(
    solver,
    delta,
    shots,
    fluid_mask,
    backend,
    seed,
    node_batch_size=8,
    transpile_optimization_level=0,
    zero_tolerance=1.0e-14,
    conservation_projection=True,
):
    """Measure every active node; no ideal statevector reconstructs amplitudes."""
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (9, solver.ny, solver.nx):
        raise ValueError(f"delta has shape {delta.shape}, expected {(9, solver.ny, solver.nx)}")
    fluid_mask = np.asarray(fluid_mask, dtype=bool)
    if fluid_mask.shape != (solver.ny, solver.nx):
        raise ValueError("fluid_mask has the wrong shape")
    shots = int(shots)
    node_batch_size = int(node_batch_size)
    if shots <= 0 or node_batch_size <= 0:
        raise ValueError("shots and node_batch_size must be positive")

    active_nodes = [
        (iy, ix)
        for iy in range(solver.ny)
        for ix in range(solver.nx)
        if fluid_mask[iy, ix]
        and np.linalg.norm(delta[:, iy, ix]) > float(zero_tolerance)
    ]
    delta_star = np.zeros_like(delta)
    amplitude_variance_sum = 0.0
    amplitude_count = 0
    postselection_sum = 0.0
    rng = np.random.default_rng(int(seed))

    for batch_start in range(0, len(active_nodes), node_batch_size):
        nodes = active_nodes[batch_start:batch_start + node_batch_size]
        circuits = []
        node_info = []
        for iy, ix in nodes:
            local_unitary, norm, global_sign = _build_local_bgk_collision_unitary(
                solver, delta[:, iy, ix]
            )
            first = len(circuits)
            circuits.append(_postselection_circuit(local_unitary))
            circuits.extend(
                _signed_amplitude_circuit(local_unitary, direction)
                for direction in range(9)
            )
            node_info.append((iy, ix, norm, global_sign, first))

        compiled = transpile(
            circuits,
            backend,
            optimization_level=int(transpile_optimization_level),
        )
        result = backend.run(
            compiled,
            shots=shots,
            seed_simulator=int(rng.integers(0, np.iinfo(np.int32).max)),
        ).result()

        for iy, ix, norm, global_sign, first in node_info:
            postselection_sum += _probability_zero(result.get_counts(first), shots)
            for direction in range(9):
                p_zero = _probability_zero(
                    result.get_counts(first + 1 + direction), shots
                )
                amplitude = 2.0 * p_zero - 1.0
                delta_star[direction, iy, ix] = global_sign * norm * amplitude
                amplitude_variance_sum += (
                    norm * norm * max(0.0, 1.0 - amplitude * amplitude) / shots
                )
                amplitude_count += 1

    if conservation_projection and active_nodes:
        measured_moments = solver.f_to_orth(delta_star)
        original_moments = solver.f_to_orth(delta)
        measured_moments[list(solver.cons_idx)] = original_moments[list(solver.cons_idx)]
        delta_star = solver.orth_to_f(measured_moments)

    circuits_executed = 10 * len(active_nodes)
    diagnostics = TrueShotDiagnostics(
        nonzero_nodes=len(active_nodes),
        circuits_executed=circuits_executed,
        backend_measurement_shots=circuits_executed * shots,
        rms_amplitude_standard_error=math.sqrt(
            amplitude_variance_sum / max(1, amplitude_count)
        ),
        mean_postselection_probability=(
            postselection_sum / len(active_nodes) if active_nodes else 1.0
        ),
    )
    return delta_star, diagnostics


def step_square_qsrt_true_shots(
    solver,
    f,
    solid_mask,
    rectangles,
    shots,
    backend,
    seed,
    node_batch_size=8,
    transpile_optimization_level=0,
    conservation_projection=True,
    stabilize=True,
):
    """One full QSRT step whose local collision field comes from Aer counts."""
    rho, u, v = solver.f_to_macro(f)
    feq = solver.get_equil(rho, u, v)
    delta = f - feq
    delta_star, diagnostics = sample_local_collision_field_true_shots(
        solver=solver,
        delta=delta,
        shots=shots,
        fluid_mask=~solid_mask,
        backend=backend,
        seed=seed,
        node_batch_size=node_batch_size,
        transpile_optimization_level=transpile_optimization_level,
        conservation_projection=conservation_projection,
    )
    f_coll = feq + delta_star
    if stabilize:
        f_coll = solver.stabilize_populations(f_coll)
    f_stream = solver.apply_quantum_transport_array(f_coll, step=1)
    f_next = solver.apply_quantum_specular_bc_array(
        f_stream, rectangles=rectangles
    )
    if stabilize:
        f_next = solver.stabilize_populations(f_next)
    return f_next, diagnostics


def estimate_true_shot_workload(nx, ny, square_size, nsteps, shots_list=(512, 2048)):
    """Conservative estimate assuming every fluid node is active every step."""
    solid_nodes = int(square_size) * int(square_size)
    fluid_nodes = max(0, int(nx) * int(ny) - solid_nodes)
    circuits_per_step_per_case = 10 * fluid_nodes
    circuits_total = circuits_per_step_per_case * int(nsteps) * len(shots_list)
    backend_shots = (
        circuits_per_step_per_case * int(nsteps)
        * sum(int(value) for value in shots_list)
    )
    return {
        "fluid_nodes": fluid_nodes,
        "circuits_per_step_per_case": circuits_per_step_per_case,
        "circuits_total_upper_bound": circuits_total,
        "backend_measurement_shots_upper_bound": backend_shots,
    }


def save_true_shot_vorticity_comparison(x, y, w512, w2048, solid_mask, out_prefix):
    """Save 512, 2048 and their absolute difference with paper-style fonts."""
    X, Y = np.meshgrid(x, y, indexing="xy")
    valid = ~solid_mask
    field_vmax = max(
        float(np.max(np.abs(w512[valid]))),
        float(np.max(np.abs(w2048[valid]))),
        1.0e-14,
    )
    error = np.abs(w512 - w2048)
    error_vmax = max(float(np.max(error[valid])), 1.0e-14)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 12,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.2), constrained_layout=True)
    field_levels = np.linspace(-field_vmax, field_vmax, 61)
    error_levels = np.linspace(0.0, error_vmax, 61)
    field_mappable = None
    for ax, field, title in zip(
        axes[:2], (w512, w2048), ("512 shots", "2048 shots")
    ):
        field_mappable = ax.contourf(
            X, Y, np.ma.array(field, mask=solid_mask),
            levels=field_levels, cmap="RdBu_r", extend="both",
        )
        ax.contourf(
            X, Y, solid_mask.astype(float),
            levels=[0.5, 1.5], colors=["0.25"],
        )
        ax.set_title(title)

    error_mappable = axes[2].contourf(
        X, Y, np.ma.array(error, mask=solid_mask),
        levels=error_levels, cmap="Reds", extend="max",
    )
    axes[2].contourf(
        X, Y, solid_mask.astype(float),
        levels=[0.5, 1.5], colors=["0.25"],
    )
    axes[2].set_title(r"$|\omega_{512}-\omega_{2048}|$")
    for ax in axes:
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
    field_cbar = fig.colorbar(field_mappable, ax=axes[:2], shrink=0.90)
    field_cbar.set_label(r"$\omega$")
    error_cbar = fig.colorbar(error_mappable, ax=axes[2], shrink=0.90)
    error_cbar.set_label("Absolute vorticity difference")
    fig.savefig(out_prefix + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix + ".pdf", bbox_inches="tight")
    fig.savefig(out_prefix + ".svg", bbox_inches="tight")
    plt.close(fig)


def run_square_qsrt_true_shots_512_2048(
    nx=32,
    ny=16,
    u0=0.03,
    v0=0.0,
    square_size=4,
    tau=0.8,
    nsteps=20,
    shots_list=(512, 2048),
    print_stride=1,
    node_batch_size=16,
    transpile_optimization_level=0,
    conservation_projection=True,
    stabilize=True,
    seed=20260913,
    out_dir="periodic_square_true_shots_512_2048",
    allow_large_run=False,
    max_circuits_without_confirmation=250000,
):
    """Run true local finite-shot collision and feed measurements forward."""
    if nx & (nx - 1) or ny & (ny - 1):
        raise ValueError("nx and ny must be powers of two for quantum transport")
    os.makedirs(out_dir, exist_ok=True)
    workload = estimate_true_shot_workload(
        nx, ny, square_size, nsteps, shots_list=shots_list
    )
    print("=" * 88)
    print("True per-node, per-time-step Aer workload estimate")
    for key, value in workload.items():
        print(f"{key:42s}: {value:,}")
    print("=" * 88)
    if (
        workload["circuits_total_upper_bound"]
        > int(max_circuits_without_confirmation)
        and not bool(allow_large_run)
    ):
        raise RuntimeError(
            "Safety stop: estimated circuit count exceeds the configured limit. "
            "Reduce nx/ny/nsteps, or set allow_large_run=True after checking the estimate."
        )

    params = QLBMParams(
        nx=int(nx), ny=int(ny), tau=float(tau),
        xmin=0.0, xmax=4.0, ymin=0.0, ymax=2.0,
    )
    solver = QuantumLBMUnaryPhysMRT(params)
    f0, _, _, _, solid_mask, rectangles, _ = initialize_periodic_square_scattering_flow(
        solver,
        u0=float(u0),
        v0=float(v0),
        square_size=int(square_size),
        cx=int(nx) // 3,
        cy=int(ny) // 2,
        density0=1.0,
    )
    backend = AerSimulator()
    states = {int(shots): f0.copy() for shots in shots_list}
    cumulative_circuits = {int(shots): 0 for shots in shots_list}
    cumulative_backend_shots = {int(shots): 0 for shots in shots_list}
    history_rows = []

    for iteration in range(1, int(nsteps) + 1):
        for shots in shots_list:
            shots = int(shots)
            state, diagnostics = step_square_qsrt_true_shots(
                solver=solver,
                f=states[shots],
                solid_mask=solid_mask,
                rectangles=rectangles,
                shots=shots,
                backend=backend,
                seed=int(seed) + 1000003 * shots + iteration,
                node_batch_size=node_batch_size,
                transpile_optimization_level=transpile_optimization_level,
                conservation_projection=conservation_projection,
                stabilize=stabilize,
            )
            safe_nan_check(f"f_shots_{shots}", state)
            states[shots] = state
            cumulative_circuits[shots] += diagnostics.circuits_executed
            cumulative_backend_shots[shots] += diagnostics.backend_measurement_shots

            if iteration == 1 or iteration % int(print_stride) == 0 or iteration == int(nsteps):
                rho, u, v = solver.f_to_macro(state)
                u = u.copy(); v = v.copy(); rho = rho.copy()
                u[solid_mask] = 0.0
                v[solid_mask] = 0.0
                rho[solid_mask] = 0.0
                vor = compute_channel_vorticity_fd(
                    u, v, solver.xmin, solver.xmax, solver.ymin, solver.ymax
                )
                vor[solid_mask] = 0.0
                history_rows.append({
                    "iter": int(iteration),
                    "shots": shots,
                    "active_nodes": diagnostics.nonzero_nodes,
                    "circuits_this_step": diagnostics.circuits_executed,
                    "backend_shots_this_step": diagnostics.backend_measurement_shots,
                    "circuits_cumulative": cumulative_circuits[shots],
                    "backend_shots_cumulative": cumulative_backend_shots[shots],
                    "rms_amplitude_standard_error": diagnostics.rms_amplitude_standard_error,
                    "mean_postselection_probability": diagnostics.mean_postselection_probability,
                    "max_speed": float(np.max(np.hypot(u, v))),
                    "peak_vorticity": float(np.max(np.abs(vor))),
                    "enstrophy": 0.5 * float(np.mean(vor[~solid_mask] ** 2)),
                })
                print(
                    f"[true shots={shots}] it={iteration:5d}, "
                    f"active={diagnostics.nonzero_nodes:6d}, "
                    f"circuits={diagnostics.circuits_executed:7d}, "
                    f"RMS_SE={diagnostics.rms_amplitude_standard_error:.3e}, "
                    f"max|w|={np.max(np.abs(vor)):.3e}"
                )

    x = np.linspace(solver.xmin, solver.xmax, solver.nx, endpoint=False)
    y = np.linspace(solver.ymin, solver.ymax, solver.ny, endpoint=False)
    final_fields = {}
    summary_rows = []
    for shots in shots_list:
        shots = int(shots)
        rho, u, v = solver.f_to_macro(states[shots])
        rho = rho.copy(); u = u.copy(); v = v.copy()
        rho[solid_mask] = 0.0
        u[solid_mask] = 0.0
        v[solid_mask] = 0.0
        vor = compute_channel_vorticity_fd(
            u, v, solver.xmin, solver.xmax, solver.ymin, solver.ymax
        )
        vor[solid_mask] = 0.0
        final_fields[shots] = {"rho": rho, "u": u, "v": v, "vor": vor}
        solver.export_flow_field_dat(
            os.path.join(out_dir, f"qsrt_periodic_square_{shots}.dat"),
            rho=rho, u=u, v=v, vor=vor,
            zone_title=f"QSRT_true_Aer_shots_{shots}",
        )
        summary_rows.append({
            "shots": shots,
            "nx": int(nx), "ny": int(ny), "square_size": int(square_size),
            "tau": float(tau), "nsteps": int(nsteps), "seed": int(seed),
            "true_local_measurement_every_step": 1,
            "circuits_total": cumulative_circuits[shots],
            "backend_measurement_shots_total": cumulative_backend_shots[shots],
            "peak_vorticity": float(np.max(np.abs(vor))),
            "enstrophy": 0.5 * float(np.mean(vor[~solid_mask] ** 2)),
        })

    pd.DataFrame(history_rows).to_csv(
        os.path.join(out_dir, "true_shots_history.csv"), index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(out_dir, "true_shots_summary.csv"), index=False
    )
    w512 = final_fields[512]["vor"]
    w2048 = final_fields[2048]["vor"]
    save_true_shot_vorticity_comparison(
        x, y, w512, w2048, solid_mask,
        os.path.join(out_dir, "qsrt_true_shots_512_2048_vorticity"),
    )
    np.savez_compressed(
        os.path.join(out_dir, "qsrt_true_shots_512_2048_final_fields.npz"),
        x=x, y=y, solid_mask=solid_mask,
        rho_512=final_fields[512]["rho"],
        u_512=final_fields[512]["u"],
        v_512=final_fields[512]["v"],
        w_512=w512,
        rho_2048=final_fields[2048]["rho"],
        u_2048=final_fields[2048]["u"],
        v_2048=final_fields[2048]["v"],
        w_2048=w2048,
        absolute_vorticity_error=np.abs(w512 - w2048),
    )
    return {
        "solver": solver,
        "final_fields": final_fields,
        "history": history_rows,
        "summary": summary_rows,
        "out_dir": out_dir,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["deterministic", "shots"])
    parser.add_argument("--nx", type=int)
    parser.add_argument("--ny", type=int)
    parser.add_argument("--square-size", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out")
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--u0", type=float, default=0.03)
    parser.add_argument("--v0", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260913,
                        help="Base Aer seed for the finite-shot calculation.")
    parser.add_argument("--no-stabilize", action="store_true",
                        help="Disable population clipping in the finite-shot calculation.")
    parser.add_argument("--no-conservation-projection", action="store_true",
                        help="Disable sampled conserved-moment restoration.")
    parser.add_argument("--allow-large-run", action="store_true",
                        help="Allow more than 250000 estimated Aer circuits.")
    args = parser.parse_args()
    sampled = args.mode == "shots"
    nx = args.nx if args.nx is not None else (32 if sampled else 256)
    ny = args.ny if args.ny is not None else (16 if sampled else 128)
    size = args.square_size if args.square_size is not None else (4 if sampled else 20)
    steps = args.steps if args.steps is not None else (20 if sampled else 2000)
    if min(nx,ny) < 4 or nx & (nx-1) or ny & (ny-1) or not 0 < size < min(nx,ny) or steps < 1:
        parser.error("Use power-of-two grids, an interior obstacle and positive steps.")
    if not all(math.isfinite(x) for x in (args.tau, args.u0, args.v0)) or args.tau <= 0.5:
        parser.error("Use finite velocities and tau > 0.5.")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if not sampled and (args.no_stabilize or args.no_conservation_projection):
        parser.error("The safeguard switches apply only to mode shots.")
    if not sampled and args.tau != 0.8:
        parser.error("The recorded deterministic comparison uses tau=0.8.")
    options = dict(nx=nx, ny=ny, square_size=size, nsteps=steps,
                   u0=args.u0, v0=args.v0,
                   out_dir=args.out or f"results/square_{args.mode}")
    if sampled:
        run_square_qsrt_true_shots_512_2048(
            **options, tau=args.tau, seed=args.seed, stabilize=not args.no_stabilize,
            conservation_projection=not args.no_conservation_projection,
            allow_large_run=args.allow_large_run)
    else:
        compare_periodic_square_scattering_qsrt_qmrt_ns(**options)

if __name__ == "__main__":
    main()
