"""Gaussian vortex pair with node-wise Aer Hadamard readout."""
import numpy as np
import math
import matplotlib
matplotlib.use("Agg")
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

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import QFT, UnitaryGate
from qiskit_aer import Aer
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


    def write_scalar(self, vor, time, basename):
        name = self.name
        np.save(basename + str(time) + name + '.npy', vor)

    def write_file(self, vor, rho, time, name1=None, name2=None):
        name = self.name
        if name1 is None:
            name1 = 'vor'
        if name2 is None:
            name2 = 'rho'
        if name1 + name + '.npz' in os.listdir('.'):
            data = np.load(name1 + name + '.npz')
            data = dict(data)
        else:
            data = {}
        data[f'vor_{time}'] = vor
        np.savez(name1 + name + '.npz', **data)
        if name2 + name + '.npz' in os.listdir('.'):
            data = np.load(name2 + name + '.npz')
            data = dict(data)
        else:
            data = {}
        data[f'rho_{time}'] = rho
        np.savez(name2 + name + '.npz', **data)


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


    def set_viscosity(self, Re=None):# 涡参数
        if Re is None:
            Re = self.Re
        self.nu = 1 / Re
        self.tau = 0.5 + self.nu / self.cs2
        self.omega = 1.0 / self.tau
        self.tau_p = self.tau
        self.lambda_trt = 1.0 / 4.0
        self.tau_m = self.lambda_trt / (self.tau_p - 0.5) + 0.5
        self.omega_p = 1.0 / self.tau_p
        self.omega_m = 1.0 / self.tau_m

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


def check_elimination(Q, ops):
    A = Q.copy().astype(float)
    n = A.shape[0]

    for (i, j, th) in ops:
        c = math.cos(th)
        s = math.sin(th)
        G = np.eye(n)
        G[i, i] = c
        G[i, j] = -s
        G[j, i] = s
        G[j, j] = c
        A = G @ A

    print("diag(A_end) =", np.round(np.diag(A), 6))
    print("det(Q) =", np.linalg.det(Q))
    print("||A - I|| =", np.linalg.norm(A - np.eye(n)))
    return A

def reconstruct_Q_from_ops(ops, n):
    U = np.eye(n)

    # Q = G1^T G2^T ... Gm^T
    for (i, j, th) in ops:
        c = math.cos(-th)
        s = math.sin(-th)

        Gt = np.eye(n)
        Gt[i, i] = c
        Gt[i, j] = -s
        Gt[j, i] = s
        Gt[j, j] = c

        U = U @ Gt   # 右乘，保持 G1^T G2^T ... 的自然顺序

    return U


def export_single_node_quantum_circuit(
    solver: QuantumLBMUnary,
    out_dir: str = 'quantum_circuit_outputs',
    circuit_kind: str = 'mrt_collision',
    rectangles: Optional[List[Dict[str, int]]] = None,
    scale: float = 0.7,
    fold: int = -1,
):
    """
    Export a single-node quantum circuit diagram.

    Parameters
    ----------
    solver : QuantumLBMUnary
    out_dir : output folder
    circuit_kind :
        'mrt_collision' : local single-node MRT collision circuit (Dir + anc)
        'transport'     : transport circuit (Dir + X + Y)
        'one_step'      : one-step circuit with MRT collision + transport + BC
    rectangles : optional wall rectangles, only used when circuit_kind='one_step'
    scale : matplotlib drawer scale
    fold : qiskit drawer fold parameter

    Returns
    -------
    info : dict with saved paths and generated circuit
    """
    if rectangles is None:
        rectangles = []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = circuit_kind.lower()
    if ck == 'mrt_collision':
        qc = solver.build_mrt_amplitude_circuit()
        stem = 'single_node_mrt_collision_circuit'
    elif ck == 'transport':
        qc = solver.build_transport_circuit()
        stem = 'single_node_transport_circuit'
    elif ck == 'one_step':
        qc = solver.build_one_step_mrt_stream_bc_circuit(rectangles=rectangles)
        stem = 'single_node_one_step_circuit'
    else:
        raise ValueError("circuit_kind must be one of: 'mrt_collision', 'transport', 'one_step'")

    png_path = out_dir / f'{stem}.png'
    txt_path = out_dir / f'{stem}.txt'

    # Always save a text diagram as a fallback.
    txt_path.write_text(str(qc.draw(output='text', fold=120, idle_wires=False)))

    try:
        fig = qc.draw(output='mpl', fold=fold, idle_wires=False, scale=scale)
        fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        png_saved = True
    except Exception as e:
        png_saved = False
        png_path = None
        fallback_path = out_dir / f'{stem}_draw_error.txt'
        fallback_path.write_text(repr(e))

    return {
        'circuit': qc,
        'text_path': str(txt_path),
        'png_path': None if png_path is None else str(png_path),
        'png_saved': png_saved,
    }


class TGVortexDNS2D:
    """
    2D incompressible NS / DNS reference solver
    periodic BC on [xmin,xmax] x [ymin,ymax]
    equation in vorticity form:
        w_t + u w_x + v w_y = nu Laplacian(w)
    """

    def __init__(
        self,
        nx=128,
        ny=128,
        xmin=-np.pi,
        xmax=np.pi,
        ymin=-np.pi,
        ymax=np.pi,
        nu=0.01,
        dtype_real=np.float64,
        dtype_complex=np.complex128,
    ):
        self.nx = nx
        self.ny = ny
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.Lx = xmax - xmin
        self.Ly = ymax - ymin
        self.nu = nu

        self.dtype_real = dtype_real
        self.dtype_complex = dtype_complex

        self.dx = self.Lx / nx
        self.dy = self.Ly / ny

        self.x = np.linspace(xmin, xmax, nx, endpoint=False, dtype=dtype_real)
        self.y = np.linspace(ymin, ymax, ny, endpoint=False, dtype=dtype_real)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="xy")

        kx_1d = 2.0 * np.pi * np.fft.fftfreq(nx, d=self.dx)
        ky_1d = 2.0 * np.pi * np.fft.fftfreq(ny, d=self.dy)
        self.kx, self.ky = np.meshgrid(kx_1d, ky_1d, indexing="xy")

        self.k2 = self.kx**2 + self.ky**2
        self.k2_nozero = self.k2.copy()
        self.k2_nozero[0, 0] = 1.0

        # 2/3 de-aliasing
        kx_cut = (2.0 / 3.0) * np.max(np.abs(kx_1d))
        ky_cut = (2.0 / 3.0) * np.max(np.abs(ky_1d))
        self.dealias = ((np.abs(self.kx) <= kx_cut) &
                        (np.abs(self.ky) <= ky_cut))

    def _safe_dealias_hat(self, hat):
        return np.where(self.dealias, hat, 0.0 + 0.0j).astype(self.dtype_complex, copy=False)

    def velocity_to_vorticity(self, u, v):
        """
        omega = dv/dx - du/dy
        """
        u_hat = np.fft.fft2(u).astype(self.dtype_complex)
        v_hat = np.fft.fft2(v).astype(self.dtype_complex)
        u_hat = self._safe_dealias_hat(u_hat)
        v_hat = self._safe_dealias_hat(v_hat)

        w_hat = 1j * self.kx * v_hat - 1j * self.ky * u_hat
        w = np.fft.ifft2(w_hat).real.astype(self.dtype_real)
        return w

    def omega_to_stream_hat(self, w_hat):
        """
        对应：
            omega = dv/dx - du/dy
            u = dpsi/dy
            v = -dpsi/dx

        有：
            omega = -Delta psi
        Fourier 空间：
            omega_hat = k^2 psi_hat
            psi_hat = omega_hat / k^2
        """
        psi_hat = w_hat / self.k2_nozero
        psi_hat[0, 0] = 0.0
        return psi_hat

    def omega_to_velocity(self, w):
        w_hat = np.fft.fft2(w).astype(self.dtype_complex)
        w_hat = self._safe_dealias_hat(w_hat)

        psi_hat = self.omega_to_stream_hat(w_hat)
        u_hat = 1j * self.ky * psi_hat
        v_hat = -1j * self.kx * psi_hat

        u = np.fft.ifft2(u_hat).real.astype(self.dtype_real)
        v = np.fft.ifft2(v_hat).real.astype(self.dtype_real)
        return u, v

    def adv_rhs(self, w):
        w_hat = np.fft.fft2(w).astype(self.dtype_complex)
        w_hat = self._safe_dealias_hat(w_hat)

        psi_hat = self.omega_to_stream_hat(w_hat)
        u_hat = 1j * self.ky * psi_hat
        v_hat = -1j * self.kx * psi_hat

        wx_hat = 1j * self.kx * w_hat
        wy_hat = 1j * self.ky * w_hat

        u = np.fft.ifft2(u_hat).real.astype(self.dtype_real)
        v = np.fft.ifft2(v_hat).real.astype(self.dtype_real)
        wx = np.fft.ifft2(wx_hat).real.astype(self.dtype_real)
        wy = np.fft.ifft2(wy_hat).real.astype(self.dtype_real)

        adv = u * wx + v * wy
        adv_hat = np.fft.fft2(adv).astype(self.dtype_complex)
        adv_hat = self._safe_dealias_hat(adv_hat)

        rhs = np.fft.ifft2(-adv_hat).real.astype(self.dtype_real)
        return rhs

    def diffuse_exact(self, w, dt, half=False):
        fac_dt = 0.5 * dt if half else dt
        w_hat = np.fft.fft2(w).astype(self.dtype_complex)
        w_hat = self._safe_dealias_hat(w_hat)
        w_hat *= np.exp(-self.nu * self.k2 * fac_dt)
        w_new = np.fft.ifft2(w_hat).real.astype(self.dtype_real)
        return w_new

    def step_strang_rk4(self, w, dt):
        # 1/2 diffusion
        w1 = self.diffuse_exact(w, dt, half=True)

        # advection RK4
        k1 = self.adv_rhs(w1)
        k2 = self.adv_rhs(w1 + 0.5 * dt * k1)
        k3 = self.adv_rhs(w1 + 0.5 * dt * k2)
        k4 = self.adv_rhs(w1 + dt * k3)
        w2 = w1 + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # 1/2 diffusion
        w3 = self.diffuse_exact(w2, dt, half=True)
        return w3

    def diagnostics_from_w(self, w):
        u, v = self.omega_to_velocity(w)
        ke = 0.5 * np.mean(u*u + v*v)
        ens = np.mean(w*w)
        return u, v, ke, ens


class GaussianPairDNS2D(TGVortexDNS2D):
    def __init__(self, nx=128, ny=128, Lx=2*np.pi, Ly=2*np.pi, Re=350.0, U_ref=1.0, vortex_sign=-1.0, **kwargs):
        nu = U_ref * Lx / Re
        super().__init__(nx=nx, ny=ny, xmin=0.0, xmax=Lx, ymin=0.0, ymax=Ly, nu=nu, **kwargs)
        self.Re = Re
        self.vortex_sign = float(vortex_sign)

    def gaussian_pair_vorticity(
        self,
        center_x_left=np.pi - 0.60,
        center_x_right=np.pi + 0.60,
        center_y=np.pi,
        sigma=0.22,
        peak=1.0,
    ):
        _, _, _, _, _, _, w0 = gaussian_pair_velocity(
            nx=self.nx, ny=self.ny,
            xmin=self.xmin, xmax=self.xmax,
            ymin=self.ymin, ymax=self.ymax,
            center_y=center_y,
            center_x_left=center_x_left,
            center_x_right=center_x_right,
            sigma=sigma, peak=peak,
            vortex_sign=self.vortex_sign,
        )
        return w0

    def diagnostics(self, w):
        return self.diagnostics_from_w(w)

    def step_rk4(self, w, dt):
        return self.step_strang_rk4(w, dt)


def gaussian_pair_velocity(
    nx=128,
    ny=128,
    xmin=0.0,
    xmax=2.0*np.pi,
    ymin=0.0,
    ymax=2.0*np.pi,
    center_y=np.pi,
    center_x_left=np.pi - 0.60,
    center_x_right=np.pi + 0.60,
    sigma=0.22,
    peak=1.0,
    vortex_sign=-1.0,
):
    """
    由双高斯涡量场通过流函数恢复速度场。
    两个同号高斯涡，周期区域 [0,2π]×[0,2π]。

    说明
    ----
    为与外部 FPS-NS 结果的速度方向约定保持一致，这里默认采用
    vortex_sign = -1.0，即将双高斯涡量整体取反。这样由流函数恢复的
    u、v 方向也会整体翻转。
    """
    x = np.linspace(xmin, xmax, nx, endpoint=False)
    y = np.linspace(ymin, ymax, ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="xy")

    def periodic_dx(X, xc, Lx):
        return (X - xc + 0.5 * Lx) % Lx - 0.5 * Lx

    def periodic_dy(Y, yc, Ly):
        return (Y - yc + 0.5 * Ly) % Ly - 0.5 * Ly

    Lx = xmax - xmin
    Ly = ymax - ymin

    dx1 = periodic_dx(X, center_x_left, Lx)
    dy1 = periodic_dy(Y, center_y, Ly)
    dx2 = periodic_dx(X, center_x_right, Lx)
    dy2 = periodic_dy(Y, center_y, Ly)

    w0 = peak * np.exp(-(dx1*dx1 + dy1*dy1) / (2.0 * sigma*sigma))
    w0 += peak * np.exp(-(dx2*dx2 + dy2*dy2) / (2.0 * sigma*sigma))
    w0 *= float(vortex_sign)

    dx = Lx / nx
    dy = Ly / ny
    kx_1d = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky_1d = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing="xy")
    k2 = kx*kx + ky*ky
    k2_nozero = k2.copy()
    k2_nozero[0, 0] = 1.0

    w_hat = np.fft.fft2(w0)
    psi_hat = w_hat / k2_nozero
    psi_hat[0, 0] = 0.0
    u_hat = 1j * ky * psi_hat
    v_hat = -1j * kx * psi_hat
    u0 = np.fft.ifft2(u_hat).real
    v0 = np.fft.ifft2(v_hat).real

    return x, y, X, Y, u0, v0, w0

def compute_l2_error(a, b):
    denom = np.sqrt(np.mean(b**2)) + 1e-15
    return np.sqrt(np.mean((a - b)**2)) / denom

def compute_peak_vorticity(w):
    return float(np.max(np.abs(np.asarray(w))))

def estimate_two_core_distance(x, y, w):
    """
    Estimate the distance between the two strongest positive-vorticity cores.
    Returns only Python floats in the output.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    w = np.asarray(w)

    if x.ndim == 2:
        x = x[0, :]
    if y.ndim == 2:
        y = y[:, 0]

    x = x.ravel()
    y = y.ravel()

    wpos = np.maximum(w, 0.0)
    ny, nx = w.shape

    n_pick = min(8, wpos.size)
    flat_idx = np.argpartition(wpos.ravel(), -n_pick)[-n_pick:]
    cand = []
    for idx in flat_idx:
        iy, ix = np.unravel_index(int(idx), (ny, nx))
        cand.append((float(wpos[iy, ix]), int(iy), int(ix)))

    cand.sort(reverse=True, key=lambda t: t[0])

    _, iy1, ix1 = cand[0]

    iy2, ix2 = iy1, ix1
    found = False
    for _, iy, ix in cand[1:]:
        if abs(ix - ix1) > 2 or abs(iy - iy1) > 2:
            iy2, ix2 = iy, ix
            found = True
            break

    x1 = float(x[ix1])
    y1 = float(y[iy1])

    if not found:
        return 0.0, (x1, y1), (x1, y1)

    x2 = float(x[ix2])
    y2 = float(y[iy2])
    d = float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
    return d, (x1, y1), (x2, y2)


# 1) 统一的二维涡量计算函数
#    omega = dv/dx - du/dy

def velocity_to_vorticity_fd(u, v, xmin, xmax, ymin, ymax):
    """
    周期边界中心差分：
        omega = dv/dx - du/dy
    """
    ny, nx = u.shape
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    u_ext = np.pad(u, ((1, 1), (1, 1)), mode='wrap')
    v_ext = np.pad(v, ((1, 1), (1, 1)), mode='wrap')

    dvdx = (v_ext[1:-1, 2:] - v_ext[1:-1, :-2]) / (2.0 * dx)
    dudy = (u_ext[2:, 1:-1] - u_ext[:-2, 1:-1]) / (2.0 * dy)

    return dvdx - dudy

def save_gaussian_pair_comparison_figure(
    x, y,
    uq, vq, wq,
    uc, vc, wc,
    ud, vd, wd,
    step, out_prefix, dpi=220, cmap="RdBu_r"
):
    X, Y = np.meshgrid(x, y, indexing="xy")
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 10.0), constrained_layout=True)

    fields = [
        (wq, "QOM-BGK vorticity"),
        (wc, "Classic BGK vorticity"),
        (wd, "FPS-NS vorticity"),
        (uq, "QOM-BGK u"),
        (uc, "Classic BGK u"),
        (ud, "FPS-NS u"),
        (vq, "QOM-BGK v"),
        (vc, "Classic BGK v"),
        (vd, "FPS-NS v"),
    ]

    for ax, (fld, ttl) in zip(axes.flat, fields):
        pcm = ax.pcolormesh(X, Y, fld, shading="auto", cmap=cmap)
        ax.set_aspect("equal")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(pcm, ax=ax, shrink=0.85)

    fig.suptitle(f"2D Gaussian pair comparison, step={step}", fontsize=13)
    fig.savefig(out_prefix + ".png", dpi=dpi)
    fig.savefig(out_prefix + ".pdf")
    plt.close(fig)


def save_gaussian_pair_line_compare(
    x, y_mid,
    uq, uc, ud,
    vq, vc, vd,
    wq, wc, wd,
    step, out_prefix, dpi=220
):
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 8.8), constrained_layout=True)

    axes[0].plot(x, uq, lw=2.0, label="QOM-BGK")
    axes[0].plot(x, uc, lw=2.0, ls="--", label="Classic BGK")
    axes[0].plot(x, ud, lw=2.0, ls=":", label="FPS-NS")
    axes[0].set_ylabel(r"$u(x,y_{mid})$")
    axes[0].legend()

    axes[1].plot(x, vq, lw=2.0, label="QOM-BGK")
    axes[1].plot(x, vc, lw=2.0, ls="--", label="Classic BGK")
    axes[1].plot(x, vd, lw=2.0, ls=":", label="FPS-NS")
    axes[1].set_ylabel(r"$v(x,y_{mid})$")

    axes[2].plot(x, wq, lw=2.0, label="QOM-BGK")
    axes[2].plot(x, wc, lw=2.0, ls="--", label="Classic BGK")
    axes[2].plot(x, wd, lw=2.0, ls=":", label="FPS-NS")
    axes[2].set_ylabel(r"$\omega(x,y_{mid})$")
    axes[2].set_xlabel("x")

    fig.suptitle(f"Midline comparison at y={y_mid:.4f}, step={step}", fontsize=12)
    fig.savefig(out_prefix + ".png", dpi=dpi)
    fig.savefig(out_prefix + ".pdf")
    plt.close(fig)

def _to_scalar(v):
    """
    将 numpy 标量、0维数组、单元素数组、普通 Python 标量
    统一转成可写入 csv / DataFrame 的 Python 标量。
    """
    import numpy as np

    if v is None:
        return None

    # Python 原生标量
    if isinstance(v, (int, float, str, bool)):
        return v

    # numpy 标量
    if isinstance(v, np.generic):
        return v.item()

    # numpy 数组
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return v.item()
        if v.size == 1:
            return v.reshape(-1)[0].item()
        return v.tolist()

    # 兜底
    try:
        return float(v)
    except Exception:
        return v


# 9) 主函数：比较 Gaussian pair 的 QBGK / classic BGK / DNS


def compare_2d_gaussian_pair_qbgk_classic_dns(
    nx=128,
    ny=128,
    Re=350.0,
    t_end=None,
    lbm_dt=None,
    dns_dt=None,
    out_dir="gaussian_pair_compare_physical_time_calibrated",
    vis_stride_steps=100,
    print_stride_steps=50,
    output_times=None,
    center_y=np.pi,
    center_x_left=np.pi - 0.60,
    center_x_right=np.pi + 0.60,
    sigma=0.22,
    peak=1.0,
    vortex_sign=1.0,
    save_npy=True,
):
    """
    Gaussian pair 三方对比：classic BGK / QBGK / DNS

    这一版修正了旧版物理时间对齐中的两个关键尺度问题：
    1) 旧版默认把 1 个 LBM 步直接当成 1 个物理时间单位，即 lbm_dt=1；
       但当前脚本里的 streaming 是每步平移 1 个网格，因此与物理坐标 [0,2π] 对应时，
       更合理的默认换算应是 1 个 LBM 步对应 1 个网格宽度的物理时间，即 lbm_dt = dx。
    2) 旧版直接把 solver.nu 作为 DNS 的物理黏性使用；
       但 solver.nu 来自 LBM 格子单位，需按
           nu_phys = nu_lbm * dx_phys^2 / dt_phys
       转成物理单位后再传给 DNS。

    因此，这一版会默认使用：
        lbm_dt = dx = (xmax-xmin)/nx
        nu_dns = solver.nu * dx^2 / lbm_dt
    从而避免出现 “FPS-NS 比 BGK 演化快很多” 的假象。
    """
    os.makedirs(out_dir, exist_ok=True)

    params = QLBMParams(
        nx=nx, ny=ny,
        xmin=0.0, xmax=2.0*np.pi,
        ymin=0.0, ymax=2.0*np.pi,
    )
    solver = QuantumLBMUnary(params)


    # Shared initial condition

    x, y, X, Y, u0, v0, w0 = gaussian_pair_velocity(
        nx=nx, ny=ny,
        xmin=0.0, xmax=2.0*np.pi,
        ymin=0.0, ymax=2.0*np.pi,
        center_y=center_y,
        center_x_left=center_x_left,
        center_x_right=center_x_right,
        sigma=sigma, peak=peak,
        vortex_sign=vortex_sign,
    )

    # ---------------- viscosity calibration -------------------
    # 关键修正：黏性应按格子单位标定，而不是直接用物理长度 Lx。
    # 这里取初始速度最大值作为 U_ref，并取特征长度 L_ref_lbm = nx，
    # 使得在 lbm_dt = dx_phys 时，映射到物理空间后的有效 Re 与输入 Re 一致。
    u_ref0 = float(np.max(np.sqrt(u0*u0 + v0*v0)))
    if u_ref0 <= 0.0:
        raise ValueError(f"Initial reference velocity must be positive, got {u_ref0}")
    solver.set_viscosity(Re=Re)

    # ---------------- physical mapping -------------------
    # LBM uses lattice streaming by one cell per step.
    # Since u0,v0 are directly injected into feq with physical-domain-generated values,
    # the consistent default mapping is: one LBM step <-> one physical cell crossing time.
    dx_phys = (solver.xmax - solver.xmin) / solver.nx
    dy_phys = (solver.ymax - solver.ymin) / solver.ny
    if abs(dx_phys - dy_phys) > 1.0e-14:
        raise ValueError("Current calibration assumes dx=dy.")

    if lbm_dt is None:
        lbm_dt = dx_phys
    else:
        lbm_dt = float(lbm_dt)
    if not np.isfinite(lbm_dt) or lbm_dt <= 0.0:
        raise ValueError(f"lbm_dt must be a finite positive float, got {lbm_dt}")

    # Convert lattice viscosity to physical viscosity for DNS
    nu_lbm = solver.nu
    nu_dns = nu_lbm * dx_phys * dx_phys / lbm_dt

    # A reference velocity only for reporting / sanity check
    L_phys = solver.xmax - solver.xmin
    Re_eff_dns = u_ref0 * L_phys / max(nu_dns, 1e-15)
    Re_eff_lbm = u_ref0 * L_phys / max(nu_lbm * dx_phys * dx_phys / lbm_dt, 1e-15)

    if vis_stride_steps is None:
        vis_stride_steps = 100
    vis_stride_steps = int(vis_stride_steps)
    if vis_stride_steps <= 0:
        raise ValueError(f"vis_stride_steps must be a positive integer, got {vis_stride_steps}")

    if print_stride_steps is None:
        print_stride_steps = max(1, vis_stride_steps // 2)
    print_stride_steps = int(print_stride_steps)
    if print_stride_steps <= 0:
        raise ValueError(f"print_stride_steps must be a positive integer, got {print_stride_steps}")

    if t_end is None:
        t_end = vis_stride_steps * lbm_dt * 10.0
    else:
        t_end = float(t_end)
    if not np.isfinite(t_end) or t_end < 0.0:
        raise ValueError(f"t_end must be a finite nonnegative float, got {t_end}")

    n_lbm_steps = int(round(t_end / lbm_dt))
    if abs(n_lbm_steps * lbm_dt - t_end) > 1.0e-12:
        raise ValueError(
            f"t_end={t_end} is not an integer multiple of lbm_dt={lbm_dt}. "
            "Please choose t_end = N * lbm_dt for strict time alignment."
        )

    if dns_dt is None:
        dns_dt = min(0.2 * lbm_dt, 2.0e-3)
    else:
        dns_dt = float(dns_dt)
    if not np.isfinite(dns_dt) or dns_dt <= 0.0:
        raise ValueError(f"dns_dt must be a finite positive float, got {dns_dt}")

    if output_times is None:
        output_steps = np.arange(0, n_lbm_steps + 1, vis_stride_steps, dtype=int)
        if output_steps[-1] != n_lbm_steps:
            output_steps = np.append(output_steps, n_lbm_steps)
        output_times = output_steps.astype(float) * lbm_dt
    else:
        output_times = np.array(sorted(set(float(t) for t in output_times)), dtype=float)
        if output_times[0] < -1e-14 or output_times[-1] > t_end + 1e-14:
            raise ValueError("All output_times must lie in [0, t_end].")
        output_steps = []
        for t in output_times:
            n = int(round(t / lbm_dt))
            if abs(n * lbm_dt - t) > 1.0e-12:
                raise ValueError(
                    f"Output time t={t} is not an integer multiple of lbm_dt={lbm_dt}. "
                    "Choose output_times = n * lbm_dt for strict alignment."
                )
            output_steps.append(n)
        output_steps = np.array(output_steps, dtype=int)

    print("=" * 80)
    print("[compare_2d_gaussian_pair_qbgk_classic_dns | calibrated physical-time aligned]")
    print(f"nx={nx}, ny={ny}, Re(input)={Re}")
    print(f"LBM tau={solver.tau:.8f}, omega={solver.omega:.8f}, nu_lbm={nu_lbm:.8e}")
    print(f"dx_phys={dx_phys:.8e}, lbm_dt={lbm_dt:.8e}, dns_dt={dns_dt:.8e}")
    print(f"nu_dns(converted)={nu_dns:.8e}")
    print(f"u_ref0(max|u|)={u_ref0:.8e}, Re_eff_lbm≈{Re_eff_lbm:.4f}, Re_eff_dns≈{Re_eff_dns:.4f}")
    print(f"vortex_sign={vortex_sign:+.1f}, t_end={t_end:.8e}, n_lbm_steps={n_lbm_steps}")
    print("=" * 80)

    rho0 = np.ones((ny, nx), dtype=float)
    f0 = solver.get_equil(rho0, u0, v0)
    f_q = f0.copy()
    f_c = f0.copy()

    dns = TGVortexDNS2D(
        nx=nx, ny=ny,
        xmin=0.0, xmax=2.0*np.pi,
        ymin=0.0, ymax=2.0*np.pi,
        nu=nu_dns,
        dtype_real=np.float64,
        dtype_complex=np.complex128,
    )
    w_d = dns.velocity_to_vorticity(u0, v0)

    u_d0_chk, v_d0_chk = dns.omega_to_velocity(w_d)
    err_u0_dns = np.sqrt(np.mean((u_d0_chk - u0)**2))
    err_v0_dns = np.sqrt(np.mean((v_d0_chk - v0)**2))
    err_w0_dns = np.sqrt(np.mean((w_d - w0)**2))
    print(f"[initial consistency] ||u_dns(omega0)-u0||_2 = {err_u0_dns:.8e}")
    print(f"[initial consistency] ||v_dns(omega0)-v0||_2 = {err_v0_dns:.8e}")
    print(f"[initial consistency] ||w_dns(u0,v0)-w0||_2 = {err_w0_dns:.8e}")

    hist = {
        "step": [],
        "time": [],
        "ke_q": [], "ke_c": [], "ke_d": [],
        "ens_q": [], "ens_c": [], "ens_d": [],
        "err_u_q_dns": [], "err_u_c_dns": [],
        "err_v_q_dns": [], "err_v_c_dns": [],
        "err_w_q_dns": [], "err_w_c_dns": [],
    }
    diag_rows = []

    mid_j = ny // 2
    output_plan = {int(s): float(t) for s, t in zip(output_steps.tolist(), output_times.tolist())}
    t_dns = 0.0

    def advance_dns_to_time(w, t_cur, t_target):
        if t_target < t_cur - 1.0e-15:
            raise ValueError("DNS target time is earlier than current time.")
        while t_cur + dns_dt < t_target - 1.0e-15:
            w = dns.step_strang_rk4(w, dns_dt)
            t_cur += dns_dt
        dt_last = t_target - t_cur
        if dt_last > 1.0e-15:
            w = dns.step_strang_rk4(w, dt_last)
            t_cur = t_target
        return w, t_cur

    for step in range(n_lbm_steps + 1):
        t_phys = step * lbm_dt
        if t_dns < t_phys - 1.0e-15:
            w_d, t_dns = advance_dns_to_time(w_d, t_dns, t_phys)

        rho_q, u_q, v_q = solver.f_to_macro(f_q)
        rho_c, u_c, v_c = solver.f_to_macro(f_c)

        w_q = velocity_to_vorticity_fd(u_q, v_q, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
        w_c = velocity_to_vorticity_fd(u_c, v_c, solver.xmin, solver.xmax, solver.ymin, solver.ymax)
        u_d, v_d, ke_d, ens_d = dns.diagnostics_from_w(w_d)

        ke_q = 0.5 * np.mean(u_q*u_q + v_q*v_q)
        ke_c = 0.5 * np.mean(u_c*u_c + v_c*v_c)
        ens_q = np.mean(w_q*w_q)
        ens_c = np.mean(w_c*w_c)

        err_u_q_dns = compute_l2_error(u_q, u_d)
        err_u_c_dns = compute_l2_error(u_c, u_d)
        err_v_q_dns = compute_l2_error(v_q, v_d)
        err_v_c_dns = compute_l2_error(v_c, v_d)
        err_w_q_dns = compute_l2_error(w_q, w_d)
        err_w_c_dns = compute_l2_error(w_c, w_d)

        hist["step"].append(step)
        hist["time"].append(t_phys)
        hist["ke_q"].append(ke_q)
        hist["ke_c"].append(ke_c)
        hist["ke_d"].append(ke_d)
        hist["ens_q"].append(ens_q)
        hist["ens_c"].append(ens_c)
        hist["ens_d"].append(ens_d)
        hist["err_u_q_dns"].append(err_u_q_dns)
        hist["err_u_c_dns"].append(err_u_c_dns)
        hist["err_v_q_dns"].append(err_v_q_dns)
        hist["err_v_c_dns"].append(err_v_c_dns)
        hist["err_w_q_dns"].append(err_w_q_dns)
        hist["err_w_c_dns"].append(err_w_c_dns)

        if step % print_stride_steps == 0 or step in output_plan:
            print(
                f"[step={step:05d}, t={t_phys:.8f}] "
                f"KE: q={ke_q:.8e}, c={ke_c:.8e}, dns={ke_d:.8e} | "
                f"Ens: q={ens_q:.8e}, c={ens_c:.8e}, dns={ens_d:.8e} | "
                f"err_u={err_u_q_dns:.4e}/{err_u_c_dns:.4e}, "
                f"err_v={err_v_q_dns:.4e}/{err_v_c_dns:.4e}, "
                f"err_w={err_w_q_dns:.4e}/{err_w_c_dns:.4e}"
            )

        if step in output_plan:
            t_out = output_plan[step]

            wmax_q = compute_peak_vorticity(w_q)
            wmax_c = compute_peak_vorticity(w_c)
            wmax_d = compute_peak_vorticity(w_d)

            core_dist_q, p1_q, p2_q = estimate_two_core_distance(x, y, w_q)
            core_dist_c, p1_c, p2_c = estimate_two_core_distance(x, y, w_c)
            core_dist_d, p1_d, p2_d = estimate_two_core_distance(x, y, w_d)

            row = {
                "step": int(step),
                "target_t": float(t_out),
                "dns_actual_t": float(t_dns),
                "dns_t_diff": float(t_dns - t_out),
                "ke_q": float(ke_q),
                "ke_c": float(ke_c),
                "ke_d": float(ke_d),
                "ens_q": float(ens_q),
                "ens_c": float(ens_c),
                "ens_d": float(ens_d),
                "wmax_q": float(wmax_q),
                "wmax_c": float(wmax_c),
                "wmax_d": float(wmax_d),
                "core_dist_q": float(core_dist_q),
                "core_dist_c": float(core_dist_c),
                "core_dist_d": float(core_dist_d),
                "err_u_q_dns": float(err_u_q_dns),
                "err_u_c_dns": float(err_u_c_dns),
                "err_v_q_dns": float(err_v_q_dns),
                "err_v_c_dns": float(err_v_c_dns),
                "err_w_q_dns": float(err_w_q_dns),
                "err_w_c_dns": float(err_w_c_dns),
                "q_core1_x": float(p1_q[0]), "q_core1_y": float(p1_q[1]),
                "q_core2_x": float(p2_q[0]), "q_core2_y": float(p2_q[1]),
                "c_core1_x": float(p1_c[0]), "c_core1_y": float(p1_c[1]),
                "c_core2_x": float(p2_c[0]), "c_core2_y": float(p2_c[1]),
                "d_core1_x": float(p1_d[0]), "d_core1_y": float(p1_d[1]),
                "d_core2_x": float(p2_d[0]), "d_core2_y": float(p2_d[1]),
            }
            row = {str(k): _to_scalar(v) for k, v in row.items()}
            diag_rows.append(row)

            print(
                f"[compare] step={step:6d}, t={t_out:.8f}, dns_t={t_dns:.8f}, "
                f"dt_err={t_dns - t_out:+.3e}, "
                f"wmax(Q/C/D)=({wmax_q:.6e}, {wmax_c:.6e}, {wmax_d:.6e}), "
                f"dc(Q/C/D)=({core_dist_q:.6e}, {core_dist_c:.6e}, {core_dist_d:.6e}), "
                f"KE(Q/C/D)=({ke_q:.6e}, {ke_c:.6e}, {ke_d:.6e}), "
                f"Err_w(Q,D)={err_w_q_dns:.6e}, Err_w(C,D)={err_w_c_dns:.6e}"
            )

            prefix = os.path.join(out_dir, f"gaussian_pair_t_{t_out:010.4f}")
            save_gaussian_pair_comparison_figure(
                x=x, y=y,
                uq=u_q, vq=v_q, wq=w_q,
                uc=u_c, vc=v_c, wc=w_c,
                ud=u_d, vd=v_d, wd=w_d,
                step=step,
                out_prefix=prefix + "_fields"
            )
            save_gaussian_pair_line_compare(
                x=x, y_mid=y[mid_j],
                uq=u_q[mid_j, :], uc=u_c[mid_j, :], ud=u_d[mid_j, :],
                vq=v_q[mid_j, :], vc=v_c[mid_j, :], vd=v_d[mid_j, :],
                wq=w_q[mid_j, :], wc=w_c[mid_j, :], wd=w_d[mid_j, :],
                step=step,
                out_prefix=prefix + "_midline"
            )
            if save_npy:
                np.save(prefix + "_u_q.npy", u_q)
                np.save(prefix + "_v_q.npy", v_q)
                np.save(prefix + "_w_q.npy", w_q)
                np.save(prefix + "_u_c.npy", u_c)
                np.save(prefix + "_v_c.npy", v_c)
                np.save(prefix + "_w_c.npy", w_c)
                np.save(prefix + "_u_dns.npy", u_d)
                np.save(prefix + "_v_dns.npy", v_d)
                np.save(prefix + "_w_dns.npy", w_d)

        if step < n_lbm_steps:
            f_q = solver.step_qmrt_hybrid_quantum_stream_bc(f_q, rectangles=[], rebuild_T=False, use_quantum_collision=False)
            #f_c = solver.step_qmrt_hybrid_quantum_stream_bc(f_q, rectangles=[], rebuild_T=False, use_quantum_collision=False)
            f_c = solver.step_qbgk_us_stream_classical(f_c)

    fig, axes = plt.subplots(3, 1, figsize=(8.0, 10.0), constrained_layout=True)
    axes[0].plot(hist["time"], hist["ke_q"], lw=2.0, label="QOM-BGK")
    axes[0].plot(hist["time"], hist["ke_c"], lw=2.0, ls="--", label="Classic BGK")
    axes[0].plot(hist["time"], hist["ke_d"], lw=2.0, ls=":", label="FPS-NS")
    axes[0].set_ylabel("Kinetic energy")
    axes[0].legend()

    axes[1].plot(hist["time"], hist["ens_q"], lw=2.0, label="QOM-BGK")
    axes[1].plot(hist["time"], hist["ens_c"], lw=2.0, ls="--", label="Classic BGK")
    axes[1].plot(hist["time"], hist["ens_d"], lw=2.0, ls=":", label="FPS-NS")
    axes[1].set_ylabel("Enstrophy")

    axes[2].plot(hist["time"], hist["err_w_q_dns"], lw=2.0, label="QOM-BGK vs FPS-NS")
    axes[2].plot(hist["time"], hist["err_w_c_dns"], lw=2.0, ls="--", label="Classic BGK vs FPS-NS")
    axes[2].set_ylabel(r"relative $L_2$ error of $\omega$")
    axes[2].set_xlabel("physical time t")
    axes[2].legend()

    fig.suptitle("2D Gaussian pair comparison history (calibrated physical time)", fontsize=13)
    fig.savefig(os.path.join(out_dir, "gaussian_pair_history.png"), dpi=220)
    fig.savefig(os.path.join(out_dir, "gaussian_pair_history.pdf"))
    plt.close(fig)

    for i, row in enumerate(diag_rows):
        clean_row = {}
        for k, v in row.items():
            try:
                clean_row[str(k)] = _to_scalar(v)
            except Exception:
                print(f"[diag_rows error] row={i}, key={k}, type(v)={type(v)}, value={v}")
                raise
        diag_rows[i] = clean_row

    diag_df = pd.DataFrame(diag_rows)
    diag_csv = os.path.join(out_dir, "time_aligned_comparison_table.csv")
    diag_npy = os.path.join(out_dir, "time_aligned_comparison_table.npy")
    diag_xlsx = os.path.join(out_dir, "time_aligned_comparison_table.xlsx")

    diag_df.to_csv(diag_csv, index=False, encoding="utf-8-sig")
    np.save(diag_npy, diag_df.to_records(index=False))
    try:
        diag_df.to_excel(diag_xlsx, index=False)
    except Exception as e:
        print(f"[warn] failed to save xlsx: {e}")

    print("=" * 90)
    print(f"Saved time-aligned comparison table to: {diag_csv}")
    print("=" * 90)

    return {
        "x": x,
        "y": y,
        "history": hist,
        "f_q_final": f_q,
        "f_c_final": f_c,
        "w_dns_final": w_d,
        "solver": solver,
        "dns_solver": dns,
        "lbm_dt": lbm_dt,
        "nu_lbm": nu_lbm,
        "nu_dns": nu_dns,
        "dx_phys": dx_phys,
        "out_dir": out_dir,
        "comparison_table_csv": diag_csv,
        "comparison_table_npy": diag_npy,
        "comparison_table_xlsx": diag_xlsx,
    }


def run_gaussian_pair_compare_demo():
    nx = 256
    dt_lbm = 2.0 * np.pi / nx

    # 总步数：t_end = 6π，对应 384 个 LBM 步
    t_end = 6.0 * np.pi
    n_steps = int(round(t_end / dt_lbm))

    # 每隔多少个 LBM 步输出一次
    output_interval_steps = 32

    # 生成更密集的输出时间：0, π/2, π, 3π/2, ..., 6π
    output_times = [
        step * dt_lbm
        for step in range(0, n_steps + 1, output_interval_steps)
    ]

    # 确保最后一个时刻 6π 被输出
    if abs(output_times[-1] - t_end) > 1e-12:
        output_times.append(t_end)

    return compare_2d_gaussian_pair_qbgk_classic_dns(
        nx=nx,
        ny=nx,
        Re=350.0,

        t_end=t_end,
        lbm_dt=dt_lbm,
        dns_dt=dt_lbm / 20.0,

        # 更密集输出
        output_times=output_times,

        out_dir="gaussian_pair_compare_128_large_vortex_dense_output",

        # 这里主要影响默认输出和打印频率
        vis_stride_steps=output_interval_steps,
        print_stride_steps=16,

        center_y=np.pi,

        center_x_left=np.pi - 0.45,
        center_x_right=np.pi + 0.45,

        sigma=0.34,
        peak=0.90,

        vortex_sign=1.0,
        save_npy=True,
    )


# 有限shots电路后选择与幅值重建

# Qiskit shots backend used by the integrated implementation below.
from qiskit import transpile
from qiskit_aer import AerSimulator

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


@dataclass
class QOMShotDiagnostics:
    """Diagnostics for one reconstructed collision field."""
    postselection_probability: np.ndarray
    amplitude_standard_error: np.ndarray
    nonzero_nodes: int
    circuits_executed: int
    total_shots: int


def _prepare_real_unary_state(solver, qc, qD, vector, atol=1.0e-15):
    """Prepare a real normalized 9-component vector in the unary subspace.

    A deterministic global-phase convention is retained separately so the
    physical sign is restored after Hadamard-test reconstruction.
    """
    vector = np.asarray(vector, dtype=float).reshape(9)
    norm = float(np.linalg.norm(vector))
    if norm <= atol:
        return norm, 1.0, 0

    pivot = int(np.argmax(np.abs(vector)))
    global_sign = 1.0 if vector[pivot] >= 0.0 else -1.0
    target = global_sign * vector / norm

    qc.x(qD[pivot])
    residual = 1.0
    for k in range(9):
        if k == pivot:
            continue
        value = float(target[k])
        next_residual = math.sqrt(max(0.0, residual * residual - value * value))
        if residual > atol:
            theta = math.atan2(value / residual, next_residual / residual)
            solver._givens_pair_real(qc, qD, pivot, k, theta)
        residual = next_residual

    return norm, global_sign, pivot


def _local_collision_unitary(solver, delta_local, omega=None):
    """Return A such that A|0> contains the normalized post-collision state."""
    if omega is None:
        omega = float(solver.omega)

    qD = QuantumRegister(9, "Dir")
    qa = QuantumRegister(1, "anc")
    circuit = QuantumCircuit(qD, qa, name="A_delta_BGK")
    norm, global_sign, pivot = _prepare_real_unary_state(
        solver, circuit, qD, delta_local
    )
    collision = solver.build_bgk_amplitude_circuit(omega=omega)
    circuit.compose(collision, qubits=list(qD) + list(qa), inplace=True)
    return circuit, norm, global_sign, pivot


def _postselection_measurement_circuit(local_unitary):
    qD = QuantumRegister(9, "Dir")
    qa = QuantumRegister(1, "anc")
    c = ClassicalRegister(1, "post")
    qc = QuantumCircuit(qD, qa, c, name="postselect_anc0")
    qc.compose(local_unitary, qubits=list(qD) + list(qa), inplace=True)
    qc.measure(qa[0], c[0])
    return qc


def _signed_amplitude_hadamard_circuit(local_unitary, direction):
    """Estimate Re(<e_direction,anc=0|A|0>) with actual finite shots."""
    probe = local_unitary.copy()
    probe.x(probe.qubits[int(direction)])
    controlled_probe = probe.to_gate(label=f"V{direction}").control(1)

    h = QuantumRegister(1, "h")
    qD = QuantumRegister(9, "Dir")
    qa = QuantumRegister(1, "anc")
    c = ClassicalRegister(1, "readout")
    qc = QuantumCircuit(h, qD, qa, c, name=f"real_amp_{direction}")
    qc.h(h[0])
    qc.append(controlled_probe, [h[0]] + list(qD) + list(qa))
    qc.h(h[0])
    qc.measure(h[0], c[0])
    return qc


def _count_probability_zero(counts, shots):
    return float(counts.get("0", 0)) / float(shots)


def sample_qom_bgk_collision_field(
    solver,
    delta,
    shots=2048,
    backend=None,
    seed=1234,
    node_batch_size=16,
    transpile_optimization_level=0,
    zero_tolerance=1.0e-15,
    conservation_projection=False,
):
    """Reconstruct QOM-BGK collision amplitudes from real backend shots.

    The returned array estimates T_BGK @ delta.  It never reads an ideal
    statevector or a deterministic output to recover amplitude signs.
    """
    delta = np.asarray(delta, dtype=float)
    expected_shape = (9, solver.ny, solver.nx)
    if delta.shape != expected_shape:
        raise ValueError(f"delta must have shape {expected_shape}, got {delta.shape}")
    if int(shots) <= 0:
        raise ValueError("shots must be a positive integer")
    if int(node_batch_size) <= 0:
        raise ValueError("node_batch_size must be positive")

    shots = int(shots)
    backend = AerSimulator() if backend is None else backend
    rng = np.random.default_rng(seed)
    delta_star = np.zeros_like(delta)
    p_success = np.ones((solver.ny, solver.nx), dtype=float)
    amplitude_stderr = np.zeros_like(delta)
    active_nodes = [
        (iy, ix)
        for iy in range(solver.ny)
        for ix in range(solver.nx)
        if np.linalg.norm(delta[:, iy, ix]) > zero_tolerance
    ]

    for batch_start in range(0, len(active_nodes), int(node_batch_size)):
        nodes = active_nodes[batch_start:batch_start + int(node_batch_size)]
        circuits = []
        node_info = []
        for iy, ix in nodes:
            local, norm, global_sign, _ = _local_collision_unitary(
                solver, delta[:, iy, ix], omega=float(solver.omega)
            )
            first = len(circuits)
            circuits.append(_postselection_measurement_circuit(local))
            circuits.extend(
                _signed_amplitude_hadamard_circuit(local, d) for d in range(9)
            )
            node_info.append((iy, ix, norm, global_sign, first))

        compiled = transpile(
            circuits,
            backend,
            optimization_level=int(transpile_optimization_level),
        )
        run_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        run_options = {"shots": shots}
        if backend.__class__.__module__.startswith("qiskit_aer"):
            run_options["seed_simulator"] = run_seed
        result = backend.run(compiled, **run_options).result()

        for iy, ix, norm, global_sign, first in node_info:
            p_success[iy, ix] = _count_probability_zero(
                result.get_counts(first), shots
            )
            for d in range(9):
                p0 = _count_probability_zero(result.get_counts(first + 1 + d), shots)
                amplitude = 2.0 * p0 - 1.0
                delta_star[d, iy, ix] = global_sign * norm * amplitude
                amplitude_stderr[d, iy, ix] = (
                    norm * math.sqrt(max(0.0, 1.0 - amplitude * amplitude) / shots)
                )

    if conservation_projection:
        # Optional error mitigation using the exactly known local BGK invariants.
        moment_noise = solver.f_to_orth(delta_star)
        moment_noise[list(solver.cons_idx)] = 0.0
        delta_star = solver.orth_to_f(moment_noise)

    circuits_executed = 10 * len(active_nodes)
    diagnostics = QOMShotDiagnostics(
        postselection_probability=p_success,
        amplitude_standard_error=amplitude_stderr,
        nonzero_nodes=len(active_nodes),
        circuits_executed=circuits_executed,
        total_shots=circuits_executed * shots,
    )
    return delta_star, diagnostics


def qom_bgk_true_shot_step(
    solver,
    f,
    shots=2048,
    backend=None,
    seed=1234,
    rectangles=None,
    node_batch_size=16,
    transpile_optimization_level=0,
    conservation_projection=False,
):
    """One connected hybrid QOM-LBM step with circuit-level shot sampling."""
    if rectangles is None:
        rectangles = []

    rho, u, v = solver.f_to_macro(f)
    feq = solver.get_equil(rho, u, v)
    delta = f - feq
    delta_star, diagnostics = sample_qom_bgk_collision_field(
        solver=solver,
        delta=delta,
        shots=shots,
        backend=backend,
        seed=seed,
        node_batch_size=node_batch_size,
        transpile_optimization_level=transpile_optimization_level,
        conservation_projection=conservation_projection,
    )

    f_coll = feq + delta_star
    f_stream = solver.apply_quantum_transport_array(f_coll, step=1)
    f_next = solver.apply_quantum_specular_bc_array(
        f_stream, rectangles=rectangles
    )
    return f_next, diagnostics


# 高斯涡合并的全时间步试验


def make_gaussian_pair_qom_case(
    nx=16,
    ny=None,
    Re=350.0,
    sigma=0.40,
    peak=1.0,
    center_offset=0.65,
    vortex_sign=1.0,
):
    """Construct the Gaussian-pair case with the manuscript parameters."""
    ny = nx if ny is None else int(ny)
    params = QLBMParams(
        nx=int(nx), ny=ny,
        xmin=0.0, xmax=2.0 * np.pi,
        ymin=0.0, ymax=2.0 * np.pi,
    )
    solver = QuantumLBMUnary(params)
    solver.set_viscosity(Re=float(Re))
    # Keep MRT metadata consistent with the viscosity setter inherited from D2Q9.
    solver.set_mrt_relax_rates({k: float(solver.omega) for k in solver.noncons_idx})

    x, y, X, Y, u0, v0, w0 = gaussian_pair_velocity(
        nx=int(nx), ny=ny,
        center_y=np.pi,
        center_x_left=np.pi - float(center_offset),
        center_x_right=np.pi + float(center_offset),
        sigma=float(sigma), peak=float(peak), vortex_sign=float(vortex_sign),
    )
    rho0 = np.ones((ny, int(nx)), dtype=float)
    f0 = solver.get_equil(rho0, u0, v0)
    return solver, f0, {"x": x, "y": y, "X": X, "Y": Y,
                        "u0": u0, "v0": v0, "w0": w0}


def run_manuscript_deterministic_reference(
    nx=256,
    Re=350.0,
    n_steps=300,
    snapshot_steps=(0, 100, 200, 300),
    sigma=0.40,
    peak=1.0,
    center_offset=0.65,
    vortex_sign=1.0,
    progress=True,
):
    """Fast nx=256 manuscript fields using ideal QOM and equivalent CLBM.

    This path contains no finite-shot tomography.  It is intended for the
    publication-resolution cloud figure, while true-shot statistics are run
    separately on an affordable grid.
    """
    solver, f0, initial = make_gaussian_pair_qom_case(
        nx=nx, Re=Re, sigma=sigma, peak=peak,
        center_offset=center_offset, vortex_sign=vortex_sign,
    )
    snapshot_steps = tuple(sorted(set(int(s) for s in snapshot_steps)))
    if any(s < 0 or s > int(n_steps) for s in snapshot_steps):
        raise ValueError(f"snapshot_steps must be within [0, {int(n_steps)}]")

    f_qom = f0.copy()
    f_clbm = f0.copy()
    qom_snapshots = {0: f_qom.copy()} if 0 in snapshot_steps else {}
    clbm_snapshots = {0: f_clbm.copy()} if 0 in snapshot_steps else {}
    iterator = range(1, int(n_steps) + 1)
    if progress and tqdm is not None:
        iterator = tqdm(iterator, desc="nx=256 deterministic manuscript reference")
    for step in iterator:
        f_qom = solver.step_qbgk_us_stream_Tamp(f_qom)
        f_clbm = solver.step_qbgk_us_stream_classical(f_clbm)
        if step in snapshot_steps:
            qom_snapshots[step] = f_qom.copy()
            clbm_snapshots[step] = f_clbm.copy()

    return {
        "config": {
            "nx": solver.nx, "ny": solver.ny, "Re": float(Re),
            "n_steps": int(n_steps), "reported_dt": 2.0 * np.pi / solver.nx,
            "snapshot_steps": snapshot_steps,
            "sigma": float(sigma), "peak_vorticity": float(peak),
            "center_offset": float(center_offset), "vortex_sign": float(vortex_sign),
        },
        "solver": solver,
        "initial": initial,
        "qom_snapshots": qom_snapshots,
        "clbm_snapshots": clbm_snapshots,
        "qom_final": f_qom,
        "clbm_final": f_clbm,
    }


def run_true_shot_gaussian_pair(
    shots_list=(256, 2048),
    nx=8,
    ny=None,
    Re=350.0,
    n_steps=8,
    seed=1234,
    backend=None,
    node_batch_size=16,
    conservation_projection=False,
    progress=True,
    snapshot_steps=None,
    sigma=0.40,
    peak=1.0,
    center_offset=0.65,
    vortex_sign=1.0,
    final_data_out_dir=None,
    final_data_prefix="gaussian_pair",
    include_populations_in_dat=True,
):
    """Compare time-accumulating circuit-shot QOM-LBM with ideal QOM-BGK.

    When ``final_data_out_dir`` is not None, one final-time DAT file is
    exported automatically for every entry actually supplied through
    ``shots_list``.  Therefore three shot counts produce three shot DAT files.
    """
    solver, f0, initial = make_gaussian_pair_qom_case(
        nx=nx, ny=ny, Re=Re, sigma=sigma, peak=peak,
        center_offset=center_offset, vortex_sign=vortex_sign,
    )
    backend = AerSimulator() if backend is None else backend
    shots_list = tuple(dict.fromkeys(int(s) for s in shots_list))
    if not shots_list:
        raise ValueError("shots_list must contain at least one shot count")
    if any(s <= 0 for s in shots_list):
        raise ValueError(f"all shot counts must be positive, got {shots_list}")
    n_steps = int(n_steps)
    if snapshot_steps is None:
        snapshot_steps = [s for s in (0, 100, 200, 300) if s <= n_steps]
        if n_steps not in snapshot_steps:
            snapshot_steps.append(n_steps)
    snapshot_steps = tuple(sorted(set(int(s) for s in snapshot_steps)))
    if any(s < 0 or s > n_steps for s in snapshot_steps):
        raise ValueError(f"snapshot_steps must be within [0, {n_steps}]")

    results = {
        "config": {
            "shots_list": shots_list,
            "nx": solver.nx, "ny": solver.ny, "Re": float(Re),
            "n_steps": n_steps, "seed": int(seed),
            "reported_dt": 2.0 * np.pi / solver.nx,
            "snapshot_steps": snapshot_steps,
            "sigma": float(sigma), "peak_vorticity": float(peak),
            "center_offset": float(center_offset), "vortex_sign": float(vortex_sign),
            "conservation_projection": bool(conservation_projection),
            "shots_semantics": "per node per Hadamard-test/postselection circuit",
        },
        "solver": solver,
        "f0": f0,
        "initial": initial,
        "ideal_final": None,
        "ideal_snapshots": {0: f0.copy()} if 0 in snapshot_steps else {},
        "shots": {},
    }

    base_mass = float(np.sum(f0))
    base_px = float(np.sum(f0 * solver.ex[:, None, None]))
    base_py = float(np.sum(f0 * solver.ey[:, None, None]))

    for shot_count in shots_list:
        f = f0.copy()
        f_ref = f0.copy()
        shot_snapshots = {0: f0.copy()} if 0 in snapshot_steps else {}
        history = {
            "relative_f_error": [], "relative_velocity_error": [],
            "relative_density_error": [], "mass_drift": [],
            "momentum_x_drift": [], "momentum_y_drift": [],
            "mean_postselection_probability": [], "rms_amplitude_stderr": [],
            "min_population": [], "circuits": [], "total_shots": [],
        }
        iterator = range(n_steps)
        if progress and tqdm is not None:
            iterator = tqdm(iterator, desc=f"QOM true shots={shot_count}")

        for step in iterator:
            f_ref = solver.step_qbgk_us_stream_Tamp(f_ref)
            f, diag = qom_bgk_true_shot_step(
                solver=solver,
                f=f,
                shots=int(shot_count),
                backend=backend,
                seed=int(seed) + 1000003 * int(shot_count) + step,
                node_batch_size=node_batch_size,
                conservation_projection=conservation_projection,
            )
            step_number = step + 1
            if step_number in snapshot_steps:
                results["ideal_snapshots"][step_number] = f_ref.copy()
                shot_snapshots[step_number] = f.copy()
            rho, u, v = solver.f_to_macro(f)
            rho_ref, u_ref, v_ref = solver.f_to_macro(f_ref)
            vel = np.stack([u, v])
            vel_ref = np.stack([u_ref, v_ref])

            history["relative_f_error"].append(
                np.linalg.norm(f - f_ref) / (np.linalg.norm(f_ref) + 1.0e-15)
            )
            history["relative_velocity_error"].append(
                np.linalg.norm(vel - vel_ref) / (np.linalg.norm(vel_ref) + 1.0e-15)
            )
            history["relative_density_error"].append(
                np.linalg.norm(rho - rho_ref) / (np.linalg.norm(rho_ref) + 1.0e-15)
            )
            history["mass_drift"].append((float(np.sum(f)) - base_mass) / (abs(base_mass) + 1e-15))
            history["momentum_x_drift"].append(float(np.sum(f * solver.ex[:, None, None])) - base_px)
            history["momentum_y_drift"].append(float(np.sum(f * solver.ey[:, None, None])) - base_py)
            history["mean_postselection_probability"].append(float(np.mean(diag.postselection_probability)))
            history["rms_amplitude_stderr"].append(float(np.sqrt(np.mean(diag.amplitude_standard_error ** 2))))
            history["min_population"].append(float(np.min(f)))
            history["circuits"].append(int(diag.circuits_executed))
            history["total_shots"].append(int(diag.total_shots))

        results["shots"][int(shot_count)] = {
            "history": {k: np.asarray(v) for k, v in history.items()},
            "f_final": f,
            "snapshots": shot_snapshots,
        }
        results["ideal_final"] = f_ref.copy()

    if final_data_out_dir is not None:
        results["final_data_paths"] = export_gaussian_pair_final_dat(
            results,
            out_dir=final_data_out_dir,
            prefix=final_data_prefix,
            include_ideal=True,
            include_populations=include_populations_in_dat,
        )

    return results


def plot_true_shot_results(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for shots, data in results["shots"].items():
        h = data["history"]
        t = np.arange(1, len(h["relative_f_error"]) + 1)
        axes[0].semilogy(t, h["relative_f_error"], "o-", label=f"{shots} shots")
        axes[1].semilogy(t, h["relative_velocity_error"], "o-", label=f"{shots} shots")
        axes[2].plot(t, h["mean_postselection_probability"], "o-", label=f"{shots} shots")
    axes[0].set(xlabel="time step", ylabel="relative f error", title="Distribution error accumulation")
    axes[1].set(xlabel="time step", ylabel="relative velocity error", title="Macroscopic error accumulation")
    axes[2].set(xlabel="time step", ylabel="P(ancilla=0)", title="Measured post-selection success")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    return fig, axes


# 云图对比-原始vs误差对比图
from pathlib import Path
from matplotlib.colors import BoundaryNorm

# Embed editable TrueType fonts in vector PDF output.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def _qom_macroscopic_fields(solver, f):
    rho, u, v = solver.f_to_macro(f)
    speed = np.sqrt(u * u + v * v)
    vorticity = velocity_to_vorticity_fd(
        u, v, solver.xmin, solver.xmax, solver.ymin, solver.ymax
    )
    return {"rho": rho, "u": u, "v": v, "speed": speed, "vorticity": vorticity}


def export_gaussian_pair_final_dat(
    results,
    out_dir="qom_true_shot_data",
    prefix="gaussian_pair",
    include_ideal=True,
    include_populations=True,
):
    """Export final Ideal and every configured shots field as plain DAT files.

    Files are whitespace-delimited and can be loaded directly with
    ``numpy.loadtxt(path)`` because metadata lines start with ``#``.  Rows use
    y-major/x-minor ordering and contain at least
    ``x, y, rho, u, v, speed, vorticity``.  Optionally, f0...f8 are appended.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(prefix)

    solver = results["solver"]
    x = np.asarray(results["initial"]["x"], dtype=float)
    y = np.asarray(results["initial"]["y"], dtype=float)
    X, Y = np.meshgrid(x, y, indexing="xy")
    n_steps = int(results["config"]["n_steps"])
    dt_reported = float(
        results["config"].get("reported_dt", 2.0 * np.pi / solver.nx)
    )
    final_time = n_steps * dt_reported

    configured_shots = tuple(
        int(s) for s in results["config"].get("shots_list", ())
    )
    available_shots = tuple(int(s) for s in results["shots"].keys())
    ordered_shots = list(dict.fromkeys(
        [s for s in configured_shots if s in results["shots"]]
        + list(available_shots)
    ))
    if not ordered_shots:
        raise ValueError("results contains no completed shots fields")

    paths = {}

    def write_one(path, populations, case_label, shot_count):
        populations = np.asarray(populations, dtype=float)
        expected_shape = (9, solver.ny, solver.nx)
        if populations.shape != expected_shape:
            raise ValueError(
                f"{case_label} populations must have shape {expected_shape}, "
                f"got {populations.shape}"
            )
        fields = _qom_macroscopic_fields(solver, populations)
        columns = [
            X.ravel(),
            Y.ravel(),
            fields["rho"].ravel(),
            fields["u"].ravel(),
            fields["v"].ravel(),
            fields["speed"].ravel(),
            fields["vorticity"].ravel(),
        ]
        names = ["x", "y", "rho", "u", "v", "speed", "vorticity"]
        if include_populations:
            columns.extend(populations[i].ravel() for i in range(9))
            names.extend(f"f{i}" for i in range(9))
        table = np.column_stack(columns)
        header = "\n".join([
            "2D Gaussian-pair QOM-LBM final-time field",
            f"case = {case_label}",
            f"shots = {shot_count if shot_count is not None else 'ideal'}",
            f"step = {n_steps}",
            f"time = {final_time:.12e}",
            f"nx = {solver.nx}, ny = {solver.ny}",
            "columns = " + " ".join(names),
        ])
        np.savetxt(path, table, fmt="%.12e", header=header, comments="# ")

    if include_ideal:
        ideal_path = out_dir / f"{prefix}_ideal_final.dat"
        write_one(
            ideal_path,
            results["ideal_final"],
            case_label="Ideal QOM-LBM",
            shot_count=None,
        )
        paths["ideal"] = ideal_path

    for shot_count in ordered_shots:
        shot_path = out_dir / f"{prefix}_shots_{shot_count}_final.dat"
        write_one(
            shot_path,
            results["shots"][shot_count]["f_final"],
            case_label=f"{shot_count}-shot QOM-LBM",
            shot_count=shot_count,
        )
        paths[shot_count] = shot_path

    print("Saved final-time DAT files:")
    for case, path in paths.items():
        print(f"  {case}: {path.resolve()}")
    return paths


def _cloud(ax, X, Y, field, title, cmap="RdBu_r", vmin=None, vmax=None):
    vmin = float(np.nanmin(field)) if vmin is None else float(vmin)
    vmax = float(np.nanmax(field)) if vmax is None else float(vmax)
    if abs(vmax - vmin) < 1.0e-15:
        vmax = vmin + 1.0e-15
    boundaries = np.linspace(vmin, vmax, 33)
    norm = BoundaryNorm(boundaries, ncolors=plt.get_cmap(cmap).N, clip=True)
    mesh = ax.pcolormesh(
        X, Y, field, shading="auto", cmap=cmap, norm=norm
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    plt.colorbar(
        mesh, ax=ax, shrink=0.82,
        boundaries=boundaries, spacing="proportional",
    )
    return mesh


def plot_manuscript_gaussian_shot_comparison(
    results,
    shots=None,
    selected_steps=None,
    save_path=None,
    dpi=300,
    field_vmin=0.0,
    field_vmax=1.0,
    comparison_label=None,
):
    """Figure-8-style field/profile comparison using the manuscript layout.

    Each left panel combines ideal QOM-LBM in the upper half and finite-shot
    QOM-LBM in the lower half.  Each right panel compares the corresponding
    vorticity profiles along x=pi.  The flow-field colour range is fixed to
    0 <= omega <= 1, exactly as in the manuscript.
    """
    available_shots = sorted(results["shots"])
    if not available_shots:
        raise ValueError("results contains no finite-shot run")
    shots = available_shots[-1] if shots is None else int(shots)
    if shots not in results["shots"]:
        raise KeyError(f"shots={shots} not found; available={available_shots}")
    comparison_label = (
        f"{shots}-shot QOM-LBM" if comparison_label is None else str(comparison_label)
    )

    ideal_snapshots = results.get("ideal_snapshots", {})
    shot_snapshots = results["shots"][shots].get("snapshots", {})
    common_steps = sorted(set(ideal_snapshots).intersection(shot_snapshots))
    if selected_steps is None:
        selected_steps = common_steps[:4]
    selected_steps = [int(s) for s in selected_steps]
    missing = [s for s in selected_steps if s not in common_steps]
    if missing:
        raise KeyError(
            f"Snapshots {missing} are unavailable. Rerun with "
            f"snapshot_steps={tuple(selected_steps)}. Available={common_steps}"
        )
    if not selected_steps:
        raise ValueError("No common snapshots are available")

    solver = results["solver"]
    x = np.asarray(results["initial"]["x"])
    y = np.asarray(results["initial"]["y"])
    X, Y = results["initial"]["X"], results["initial"]["Y"]
    ix_pi = int(np.argmin(np.abs(x - np.pi)))
    dt_reported = float(results["config"].get("reported_dt", 2.0 * np.pi / solver.nx))
    nrows = len(selected_steps)
    letter_code = ord("a")

    manuscript_rc = {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
    with plt.rc_context(manuscript_rc):
        fig, axes = plt.subplots(
            nrows, 2, figsize=(10.2, 3.25 * nrows),
            gridspec_kw={"width_ratios": [1.0, 1.35]},
            squeeze=False,
        )
        for row, step in enumerate(selected_steps):
            ideal_w = _qom_macroscopic_fields(solver, ideal_snapshots[step])["vorticity"]
            shot_w = _qom_macroscopic_fields(solver, shot_snapshots[step])["vorticity"]
            combined = np.where(Y >= np.pi, ideal_w, shot_w)
            time_value = step * dt_reported

            ax_field = axes[row, 0]
            # Cell-edge pcolormesh keeps the cloud field vector-native in PDF.
            x_edges = np.linspace(0.0, 2.0 * np.pi, solver.nx + 1)
            y_edges = np.linspace(0.0, 2.0 * np.pi, solver.ny + 1)
            field_boundaries = np.linspace(
                float(field_vmin), float(field_vmax), 33
            )
            field_norm = BoundaryNorm(
                field_boundaries,
                ncolors=plt.get_cmap("RdBu_r").N,
                clip=True,
            )
            mesh = ax_field.pcolormesh(
                x_edges, y_edges, combined, shading="flat",
                cmap="RdBu_r", norm=field_norm,
            )
            ax_field.axhline(np.pi, color="white", ls="--", lw=0.8, alpha=0.95)
            ax_field.text(
                0.03, 0.92, "Ideal QOM-LBM", transform=ax_field.transAxes,
                color="white", fontsize=9, weight="bold", va="top",
            )
            ax_field.text(
                0.03, 0.05, comparison_label, transform=ax_field.transAxes,
                color="white", fontsize=9, weight="bold", va="bottom",
            )
            ax_field.set_title(rf"$t={time_value:.4f}$", fontsize=10)
            ax_field.set_xlabel(r"$X/m$")
            ax_field.set_ylabel(r"$Y/m$")
            ax_field.set_aspect("equal")
            ax_field.set_xlim(0.0, 2.0 * np.pi)
            ax_field.set_ylim(0.0, 2.0 * np.pi)
            ax_field.set_xticks([0.0, np.pi, 2.0 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
            ax_field.set_yticks([0.0, np.pi, 2.0 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
            cbar = fig.colorbar(
                mesh, ax=ax_field, fraction=0.047, pad=0.03,
                boundaries=field_boundaries, spacing="proportional",
            )
            cbar.set_label(r"$\omega$")

            ax_profile = axes[row, 1]
            stride = max(1, solver.ny // 32)
            y_periodic = np.r_[y, 2.0 * np.pi]
            ideal_profile = np.r_[ideal_w[:, ix_pi], ideal_w[0, ix_pi]]
            shot_profile = np.r_[shot_w[:, ix_pi], shot_w[0, ix_pi]]
            marker_idx = np.unique(np.r_[np.arange(0, solver.ny, stride), solver.ny])
            ax_profile.plot(y_periodic, ideal_profile, color="#1f5aa6", lw=1.8, label="Ideal QOM-LBM")
            ax_profile.plot(
                y_periodic[marker_idx], shot_profile[marker_idx], "o",
                ms=4.0, mfc="#e24a33", mec="black", mew=0.5,
                label=comparison_label,
            )
            profile_max = max(
                float(np.max(ideal_w[:, ix_pi])),
                float(np.max(shot_w[:, ix_pi])),
                1.0e-12,
            )
            ax_profile.set_xlim(0.0, 2.0 * np.pi)
            ax_profile.set_ylim(min(0.0, 1.05 * float(np.min(shot_w[:, ix_pi]))), 1.08 * profile_max)
            ax_profile.set_xticks(
                [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi],
                ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"],
            )
            ax_profile.set_xlabel(r"$Y/m$")
            ax_profile.set_ylabel(r"$\omega$")
            ax_profile.set_title(
                rf"Vorticity profile at $x=\pi$, $t={time_value:.4f}$",
                fontsize=10,
            )
            ax_profile.grid(ls=":", lw=0.6, alpha=0.55)
            ax_profile.legend(fontsize=8, loc="upper right")

            ax_field.text(0.5, -0.21, f"({chr(letter_code)})", transform=ax_field.transAxes,
                          ha="center", va="top", fontsize=12)
            letter_code += 1
            ax_profile.text(0.5, -0.21, f"({chr(letter_code)})", transform=ax_profile.transAxes,
                            ha="center", va="top", fontsize=12)
            letter_code += 1

        fig.subplots_adjust(hspace=0.62, wspace=0.33, top=0.97, bottom=0.06)
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, axes


def plot_manuscript_qom_clbm_reference(
    reference_results,
    selected_steps=(0, 100, 200, 300),
    save_path="qom_true_shot_figures/manuscript_qom_clbm_reference.png",
    dpi=300,
):
    """Plot the affordable nx=256 ideal-QOM/CLBM manuscript reference."""
    proxy = {
        "config": reference_results["config"],
        "solver": reference_results["solver"],
        "initial": reference_results["initial"],
        "ideal_snapshots": reference_results["qom_snapshots"],
        "shots": {0: {"snapshots": reference_results["clbm_snapshots"]}},
    }
    return plot_manuscript_gaussian_shot_comparison(
        proxy,
        shots=0,
        selected_steps=selected_steps,
        save_path=save_path,
        dpi=dpi,
        field_vmin=0.0,
        field_vmax=1.0,
        comparison_label="CLBM",
    )


def plot_original_qom_clouds(results, save_path=None, dpi=300):
    """Original-style initial/final deterministic QOM-LBM cloud maps."""
    solver = results["solver"]
    initial = results["initial"]
    final = _qom_macroscopic_fields(solver, results["ideal_final"])
    X, Y = initial["X"], initial["Y"]

    uv_lim = max(
        float(np.max(np.abs(initial["u0"]))),
        float(np.max(np.abs(initial["v0"]))),
        float(np.max(np.abs(final["u"]))),
        float(np.max(np.abs(final["v"]))),
        1.0e-15,
    )
    w_lim = max(
        float(np.max(np.abs(initial["w0"]))),
        float(np.max(np.abs(final["vorticity"]))),
        1.0e-15,
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    _cloud(axes[0, 0], X, Y, initial["u0"], "Initial u", vmin=-uv_lim, vmax=uv_lim)
    _cloud(axes[0, 1], X, Y, initial["v0"], "Initial v", vmin=-uv_lim, vmax=uv_lim)
    _cloud(axes[0, 2], X, Y, initial["w0"], "Initial vorticity", vmin=-w_lim, vmax=w_lim)
    _cloud(axes[1, 0], X, Y, final["u"], "Ideal QOM final u", vmin=-uv_lim, vmax=uv_lim)
    _cloud(axes[1, 1], X, Y, final["v"], "Ideal QOM final v", vmin=-uv_lim, vmax=uv_lim)
    _cloud(axes[1, 2], X, Y, final["vorticity"], "Ideal QOM final vorticity", vmin=-w_lim, vmax=w_lim)
    fig.suptitle(
        f"Gaussian pair: deterministic QOM-LBM, step={results['config']['n_steps']}",
        fontsize=14,
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, axes


def plot_shot_cloud_comparison(results, shots=None, save_path=None, dpi=300):
    """Final ideal/shot/error clouds for density, speed and vorticity."""
    available = sorted(results["shots"])
    if not available:
        raise ValueError("results contains no shot runs")
    shots = available[-1] if shots is None else int(shots)
    if shots not in results["shots"]:
        raise KeyError(f"shots={shots} not found; available={available}")

    solver = results["solver"]
    X, Y = results["initial"]["X"], results["initial"]["Y"]
    ideal = _qom_macroscopic_fields(solver, results["ideal_final"])
    sampled = _qom_macroscopic_fields(solver, results["shots"][shots]["f_final"])
    rows = [
        ("rho", "Density", "viridis"),
        ("speed", "Speed", "magma"),
        ("vorticity", "Vorticity", "RdBu_r"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 13), constrained_layout=True)
    for row, (key, label, cmap) in enumerate(rows):
        ref = ideal[key]
        val = sampled[key]
        error = val - ref
        if key == "vorticity":
            limit = max(float(np.max(np.abs(ref))), float(np.max(np.abs(val))), 1.0e-15)
            vmin, vmax = -limit, limit
        else:
            vmin = min(float(np.min(ref)), float(np.min(val)))
            vmax = max(float(np.max(ref)), float(np.max(val)))
            if abs(vmax - vmin) < 1.0e-15:
                vmax = vmin + 1.0e-15
        error_limit = max(float(np.max(np.abs(error))), 1.0e-15)
        rel_l2 = np.linalg.norm(error) / (np.linalg.norm(ref) + 1.0e-15)

        _cloud(axes[row, 0], X, Y, ref, f"Ideal QOM {label}", cmap=cmap, vmin=vmin, vmax=vmax)
        _cloud(axes[row, 1], X, Y, val, f"{shots}-shot {label}", cmap=cmap, vmin=vmin, vmax=vmax)
        _cloud(
            axes[row, 2], X, Y, error,
            f"Shot − ideal {label}\nrelative L2={rel_l2:.3e}",
            cmap="coolwarm", vmin=-error_limit, vmax=error_limit,
        )

    fig.suptitle(
        f"True-shot QOM-LBM field comparison, step={results['config']['n_steps']}",
        fontsize=14,
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, axes


def plot_shot_error_summary(results, save_path=None, dpi=300):
    """Temporal error, conservation drift, success probability and shot convergence."""
    available = sorted(results["shots"])
    if not available:
        raise ValueError("results contains no shot runs")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    metrics = [
        ("relative_f_error", "Relative distribution error"),
        ("relative_velocity_error", "Relative velocity error"),
        ("relative_density_error", "Relative density error"),
    ]
    for ax, (key, title) in zip(axes[0], metrics):
        for shots in available:
            values = results["shots"][shots]["history"][key]
            ax.semilogy(np.arange(1, len(values) + 1), np.maximum(values, 1e-16), "o-", label=f"{shots} shots")
        ax.set(xlabel="time step", ylabel=title, title=title)
        ax.grid(alpha=0.25)
        ax.legend()

    final_f = np.asarray([
        results["shots"][shots]["history"]["relative_f_error"][-1]
        for shots in available
    ])
    axes[1, 0].loglog(available, final_f, "o-", lw=2, label="measured final error")
    if len(available) >= 2 and final_f[0] > 0.0:
        reference = final_f[0] * np.sqrt(float(available[0]) / np.asarray(available, dtype=float))
        axes[1, 0].loglog(available, reference, "--", label=r"$N_{shots}^{-1/2}$ guide")
    axes[1, 0].set(xlabel="shots per circuit", ylabel="final relative f error", title="Shot convergence")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    for shots in available:
        h = results["shots"][shots]["history"]
        t = np.arange(1, len(h["mass_drift"]) + 1)
        axes[1, 1].plot(t, h["mass_drift"], "o-", label=f"mass, {shots}")
        axes[1, 1].plot(t, h["momentum_x_drift"], "--", label=f"px, {shots}")
        axes[1, 1].plot(t, h["momentum_y_drift"], ":", label=f"py, {shots}")
        axes[1, 2].plot(t, h["mean_postselection_probability"], "o-", label=f"{shots} shots")
    axes[1, 1].set(xlabel="time step", ylabel="drift", title="Conservation drift")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=8, ncol=2)
    axes[1, 2].set(xlabel="time step", ylabel="P(ancilla=0)", title="Measured post-selection success")
    axes[1, 2].grid(alpha=0.25)
    axes[1, 2].legend()

    fig.suptitle("Finite-shot QOM-LBM error comparison", fontsize=14)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, axes


def generate_true_shot_report_figures(
    results,
    out_dir="qom_true_shot_figures",
    cloud_shots=None,
    dpi=300,
    formats=("png", "pdf"),
    close_after_save=False,
):
    """Generate raster PNG and vector PDF report figures in one call."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = sorted(results["shots"]) if cloud_shots is None else [int(s) for s in cloud_shots]
    if not selected:
        raise ValueError("cloud_shots must contain at least one available shot count")
    formats = tuple(str(fmt).lower().lstrip(".") for fmt in formats)
    unsupported = sorted(set(formats) - {"png", "pdf"})
    if unsupported:
        raise ValueError(f"Unsupported figure formats: {unsupported}; use PNG and/or PDF")
    paths = {}

    def save_all_formats(fig, stem):
        for fmt in formats:
            path = out_dir / f"{stem}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            paths[f"{stem}_{fmt}"] = path

    manuscript_shots = selected[-1]
    fig, _ = plot_manuscript_gaussian_shot_comparison(
        results, shots=manuscript_shots, save_path=None, dpi=dpi
    )
    save_all_formats(fig, f"manuscript_gaussian_shot_comparison_{manuscript_shots}")
    if close_after_save:
        plt.close(fig)

    fig, _ = plot_original_qom_clouds(
        results, save_path=None, dpi=dpi
    )
    save_all_formats(fig, "original_qom_clouds")
    if close_after_save:
        plt.close(fig)

    fig, _ = plot_shot_error_summary(
        results, save_path=None, dpi=dpi
    )
    save_all_formats(fig, "shot_error_summary")
    if close_after_save:
        plt.close(fig)

    for shots in selected:
        fig, _ = plot_shot_cloud_comparison(
            results, shots=shots, save_path=None, dpi=dpi
        )
        save_all_formats(fig, f"shot_cloud_comparison_{shots}")
        if close_after_save:
            plt.close(fig)

    print("Saved figures:")
    for name, path in paths.items():
        print(f"  {name}: {path.resolve()}")
    return paths


# shots试验-先从nx=32开始试验，然后再是64，最多128
# Research run configuration.
# Manuscript case: [0,2π]^2, Re=350, centres π±0.65, sigma=0.40,
# peak vorticity=1, nx=256, steps=(0,100,200,300), reported dt=2π/256.
#
# IMPORTANT: the present full-field tomography uses 10 circuits per active node
# per step.  nx=256 finite-shot time marching is therefore not a practical local
# test.  Keep the finite-shot grid small and use nx=256 for the deterministic
# manuscript reference unless a massively parallel sampling workflow is available.

def estimate_true_shot_workload(nx, n_steps, shots_list=(256, 2048),
                                active_fraction=1.0,
                                measured_circuits_per_second=None):
    active_steps = max(int(n_steps) - 1, 0)  # initial f=feq normally skips sampling
    circuits_per_active_step = int(round(10 * int(nx) * int(nx) * active_fraction))
    circuits_per_shot_setting = circuits_per_active_step * active_steps
    report = {
        "circuits_per_active_step": circuits_per_active_step,
        "circuits_per_shot_setting": circuits_per_shot_setting,
        "backend_shots": {
            int(s): circuits_per_shot_setting * int(s) for s in shots_list
        },
    }
    if measured_circuits_per_second is not None:
        seconds_each = circuits_per_shot_setting / float(measured_circuits_per_second)
        report["estimated_days_per_shot_setting"] = seconds_each / 86400.0
        report["estimated_days_all_shot_settings"] = (
            seconds_each * len(tuple(shots_list)) / 86400.0
        )
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--shots", type=int, nargs="+", default=[64, 256, 2048])
    parser.add_argument("--out", default="results/gaussian_shots_dat")
    args = parser.parse_args()
    if args.nx < 4 or args.nx & (args.nx - 1) or args.steps < 1 or min(args.shots) < 1:
        parser.error("Use a power-of-two grid of at least 4, positive steps and positive shot budgets.")
    result = run_true_shot_gaussian_pair(
        shots_list=tuple(args.shots), nx=args.nx, n_steps=args.steps, Re=350.0,
        snapshot_steps=tuple(sorted({0, args.steps // 2, args.steps})),
        sigma=0.40, peak=1.0, center_offset=0.65, vortex_sign=1.0, seed=1234,
        node_batch_size=8, conservation_projection=False, progress=True,
        final_data_out_dir=args.out, final_data_prefix="gaussian_pair", include_populations_in_dat=True,
    )
    generate_true_shot_report_figures(result, out_dir=args.out, cloud_shots=tuple(args.shots),
                                      dpi=300, formats=("png", "pdf"), close_after_save=True)

if __name__ == "__main__":
    main()
