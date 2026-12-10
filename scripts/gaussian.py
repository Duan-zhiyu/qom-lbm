"""Periodic Gaussian vortex pair with a matched-grid Fourier NS reference, a deterministic QSRT/BGK check and optional Aer sampling."""
import numpy as np
import math, random, os, copy, sys, time
from scipy.fft import fft2, ifft2, fftshift
from scipy.optimize import root, fsolve
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import QFT, UnitaryGate
from qiskit_aer import Aer, AerSimulator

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


# R2 driver. All compared methods share grid, initial velocity and output times.

import argparse
import csv
import json
import hashlib
import importlib.metadata
from dataclasses import asdict


class AuditQSRT(QuantumLBMUnary):
    """Original circuit, with unmodified polynomial equilibrium for the audit.

    Silently clipping equilibrium populations changes BGK and its invariants.
    Invalid states are therefore reported, rather than repaired by clipping.
    """
    def get_equil(self, rho, u, v):
        eu = self.ex[:, None, None]*u + self.ey[:, None, None]*v
        return rho*self.w[:, None, None]*(1+eu/self.cs2+
                0.5*eu**2/self.cs2**2-0.5*(u*u+v*v)/self.cs2)

    def f_to_macro(self, f):
        if not np.all(np.isfinite(f)):
            raise FloatingPointError('Non-finite populations; calculation stopped.')
        rho = np.sum(f, axis=0)
        if np.min(rho) <= 0:
            raise FloatingPointError('Non-positive density; calculation stopped without clipping.')
        return (rho, np.sum(f*self.ex[:,None,None],axis=0)/rho,
                np.sum(f*self.ey[:,None,None],axis=0)/rho)


@dataclass
class R2Config:
    nx: int = 32
    steps: Optional[int] = None
    re_parameter: float = 350.0
    base_dt: float = 2*np.pi/32
    sigma: float = 0.40
    peak: float = 1.0
    center_offset: float = 0.65
    ns_substeps: int = 4
    shots: tuple = (512, 2048)
    seed: int = 1234
    batch_size: int = 8
    conservation_projection: bool = False

    def resolved(self):
        if self.nx < 4 or self.nx & (self.nx-1):
            raise ValueError('nx must be a power of two >=4 (use >=32 for the manuscript).')
        if self.re_parameter <= 0 or self.base_dt <= 0 or self.ns_substeps < 1:
            raise ValueError('Re parameter, base_dt and ns_substeps must be positive.')
        if self.sigma <= 0 or self.batch_size < 1 or any(s<=0 for s in self.shots):
            raise ValueError('sigma, batch_size and shot budgets must be positive.')
        dx = 2*np.pi/self.nx
        # Diffusive scaling preserves reported viscosity, initial physical velocity
        # and final physical time if nx is changed with --steps omitted.
        dt = self.base_dt*(32/self.nx)**2
        steps = int(round(8*(self.nx/32)**2)) if self.steps is None else self.steps
        if steps < 1:
            raise ValueError('steps must be >=1.')
        return dx, dt, steps


class PeriodicNS:
    """Independent 2D incompressible vorticity solver.

    Full retained Fourier grid; nonlinear products on a 3/2 padded grid.
    Even-grid Nyquist rows/columns are zero, also in the common initial data.
    Strang exact diffusion / RK4 advection / exact diffusion. Overall order 2.
    No LBM populations or QSRT outputs enter the NS evolution.
    """
    def __init__(self, n, nu):
        self.n, self.nu = n, float(nu)
        self.dx = 2*np.pi/n
        self.kx,self.ky = np.meshgrid(np.fft.fftfreq(n,1/n),np.fft.fftfreq(n,1/n))
        self.k2 = self.kx**2+self.ky**2
        self.den = self.k2.copy(); self.den[0,0] = 1
        self.m = 3*n//2
        self.lo = self.m//2-n//2

    def clean(self, h):
        h = np.asarray(h,dtype=complex).copy()
        h[self.n//2,:] = 0; h[:,self.n//2] = 0; h[0,0] = 0
        return h

    def velocity(self, h):
        psi = self.clean(h)/self.den
        return np.fft.ifft2(1j*self.ky*psi).real, np.fft.ifft2(-1j*self.kx*psi).real

    def padded(self, h):
        z = np.zeros((self.m,self.m),dtype=complex)
        z[self.lo:self.lo+self.n,self.lo:self.lo+self.n] = np.fft.fftshift(h)
        return np.fft.ifft2(np.fft.ifftshift(z)).real*(self.m/self.n)**2

    def crop_product(self, a):
        z = np.fft.fftshift(np.fft.fft2(a))
        z = z[self.lo:self.lo+self.n,self.lo:self.lo+self.n]
        return self.clean(np.fft.ifftshift(z)*(self.n/self.m)**2)

    def rhs(self, h):
        h = self.clean(h)
        psi = h/self.den
        u,v = self.padded(1j*self.ky*psi),self.padded(-1j*self.kx*psi)
        wx,wy = self.padded(1j*self.kx*h),self.padded(1j*self.ky*h)
        return -self.crop_product(u*wx+v*wy)

    def step(self,h,dt):
        diffusion = np.exp(-self.nu*self.k2*dt/2)
        a = self.clean(h)*diffusion
        k1=self.rhs(a); k2=self.rhs(a+dt*k1/2)
        k3=self.rhs(a+dt*k2/2); k4=self.rhs(a+dt*k3)
        return self.clean((a+dt*(k1+2*k2+2*k3+k4)/6)*diffusion)

    def advance(self,h,interval,substeps):
        remaining = float(interval)
        while remaining > 1e-14*interval:
            u,v=self.velocity(h)
            vmax=float(np.max(np.abs(u)+np.abs(v)))
            dt=min(remaining,interval/substeps,0.25*self.dx/max(vmax,1e-14))
            h=self.step(h,dt); remaining-=dt
            if not np.all(np.isfinite(h)):
                raise FloatingPointError('NS reference became non-finite.')
        return h


def make_r2_case(cfg):
    dx,dt,steps=cfg.resolved()
    solver=AuditQSRT(QLBMParams(nx=cfg.nx,ny=cfg.nx,xmin=0,xmax=2*np.pi,ymin=0,ymax=2*np.pi))
    solver.set_viscosity(Re=cfg.re_parameter)
    solver.set_mrt_relax_rates({k:solver.omega for k in solver.noncons_idx})
    ns=PeriodicNS(cfg.nx,solver.nu*dx*dx/dt)
    x,y,X,Y,u,v,wseed=gaussian_pair_velocity(nx=cfg.nx,ny=cfg.nx,
        center_x_left=np.pi-cfg.center_offset,center_x_right=np.pi+cfg.center_offset,
        sigma=cfg.sigma,peak=cfg.peak,vortex_sign=1)
    # Preserve the supplied lattice velocity at nx=32; map it consistently to
    # reported coordinates. Remove mean and Nyquist modes ONCE for all methods.
    hseed=ns.clean(np.fft.fft2(wseed-wseed.mean()))
    ubase,vbase=ns.velocity(hseed)
    velocity_scale_base=(2*np.pi/32)/cfg.base_dt
    h0=hseed*velocity_scale_base
    uref,vref=ns.velocity(h0)
    ulb,vlb=uref*dt/dx,vref*dt/dx
    f0=solver.get_equil(np.ones_like(ulb),ulb,vlb)
    legacy_delta=float(np.max(np.abs(np.stack([ubase-u,vbase-v]))))
    metadata=dict(asdict(cfg),nx=cfg.nx,ny=cfg.nx,steps=steps,dx=dx,dt=dt,
        final_time=steps*dt,nu_lattice=float(solver.nu),nu_reference=float(ns.nu),
        tau=float(solver.tau),velocity_scale_lattice_to_reference=dx/dt,
        max_initial_mach=float(np.max(np.hypot(ulb,vlb))/np.sqrt(solver.cs2)),
        initial_nyquist_cleanup_max_velocity_change_at_base_scale=legacy_delta,
        reported_Re_convention='nu_lattice=1/re_parameter; not Umax*domain_size/nu',
        ns_method='same-grid Fourier pseudospectral, 3/2 product padding, Strang/RK4',
        vorticity_comparison='same periodic centred difference applied to all reported velocities',
        shot_protocol='original Aer: nine signed-amplitude Hadamard circuits plus one ancilla circuit per active node',
        seed_mean_subtracted=float(wseed.mean()),
        initial_common_velocity_mismatch=float(np.max(np.abs(uref-ulb*dx/dt))))
    return solver,ns,f0,h0,metadata


def direct_bgk_update(solver,f):
    """Independent scalar BGK collision; deliberately no Q, T_amp or moment map."""
    rho,u,v=solver.f_to_macro(f)
    eq=solver.get_equil(rho,u,v)
    post=f-solver.omega*(f-eq)
    return solver.convect(post,step=1)


def macroscopic_output(solver,f,scale):
    rho,u,v=solver.f_to_macro(f)
    u,v=u*scale,v*scale
    w=velocity_to_vorticity_fd(u,v,0,2*np.pi,0,2*np.pi)
    return rho,u,v,w


def rel_l2(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))


def save_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def save_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def write_field(path,x,fields,metadata):
    X,Y=np.meshgrid(x,x)
    names=['x','y']+list(fields)
    arrays=[X.ravel(),Y.ravel()]+[np.asarray(v).ravel() for v in fields.values()]
    header='\n'.join([json.dumps(metadata,ensure_ascii=False),'columns: '+' '.join(names)])
    np.savetxt(path,np.column_stack(arrays),header=header,fmt='%.17e',encoding='utf-8')


def write_legacy_dat(path,solver,f,x,metadata):
    """Original DAT column order for existing plotting scripts (lattice velocities)."""
    rho,u,v,w=macroscopic_output(solver,f,1.)
    fields=dict(rho=rho,u=u,v=v,speed=np.hypot(u,v),vorticity=w)
    fields.update({f'f{i}':f[i] for i in range(9)})
    write_field(path,x,fields,dict(metadata,units='u,v in lattice units; vorticity is their derivative on [0,2pi)'))


def run_r2(cfg,output,mode='deterministic',plots=True,pdf=False):
    """Run deterministic audit first; optional shots use EXACTLY the same case."""
    output=Path(output)
    if (output/'run_metadata.json').exists():
        raise FileExistsError(f'{output} already contains a run. Choose a new --out directory.')
    output.mkdir(parents=True,exist_ok=True)
    solver,ns,f0,h0,meta=make_r2_case(cfg)
    n=meta['steps'];dt=meta['dt'];scale=meta['velocity_scale_lattice_to_reference']
    meta.update(mode=mode,python_version=sys.version,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','qiskit','qiskit-aer')})
    save_json(output/'run_metadata.json',meta)
    print(f"Shared grid {cfg.nx}x{cfg.nx}; steps={n}; t_end={n*dt:.8g}; tau={solver.tau:.8g}",flush=True)
    print(f"u_ref/u_lb={scale:.8g}; nu_ref={ns.nu:.8g}; initial Mach={meta['max_initial_mach']:.5g}",flush=True)
    T=solver.build_T_amp_statevector()
    solver._T_amp=T;solver._T_amp_omega=solver.omega
    theory=solver.QT_so @ np.diag([1.,1.,1.]+[1-solver.omega]*6) @ solver.Q_so
    audit={'T_circuit_vs_QtSQ_max_abs':float(np.max(np.abs(T-theory))),
           'single_step_f_max_abs':0.,'trajectory_f_max_abs':0.,
           'trajectory_rho_max_abs':0.,'trajectory_velocity_component_max_abs_lattice':0.,
           'scope':f'Gaussian only, {cfg.nx}x{cfg.nx}, all nodes/directions, steps 1..{n}',
           'same_input_scope':'single-step maps evaluated on both independently evolved trajectories'}
    if audit['T_circuit_vs_QtSQ_max_abs']>1e-10:
        raise RuntimeError('Circuit effective map failed its Q^T S Q check.')
    fq,fb=f0.copy(),f0.copy();h=h0.copy();h_fine=h0.copy()
    history=[];snapshots={};selected={0,n//4,n//2,n}
    # npy memory map makes all ideal states available to later shot runs without
    # holding the full trajectory in RAM. This is also a reproducibility artifact.
    ideal=np.lib.format.open_memmap(output/'ideal_trajectory.npy',mode='w+',dtype='float64',shape=(n+1,9,cfg.nx,cfg.nx))
    ideal[0]=f0
    x=np.arange(cfg.nx)*ns.dx
    for step in range(n+1):
        single=0.
        if step:
            qnext=solver.step_qbgk_us_stream_Tamp(fq)
            bnext=direct_bgk_update(solver,fb)
            single=max(float(np.max(np.abs(qnext-direct_bgk_update(solver,fq)))),
                       float(np.max(np.abs(solver.step_qbgk_us_stream_Tamp(fb)-bnext))))
            fq,fb=qnext,bnext;ideal[step]=fq
            h=ns.advance(h,dt,cfg.ns_substeps)
            h_fine=ns.advance(h_fine,dt,2*cfg.ns_substeps)
        rq,uq,vq,wq=macroscopic_output(solver,fq,scale)
        rb,ub,vb,wb=macroscopic_output(solver,fb,scale)
        uns,vns=ns.velocity(h)
        wns=velocity_to_vorticity_fd(uns,vns,0,2*np.pi,0,2*np.pi)
        ufin,vfin=ns.velocity(h_fine)
        df=float(np.max(np.abs(fq-fb)))
        dr=float(np.max(np.abs(rq-rb)))
        du=float(np.max(np.abs(np.stack([uq-ub,vq-vb])))/scale)
        if df>audit['trajectory_f_max_abs']:
            i,iy,ix=np.unravel_index(np.argmax(np.abs(fq-fb)),fq.shape)
            audit['maximum_location']={'step':step,'direction':int(i),'iy':int(iy),'ix':int(ix),'x':float(x[ix]),'y':float(x[iy])}
        for k,val in [('single_step_f_max_abs',single),('trajectory_f_max_abs',df),('trajectory_rho_max_abs',dr),('trajectory_velocity_component_max_abs_lattice',du)]:
            audit[k]=max(audit[k],val)
        history.append(dict(step=step,time=step*dt,single_step_f_max_abs=single,
            trajectory_f_max_abs=df,trajectory_rho_max_abs=dr,trajectory_velocity_component_max_abs_lattice=du,
            qsrt_ns_velocity_relative_l2=rel_l2(np.stack([uq,vq]),np.stack([uns,vns])),
            qsrt_ns_vorticity_fd_relative_l2=rel_l2(wq,wns),
            ns_time_refinement_velocity_relative_l2=rel_l2(np.stack([uns,vns]),np.stack([ufin,vfin])),
            kinetic_energy_qsrt=float(0.5*np.mean(uq**2+vq**2)),
            kinetic_energy_ns=float(0.5*np.mean(uns**2+vns**2)),min_population=float(fq.min())))
        if step in selected:
            snapshots[f'qsrt_{step}']=wq.copy();snapshots[f'bgk_{step}']=wb.copy();snapshots[f'ns_{step}']=wns.copy()
        if step%max(1,n//8)==0:
            print(f"step {step}/{n}: max|f_Q-f_B|={df:.3e}; velocity error vs NS={history[-1]['qsrt_ns_velocity_relative_l2']:.3e}",flush=True)
    ideal.flush()
    save_csv(output/'deterministic_history.csv',history)
    audit['final_qsrt_ns_velocity_relative_l2']=history[-1]['qsrt_ns_velocity_relative_l2']
    audit['final_qsrt_ns_vorticity_fd_relative_l2']=history[-1]['qsrt_ns_vorticity_fd_relative_l2']
    audit['final_ns_time_refinement_velocity_relative_l2']=history[-1]['ns_time_refinement_velocity_relative_l2']
    audit['max_ns_time_refinement_velocity_relative_l2']=max(r['ns_time_refinement_velocity_relative_l2'] for r in history)
    save_json(output/'equivalence_summary.json',audit)
    for name,f in [('QSRT',fq),('BGK',fb)]:
        rho,u,v,w=macroscopic_output(solver,f,scale)
        fields=dict(rho=rho,u_ref=u,v_ref=v,omega_fd_ref=w,u_lb=u/scale,v_lb=v/scale,omega_legacy=w/scale)
        fields.update({f'f{i}':f[i] for i in range(9)})
        write_field(output/f'{name}_final.dat',x,fields,dict(step=n,time=n*dt,nx=cfg.nx))
    write_legacy_dat(output/'gaussian_pair_ideal_final.dat',solver,fq,x,dict(step=n,time=n*dt,nx=cfg.nx))
    write_field(output/'NS_final.dat',x,dict(u_ref=uns,v_ref=vns,omega_fd_ref=wns,omega_spectral_ref=np.fft.ifft2(h).real,
                omega_legacy=wns/scale),dict(step=n,time=n*dt,nx=cfg.nx,nu=ns.nu))
    np.savez_compressed(output/'deterministic_snapshots.npz',x=x,steps=np.array(sorted(selected)),**snapshots)
    sentence=(f'For the Gaussian vortex-interaction benchmark on a {cfg.nx} x {cfg.nx} lattice, '
        f'the maximum absolute population discrepancy between independently advanced deterministic QSRT and classical BGK solutions '
        f'over all nodes, velocity directions and {n} time steps was {audit["trajectory_f_max_abs"]:.6e} in lattice units. '
        f'The maximum single-step discrepancy on identical inputs was {audit["single_step_f_max_abs"]:.6e}.\n')
    (output/'equivalence.txt').write_text(sentence,encoding='utf-8')
    if plots:
        plot_r2_reference(output,x,snapshots,n,dt,scale,history,pdf)
    if mode=='all':
        backend=AerSimulator(method='statevector',max_parallel_threads=1)
        for shots in dict.fromkeys(cfg.shots):
            f=f0.copy();rows=[];started=time.perf_counter()
            print(f"Starting REAL Aer sampling: {shots} shots per circuit, up to {10*cfg.nx**2*max(n-1,0):,} circuits.",flush=True)
            for step in range(1,n+1):
                f,diag=qom_bgk_true_shot_step(solver,f,shots=shots,backend=backend,
                    seed=(cfg.seed+1000003*shots+step)%(2**31-1),node_batch_size=cfg.batch_size,
                    conservation_projection=cfg.conservation_projection)
                _,u,v,w=macroscopic_output(solver,f,scale)
                _,ui,vi,wi=macroscopic_output(solver,ideal[step],scale)
                row=dict(step=step,time=step*dt,shots_per_circuit=shots,circuits=diag.circuits_executed,
                    total_backend_shots=diag.total_shots,
                    velocity_relative_l2_vs_ideal=rel_l2(np.stack([u,v]),np.stack([ui,vi])),
                    vorticity_relative_l2_vs_ideal=rel_l2(w,wi),
                    min_population=float(f.min()),elapsed_seconds=time.perf_counter()-started)
                rows.append(row)
                np.savez_compressed(output/f'shots_{shots}_checkpoint.npz',f=f,step=step,shots=shots)
                save_csv(output/f'shots_{shots}_history.csv',rows)
                print(f"shots={shots}: {step}/{n}; velocity error={row['velocity_relative_l2_vs_ideal']:.3e}",flush=True)
            rho,u,v,w=macroscopic_output(solver,f,scale)
            write_field(output/f'shots_{shots}_final.dat',x,dict(rho=rho,u_ref=u,v_ref=v,omega_fd_ref=w,omega_legacy=w/scale),
                dict(step=n,time=n*dt,shots=shots,conservation_projection=cfg.conservation_projection))
            write_legacy_dat(output/f'gaussian_pair_shots_{shots}_final.dat',solver,f,x,
                dict(step=n,time=n*dt,shots=shots,conservation_projection=cfg.conservation_projection))
            if plots: plot_r2_shots(output,x,w,snapshots[f'qsrt_{n}'],snapshots[f'ns_{n}'],shots,n*dt,scale,pdf)
    save_json(output/'completion.json',dict(status='complete',mode=mode,actual_shot_budgets=list(dict.fromkeys(cfg.shots)) if mode=='all' else []))
    print(sentence,flush=True)
    return audit


def figure_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':11,'axes.linewidth':1.,'pdf.fonttype':42,'ps.fonttype':42})
    return plt


def save_figure(fig,stem,pdf):
    fig.savefig(str(stem)+'.png',dpi=200,bbox_inches='tight')
    if pdf: fig.savefig(str(stem)+'.pdf',bbox_inches='tight')


def plot_r2_reference(output,x,snap,n,dt,scale,history,pdf=False):
    plt=figure_style()
    # Divide by the initial velocity scale in all methods: retains the manuscript
    # vorticity convention without comparing differently scaled NS and LBM fields.
    q,b,s=[snap[f'{name}_{n}']/scale for name in ['qsrt','bgk','ns']]
    fig,axs=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
    low=min(a.min() for a in [q,b,s]);high=max(a.max() for a in [q,b,s])
    edges=np.linspace(0,2*np.pi,len(x)+1)
    for ax,a,title in zip(axs,[q,b,s],['Deterministic QSRT','Classical BGK','Independent NS']):
        im=ax.pcolormesh(edges,edges,a,shading='flat',cmap='RdBu_r',vmin=low,vmax=high)
        ax.set(title=title,xlabel='$x$',ylabel='$y$',aspect='equal')
        ax.set_xticks([0,np.pi,2*np.pi],['0',r'$\pi$',r'$2\pi$'])
        ax.set_yticks([0,np.pi,2*np.pi],['0',r'$\pi$',r'$2\pi$'])
    fig.colorbar(im,ax=axs,label=r'$\omega_{\mathrm{ref}}/(\Delta x/\Delta t)$',shrink=0.8)
    fig.suptitle(f'Same grid {len(x)} x {len(x)}, t={n*dt:.4f}')
    save_figure(fig,output/'F01_same_grid_reference',pdf);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,4.0),layout='constrained')
    xp=np.r_[x,2*np.pi];ix=len(x)//2
    for a,style,label in [(s,'k-','Independent NS'),(b,'--','Classical BGK'),(q,'o','Deterministic QSRT')]:
        ax.plot(xp,np.r_[a[:,ix],a[0,ix]],style,ms=3,mfc='none',label=label)
    ax.set(xlabel='$y$',ylabel=r'$\omega_{\mathrm{ref}}/(\Delta x/\Delta t)$',title=r'Section at $x=\pi$')
    ax.legend();ax.grid(alpha=.2);save_figure(fig,output/'F02_same_grid_profile',pdf);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    times=np.array([r['time'] for r in history])
    for key,label in [('trajectory_f_max_abs','Independent trajectories'),('single_step_f_max_abs','Same-input single step')]:
        vals=np.array([r[key] for r in history]);mask=vals>0
        axs[0].semilogy(times[mask],vals[mask],label=label)
    axs[0].set(xlabel='$t$',ylabel='Maximum absolute population difference');axs[0].legend(fontsize=9)
    axs[1].plot(times,[r['qsrt_ns_velocity_relative_l2'] for r in history],label='Velocity')
    axs[1].plot(times,[r['qsrt_ns_vorticity_fd_relative_l2'] for r in history],label='Vorticity (same derivative)')
    axs[1].set(xlabel='$t$',ylabel='Relative L2 error against NS');axs[1].legend(fontsize=9)
    for ax in axs:ax.grid(alpha=.2)
    save_figure(fig,output/'F03_verification_history',pdf);plt.close(fig)


def plot_r2_shots(output,x,w,q,s,shots,t,scale,pdf=False):
    plt=figure_style();fig,(cloud,ax)=plt.subplots(1,2,figsize=(10.4,4.1),layout='constrained');ix=len(x)//2
    X,Y=np.meshgrid(x,x)
    combined=np.where(Y>=np.pi,q,w)/scale
    edges=np.linspace(0,2*np.pi,len(x)+1)
    im=cloud.pcolormesh(edges,edges,combined,shading='flat',cmap='RdBu_r',
        vmin=min(q.min(),w.min())/scale,vmax=max(q.max(),w.max())/scale)
    cloud.axhline(np.pi,color='black',linestyle='--',linewidth=.7)
    cloud.text(.03,.96,'Ideal QSRT',transform=cloud.transAxes,va='top',color='white')
    cloud.text(.03,.04,f'{shots} shots/circuit',transform=cloud.transAxes,color='white')
    cloud.set(xlabel='$x$',ylabel='$y$',aspect='equal',title=f't={t:.4f}')
    fig.colorbar(im,ax=cloud,shrink=.8,label=r'$\omega_{\mathrm{ref}}/(\Delta x/\Delta t)$')
    xp=np.r_[x,2*np.pi]
    for a,style,label in [(s,'k-','Independent NS'),(q,'--','Deterministic QSRT'),(w,'o',f'{shots} shots per circuit')]:
        ax.plot(xp,np.r_[a[:,ix],a[0,ix]]/scale,style,ms=3,mfc='none',label=label)
    ax.set(xlabel='$y$',ylabel=r'$\omega_{\mathrm{ref}}/(\Delta x/\Delta t)$',title=rf'$x=\pi$, $t={t:.4f}$')
    ax.legend();ax.grid(alpha=.2);save_figure(fig,output/f'F04_shots_{shots}_profile',pdf);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['deterministic','all'],default='deterministic')
    parser.add_argument('--nx',type=int,default=32)
    parser.add_argument('--steps',type=int,default=None,help='Omit for fixed physical final time under grid refinement.')
    parser.add_argument('--base-dt',type=float,default=2*np.pi/32,help='Reported dt at nx=32; matches the original eight-step figure.')
    parser.add_argument('--re',type=float,default=350,help='Original convention nu_lattice=1/Re.')
    parser.add_argument('--shots',type=int,nargs='+',default=[512,2048])
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--ns-substeps',type=int,default=4)
    parser.add_argument('--conservation-projection',action='store_true',help='Optional mitigation; original supplied code defaults to off.')
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--pdf',action='store_true',help='Export vector PDF figures in addition to PNG.')
    parser.add_argument('--out',default=None)
    args=parser.parse_args()
    cfg=R2Config(nx=args.nx,steps=args.steps,re_parameter=args.re,base_dt=args.base_dt,
        shots=tuple(args.shots),seed=args.seed,batch_size=args.batch_size,ns_substeps=args.ns_substeps,
        conservation_projection=args.conservation_projection)
    out=args.out or str(Path('results')/f'gaussian_{time.strftime("%Y%m%d_%H%M%S")}')
    run_r2(cfg,out,args.mode,not args.no_plots,args.pdf)


if __name__=='__main__':
    main()
