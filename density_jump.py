"""D2Q9 isothermal density jump with node-wise Aer collision measurements."""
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
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.circuit.library import QFT
from qiskit.circuit.library import RXXGate, RYYGate
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
import math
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
        t1, t2 = (x * coll_coef_list[0] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 5
        i2 = 7
        i3 = 6
        i4 = 8
        t1, t2 = (x * coll_coef_list[1] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 5
        i3 = 1
        i4 = 2
        t1, t2 = (x * coll_coef_list[2] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 6
        i3 = 2
        i4 = 3
        t1, t2 = (x * coll_coef_list[2] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 7
        i3 = 3
        i4 = 4
        t1, t2 = (x * coll_coef_list[2] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 0
        i2 = 8
        i3 = 4
        i4 = 1
        t1, t2 = (x * coll_coef_list[2] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 4
        i2 = 5
        i3 = 8
        i4 = 2
        t1, t2 = (x * coll_coef_list[3] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 1
        i2 = 6
        i3 = 5
        i4 = 3
        t1, t2 = (x * coll_coef_list[3] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 2
        i2 = 7
        i3 = 6
        i4 = 4
        t1, t2 = (x * coll_coef_list[3] for x in f_HPP(f, i1, i2, i3, i4))
        ff[i1, :] = ff[i1, :] - t1 + t2
        ff[i2, :] = ff[i2, :] - t1 + t2
        ff[i3, :] = ff[i3, :] + t1 - t2
        ff[i4, :] = ff[i4, :] + t1 - t2
        i1 = 3
        i2 = 8
        i3 = 7
        i4 = 1
        t1, t2 = (x * coll_coef_list[3] for x in f_HPP(f, i1, i2, i3, i4))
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


import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector

from qiskit.circuit.library import UnitaryGate

# Params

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

    # Qiskit Aer virtual-machine configuration
    aer_method: str = "statevector"
    aer_device: str = "CPU"
    aer_precision: str = "double"
    aer_batch_size: int = 64


class QuantumLBMUnary(D2Q9):
    """
    Qiskit Aer QOM-LBM 基础求解器：
    - aer_matrix：由 AerSimulator 精确构造 T_amp，随后高效确定性推进
    - aer_full：每个格点的局部碰撞均由 AerSimulator 执行
    - 上述两个路径是有限-shots 实验所使用的理想基准
    - 文件后部的 true_shots 路径执行真实测量电路并引入有限采样误差
    - 用于验证：
        1) U_Q 是否正确
        2) T_amp 是否接近 Tc = Q^T Lambda Q
        3) 用 T_amp 做确定性 BGK 算例
    """

    def __init__(self, params: QLBMParams):
        self.p = params

        self.nx = params.nx
        self.ny = params.ny
        self.xmin = params.xmin
        self.xmax = params.xmax
        self.ymin = params.ymin
        self.ymax = params.ymax

        self.ex = np.array(params.ex, dtype=float)
        self.ey = np.array(params.ey, dtype=float)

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

        # caches
        self._UQ_ops = None
        self._T_amp = None
        self._T_amp_omega = None

        # Qiskit Aer statevector virtual machine.
        # The collision dilation uses 9 unary direction qubits + 1 ancilla.
        self._aer_backend = AerSimulator(
            method=params.aer_method,
            device=params.aer_device,
            precision=params.aer_precision,
        )
        self._aer_basis_indices = tuple(1 << d for d in range(9))
        self._aer_batch_size = max(1, int(params.aer_batch_size))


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

    @staticmethod
    def _real_amplitudes(amplitudes, name: str, tol: float = 1e-10) -> np.ndarray:
        """Convert Aer amplitudes to a real vector and reject unexpected phases."""
        arr = np.asarray(amplitudes, dtype=complex)
        imag_max = float(np.max(np.abs(arr.imag))) if arr.size else 0.0
        if imag_max > tol:
            raise RuntimeError(
                f"{name} contains non-negligible imaginary amplitudes: "
                f"max|Im|={imag_max:.3e}"
            )
        return arr.real.astype(float, copy=False)

    def build_T_amp_aer(self, omega: Optional[float] = None) -> np.ndarray:
        """
        Construct the deterministic postselected BGK amplitude map with
        Qiskit AerSimulator. Nine basis-state circuits are executed in one
        Aer job, and only the ancilla=0 unary amplitudes are returned.

        T[d,j] = <e_d, anc=0 | U_BGK | e_j, anc=0>.
        """
        if omega is None:
            omega = float(self.omega)

        qc_base = self.build_bgk_amplitude_circuit(omega=omega)
        circuits = []
        label = "unary_amp"

        for j in range(9):
            qD = QuantumRegister(9, 'Dir')
            qa = QuantumRegister(1, 'anc')
            qc = QuantumCircuit(qD, qa, name=f'Tcol_{j}')

            # Prepare |e_j, anc=0>, apply the dilation, and save only the
            # nine postselected unary amplitudes rather than all 2^10 values.
            qc.x(qD[j])
            qc.compose(qc_base, qubits=list(qD) + list(qa), inplace=True)
            qc.save_amplitudes(list(self._aer_basis_indices), label=label)
            circuits.append(qc)

        result = self._aer_backend.run(
            circuits,
            shots=None,
            seed_simulator=int(self.p.seed),
        ).result()

        if not result.success:
            raise RuntimeError(f"AerSimulator failed while constructing T_amp: {result.status}")

        T = np.zeros((9, 9), dtype=float)
        for j in range(9):
            amplitudes = result.data(j)[label]
            T[:, j] = self._real_amplitudes(amplitudes, name=f'T_amp column {j}')

        return T

    def build_T_amp_statevector(self, omega: Optional[float] = None) -> np.ndarray:
        """Backward-compatible alias; execution now uses AerSimulator."""
        return self.build_T_amp_aer(omega=omega)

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


    # Full Aer virtual-machine collision


    def apply_bgk_aer_to_vectors(
        self,
        vectors: np.ndarray,
        omega: Optional[float] = None,
        batch_size: Optional[int] = None,
        zero_tol: float = 1e-15,
    ) -> np.ndarray:
        """
        Apply the postselected BGK map to every supplied 9-component vector
        by executing Aer statevector circuits.

        Parameters
        ----------
        vectors:
            Array with shape (9, n_vectors). Negative components are valid
            because they are encoded as signed quantum amplitudes.
        omega:
            BGK relaxation rate. Defaults to ``self.omega``.
        batch_size:
            Number of local collision circuits submitted in one Aer job.

        Notes
        -----
        The input vector d is amplitude encoded as d/||d|| in the unary
        subspace. Aer returns the *unnormalized* ancilla=0 amplitudes after
        the unitary dilation. Multiplication by ||d|| therefore recovers
        T_amp @ d without postselection renormalization.
        """
        if omega is None:
            omega = float(self.omega)
        if batch_size is None:
            batch_size = self._aer_batch_size
        batch_size = max(1, int(batch_size))

        vec = np.asarray(vectors, dtype=float)
        if vec.ndim != 2 or vec.shape[0] != 9:
            raise ValueError(f'vectors must have shape (9, n), got {vec.shape}')
        if not np.all(np.isfinite(vec)):
            raise ValueError('vectors contains NaN or Inf')

        out = np.zeros_like(vec)
        norms = np.linalg.norm(vec, axis=0)
        active = np.flatnonzero(norms > zero_tol)
        if active.size == 0:
            return out

        qc_base = self.build_bgk_amplitude_circuit(omega=omega)
        label = 'unary_amp'
        n_qubits = qc_base.num_qubits
        state_dim = 1 << n_qubits

        for begin in range(0, active.size, batch_size):
            cols = active[begin:begin + batch_size]
            circuits = []

            for col in cols:
                qD = QuantumRegister(9, 'Dir')
                qa = QuantumRegister(1, 'anc')
                qc = QuantumCircuit(qD, qa, name=f'BGK_node_{int(col)}')

                initial_state = np.zeros(state_dim, dtype=complex)
                initial_state[list(self._aer_basis_indices)] = vec[:, col] / norms[col]

                # Aer-specific exact initial-state instruction.
                qc.set_statevector(Statevector(initial_state))
                qc.compose(qc_base, qubits=list(qD) + list(qa), inplace=True)
                qc.save_amplitudes(list(self._aer_basis_indices), label=label)
                circuits.append(qc)

            result = self._aer_backend.run(
                circuits,
                shots=None,
                seed_simulator=int(self.p.seed),
            ).result()

            if not result.success:
                raise RuntimeError(f'AerSimulator failed in full collision mode: {result.status}')

            for local_id, col in enumerate(cols):
                amplitudes = result.data(local_id)[label]
                postselected = self._real_amplitudes(
                    amplitudes, name=f'full Aer vector {int(col)}'
                )
                out[:, col] = norms[col] * postselected

        return out

    def collide_BGK_Aer_full(
        self,
        f: np.ndarray,
        feq: np.ndarray,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Run every local delta=f-feq collision on AerSimulator."""
        if f.shape != feq.shape or f.shape[0] != 9:
            raise ValueError(f'f and feq must have matching (9, ny, nx) shapes; got {f.shape}, {feq.shape}')

        delta = f - feq
        flat = delta.reshape(9, -1)
        flat_p = self.apply_bgk_aer_to_vectors(
            flat, omega=float(self.omega), batch_size=batch_size
        )
        return feq + flat_p.reshape(delta.shape)

    def step_qbgk_aer_full_stream(
        self,
        f: np.ndarray,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Exact virtual-machine step: macros and equilibrium are classical,
        every local collision is executed by Aer, and streaming is classical.
        """
        rho, u, v = self.f_to_macro(f)
        feq = self.get_equil(rho, u, v)
        f_coll = self.collide_BGK_Aer_full(f, feq, batch_size=batch_size)
        return self.convect(f_coll, step=1)

    def step_qbgk_aer(
        self,
        f: np.ndarray,
        mode: str = 'matrix',
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Unified Qiskit Aer step selector."""
        key = str(mode).strip().lower()
        if key in {'matrix', 'aer_matrix', 'tamp'}:
            return self.step_qbgk_us_stream_Tamp(f)
        if key in {'full', 'aer_full', 'per_node'}:
            return self.step_qbgk_aer_full_stream(f, batch_size=batch_size)
        raise ValueError(
            f"Unknown Aer mode {mode!r}; use 'matrix' or 'full'."
        )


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

            qc2.save_amplitudes(list(self._aer_basis_indices), label='uq_amp')
            result = self._aer_backend.run(qc2, shots=None).result()
            amplitudes = result.data(0)['uq_amp']
            UQ[:, j] = self._real_amplitudes(amplitudes, name=f'UQ column {j}')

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


# True finite-shots QOM-BGK reconstruction for the 1-D test

@dataclass
class QOMShotDiagnostics1D:
    """Diagnostics returned by one finite-shots collision/streaming step."""

    postselection_probability: np.ndarray
    amplitude_standard_error: np.ndarray
    nonzero_nodes: int
    circuits_executed: int
    total_backend_shots: int
    collision_mass_error_l2: float
    collision_momentum_x_error_l2: float
    collision_momentum_y_error_l2: float


def _prepare_real_unary_state_shots(
    solver, qc, qD, vector, atol=1.0e-15
):
    """Prepare a signed real 9-vector in the unary direction subspace.

    A global sign cannot be observed by a quantum measurement.  We therefore
    choose a deterministic phase convention during preparation and restore
    that sign after the Hadamard-test reconstruction.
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


def _local_collision_unitary_shots(solver, delta_local, omega=None):
    """Return A whose output contains the normalized post-collision state."""
    if omega is None:
        omega = float(solver.omega)

    qD = QuantumRegister(9, "Dir")
    qa = QuantumRegister(1, "anc")
    circuit = QuantumCircuit(qD, qa, name="A_delta_BGK")
    norm, global_sign, pivot = _prepare_real_unary_state_shots(
        solver, circuit, qD, delta_local
    )
    collision = solver.build_bgk_amplitude_circuit(omega=omega)
    circuit.compose(collision, qubits=list(qD) + list(qa), inplace=True)
    return circuit, norm, global_sign, pivot


def _postselection_measurement_circuit_shots(local_unitary):
    qD = QuantumRegister(9, "Dir")
    qa = QuantumRegister(1, "anc")
    c = ClassicalRegister(1, "post")
    qc = QuantumCircuit(qD, qa, c, name="postselect_anc0")
    qc.compose(local_unitary, qubits=list(qD) + list(qa), inplace=True)
    qc.measure(qa[0], c[0])
    return qc


def _signed_amplitude_hadamard_circuit_shots(local_unitary, direction):
    """Estimate Re(<e_direction,anc=0|A|0>) with actual circuit shots."""
    probe = local_unitary.copy()
    probe.x(probe.qubits[int(direction)])
    controlled_probe = probe.to_gate(label=f"V{direction}").control(1)

    hq = QuantumRegister(1, "h")
    qD = QuantumRegister(9, "Dir")
    qa = QuantumRegister(1, "anc")
    c = ClassicalRegister(1, "readout")
    qc = QuantumCircuit(hq, qD, qa, c, name=f"real_amp_{direction}")
    qc.h(hq[0])
    qc.append(controlled_probe, [hq[0]] + list(qD) + list(qa))
    qc.h(hq[0])
    qc.measure(hq[0], c[0])
    return qc


def _count_probability_zero_shots(counts, shots):
    return float(counts.get("0", 0)) / float(shots)


def sample_qom_bgk_collision_1d_true_shots(
    solver,
    delta,
    shots=2048,
    backend=None,
    seed=1234,
    node_batch_size=8,
    transpile_optimization_level=0,
    zero_tolerance=1.0e-15,
    conservation_projection=False,
):
    """Estimate T_BGK @ delta using real Aer measurement counts.

    Each active lattice node uses ten circuits: one ancilla postselection
    diagnostic and nine signed real-amplitude Hadamard tests.  No ideal
    statevector and no deterministic collision result is used to reconstruct
    the sampled amplitudes.
    """
    from qiskit import transpile

    delta = np.asarray(delta, dtype=float)
    expected_shape = (9, solver.ny, solver.nx)
    if delta.shape != expected_shape:
        raise ValueError(f"delta must have shape {expected_shape}, got {delta.shape}")
    shots = int(shots)
    node_batch_size = int(node_batch_size)
    if shots <= 0:
        raise ValueError("shots must be a positive integer")
    if node_batch_size <= 0:
        raise ValueError("node_batch_size must be positive")

    backend = AerSimulator() if backend is None else backend
    rng = np.random.default_rng(int(seed))
    delta_star = np.zeros_like(delta)
    p_success = np.ones((solver.ny, solver.nx), dtype=float)
    amplitude_stderr = np.zeros_like(delta)
    active_nodes = [
        (iy, ix)
        for iy in range(solver.ny)
        for ix in range(solver.nx)
        if np.linalg.norm(delta[:, iy, ix]) > float(zero_tolerance)
    ]

    for batch_start in range(0, len(active_nodes), node_batch_size):
        nodes = active_nodes[batch_start:batch_start + node_batch_size]
        circuits = []
        node_info = []
        for iy, ix in nodes:
            local, norm, global_sign, _ = _local_collision_unitary_shots(
                solver, delta[:, iy, ix], omega=float(solver.omega)
            )
            first = len(circuits)
            circuits.append(_postselection_measurement_circuit_shots(local))
            circuits.extend(
                _signed_amplitude_hadamard_circuit_shots(local, d)
                for d in range(9)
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
        if not result.success:
            raise RuntimeError(f"Aer finite-shots job failed: {result.status}")

        for iy, ix, norm, global_sign, first in node_info:
            p_success[iy, ix] = _count_probability_zero_shots(
                result.get_counts(first), shots
            )
            for d in range(9):
                p0 = _count_probability_zero_shots(
                    result.get_counts(first + 1 + d), shots
                )
                amplitude = 2.0 * p0 - 1.0
                delta_star[d, iy, ix] = global_sign * norm * amplitude
                amplitude_stderr[d, iy, ix] = (
                    norm
                    * math.sqrt(max(0.0, 1.0 - amplitude * amplitude) / shots)
                )

    # Measure collision-only invariant errors before optional mitigation.
    mass_error = np.sum(delta_star - delta, axis=0)
    px_error = np.sum(
        (delta_star - delta) * solver.ex[:, None, None], axis=0
    )
    py_error = np.sum(
        (delta_star - delta) * solver.ey[:, None, None], axis=0
    )

    if conservation_projection:
        # Error mitigation: copy the exactly known conserved moments from the
        # input delta, while leaving all sampled non-conserved modes unchanged.
        sampled_moments = solver.f_to_orth(delta_star)
        target_moments = solver.f_to_orth(delta)
        sampled_moments[list(solver.cons_idx)] = target_moments[list(solver.cons_idx)]
        delta_star = solver.orth_to_f(sampled_moments)

    circuits_executed = 10 * len(active_nodes)
    diagnostics = QOMShotDiagnostics1D(
        postselection_probability=p_success,
        amplitude_standard_error=amplitude_stderr,
        nonzero_nodes=len(active_nodes),
        circuits_executed=circuits_executed,
        total_backend_shots=circuits_executed * shots,
        collision_mass_error_l2=float(np.linalg.norm(mass_error)),
        collision_momentum_x_error_l2=float(np.linalg.norm(px_error)),
        collision_momentum_y_error_l2=float(np.linalg.norm(py_error)),
    )
    return delta_star, diagnostics


def qom_bgk_1d_true_shot_step(
    solver,
    f,
    shots=2048,
    backend=None,
    seed=1234,
    node_batch_size=8,
    transpile_optimization_level=0,
    conservation_projection=False,
):
    """One connected finite-shots QOM collision plus classical streaming."""
    rho, u, v = solver.f_to_macro(f)
    feq = solver.get_equil(rho, u, v)
    delta = f - feq
    delta_star, diagnostics = sample_qom_bgk_collision_1d_true_shots(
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
    return solver.convect(f_coll, step=1), diagnostics


def measure_postselection_convergence_1d(
    solver,
    delta_local,
    shots_list=(100, 300, 1000, 3000, 10000, 30000, 100000),
    backend=None,
    seed=2026,
    transpile_optimization_level=0,
    node_index=None,
    state_step=None,
):
    """Measure a fixed local collision state's P0 versus the shot count.

    A single fixed state is essential here: otherwise changes in P0 would mix
    finite-sampling convergence with changes of lattice node or time step.
    Error bars are the one-standard-error binomial uncertainty
    sqrt(P_hat*(1-P_hat)/N_shot).
    """
    from qiskit import transpile

    shots_array = np.asarray(sorted(set(int(s) for s in shots_list)), dtype=int)
    if shots_array.size == 0 or np.any(shots_array <= 0):
        raise ValueError("p0 shots_list must contain positive integers")

    vector = np.asarray(delta_local, dtype=float).reshape(9)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-15:
        raise ValueError("P0 calibration requires a nonzero local delta")
    backend = solver._aer_backend if backend is None else backend

    # Exact theory from the ancilla=0 amplitude map.  For a BGK delta in the
    # non-conserved subspace this reduces to (1-omega)^2.
    solver._ensure_T_amp_cached(rebuild=False)
    postselected = solver._T_amp @ vector
    analytical_p0 = float(np.dot(postselected, postselected) / np.dot(vector, vector))
    bgk_closed_form = float((1.0 - solver.omega) ** 2)

    local, _, _, _ = _local_collision_unitary_shots(
        solver, vector, omega=float(solver.omega)
    )
    circuit = _postselection_measurement_circuit_shots(local)
    compiled = transpile(
        circuit,
        backend,
        optimization_level=int(transpile_optimization_level),
    )

    estimates = []
    standard_errors = []
    zero_counts = []
    for index, shots in enumerate(shots_array):
        run_options = {"shots": int(shots)}
        if backend.__class__.__module__.startswith("qiskit_aer"):
            run_options["seed_simulator"] = int(seed) + 7919 * index
        result = backend.run(compiled, **run_options).result()
        if not result.success:
            raise RuntimeError(f"Aer P0 convergence job failed: {result.status}")
        counts = result.get_counts()
        n_zero = int(counts.get("0", 0))
        estimate = n_zero / float(shots)
        standard_error = math.sqrt(
            max(0.0, estimate * (1.0 - estimate) / float(shots))
        )
        zero_counts.append(n_zero)
        estimates.append(estimate)
        standard_errors.append(standard_error)

    return {
        "shots": shots_array,
        "estimate": np.asarray(estimates, dtype=float),
        "standard_error": np.asarray(standard_errors, dtype=float),
        "zero_counts": np.asarray(zero_counts, dtype=int),
        "analytical_p0": analytical_p0,
        "bgk_closed_form_p0": bgk_closed_form,
        "delta_norm": norm,
        "node_index": None if node_index is None else int(node_index),
        "state_step": None if state_step is None else int(state_step),
    }


def estimate_1d_true_shot_workload(nx, nsteps, shots_list):
    """Upper-bound workload; equilibrium nodes may reduce the actual count."""
    circuits_per_setting = 10 * int(nx) * int(nsteps)
    return {
        "circuits_per_shot_setting": circuits_per_setting,
        "backend_shots": {
            int(s): circuits_per_setting * int(s) for s in shots_list
        },
    }


def _apply_1d_outflow_copy(f):
    f[:, 0, 0] = f[:, 0, 1]
    f[:, 0, -1] = f[:, 0, -2]
    return f


def _advance_1d_deterministic_reference(solver, f, mode="ideal"):
    if mode == "ideal":
        f_next = solver.step_qbgk_us_stream_Tamp(f)
    elif mode == "classic":
        rho, u, v = solver.f_to_macro(f)
        feq = solver.get_equil(rho, u, v)
        f_next = solver.convect(solver.collide_ORT(f, feq))
    else:
        raise ValueError(f"unknown deterministic mode: {mode}")
    return _apply_1d_outflow_copy(f_next)


def _relative_l2(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1.0e-15))


def _save_1d_shot_results(results, out_dir, case_name):
    """Write the density-jump fields, diagnostics and figures."""
    import csv
    import json
    from pathlib import Path

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    config = results["config"]
    (out_path / f"{case_name}_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    archive = {
        "x": results["x"],
        "rho_ideal": results["ideal"]["rho"],
        "u_ideal": results["ideal"]["u"],
        "rho_classic": results["classic"]["rho"],
        "u_classic": results["classic"]["u"],
    }
    for shots, item in results["shots"].items():
        archive[f"rho_shots_{shots}"] = item["rho"]
        archive[f"u_shots_{shots}"] = item["u"]
        for key, value in item["history"].items():
            archive[f"history_{key}_{shots}"] = np.asarray(value)
    p0_data = results.get("postselection_convergence")
    if p0_data is not None:
        archive["p0_shots"] = p0_data["shots"]
        archive["p0_estimate"] = p0_data["estimate"]
        archive["p0_standard_error"] = p0_data["standard_error"]
        archive["p0_analytical"] = np.asarray([p0_data["analytical_p0"]])
    np.savez_compressed(out_path / f"{case_name}_results.npz", **archive)

    history_keys = list(next(iter(results["shots"].values()))["history"])
    for shots, item in results["shots"].items():
        csv_path = out_path / f"{case_name}_history_{shots}_shots.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step"] + history_keys)
            nrows = len(item["history"][history_keys[0]])
            for i in range(nrows):
                writer.writerow(
                    [i + 1] + [item["history"][key][i] for key in history_keys]
                )

    summary_path = out_path / f"{case_name}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "shots_per_circuit", "final_relative_rho_error",
            "final_relative_u_error", "circuits_executed",
            "total_backend_shots", "mean_postselection_probability",
            "rms_amplitude_standard_error",
        ])
        for shots, item in sorted(results["shots"].items()):
            h = item["history"]
            writer.writerow([
                shots,
                h["relative_rho_error"][-1],
                h["relative_u_error"][-1],
                int(np.sum(h["circuits_executed"])),
                int(np.sum(h["total_backend_shots"])),
                float(np.nanmean(h["mean_postselection_probability"])),
                float(np.nanmean(h["rms_amplitude_standard_error"])),
            ])

    if p0_data is not None:
        p0_csv = out_path / f"{case_name}_p0_vs_shots.csv"
        with p0_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "shots", "zero_counts", "finite_shot_p0",
                "binomial_standard_error", "analytical_p0",
            ])
            for shots, n_zero, estimate, stderr in zip(
                p0_data["shots"], p0_data["zero_counts"],
                p0_data["estimate"], p0_data["standard_error"],
            ):
                writer.writerow([
                    int(shots), int(n_zero), float(estimate), float(stderr),
                    float(p0_data["analytical_p0"]),
                ])

    x = results["x"]
    cs2 = results["solver"].cs2
    shots_sorted = sorted(results["shots"])
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(shots_sorted)))

    # Initial-manuscript style: one variable per figure, not a compressed 1x3
    # panel.  This avoids visual bending caused by the very wide aspect ratio.
    quantities = (
        ("rho", r"$\rho$", 1.0),
        ("u", r"$u$", 1.0),
        ("p", r"$p$", cs2),
    )
    for output_name, ylabel, factor in quantities:
        key = "rho" if output_name == "p" else output_name
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.plot(
            x, factor * results["classic"][key],
            color="#1f4e9e", lw=2.2, label="CLBM",
        )
        ax.plot(
            x, factor * results["ideal"][key], "--",
            color="#444444", lw=1.5, label="Ideal QOM-LBM",
        )
        stride = max(1, len(x) // 40)
        for color, shots in zip(colors, shots_sorted):
            ax.plot(
                x[::stride], factor * results["shots"][shots][key][::stride],
                linestyle="None", marker="D", markersize=4.8,
                markerfacecolor=color, markeredgecolor="black",
                markeredgewidth=0.55, label=f"QOM-LBM ({shots} shots)",
            )
        ax.set_xlabel(r"$X/m$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(float(results["config"]["xmin"]), float(results["config"]["xmax"]))
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.grid(which="major", alpha=0.20)
        ax.grid(which="minor", alpha=0.08, linestyle=":")
        legend_location = "upper left" if output_name == "u" else "upper right"
        ax.legend(frameon=True, fontsize=9, loc=legend_location)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(
                out_path / f"{case_name}_{output_name}.{suffix}",
                dpi=300, bbox_inches="tight",
            )
        plt.close(fig)

    # Fixed-state post-selection convergence.
    if p0_data is not None:
        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        shots = np.asarray(p0_data["shots"], dtype=float)
        estimate = np.asarray(p0_data["estimate"], dtype=float)
        stderr = np.asarray(p0_data["standard_error"], dtype=float)
        theory = float(p0_data["analytical_p0"])
        ax.axhline(
            theory, color="#1976d2", linestyle="--", linewidth=1.6,
            label=r"Analytical $P_0$",
        )
        ax.errorbar(
            shots, estimate, yerr=stderr, fmt="o-", color="#1976d2",
            markersize=4.8, linewidth=1.2, elinewidth=1.0, capsize=3,
            label=r"Finite-shot $\hat{P}_0$",
        )
        ax.set_xscale("log")
        ax.set_xlabel(r"Number of shots $N_{\mathrm{shot}}$")
        ax.set_ylabel(r"Post-selection probability $\hat{P}_0$")
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.grid(which="major", alpha=0.20)
        ax.grid(which="minor", alpha=0.08, linestyle=":")
        lower = float(np.min(estimate - stderr))
        upper = float(np.max(estimate + stderr))
        span = max(upper - lower, 0.02)
        ax.set_ylim(min(lower, theory) - 0.12 * span, max(upper, theory) + 0.12 * span)
        ax.text(
            0.04, 0.07, rf"$P_0^{{\mathrm{{theory}}}}={theory:.4f}$",
            transform=ax.transAxes,
        )
        ax.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(
                out_path / f"{case_name}_p0_vs_shots.{suffix}",
                dpi=300, bbox_inches="tight",
            )
        plt.close(fig)

    # Time accumulation, shot convergence and circuit diagnostics.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    for color, shots in zip(colors, shots_sorted):
        history = results["shots"][shots]["history"]
        steps = np.arange(1, len(history["relative_rho_error"]) + 1)
        axes[0, 0].semilogy(steps, np.maximum(history["relative_rho_error"], 1e-16), color=color, label=f"{shots}")
        axes[0, 1].semilogy(steps, np.maximum(history["relative_u_error"], 1e-16), color=color, label=f"{shots}")
        axes[1, 1].plot(steps, history["mean_postselection_probability"], color=color, label=f"{shots}")
    axes[0, 0].set(xlabel="time step", ylabel="relative density error", title="Accumulated density error")
    axes[0, 1].set(xlabel="time step", ylabel="relative velocity error", title="Accumulated velocity error")

    final_error = np.array([
        results["shots"][s]["history"]["relative_rho_error"][-1]
        for s in shots_sorted
    ])
    shot_array = np.asarray(shots_sorted, dtype=float)
    axes[1, 0].loglog(shot_array, final_error, "o-", label="measured")
    if final_error.size:
        guide = final_error[0] * np.sqrt(shot_array[0] / shot_array)
        axes[1, 0].loglog(shot_array, guide, "--", label=r"$N_{shots}^{-1/2}$")
    axes[1, 0].set(xlabel="shots per circuit", ylabel="final density error", title="Shot convergence")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].set(xlabel="time step", ylabel="mean probability", title="Ancilla=0 postselection")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    axes[0, 0].legend(title="shots/circuit", frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(out_path / f"{case_name}_shot_diagnostics.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ShockTube_1D_QBGK_true_shots_validate(
    case_name="shocktube_true_shots",
    shots_list=(256, 1024),
    p0_shots_list=(100, 300, 1000, 3000, 10000, 30000, 100000),
    nx=16,
    nsteps=5,
    rhoL=1.0,
    rhoR=0.5,
    uL=0.0,
    uR=0.0,
    nu=0.08,
    xmin=0.0,
    xmax=1.0,
    seed=2026,
    out_dir="shocktube_1d_true_shots",
    node_batch_size=8,
    transpile_optimization_level=0,
    conservation_projection=False,
    population_floor=1.0e-14,
    print_every=1,
):
    """Run a time-accumulating, circuit-level finite-shots 1-D test.

    ``shots`` means shots per node per measurement circuit.  Each nonzero
    local collision uses 10 circuits, so the total backend shots are reported
    separately and must not be confused with the per-circuit value.
    """
    shots_list = tuple(sorted(set(int(s) for s in shots_list)))
    p0_shots_list = tuple(sorted(set(int(s) for s in p0_shots_list)))
    if not shots_list or any(s <= 0 for s in shots_list):
        raise ValueError("shots_list must contain positive integers")
    if not p0_shots_list or any(s <= 0 for s in p0_shots_list):
        raise ValueError("p0_shots_list must contain positive integers")
    if int(nx) < 4 or int(nsteps) < 1:
        raise ValueError("nx >= 4 and nsteps >= 1 are required")

    set_shocktube_plot_style()
    params = QLBMParams(
        nx=int(nx), ny=1, xmin=float(xmin), xmax=float(xmax),
        ymin=0.0, ymax=1.0, seed=int(seed),
        aer_batch_size=int(node_batch_size),
    )
    solver = QuantumLBMUnary(params)
    solver.nu = float(nu)
    solver.tau = 0.5 + solver.nu / solver.cs2
    solver.omega = 1.0 / solver.tau
    solver.verify_bgk_amplitude_map(verbose=True)

    x = np.linspace(xmin, xmax, int(nx), endpoint=False)
    xmid = 0.5 * (xmin + xmax)
    rho0 = np.where(x < xmid, rhoL, rhoR).astype(float)[None, :]
    u0 = np.where(x < xmid, uL, uR).astype(float)[None, :]
    v0 = np.zeros_like(u0)
    f0 = solver.get_equil(rho0, u0, v0)

    workload = estimate_1d_true_shot_workload(nx, nsteps, shots_list)
    print("=" * 78)
    print("True finite-shots 1-D QOM-BGK validation")
    print(
        f"nx={nx}, nsteps={nsteps}, nsteps/nx={float(nsteps)/float(nx):.6f}, "
        f"shots/circuit={shots_list}, seed={seed}"
    )
    print("Each active node uses 10 measured circuits (1 postselection + 9 Hadamard tests).")
    print(f"Upper-bound circuits per shots setting: {workload['circuits_per_shot_setting']:,}")
    for shots, count in workload["backend_shots"].items():
        print(f"  {shots:>8d} shots/circuit -> at most {count:,} backend shots")
    print(f"Conservation projection: {bool(conservation_projection)}")
    print("=" * 78)

    # Deterministic ideal-QOM and classic-BGK references are computed once.
    f_ideal = f0.copy()
    f_classic = f0.copy()
    ideal_macro_history = []
    ideal_f_history = []
    for _ in range(int(nsteps)):
        f_ideal = _advance_1d_deterministic_reference(solver, f_ideal, mode="ideal")
        f_classic = _advance_1d_deterministic_reference(solver, f_classic, mode="classic")
        if population_floor is not None:
            f_ideal = np.maximum(f_ideal, float(population_floor))
            f_classic = np.maximum(f_classic, float(population_floor))
        ideal_macro_history.append(solver.f_to_macro(f_ideal))
        ideal_f_history.append(f_ideal.copy())

    # Use one fixed, deterministic, non-equilibrium local state for the P0
    # versus shots experiment.  Choosing the largest-norm delta after the
    # earliest available ideal step gives a reproducible interface state and
    # avoids mixing time evolution with sampling convergence.
    calibration_delta = None
    calibration_node = None
    calibration_step = None
    for step_index, f_state in enumerate(ideal_f_history, start=1):
        rho_state, u_state, v_state = solver.f_to_macro(f_state)
        feq_state = solver.get_equil(rho_state, u_state, v_state)
        delta_state = f_state - feq_state
        local_norms = np.linalg.norm(delta_state[:, 0, :], axis=0)
        node = int(np.argmax(local_norms))
        if local_norms[node] > 1.0e-15:
            calibration_delta = delta_state[:, 0, node].copy()
            calibration_node = node
            calibration_step = step_index
            break
    if calibration_delta is None:
        raise RuntimeError("Could not find a non-equilibrium state for the P0 shots scan")

    p0_convergence = measure_postselection_convergence_1d(
        solver=solver,
        delta_local=calibration_delta,
        shots_list=p0_shots_list,
        backend=solver._aer_backend,
        seed=int(seed) + 424242,
        transpile_optimization_level=int(transpile_optimization_level),
        node_index=calibration_node,
        state_step=calibration_step,
    )
    print(
        "P0 convergence state: "
        f"step={calibration_step}, node={calibration_node}, "
        f"P0(theory)={p0_convergence['analytical_p0']:.8f}, "
        f"(1-omega)^2={p0_convergence['bgk_closed_form_p0']:.8f}"
    )

    rho_ideal, u_ideal, _ = solver.f_to_macro(f_ideal)
    rho_classic, u_classic, _ = solver.f_to_macro(f_classic)
    results = {
        "config": {
            "case_name": str(case_name), "nx": int(nx), "nsteps": int(nsteps),
            "reported_lattice_time": float(nsteps) / float(nx),
            "shots_list": list(shots_list), "shots_semantics": "per node per circuit",
            "p0_shots_list": list(p0_shots_list),
            "circuits_per_active_node": 10, "rhoL": float(rhoL), "rhoR": float(rhoR),
            "uL": float(uL), "uR": float(uR), "nu": float(nu),
            "xmin": float(xmin), "xmax": float(xmax),
            "tau": float(solver.tau), "omega": float(solver.omega),
            "seed": int(seed), "node_batch_size": int(node_batch_size),
            "conservation_projection": bool(conservation_projection),
            "population_floor": None if population_floor is None else float(population_floor),
            "workload_upper_bound": workload,
        },
        "solver": solver,
        "x": x,
        "ideal": {"f": f_ideal, "rho": rho_ideal[0], "u": u_ideal[0]},
        "classic": {"f": f_classic, "rho": rho_classic[0], "u": u_classic[0]},
        "postselection_convergence": p0_convergence,
        "shots": {},
    }

    backend = solver._aer_backend
    for shot_count in shots_list:
        print(f"\n--- Running true shots={shot_count} per circuit ---")
        f = f0.copy()
        history = {
            "relative_f_error": [], "relative_rho_error": [],
            "relative_u_error": [], "relative_mass_difference": [],
            "mean_postselection_probability": [],
            "rms_amplitude_standard_error": [],
            "collision_mass_error_l2": [],
            "collision_momentum_x_error_l2": [],
            "collision_momentum_y_error_l2": [],
            "minimum_population_before_floor": [],
            "circuits_executed": [], "total_backend_shots": [],
        }
        for step in range(int(nsteps)):
            f, diag = qom_bgk_1d_true_shot_step(
                solver=solver,
                f=f,
                shots=int(shot_count),
                backend=backend,
                seed=int(seed) + 1000003 * int(shot_count) + step,
                node_batch_size=int(node_batch_size),
                transpile_optimization_level=int(transpile_optimization_level),
                conservation_projection=bool(conservation_projection),
            )
            f = _apply_1d_outflow_copy(f)
            minimum_before_floor = float(np.min(f))
            if population_floor is not None:
                f = np.maximum(f, float(population_floor))

            rho, u, _ = solver.f_to_macro(f)
            rho_ref, u_ref, _ = ideal_macro_history[step]
            relative_f_error = _relative_l2(f, ideal_f_history[step])
            active_mask = (
                np.linalg.norm(diag.amplitude_standard_error, axis=0) > 0.0
            )
            if diag.nonzero_nodes:
                if np.any(active_mask):
                    mean_post = float(np.mean(diag.postselection_probability[active_mask]))
                    rms_stderr = float(np.sqrt(np.mean(
                        diag.amplitude_standard_error[:, active_mask] ** 2
                    )))
                else:
                    mean_post = float(np.mean(diag.postselection_probability))
                    rms_stderr = float(np.sqrt(np.mean(
                        diag.amplitude_standard_error ** 2
                    )))
            else:
                # No circuit was executed; NaN prevents this step from biasing
                # averages of measurement diagnostics.
                mean_post = np.nan
                rms_stderr = np.nan

            history["relative_f_error"].append(relative_f_error)
            history["relative_rho_error"].append(_relative_l2(rho, rho_ref))
            history["relative_u_error"].append(_relative_l2(u, u_ref))
            history["relative_mass_difference"].append(
                (float(np.sum(rho)) - float(np.sum(rho_ref)))
                / (abs(float(np.sum(rho_ref))) + 1.0e-15)
            )
            history["mean_postselection_probability"].append(mean_post)
            history["rms_amplitude_standard_error"].append(rms_stderr)
            history["collision_mass_error_l2"].append(diag.collision_mass_error_l2)
            history["collision_momentum_x_error_l2"].append(diag.collision_momentum_x_error_l2)
            history["collision_momentum_y_error_l2"].append(diag.collision_momentum_y_error_l2)
            history["minimum_population_before_floor"].append(minimum_before_floor)
            history["circuits_executed"].append(diag.circuits_executed)
            history["total_backend_shots"].append(diag.total_backend_shots)

            if (step + 1) % max(1, int(print_every)) == 0:
                print(
                    f"shots={shot_count:6d}, step={step + 1:4d}, "
                    f"err_rho={history['relative_rho_error'][-1]:.3e}, "
                    f"err_u={history['relative_u_error'][-1]:.3e}, "
                    f"circuits={diag.circuits_executed:5d}, "
                    f"backend_shots={diag.total_backend_shots:10d}"
                )

        rho, u, _ = solver.f_to_macro(f)
        results["shots"][int(shot_count)] = {
            "f": f, "rho": rho[0], "u": u[0],
            "history": {key: np.asarray(value) for key, value in history.items()},
        }

    print("\nFinal true-shots errors relative to ideal QOM:")
    for shots, item in sorted(results["shots"].items()):
        print(
            f"  {shots:>8d} shots/circuit: "
            f"rho={item['history']['relative_rho_error'][-1]:.6e}, "
            f"u={item['history']['relative_u_error'][-1]:.6e}, "
            f"circuits={int(np.sum(item['history']['circuits_executed'])):,}, "
            f"backend shots={int(np.sum(item['history']['total_backend_shots'])):,}"
        )

    _save_1d_shot_results(results, out_dir=out_dir, case_name=case_name)
    print(f"Data and figures saved in: {out_dir}")
    return results


def set_shocktube_plot_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "legend.fontsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 1.4,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def ShockTube_1D_QBGK_vs_LBM_validate(
    case_name="caseA",
    nx=400,
    nsteps=200,
    print_every=20,
    rhoL=1.0,
    rhoR=0.7,
    uL=0.0,
    uR=0.0,
    nu=0.08,
    xmin=0.0,
    xmax=1.0,
    bc="outflow_copy",
    out_dir="shocktube_validation",
    floor_value=1e-14,
    quantum_mode="aer_matrix",
    aer_batch_size=64,
):
    """
    用当前 D2Q9 等温 BGK / QBGK 验证算法的一维间断算例（稳定版）

    说明：
    - 这是等温 Riemann-type 验证算例，不是严格热力学激波管
    - 重点验证 QBGK 对经典 BGK 的逼近能力
    - 自动保存 pdf/svg/eps/png
    """

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    set_shocktube_plot_style()
    os.makedirs(out_dir, exist_ok=True)


    # build solver

    params = QLBMParams(
        nx=nx, ny=1, xmin=xmin, xmax=xmax, ymin=0.0, ymax=1.0,
        aer_batch_size=int(aer_batch_size),
    )
    solver = QuantumLBMUnary(params)

    cs2 = solver.cs2
    solver.nu = float(nu)
    solver.tau = 0.5 + solver.nu / cs2
    solver.omega = 1.0 / solver.tau

    print("=" * 72)
    print(f"[{case_name}] Isothermal shock-tube-like validation (stable version)")
    print(f"nx={nx}, nsteps={nsteps}, bc={bc}")
    print(f"rhoL={rhoL}, rhoR={rhoR}, uL={uL}, uR={uR}")
    print(f"nu={solver.nu:.4e}, tau={solver.tau:.6f}, omega={solver.omega:.6f}")
    print(f"Qiskit Aer mode={quantum_mode}, backend={solver._aer_backend.name}")
    print("=" * 72)

    # Build and verify the Aer-derived deterministic amplitude map once.
    solver.verify_bgk_amplitude_map(verbose=True)


    # initial condition

    x = np.linspace(xmin, xmax, nx, endpoint=False)
    xmid = 0.5 * (xmin + xmax)

    rho0_1d = np.where(x < xmid, rhoL, rhoR).astype(float)
    u0_1d   = np.where(x < xmid, uL,  uR ).astype(float)
    v0_1d   = np.zeros_like(u0_1d)

    rho0 = rho0_1d[None, :]
    u0   = u0_1d[None, :]
    v0   = v0_1d[None, :]

    f0 = solver.get_equil(rho0, u0, v0)
    f_q = f0.copy()
    f_c = f0.copy()

    def apply_outflow_copy_bc(f_in):
        f_in[:, 0, 0]  = f_in[:, 0, 1]
        f_in[:, 0, -1] = f_in[:, 0, -2]
        return f_in


    # time marching

    for t in range(nsteps + 1):
        rho_q, u_q, v_q = solver.f_to_macro(f_q)
        rho_c, u_c, v_c = solver.f_to_macro(f_c)

        if (t % print_every) == 0:
            err_rho = np.linalg.norm(rho_q - rho_c) / (np.linalg.norm(rho_c) + 1e-15)
            err_u   = np.linalg.norm(u_q - u_c) / (np.linalg.norm(u_c) + 1e-15)

            print(f"[{case_name}][t={t:4d}] "
                  f"rho_c[min,max]=({rho_c.min():.6f},{rho_c.max():.6f}), "
                  f"rho_q[min,max]=({rho_q.min():.6f},{rho_q.max():.6f}), "
                  f"u_c[min,max]=({u_c.min():.6f},{u_c.max():.6f}), "
                  f"u_q[min,max]=({u_q.min():.6f},{u_q.max():.6f}), "
                  f"L2err(rho)={err_rho:.3e}, L2err(u)={err_u:.3e}")

        # --- QBGK step on Qiskit Aer ---
        f_q = solver.step_qbgk_aer(
            f_q, mode=quantum_mode, batch_size=int(aer_batch_size)
        )

        # --- Classic BGK step ---
        feq_c = solver.get_equil(rho_c, u_c, v_c)
        f_c = solver.collide_ORT(f_c, feq_c)
        f_c = solver.convect(f_c)

        # --- BC ---
        if bc == "outflow_copy":
            f_q = apply_outflow_copy_bc(f_q)
            f_c = apply_outflow_copy_bc(f_c)

        # --- stability floor ---
        f_q = np.maximum(f_q, floor_value)
        f_c = np.maximum(f_c, floor_value)


    # final state

    rho_q, u_q, _ = solver.f_to_macro(f_q)
    rho_c, u_c, _ = solver.f_to_macro(f_c)

    rho_q1 = rho_q[0].copy()
    rho_c1 = rho_c[0].copy()
    u_q1   = u_q[0].copy()
    u_c1   = u_c[0].copy()

    # --- clean NaN/Inf ---
    rho_q1 = np.nan_to_num(rho_q1, nan=0.0, posinf=0.0, neginf=0.0)
    rho_c1 = np.nan_to_num(rho_c1, nan=0.0, posinf=0.0, neginf=0.0)
    u_q1   = np.nan_to_num(u_q1,   nan=0.0, posinf=0.0, neginf=0.0)
    u_c1   = np.nan_to_num(u_c1,   nan=0.0, posinf=0.0, neginf=0.0)

    # 等温压力代理
    p_q1 = np.nan_to_num(cs2 * rho_q1, nan=0.0, posinf=0.0, neginf=0.0)
    p_c1 = np.nan_to_num(cs2 * rho_c1, nan=0.0, posinf=0.0, neginf=0.0)

    # 第四幅图：误差
    drho = np.nan_to_num(rho_q1 - rho_c1, nan=0.0, posinf=0.0, neginf=0.0)
    du   = np.nan_to_num(u_q1 - u_c1,     nan=0.0, posinf=0.0, neginf=0.0)

    l2_rho = np.linalg.norm(drho) / (np.linalg.norm(rho_c1) + 1e-15)
    l2_u   = np.linalg.norm(du)   / (np.linalg.norm(u_c1) + 1e-15)

    print(f"[{case_name}] final L2 relative error:")
    print(f"  rho : {l2_rho:.6e}")
    print(f"  u   : {l2_u:.6e}")

    print(f"[{case_name}] final data check:")
    print("  rho_c finite:", np.isfinite(rho_c1).all(), "min/max:", rho_c1.min(), rho_c1.max())
    print("  rho_q finite:", np.isfinite(rho_q1).all(), "min/max:", rho_q1.min(), rho_q1.max())
    print("  u_c   finite:", np.isfinite(u_c1).all(),   "min/max:", u_c1.min(),   u_c1.max())
    print("  u_q   finite:", np.isfinite(u_q1).all(),   "min/max:", u_q1.min(),   u_q1.max())


    # auto y-limits

    def get_ylim(a, b, margin=0.08):
        arr = np.concatenate([np.ravel(a), np.ravel(b)])
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return (-0.05, 0.05)
        amin = np.min(arr)
        amax = np.max(arr)
        if abs(amax - amin) < 1e-12:
            c = 0.5 * (amax + amin)
            return (c - 0.05, c + 0.05)
        pad = margin * (amax - amin)
        return (amin - pad, amax + pad)


    # figure: 2x2, paper-like style


    # figure: 1x3 横向排布

    def plot_single(ax, x, yc, yq, ylabel):
        ax.plot(x, yc, color="#1f4e9e", linewidth=2.2, label="Classic BGK")

        stride = max(1, len(x) // 60)
        xs = x[::stride]

        ax.plot(xs, yq[::stride],
                linestyle="None",
                marker="o",
                markersize=5.5,
                markerfacecolor="none",
                markeredgewidth=1.3,
                markeredgecolor="#c62828",
                label="QOM-BGK")

        ax.set_xlim(x[0], x[-1])
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"$x$")

        for spine in ax.spines.values():
            spine.set_linewidth(1.4)

        ax.tick_params(width=1.2, length=4.5)


    # ===== density =====
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    plot_single(ax, x, rho_c1, rho_q1, r"$\rho$")
    ax.set_ylim(*get_ylim(rho_c1, rho_q1))

    # 图例放到图外上方
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        borderaxespad=0.0
    )

    plt.tight_layout()
    prefix = os.path.join(out_dir, case_name + "_rho")
    fig.savefig(prefix + ".pdf", bbox_inches="tight")
    fig.savefig(prefix + ".svg", bbox_inches="tight")
    fig.savefig(prefix + ".eps", bbox_inches="tight")
    fig.savefig(prefix + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


    # ===== velocity =====
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    plot_single(ax, x, u_c1, u_q1, r"$u$")
    ax.set_ylim(*get_ylim(u_c1, u_q1))

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        borderaxespad=0.0
    )

    plt.tight_layout()
    prefix = os.path.join(out_dir, case_name + "_u")
    fig.savefig(prefix + ".pdf", bbox_inches="tight")
    fig.savefig(prefix + ".svg", bbox_inches="tight")
    fig.savefig(prefix + ".eps", bbox_inches="tight")
    fig.savefig(prefix + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


    # ===== pressure =====
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    plot_single(ax, x, p_c1, p_q1, r"$p$")
    ax.set_ylim(*get_ylim(p_c1, p_q1))

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        borderaxespad=0.0
    )

    plt.tight_layout()
    prefix = os.path.join(out_dir, case_name + "_p")
    fig.savefig(prefix + ".pdf", bbox_inches="tight")
    fig.savefig(prefix + ".svg", bbox_inches="tight")
    fig.savefig(prefix + ".eps", bbox_inches="tight")
    fig.savefig(prefix + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _build_1d_shots_argument_parser():
    import argparse
    from pathlib import Path

    default_output = Path("results/density_jump")
    parser = argparse.ArgumentParser(
        description=(
            "True finite-shots QOM-BGK validation for the 1-D "
            "isothermal shock-tube-like problem"
        )
    )
    parser.add_argument("--case-name", default="shocktube_true_shots")
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument(
        "--nsteps", type=int, default=5,
        help="time steps; use approximately 0.3*nx to match the initial manuscript profile",
    )
    parser.add_argument(
        "--shots", type=int, nargs="+", default=[256, 1024],
        help="shots per lattice node per measurement circuit",
    )
    parser.add_argument(
        "--p0-shots", type=int, nargs="+",
        default=[100, 300, 1000, 3000, 10000, 30000, 100000],
        help="shot counts used by the fixed-state P0 convergence figure",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rho-left", type=float, default=1.0)
    parser.add_argument("--rho-right", type=float, default=0.5)
    parser.add_argument("--u-left", type=float, default=0.0)
    parser.add_argument("--u-right", type=float, default=0.0)
    parser.add_argument("--nu", type=float, default=0.08)
    parser.add_argument("--out-dir", default=str(default_output))
    parser.add_argument("--node-batch-size", type=int, default=8)
    parser.add_argument("--transpile-optimization-level", type=int, default=0)
    parser.add_argument(
        "--conservation-projection", action="store_true",
        help="project sampled collision onto the exact conserved moments",
    )
    parser.add_argument("--population-floor", type=float, default=1.0e-14)
    parser.add_argument("--print-every", type=int, default=1)
    return parser


if __name__ == "__main__":
    cli = _build_1d_shots_argument_parser().parse_args()
    res = ShockTube_1D_QBGK_true_shots_validate(
        case_name=cli.case_name,
        shots_list=tuple(cli.shots),
        p0_shots_list=tuple(cli.p0_shots),
        nx=cli.nx,
        nsteps=cli.nsteps,
        rhoL=cli.rho_left,
        rhoR=cli.rho_right,
        uL=cli.u_left,
        uR=cli.u_right,
        nu=cli.nu,
        seed=cli.seed,
        out_dir=cli.out_dir,
        node_batch_size=cli.node_batch_size,
        transpile_optimization_level=cli.transpile_optimization_level,
        conservation_projection=cli.conservation_projection,
        population_floor=cli.population_floor,
        print_every=cli.print_every,
    )
