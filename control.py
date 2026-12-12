from params import Params, SPIN
from quadrotor import plant_rhs
import numpy as np

def autopilot(q: np.ndarray, ref: np.ndarray, p: Params, heading_compensation: bool=False) -> np.ndarray:
    """Уравнения (14)-(18). ref = (x_zad, y_zad, z_zad, psi_zad). Датчики идеальные.

    heading_compensation=True - дополнение, которого НЕТ в статье: пересчёт
    горизонтальных сигналов по курсу psi (без него контур работает только при psi ~ 0).
    """

    x, y, z, vx, vy, vz, psi, th, ga, wx, wy, wz = q
    xz, yz, zz, psiz = ref

    KF = p.KF * np.ones(4)
    Om_g = p.Kmg * np.sqrt(p.m * p.g) / (2 * np.sqrt(KF))          # свой для каждого ротора
    base = Om_g + p.Ky * (yz - y) - p.Kyd * vy                     # (15)

    ux = p.Kx * (xz - x) - p.Kxd * vx
    uz = p.Kz * (zz - z) - p.Kzd * vz
    if heading_compensation:
        # знак Kx в статье отрицательный (theta < 0 даёт движение в +X)
        ax_cmd, az_cmd = -ux, uz
        ux = -(np.cos(psi) * ax_cmd - np.sin(psi) * az_cmd)
        uz = np.sin(psi) * ax_cmd + np.cos(psi) * az_cmd

    th_zad = np.clip(ux, -p.theta_max, p.theta_max)
    ga_zad = np.clip(uz, -p.gamma_max, p.gamma_max)
    dx = p.Kxth * (p.Kth * (th_zad - th) - p.Kwz * wz)             # (16)
    dz = p.Kzga * (p.Kga * (ga_zad - ga) - p.Kwx * wx)             # (17)
    dpsi = p.Kpsid * (p.Kpsi * (psiz - psi) - p.Kwy * wy)          # (18)

    s = SPIN[p.layout]
    mix = np.array([dx, -dx, dz, -dz]) + s * dpsi                  # (14)
    return np.maximum(base + mix, 0.0)   # отсечка < 0 добавлена, в статье её нет

def closed_loop_rhs(t, s: np.ndarray, ref_fun, p: Params, heading_compensation: bool=False) -> np.ndarray:
    """Замкнутая система. ref_fun(t) -> (x_zad, y_zad, z_zad, psi_zad)."""
    
    u = autopilot(s[:12], ref_fun(t), p, heading_compensation)
    return plant_rhs(t, s, u, p)