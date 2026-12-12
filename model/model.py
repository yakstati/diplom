"""Модель квадрокоптера по статье Огольцова, Рожнина, Шеваля (Труды МАИ, №83).

Оси: X, Z горизонтальные, Y вверх. Углы: psi (рыскание, вокруг Y),
theta (тангаж, вокруг Z1), gamma (крен, вокруг X1). Всё в СИ и радианах.
Роторы: 1 на -X1, 2 на +X1, 3 на -Z1, 4 на +Z1.

Отличия от статьи (подробно в документе):
  * поступательное движение записано в декартовой форме вместо уравнений (1);
  * в уравнения Эйлера (4) идут моменты в связанной СК, а не проекции (13);
  * layout="corrected": противоположные винты вращаются в одну сторону.
Численных значений параметров в статье нет: их нужно задать в Params.
"""
from dataclasses import dataclass
import numpy as np

# Знак реактивного момента ротора вокруг Y1: +1 = винт по часовой стрелке
SPIN = {"corrected": np.array([1.0, 1.0, -1.0, -1.0]),
        "article":   np.array([1.0, -1.0, 1.0, -1.0])}


@dataclass(kw_only=True)
class Params:
    # корпус
    m: float; Jx: float; Jy: float; Jz: float; r: float
    # винты (скаляр или массив из 4 значений)
    alpha: float; rho: float; D: float
    # двигатель и привод стабилизации скорости (скаляр или массив из 4)
    Jn: float; Ra: float; La: float; cm: float; ce: float; kvz: float
    ku: float; kk: float; Tk: float; ktg: float; kd: float
    # автопилот: коэффициенты (нужны только для замкнутого контура)
    Kx: float = None; Kxd: float = None; Kth: float = None; Kxth: float = None; Kwz: float = None
    Kz: float = None; Kzd: float = None; Kga: float = None; Kzga: float = None; Kwx: float = None
    Ky: float = None; Kyd: float = None
    Kpsi: float = None; Kpsid: float = None; Kwy: float = None
    Kmg: float = None
    theta_max: float = None; gamma_max: float = None   # пределы насыщения f_огр
    g: float = 9.81          # в статье не задано
    layout: str = "corrected"

    @property
    def KF(self):
        """Коэффициент тяги: F = KF * Omega**2."""
        return self.alpha * self.rho * np.asarray(self.D) ** 4 / (4 * np.pi ** 2)


def rotor_forces(Omega: np.ndarray, M: np.ndarray, p: Params) -> tuple[float, float, float, float]:
    """Управляющие силы и моменты в связанной СК.

    Omega - скорости роторов [4], M - движущие моменты двигателей [4].
    Возвращает FT, Mx1, My1, Mz1.
    """
    F = p.KF * np.asarray(Omega) ** 2
    FT = F.sum()
    Mx = p.r * (F[2] - F[3])
    My = float(SPIN[p.layout] @ M)
    Mz = p.r * (F[1] - F[0])
    return FT, Mx, My, Mz


def body_rhs(q: np.ndarray, FT: float, Mx: float, My: float, Mz: float, p: Params) -> np.ndarray:
    """6 степеней свободы. q = [x, y, z, vx, vy, vz, psi, theta, gamma, wx, wy, wz]."""
    x, y, z, vx, vy, vz, psi, th, ga, wx, wy, wz = q
    sps, cps = np.sin(psi), np.cos(psi)
    sth, cth = np.sin(th), np.cos(th)
    sga, cga = np.sin(ga), np.cos(ga)

    ax = FT / p.m * (sps * sga - cps * sth * cga)
    ay = FT / p.m * (cth * cga) - p.g
    az = FT / p.m * (cps * sga + sps * sth * cga)

    dpsi = (wy * cga - wz * sga) / cth          # особенность при theta = +-90 град
    dth = wy * sga + wz * cga
    dga = wx - np.tan(th) * (wy * cga - wz * sga)

    dwx = (Mx - (p.Jz - p.Jy) * wy * wz) / p.Jx
    dwy = (My - (p.Jx - p.Jz) * wx * wz) / p.Jy
    dwz = (Mz - (p.Jy - p.Jx) * wx * wy) / p.Jz
    return np.array([vx, vy, vz, ax, ay, az, dpsi, dth, dga, dwx, dwy, dwz])


def plant_rhs(t: float, s: np.ndarray, Omega_zad: float, p: Params) -> np.ndarray:
    """Объект с приводами. Управление: Omega_zad [4], рад/с.

    s (24 элемента) = q[12], Omega[4], M[4], U[4].
    """
    q, Om, M, U = s[:12], s[12:16], s[16:20], s[20:24]
    dq = body_rhs(q, *rotor_forces(Om, M, p), p)
    dOm = (M - p.kvz * Om) / p.Jn
    Ta = p.La / p.Ra
    dM = (p.cm / p.Ra * (U - p.ce * Om) - M) / Ta
    dU = (p.kk * (p.ku * (Omega_zad - p.kd * Om) - p.ktg * Om) - U) / p.Tk
    return np.concatenate([dq, dOm, dM, dU])


def plant_rhs_ideal(t: float, q: np.ndarray, Omega: np.ndarray, p: Params) -> np.ndarray:
    """Упрощение без динамики приводов. Управление: Omega [4] напрямую.

    Момент двигателя берётся установившимся: M = kvz * Omega.
    """
    M = p.kvz * np.ones(4) * Omega
    return body_rhs(q, *rotor_forces(Omega, M, p), p)


def autopilot(q: np.ndarray, ref: np.ndarray, p: Params, heading_compensation: bool=False):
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


def hover_state(p: Params, y0: float=0.0) -> np.ndarray:
    """Начальное состояние: установившееся горизонтальное зависание на высоте y0."""
    Om = np.sqrt(p.m * p.g / (4 * p.KF)) * np.ones(4)
    M = p.kvz * Om
    U = p.ce * Om + p.Ra * M / p.cm
    q = np.zeros(12)
    q[1] = y0
    return np.concatenate([q, Om, M, U])


def simulate(p: Params, ref_fun, s0: np.ndarray, t_end: float, dt: float=0.01, **kw):
    """Интегрирование замкнутой системы (жёсткая из-за малых постоянных времени)."""
    from scipy.integrate import solve_ivp
    t = np.linspace(0, t_end, int(round(t_end / dt)) + 1)
    return solve_ivp(closed_loop_rhs, (0, t_end), s0, t_eval=t, method="RK45",
                     args=(ref_fun, p, kw.get("heading_compensation", False)),
                     rtol=1e-6, atol=1e-8)