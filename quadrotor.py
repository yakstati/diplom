from params import Params
import numpy as np
from dynamics import body_rhs, rotor_forces
from control import closed_loop_rhs
from scipy.integrate import solve_ivp

def plant_rhs(t: float, s: np.ndarray, Omega_zad: np.ndarray, p: Params) -> np.ndarray:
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

    t = np.linspace(0, t_end, int(round(t_end / dt)) + 1)
    return solve_ivp(closed_loop_rhs, (0, t_end), s0, t_eval=t, method="RK45",
                     args=(ref_fun, p, kw.get("heading_compensation", False)),
                     rtol=1e-6, atol=1e-8)