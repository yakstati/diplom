from .params import Params
import numpy as np
from .dynamics import body_rhs, rotor_forces
from .control import autopilot
from scipy.integrate import solve_ivp

def plant_rhs(t: float, s: np.ndarray, Omega_zad: np.ndarray, p: Params) -> np.ndarray:
    """
    Объект управления с динамикой электродвигателей и винтов.

    s:
        q[12]       - состояние корпуса;
        Omega[4]    - угловые скорости винтов;
        M_em[4]     - электромагнитные моменты двигателей;
        U[4]        - управляющие напряжения.
    """

    q = s[:12]
    Om = s[12:16]
    M_em = s[16:20]
    U = s[20:24]

    # Аэродинамические моменты сопротивления винтов
    M_aero = p.kvz * Om

    # Результирующие моменты, приложенные к роторам
    M_shaft = M_em - M_aero
    # Момент реакции двигателя на корпусе
    M_reaction = M_em

    # Динамика корпуса
    dq = body_rhs(q, *rotor_forces(Om, M_reaction, p), p)

    # Динамика вращения роторов
    dOm = M_shaft / p.Jn

    # Электромагнитная динамика ДПТ
    Ta = p.La / p.Ra
    dM_em = (p.cm / p.Ra * (U - p.ce * Om) - M_em) / Ta

    # Динамика системы стабилизации скорости
    dU = (p.kk * (p.ku * (Omega_zad - p.kd * Om) - p.ktg * Om) - U) / p.Tk

    return np.concatenate([dq, dOm, dM_em, dU])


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

def closed_loop_rhs(t, s: np.ndarray, ref_fun, p: Params, heading_compensation: bool=False) -> np.ndarray:
    """Замкнутая система. ref_fun(t) -> (x_zad, y_zad, z_zad, psi_zad)."""
    
    u = autopilot(s[:12], ref_fun(t), p, heading_compensation)
    return plant_rhs(t, s, u, p)