from .params import Params, SPIN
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

def hover_equilibrium(p: Params, x0: float, y0: float, z0: float, psi0: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Вычисляет точку равновесия 24-мерной модели
    при горизонтальном зависании.

    Возвращает:
        s_eq: состояние равновесия [24]
        Omega_zad_eq: управление для поддержания равновесия [4]

    Предполагается, что все четыре винта имеют одинаковые
    коэффициенты тяги.
    """

    # Проверка основных параметров
    if p.m <= 0 or p.g <= 0:
        raise ValueError("Mass and gravity must be positive")

    if p.cm <= 0 or p.Ra <= 0 or p.La <= 0:
        raise ValueError("Invalid motor electrical parameters")

    if p.Jn <= 0 or p.Tk <= 0:
        raise ValueError("Jn and Tk must be positive")

    if p.ku == 0 or p.kk == 0:
        raise ValueError("ku and kk must be nonzero")

    # Коэффициенты тяги
    KF = np.asarray(p.KF, dtype=float)

    if KF.ndim == 0:
        KF = np.full(4, float(KF))

    if KF.shape != (4,) or not np.all(np.isfinite(KF)):
        raise ValueError("KF must be a scalar or an array of 4 values")

    if np.any(KF <= 0):
        raise ValueError("All thrust coefficients must be positive")

    # В данной реализации предполагаются одинаковые винты
    if not np.allclose(KF, KF[0]):
        raise ValueError("Hover equilibrium currently assumes identical rotors")

    # Проверка балансировки направлений вращения
    if p.layout not in SPIN:
        raise ValueError(f"Unknown rotor layout: {p.layout}")

    if not np.isclose(np.sum(SPIN[p.layout]), 0.0):
        raise ValueError("Rotor spin directions are not balanced")

    # Скорости вращения винтов
    omega_h = np.sqrt(p.m * p.g / (4.0 * KF[0]))
    Omega = np.full(4, omega_h)

    # Электромагнитные моменты
    M_em = p.kvz * Omega

    # Напряжения двигателей
    U = p.ce * Omega + p.Ra * M_em / p.cm

    # Заданные скорости вращения
    Omega_zad = (U / p.kk + (p.ku * p.kd + p.ktg) * Omega) / p.ku

    if not np.all(np.isfinite(Omega_zad)) or np.any(Omega_zad <= 0):
        raise ValueError("Computed hover control is not physically valid")

    # Состояние корпуса
    q = np.zeros(12)

    q[0] = x0
    q[1] = y0
    q[2] = z0
    q[6] = psi0

    # Полный вектор состояния
    s_eq = np.concatenate([q, Omega, M_em, U])

    return s_eq, Omega_zad

def hover_state(p: Params, y0: float=0.0) -> np.ndarray:
    """Начальное состояние: установившееся горизонтальное зависание на высоте y0."""
    s_eq, _ = hover_equilibrium(p, y0=y0)
    return s_eq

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