from .params import Params, SPIN
import numpy as np

# Знак реактивного момента ротора вокруг Y1: +1 = винт по часовой стрелке

def vertical_thrust(s: np.ndarray, p: Params):
    """Вертикальная составляющая тяги [Н] для состояния (24,) или (24, N)."""
    kf = np.broadcast_to(p.KF, (4,))
    return (kf @ s[12:16]**2) * np.cos(s[7]) * np.cos(s[8])


def ground_reaction(s: np.ndarray, p: Params):
    """Нормальная реакция [Н] без мгновенного импульса в момент удара."""
    thrust = vertical_thrust(s, p)
    if p.ground_y is None:
        return np.zeros_like(thrust)
    supported = (s[1] <= p.ground_y) & (s[4] == 0)
    return np.where(supported, np.maximum(p.m * p.g - thrust, 0.0), 0.0)


def rotor_forces(Omega: np.ndarray, M_aero: np.ndarray, p: Params) -> tuple[float, float, float, float]:
    """
    Силы и моменты от винтов в связанной системе координат. \n
    Omega   - Вектор угловых скоростей четырёх роторов [рад/c] \n
    M_aero  - Вектор аэродинамических моментов сопротивления вращению винтов [Н*м] 

    Возвращает:
    FT - Суммарная тяга квадрокоптера [H] \n
    Mx1 - Момент сил относительно связанной оси X [Н*м] \n
    My1 - Суммарный реактивный момент относительно связанной оси Y [Н*м] \n
    Mz1 - Момент сил относительно связанной оси Z [Н*м]
    """
 
    F = p.KF * np.asarray(Omega) ** 2   # Вектор тяговых сил четырёх винтов [Н]

    FT = F.sum()

    Mx = p.r * (F[2] - F[3])
    My = float(SPIN @ M_aero)
    Mz = p.r * (F[1] - F[0])

    return FT, Mx, My, Mz

def body_rhs(q: np.ndarray, FT: float, Mx: float, My: float, Mz: float, p: Params) -> np.ndarray:
    """
    6 степеней свободы. q = [x, y, z, vx, vy, vz, psi, theta, gamma, wx, wy, wz].\n
    x, y, z - Координаты центра масс в стартовой системе координат [м]\n
    vx, vy, vz - Проекции линейной скорости центра масс [м/с]\n
    psi, theta, gamma - Углы рысканья, тангажа и крена соответственно [рад]\n
    wx, wy, wz - Проекции угловой скорости на связные оси [рад/c]

    Возвращает\n
    vx, vy, vz - Проекции линейной скорости центра масс [м/с]\n
    ax, ay, az - Проекции ускорений центра масс [м/c^2]\n
    dpsi, dth, dga - производные углов рысканья, тангажа и крена [рад/с]\n
    dwx, dwy, dwz - Угловые ускорения [рад/с^2]
    """

    x, y, z, vx, vy, vz, psi, th, ga, wx, wy, wz = q
    sps, cps = np.sin(psi), np.cos(psi) 
    sth, cth = np.sin(th), np.cos(th)
    sga, cga = np.sin(ga), np.cos(ga)

    ax = FT / p.m * (sps * sga - cps * sth * cga)
    ay = FT / p.m * (cth * cga) - p.g
    az = FT / p.m * (cps * sga + sps * sth * cga)

    # Неподвижная опора удерживает корпус, пока вертикальная тяга меньше веса.
    # Переход через поверхность и удар обрабатывает интегратор полной модели.
    if p.ground_y is not None and y <= p.ground_y and vy == 0 and ay <= 0:
        return np.zeros(12)

    dpsi = (wy * cga - wz * sga) / cth          # особенность при theta = +-90 град
    dth = wy * sga + wz * cga
    dga = wx - np.tan(th) * (wy * cga - wz * sga)

    dwx = (Mx - (p.Jz - p.Jy) * wy * wz) / p.Jx
    dwy = (My - (p.Jx - p.Jz) * wx * wz) / p.Jy
    dwz = (Mz - (p.Jy - p.Jx) * wx * wy) / p.Jz

    return np.array([vx, vy, vz, ax, ay, az, dpsi, dth, dga, dwx, dwy, dwz])

def plant_rhs_ideal(t, q: np.ndarray, Omega: np.ndarray, p: Params) -> np.ndarray:
    """Упрощение без динамики приводов. Управление: Omega [4] напрямую.
    Момент двигателя берётся установившимся: M = kvz * Omega.
    """

    if p.limits is not None:
        # В идеальной модели вход совпадает с фактической скоростью винта.
        Omega = np.clip(Omega, 0.0, min(p.limits.command_max, p.limits.rotor_speed_max))
    M_aero = p.kvz * np.asarray(Omega)
    return body_rhs(q, *rotor_forces(Omega, M_aero, p), p)
