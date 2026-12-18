"""Замкнутый контур управления квадрокоптером."""

import numpy as np

from .params import Params, SPIN


def autopilot(
    q: np.ndarray,
    ref: np.ndarray,
    p: Params,
    heading_compensation: bool = False,
) -> np.ndarray:
    """Вычисляет задания скоростей роторов по уравнениям автопилота.

    Parameters
    ----------
    q:
        Состояние корпуса [x, y, z, vx, vy, vz, psi, theta, gamma, wx, wy, wz].
    ref:
        Желаемые координаты и курс (x_ref, y_ref, z_ref, psi_ref).
    p:
        Параметры модели и регуляторов.
    heading_compensation:
        Поворачивать горизонтальные команды в соответствии с текущим курсом.

    Returns
    -------
    np.ndarray
        Заданные угловые скорости четырёх роторов [рад/с].
    """
    x, y, z, vx, vy, vz, psi, theta, gamma, wx, wy, wz = q
    x_ref, y_ref, z_ref, psi_ref = ref

    kf = p.KF * np.ones(4)
    omega_hover = p.Kmg * np.sqrt(p.m * p.g) / (2.0 * np.sqrt(kf))
    base = omega_hover + p.Ky * (y_ref - y) - p.Kyd * vy

    # Каналы положения по горизонтальным координатам.
    ux = p.Kx * (x_ref - x) - p.Kxd * vx
    uz = p.Kz * (z_ref - z) - p.Kzd * vz

    if heading_compensation:
        # В статье отрицательный знак канала X связан с принятой ориентацией осей:
        # отрицательный theta формирует ускорение в положительном направлении X.
        ax_cmd, az_cmd = -ux, uz
        ux = -(np.cos(psi) * ax_cmd - np.sin(psi) * az_cmd)
        uz = np.sin(psi) * ax_cmd + np.cos(psi) * az_cmd

    # Заданные углы вычисляются в обоих режимах. Ранее они определялись только
    # внутри heading_compensation, из-за чего стандартный режим завершался ошибкой.
    theta_cmd = ux
    gamma_cmd = uz
    if p.theta_max is not None:
        theta_cmd = np.clip(theta_cmd, -p.theta_max, p.theta_max)
    if p.gamma_max is not None:
        gamma_cmd = np.clip(gamma_cmd, -p.gamma_max, p.gamma_max)

    dx = p.Kxth * (p.Kth * (theta_cmd - theta) - p.Kwz * wz)
    dz = p.Kzga * (p.Kga * (gamma_cmd - gamma) - p.Kwx * wx)

    e_psi = (psi_ref - psi + np.pi) % (2.0 * np.pi) - np.pi
    dpsi = p.Kpsid * (p.Kpsi * e_psi - p.Kwy * wy)

    spin = SPIN[p.layout]
    mixing = np.array([dx, -dx, dz, -dz], dtype=float) + spin * dpsi
    return np.maximum(base + mixing, 0.0)
