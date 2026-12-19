"""Полная нелинейная модель квадрокоптера с динамикой приводов.

Система координат и порядок переменных корпуса согласованы с dynamics.py:
X, Z — горизонтальные оси, Y направлена вверх; углы заданы в радианах.

Полный вектор состояния имеет размерность 24:
    s = [q(12), Omega(4), M_em(4), V(4)],
где q — состояние корпуса, Omega — скорости роторов, M_em —
электромагнитные моменты двигателей, V — напряжения на обмотках.

Во внешнем законе управления U(t) задаются четыре требуемые скорости роторов
Omega_zad [рад/с]. Они проходят через модель сервопривода, двигателя и ротора.
Это не напряжения V: напряжения являются внутренними состояниями системы.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constraints import solve_flight, validate_state
from .control import autopilot, limit_command
from .dynamics import body_rhs, rotor_forces, vertical_thrust
from .params import Params

FloatArray = NDArray[np.float64]


def _four_vector(value: ArrayLike, name: str) -> FloatArray:
    """Преобразует значение в конечный вектор длины 4."""
    vector = np.asarray(value, dtype=float)
    if vector.size != 4:
        raise ValueError(f"{name} должен содержать ровно 4 элемента, получено {vector.shape}")
    vector = vector.reshape(4)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} должен содержать только конечные значения")
    return vector


@dataclass(frozen=True)
class ControlSchedule:
    """Дискретный закон управления с интерполяцией по времени.

    Parameters
    ----------
    times:
        Моменты времени размерности N, в секундах.
    values:
        Матрица формы (N, 4). Каждая строка содержит [Omega_1, ..., Omega_4]
        в рад/с в соответствующий момент времени.
    interpolation:
        "linear" — линейная интерполяция; "zoh" — удержание предыдущего значения.
    """

    times: ArrayLike
    values: ArrayLike
    interpolation: Literal["linear", "zoh"] = "linear"

    def __post_init__(self) -> None:
        times = np.array(self.times, dtype=float, copy=True)
        values = np.array(self.values, dtype=float, copy=True)

        if times.ndim != 1 or times.size < 2:
            raise ValueError("times должен быть одномерным массивом минимум из двух моментов времени")
        if values.shape != (times.size, 4):
            raise ValueError(f"values должен иметь форму ({times.size}, 4), получено {values.shape}")
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
            raise ValueError("times и values должны содержать только конечные значения")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("Элементы times должны строго возрастать")
        if self.interpolation not in ("linear", "zoh"):
            raise ValueError("interpolation должен быть 'linear' или 'zoh'")

        times.setflags(write=False)
        values.setflags(write=False)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "values", values)

    def __call__(self, t: float) -> FloatArray:
        """Возвращает вектор задания скоростей роторов в момент t."""
        time = float(t)
        if self.interpolation == "linear":
            return np.array(
                [np.interp(time, self.times, self.values[:, i]) for i in range(4)],
                dtype=float,
            )

        index = int(np.searchsorted(self.times, time, side="right") - 1)
        index = int(np.clip(index, 0, self.times.size - 1))
        return self.values[index].copy()


def _make_control_function(U: ArrayLike | Callable[[float], ArrayLike] | ControlSchedule, T: float) -> Callable[[float], FloatArray]:
    """Приводит пользовательский закон управления к проверяемой функции U(t)."""
    if isinstance(U, ControlSchedule):
        if U.times[0] > 0.0 or U.times[-1] < T:
            raise ValueError("ControlSchedule должен покрывать весь интервал моделирования [0, T]")
        raw_control = U
    elif callable(U):
        raw_control = U
    else:
        constant = np.asarray(U, dtype=float)
        if constant.size != 4:
            if constant.ndim == 2 and constant.shape[1] == 4:
                raise ValueError(
                    "Для дискретного закона используйте ControlSchedule(times, values); "
                    "values должен иметь форму (N, 4)"
                )
            raise ValueError("Постоянное управление U должно содержать ровно 4 элемента")
        constant = constant.reshape(4)
        if not np.all(np.isfinite(constant)):
            raise ValueError("Управление U должно содержать только конечные значения")
        constant = constant.copy()
        raw_control = lambda _t: constant

    def checked_control(t: float) -> FloatArray:
        return _four_vector(raw_control(float(t)), f"U({float(t):g})")

    # Проверяем закон до запуска численного интегратора, а не только на первом шаге.
    checked_control(0.0)
    checked_control(T)
    return checked_control


def plant_rhs(t: float, s: FloatArray, Omega_zad: ArrayLike, p: Params) -> FloatArray:
    """Правая часть полной 24-мерной модели с динамикой электроприводов.

    Omega_zad — внешнее управление, то есть требуемые угловые скорости роторов
    [рад/с]. Напряжения двигателей входят в состояние s[20:24].
    """
    del t  # система автономна; время используется внешним законом управления

    state = np.asarray(s, dtype=float)
    if state.shape != (24,):
        raise ValueError(f"Вектор состояния должен иметь форму (24,), получено {state.shape}")

    q = state[:12]
    omega = state[12:16]
    m_em = state[16:20]
    voltage = state[20:24]
    omega_zad = limit_command(_four_vector(Omega_zad, "Omega_zad"), p)

    # Момент сопротивления вращению роторов и результирующий момент на валу.
    m_aero = p.kvz * omega
    m_shaft = m_em - m_aero

    # Электромагнитный момент двигателя передаётся на корпус с противоположным
    # направлением; знак и направления роторов учитываются в rotor_forces.
    dq = body_rhs(q, *rotor_forces(omega, m_em, p), p)

    # Механика роторов.
    domega = m_shaft / p.Jn

    # Электрическая динамика двигателя постоянного тока.
    t_armature = p.La / p.Ra
    torque_target = p.cm / p.Ra * (voltage - p.ce * omega)
    voltage_target = p.kk * (p.ku * (omega_zad - p.kd * omega) - p.ktg * omega)
    if p.limits is not None:
        # Упрощённая защита по току. Насыщаем входы апериодических звеньев,
        # сохраняя инерцию привода и возможность тормозного момента.
        torque_max = p.cm * p.limits.current_max
        torque_target = np.clip(torque_target, -torque_max, torque_max)
        voltage_target = np.clip(voltage_target, 0.0, p.limits.voltage_max)
    dm_em = (torque_target - m_em) / t_armature
    dvoltage = (voltage_target - voltage) / p.Tk

    return np.concatenate((dq, domega, dm_em, dvoltage))


def hover_equilibrium(p: Params, x0: float = 0.0, y0: float = 0.0, z0: float = 0.0, psi0: float = 0.0) -> tuple[FloatArray, FloatArray]:
    """Вычисляет равновесие полной модели для горизонтального зависания.

    Предполагаются одинаковые коэффициенты тяги четырёх роторов и
    сбалансированные направления их вращения. Возвращает пару:
    (состояние размерности 24, постоянное задание скоростей роторов).
    """
    if p.m <= 0.0 or p.g <= 0.0:
        raise ValueError("Масса и ускорение свободного падения должны быть положительными")
    if min(p.cm, p.Ra, p.La, p.Jn, p.Tk) <= 0.0:
        raise ValueError("Параметры двигателя, ротора и привода должны быть положительными")
    if p.ku == 0.0 or p.kk == 0.0:
        raise ValueError("ku и kk не должны быть равны нулю")

    kf = np.asarray(p.KF, dtype=float)
    if kf.ndim == 0:
        kf = np.full(4, float(kf))
    if kf.shape != (4,) or not np.all(np.isfinite(kf)) or np.any(kf <= 0.0):
        raise ValueError("Коэффициент KF должен быть положительным скаляром или вектором из 4 значений")
    if not np.allclose(kf, kf[0]):
        raise ValueError("Расчёт зависания предполагает одинаковые коэффициенты тяги всех роторов")

    omega_hover = np.sqrt(p.m * p.g / (4.0 * kf[0]))
    omega = np.full(4, omega_hover, dtype=float)
    m_em = p.kvz * omega
    voltage = p.ce * omega + p.Ra * m_em / p.cm
    omega_zad = (voltage / p.kk + (p.ku * p.kd + p.ktg) * omega) / p.ku

    if not np.all(np.isfinite(omega_zad)) or np.any(omega_zad <= 0.0):
        raise ValueError("Для зависания получено физически некорректное задание скоростей роторов")

    q = np.zeros(12, dtype=float)
    q[0], q[1], q[2], q[6] = x0, y0, z0, psi0
    state = np.concatenate((q, omega, m_em, voltage))
    if p.limits is not None and np.any(omega_zad > p.limits.command_max):
        raise ValueError("Зависание невозможно: требуемая команда превышает command_max")
    return validate_state(state, p), omega_zad


def hover_state(p: Params, y0: float = 0.0, *, x0: float = 0.0, z0: float = 0.0, psi0: float = 0.0) -> FloatArray:
    """Возвращает только 24-мерное состояние горизонтального зависания."""
    state, _ = hover_equilibrium(p, x0=x0, y0=y0, z0=z0, psi0=psi0)
    return state


def closed_loop_rhs(t: float, s: FloatArray, ref_fun: Callable[[float], ArrayLike], p: Params, heading_compensation: bool = False) -> FloatArray:
    """Правая часть замкнутой системы с автопилотом из control.py."""
    ref = np.asarray(ref_fun(t), dtype=float)
    supported = (p.ground_y is not None and s[1] <= p.ground_y
                 and s[4] == 0 and vertical_thrust(s, p) <= p.m * p.g)
    omega_zad = autopilot(s[:12], ref, p, heading_compensation, supported=supported)
    return plant_rhs(t, s, omega_zad, p)


def simulate(p: Params, ref_fun: Callable[[float], ArrayLike], s0: ArrayLike, t_end: float, dt: float = 0.01, **kwargs):
    """Совместимый интерфейс моделирования замкнутого контура с автопилотом."""
    if not np.isfinite(t_end) or t_end <= 0.0:
        raise ValueError("t_end должен быть положительным конечным числом")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt должен быть положительным конечным числом")
    t_eval = np.arange(0.0, t_end, dt)
    t_eval = np.append(t_eval, t_end)
    method = kwargs.pop("method", "Radau")
    rtol = kwargs.pop("rtol", 1e-6)
    atol = kwargs.pop("atol", 1e-8)
    return solve_flight(
        closed_loop_rhs,
        (0.0, t_end),
        s0,
        p,
        t_eval=t_eval,
        method=method,
        args=(ref_fun, p, kwargs.pop("heading_compensation", False)),
        rtol=rtol,
        atol=atol,
        **kwargs,
    )


class QuadrotorModel:
    """Единый объект полной нелинейной модели квадрокоптера.

    В конструктор передаются физические параметры и, при необходимости,
    начальное 24-мерное состояние. По умолчанию аппарат покоится на площадке
    с выключенными двигателями. Для зависания вызовите set_hover_state().

    Основной метод:
        result = model.simulate(T, U)

    U задаётся одним из способов:
      * функция U(t), возвращающая [Omega_1, Omega_2, Omega_3, Omega_4];
      * постоянный вектор формы (4,);
      * ControlSchedule для дискретного закона управления.

    Метод возвращает scipy.integrate.OdeResult: время находится в result.t,
    траектория состояния — в result.y (форма 24 x N). При успешном завершении
    конечное состояние становится текущим состоянием объекта.
    """

    STATE_DIM = 24
    BODY_SLICE = slice(0, 12)
    ROTOR_SPEED_SLICE = slice(12, 16)
    MOTOR_TORQUE_SLICE = slice(16, 20)
    MOTOR_VOLTAGE_SLICE = slice(20, 24)
    STATE_NAMES = (
        "x", "y", "z", "vx", "vy", "vz", "psi", "theta", "gamma", "wx", "wy", "wz",
        "Omega_1", "Omega_2", "Omega_3", "Omega_4",
        "M_em_1", "M_em_2", "M_em_3", "M_em_4",
        "V_1", "V_2", "V_3", "V_4",
    )

    def __init__(self, params: Params, initial_state: ArrayLike | None = None) -> None:
        self.params = params
        self._validate_parameters()
        if initial_state is None:
            initial_state = np.zeros(self.STATE_DIM, dtype=float)
            if params.ground_y is not None:
                initial_state[1] = params.ground_y
        self._state = validate_state(initial_state, params)
        self.last_result = None

    def _validate_parameters(self) -> None:
        p = self.params
        positive = ("m", "Jx", "Jy", "Jz", "r", "rho", "Jn", "Ra", "La", "cm", "ce", "Tk", "g")
        for name in positive:
            value = float(getattr(p, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Параметр {name} должен быть положительным и конечным")
        if not np.isfinite(p.kvz) or p.kvz < 0.0:
            raise ValueError("Параметр kvz должен быть неотрицательным и конечным")

        kf = np.asarray(p.KF, dtype=float)
        if kf.ndim == 0:
            kf = np.full(4, float(kf))
        if kf.shape != (4,) or not np.all(np.isfinite(kf)) or np.any(kf <= 0.0):
            raise ValueError("Параметры винтов alpha и D должны задавать 4 положительных коэффициента тяги")

        for name in ("ku", "kk", "ktg", "kd"):
            if not np.isfinite(float(getattr(p, name))):
                raise ValueError(f"Параметр {name} должен быть конечным")

    @property
    def state(self) -> FloatArray:
        """Текущее состояние модели; возвращается копия массива."""
        return self._state.copy()

    def set_state(self, state: ArrayLike) -> None:
        """Устанавливает текущее 24-мерное состояние модели."""
        self._state = validate_state(state, self.params)
        self.last_result = None

    def set_hover_state(self, x0: float = 0.0, y0: float = 0.0, z0: float = 0.0, psi0: float = 0.0) -> FloatArray:
        """Устанавливает равновесное состояние зависания и возвращает U_hover.

        Возвращённый вектор можно непосредственно передать в simulate(T, U).
        """
        state, omega_zad = hover_equilibrium(self.params, x0=x0, y0=y0, z0=z0, psi0=psi0)
        self.set_state(state)
        return omega_zad

    def rhs(self, t: float, state: ArrayLike, U: ArrayLike) -> FloatArray:
        """Вычисляет производную полного состояния при заданном управлении."""
        return plant_rhs(t, np.asarray(state, dtype=float), U, self.params)

    def simulate(
        self,
        T: float,
        U: ArrayLike | Callable[[float], ArrayLike] | ControlSchedule,
        *,
        initial_state: ArrayLike | None = None,
        dt: float | None = 0.01,
        method: str = "Radau",
        rtol: float = 1e-7,
        atol: float = 1e-9,
        max_step: float = np.inf,
        **solver_options,
    ):
        """Моделирует квадрокоптер на интервале времени [0, T].

        Parameters
        ----------
        T:
            Продолжительность моделирования, секунды.
        U:
            Закон задания скоростей четырёх роторов [рад/с]. Допустимы функция
            U(t), постоянный вектор формы (4,) или ControlSchedule.
        initial_state:
            Начальное состояние формы (24,). Если None, берётся self.state.
        dt:
            Шаг вывода результатов. Это не фиксированный шаг интегратора.
            При None возвращаются внутренние адаптивные точки solve_ivp.
        method, rtol, atol, max_step:
            Параметры scipy.integrate.solve_ivp. Для модели с быстрыми
            электроприводами по умолчанию выбран неявный метод Radau.
        solver_options:
            Дополнительные параметры solve_ivp, например first_step или jac.

        Returns
        -------
        OdeResult
            result.t — время; result.y — массив состояния формы (24, N).
            При result.success == True конечное состояние сохраняется в self.state.
            При остановке на границе result.status == 1, result.limit_violation
            содержит имя ограничения, последняя точка соответствует событию.
            result.takeoff_times и result.touchdown_times — времена отрыва и
            касания, result.touchdown_states — состояния перед ударами (N, 24).
        """
        if not np.isfinite(T) or T <= 0.0:
            raise ValueError("T должен быть положительным конечным числом")
        if dt is not None and (not np.isfinite(dt) or dt <= 0.0):
            raise ValueError("dt должен быть положительным конечным числом или None")
        if not np.isfinite(rtol) or rtol <= 0.0 or not np.isfinite(atol) or atol <= 0.0:
            raise ValueError("rtol и atol должны быть положительными конечными числами")
        if np.isnan(max_step) or max_step <= 0.0:
            raise ValueError("max_step должен быть положительным (допускается np.inf)")

        state0 = self._state if initial_state is None else initial_state
        control = _make_control_function(U, float(T))

        if dt is None:
            t_eval = None
        else:
            t_eval = np.arange(0.0, T, dt, dtype=float)
            t_eval = np.append(t_eval, float(T))

        def full_rhs(t: float, state: FloatArray) -> FloatArray:
            return self.rhs(t, state, control(t))

        result = solve_flight(
            full_rhs,
            (0.0, float(T)),
            state0,
            self.params,
            t_eval=t_eval,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            **solver_options,
        )
        self.last_result = result
        if result.success and result.y.size:
            self._state = result.y[:, -1].copy()
        return result
