"""Контроль области допустимых состояний полной модели."""

import numpy as np
from scipy.integrate import OdeSolution, solve_ivp

from .dynamics import vertical_thrust
from .params import Limits, Params


def _margins(s, limits: Limits):
    """Запас до каждой границы. Отрицательный знак означает выход за предел."""
    return {
        "altitude_min": s[1] - limits.altitude_min,
        "altitude_max": limits.altitude_max - s[1],
        "horizontal_speed_max": limits.horizontal_speed_max - np.hypot(s[3], s[5]),
        "vertical_speed_max": limits.vertical_speed_max - abs(s[4]),
        "theta": limits.tilt_max - abs(s[7]),
        "gamma": limits.tilt_max - abs(s[8]),
        "body_rate_max": limits.body_rate_max - np.linalg.norm(s[9:12]),
        "rotor_speed_min": np.min(s[12:16]),
        "rotor_speed_max": limits.rotor_speed_max - np.max(s[12:16]),
    }


def validate_state(state, p: Params):
    """Проверить также состояния электрических звеньев до интегрирования."""
    s = np.asarray(state, dtype=float)
    if s.shape != (24,) or not np.isfinite(s).all():
        raise ValueError("Состояние должно содержать 24 конечных числа в одномерном массиве")
    if p.ground_y is not None:
        if not np.isfinite(p.ground_y) or s[1] < p.ground_y:
            raise ValueError("Начальное состояние ниже поверхности или неверный ground_y")
        if not np.isfinite(p.landing_speed) or p.landing_speed <= 0:
            raise ValueError("landing_speed должен быть положительным и конечным")
    if p.limits is not None:
        margins = _margins(s, p.limits)
        margins["current_max"] = p.cm * p.limits.current_max - np.max(np.abs(s[16:20]))
        margins["voltage_min"] = np.min(s[20:24])
        margins["voltage_max"] = p.limits.voltage_max - np.max(s[20:24])
        for name, margin in margins.items():
            if margin < -1e-8:
                raise ValueError(f"Недопустимое состояние: нарушено ограничение {name}")
    return s.copy()


def _solve_contact(rhs, interval, initial, p, events, *, t_eval, dense_output=False, **options):
    """Чередовать опору и полёт, перезапуская интегратор после каждого удара."""
    start, end = interval
    floor = p.ground_y
    takeoffs, landings, impacts, parts = [], [], [], []

    def lift(t, s, *args):
        return vertical_thrust(s, p) - p.m * p.g - 1e-9

    def touch(t, s, *args):
        return s[1] - floor

    lift.terminal = touch.terminal = True
    lift.direction, touch.direction = 1, -1

    def on_ground(t, s, *args):
        # Корпус неподвижен. Приводы продолжают работать, в том числе
        # после снятия команды. Не передаём возмущения численного якобиана
        # координат в логику выключения двигателей на земле.
        state = s.copy()
        state[:12] = initial[:12]
        derivative = rhs(t, state, *args)
        derivative[:12] = 0.0
        return derivative

    grounded = initial[1] == floor and initial[4] <= 0
    while True:
        if grounded:
            if initial[4] < 0:
                landings.append(start)
                impacts.append(initial.copy())
            initial[3:6] = 0.0
            initial[9:12] = 0.0
            if lift(start, initial) > 0:
                grounded = False
                takeoffs.append(start)

        phase_options = options.copy()
        if grounded and options.get("method") in ("RK23", "RK45", "DOP853"):
            # При выбеге ротора явный метод с большим шагом возбуждает
            # затухший электрический переходный процесс около нуля.
            phase_options["max_step"] = min(options.get("max_step", np.inf), 2 * p.La / p.Ra)
        part = solve_ivp(on_ground if grounded else rhs, (start, end), initial,
                         dense_output=True, events=[*events, lift if grounded else touch],
                         **phase_options)
        if part.t[-1] == start and parts:
            # Не передавать вырожденный интервал в кусочную интерполяцию.
            if not part.success:
                raise RuntimeError(f"Ошибка интегрирования при t = {start:g}: {part.message}")
            if part.t_events[-1].size:
                raise RuntimeError(f"Повторное событие контакта при t = {start:g}")
            parts[-1].status, parts[-1].message = part.status, part.message
            break
        parts.append(part)
        if not part.t_events[-1].size:
            break
        start = part.t[-1]
        initial = part.y[:, -1].copy()
        initial[1] = floor
        if grounded:
            takeoffs.append(start)
        grounded = not grounded
        options.pop("first_step", None)
        if start >= end:
            if grounded:
                landings.append(start)
                impacts.append(initial.copy())
                initial[3:6] = initial[9:12] = 0.0
            part.y[:, -1] = initial
            part.status, part.message = 0, "Достигнут конец интервала"
            break

    # В точке удара выдаём состояние после остановки, а скорость подхода
    # доступна отдельно в touchdown_states. Между фазами интерполяции нет.
    result = parts[-1]
    knots = [seg.t[0] for seg in parts] + [result.t[-1]]
    solution = OdeSolution(knots, [seg.sol for seg in parts], alt_segment=True)
    if t_eval is None:
        times = np.concatenate([seg.t[:-1] for seg in parts] + [result.t[-1:]])
    else:
        times = t_eval[t_eval < result.t[-1]]
        times = np.append(times, result.t[-1])
    states = solution(times)
    states[:, -1] = result.y[:, -1]
    result.t, result.y = times, states
    result.sol = solution if dense_output else None
    for key in ("nfev", "njev", "nlu"):
        result[key] = sum(seg[key] for seg in parts)
    for key in ("t_events", "y_events"):
        result[key] = [np.concatenate([seg[key][i] for seg in parts if seg[key][i].size])
                       if any(seg[key][i].size for seg in parts) else np.array([])
                       for i in range(len(events))] or None
    result.takeoff_times = np.asarray(takeoffs)
    result.touchdown_times = np.asarray(landings)
    result.touchdown_states = np.asarray(impacts).reshape(-1, 24)
    return result


def solve_flight(rhs, interval, state, p: Params, *, events=None, **options):
    """Добавить событие остановки, сохранив порядок пользовательских событий."""
    initial = validate_state(state, p)
    limits = p.limits

    def boundary(t, s, *args):
        # Небольшой допуск позволяет оставаться точно на границе, например
        # в равновесии при Y = 0, без ложного события в начальный момент.
        return min(_margins(s, limits).values()) + 1e-9

    boundary.terminal = True
    boundary.direction = -1
    if events is None:
        events = ()
    user_events = [events] if callable(events) else list(events)
    if limits is not None:
        user_events.append(boundary)
    if p.ground_y is None:
        result = solve_ivp(rhs, interval, initial, events=user_events or None, **options)
        result.takeoff_times = result.touchdown_times = np.array([])
        result.touchdown_states = np.empty((0, 24))
    else:
        result = _solve_contact(rhs, interval, initial, p, user_events, **options)
    result.limit_violation = None
    if limits is not None and result.t_events[-1].size:
        time = result.t_events[-1][0]
        final = result.y_events[-1][0]
        margins = _margins(final, limits)
        result.limit_violation = min(margins, key=margins.get)
        result.message = f"Достигнуто ограничение {result.limit_violation} при t = {time:.6g} с"
        # С t_eval решатель обычно возвращает только отсчёты до события.
        # Сохраняем и саму граничную точку, в том числе для QuadrotorModel.state.
        if result.t[-1] < time:
            result.t = np.append(result.t, time)
            result.y = np.column_stack((result.y, final))
    return result
