"""Тестовый полёт полной модели. Запуск из корня проекта: python test_model.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from scipy.interpolate import CubicHermiteSpline

from model.config import make_params
from model.dynamics import body_rhs, rotor_forces
from model.quadrotor import closed_loop_rhs, hover_state, simulate


PLOT_DIR = Path(__file__).resolve().parent / "model" / "test_plots"
# Начало и конец удержания точки [с], X, высота Y, Z [м], курс [°].
WAYPOINTS = np.array([
    [0,  1, 0, 1, 0,   0],
    [3,  7, 0, 3, 0,   0],
    [10, 15, 4, 3, 2,  30],
    [18, 23, 1, 3, 4, -15],
    [26, 32, 0, 1, 0,   0],
], dtype=float)


def run_flight(p, dt=0.01, rtol=1e-7):
    """Между точками задание плавно меняется, в самих точках скорость задания нулевая."""
    times = WAYPOINTS[:, :2].ravel()
    targets = np.repeat(WAYPOINTS[:, 2:], 2, axis=0)
    targets[:, 3] = np.deg2rad(targets[:, 3])
    reference = CubicHermiteSpline(times, targets, np.zeros_like(targets))
    x, y, z, psi = targets[0]
    initial = hover_state(p, x0=x, y0=y, z0=z, psi0=psi)
    result = simulate(
        p, reference, initial, times[-1], dt=dt, heading_compensation=True,
        method="Radau", max_step=0.05, rtol=rtol, atol=rtol * 0.01,
    )
    if not result.success or not np.isfinite(result.y).all():
        raise RuntimeError(f"Ошибка интегрирования: {result.message}")
    return result.t, result.y, reference(result.t).T


def test_hover():
    """При нулевой ошибке задания равновесие сохраняется и с автопилотом."""
    p = make_params()
    initial = hover_state(p, y0=1.0)
    derivative = closed_loop_rhs(0, initial, lambda t: [0, 1, 0, 0], p, True)
    np.testing.assert_allclose(derivative, 0.0, atol=1e-9)


def test_flight():
    """Проверить достижение точек к концу каждой остановки."""
    t, s, ref = run_flight(make_params())
    ends = np.searchsorted(t, WAYPOINTS[:, 1])
    assert np.all(np.linalg.norm(s[:3, ends] - ref[:3, ends], axis=0) < 0.05)
    assert np.all(np.abs(s[6, ends] - ref[3, ends]) < np.deg2rad(1))


BLUE, ORANGE, GREEN, PURPLE = "#1764A0", "#CD5226", "#008477", "#8554A3"
INK = "#192F46"
REFERENCE = dict(color=INK, ls=(0, (5, 3)), lw=1.45, label="Задание")


def time_panels(t, title, labels):
    """Заливка отмечает интервалы, когда меняется заданная точка."""
    fig = Figure(figsize=(12, 2.45 * len(labels) + 1), layout="constrained")
    axes = fig.subplots(len(labels), sharex=True)
    fig.suptitle(title, color=INK, fontsize=16, weight="bold")
    for ax, label in zip(axes, labels):
        ax.set_ylabel(label, color=INK, fontsize=11)
        ax.set_xlim(t[0], t[-1])
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.margins(y=0.16)
        ax.grid(color="#D7E0E7", lw=0.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0, pad=6)
        for start, end in zip(WAYPOINTS[:-1, 1], WAYPOINTS[1:, 0]):
            ax.axvspan(start, end, color="#EEF4FA", zorder=-1)
    axes[-1].set_xlabel("Время, с     ·     Голубой фон — изменение задания", labelpad=10)
    return fig, axes


def save(fig, filename):
    for ax in fig.axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right", ncol=len(handles), fontsize=9,
                      framealpha=0.93, edgecolor="none")
    fig.savefig(PLOT_DIR / filename, dpi=160)


def plot_flight(t, s, ref, p):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = time_panels(t, "Координаты центра масс", ["X, м", "Y · высота, м", "Z, м"])
    for i, ax in enumerate(axes):
        ax.plot(t, s[i], color=BLUE, lw=2.3, label="Модель")
        ax.plot(t, ref[i], **REFERENCE)
    save(fig, "01_coordinates.png")

    # Ускорение из уравнений движения, без численного дифференцирования.
    acceleration = np.array([
        body_rhs(q[:12], *rotor_forces(q[12:16], q[16:20], p), p)[3:6]
        for q in s.T
    ]).T
    fig, axes = time_panels(t, "Линейное движение", ["Скорость, м/с", "Ускорение, м/с²"])
    for ax, values in zip(axes, (s[3:6], acceleration)):
        for component, name, color in zip(values, "XYZ", (BLUE, ORANGE, GREEN)):
            ax.plot(t, component, color=color, lw=1.9, label=name)
    axes[0].plot(t, np.linalg.norm(s[3:6], axis=0), "--", color=INK, lw=1.5, label="Модуль")
    save(fig, "02_velocity_acceleration.png")

    fig, axes = time_panels(t, "Ориентация и вращение корпуса",
                            ["Курс, °", "Наклон, °", "Угловая скорость, °/с"])
    axes[0].plot(t, np.rad2deg(s[6]), color=BLUE, lw=2.3, label="Рыскание ψ")
    axes[0].plot(t, np.rad2deg(ref[3]), **REFERENCE)
    axes[1].plot(t, np.rad2deg(s[7]), color=ORANGE, lw=1.9, label="Тангаж θ")
    axes[1].plot(t, np.rad2deg(s[8]), color=GREEN, lw=1.9, label="Крен γ")
    for row, name, color in zip(s[9:12], ("ωx", "ωy", "ωz"), (BLUE, ORANGE, GREEN)):
        axes[2].plot(t, np.rad2deg(row), color=color, lw=1.9, label=name)
    save(fig, "03_attitude.png")

    fig, axes = time_panels(t, "Роторы и суммарная тяга",
                            ["Скорость, рад/с", "Напряжение, В", "Тяга, Н"])
    for ax, values in zip(axes, (s[12:16], s[20:24])):
        for i, color in enumerate((BLUE, ORANGE, GREEN, PURPLE)):
            ax.plot(t, values[i], color=color, lw=1.7, label=f"№ {i + 1}")
    thrust = np.sum(np.asarray(p.KF).reshape(-1, 1) * s[12:16]**2, axis=0)
    axes[2].plot(t, thrust, color=BLUE, lw=2, label="Тяга")
    axes[2].axhline(p.m * p.g, color=INK, ls="--", lw=1.4, label="Вес mg")
    save(fig, "04_rotors.png")

    error = np.linalg.norm(s[:3] - ref[:3], axis=0)
    peak = error.argmax()
    fig = Figure(figsize=(12, 5.3), layout="constrained")
    plan, tracking = fig.subplots(1, 2, width_ratios=(1, 1.65))
    fig.suptitle("Траектория и точность слежения", color=INK, fontsize=16, weight="bold")
    plan.set(aspect="equal", xlabel="X, м", ylabel="Z, м", title="Вид сверху")
    plan.plot(s[0], s[2], color=BLUE, lw=3, label="Модель")
    plan.plot(ref[0], ref[2], **REFERENCE)
    plan.scatter(WAYPOINTS[:, 2], WAYPOINTS[:, 4], color=INK, zorder=4)
    plan.plot([s[0, peak], ref[0, peak]], [s[2, peak], ref[2, peak]], "o-",
              color=ORANGE, lw=2.5, zorder=5)
    plan.text(0.98, 0.06, f"Разрыв при t = {t[peak]:.2f} с", transform=plan.transAxes,
              ha="right", color=ORANGE, weight="bold")
    plan.margins(x=0.09, y=0.18)
    tracking.set(xlabel="Время, с", ylabel="Ошибка, м", xlim=(t[0], t[-1]),
                 title="Расстояние до задания в тот же момент времени")
    tracking.plot(t, error, color=BLUE, lw=2.2)
    tracking.fill_between(t, error, color=BLUE, alpha=0.09)
    tracking.scatter(t[peak], error[peak], color=ORANGE, zorder=4)
    tracking.annotate(f"{error[peak]:.2f} м при t = {t[peak]:.2f} с",
                      (t[peak], error[peak]), xytext=(10, 5), textcoords="offset points",
                      color=ORANGE, weight="bold")
    tracking.set_ylim(0, 1.15 * error[peak])
    for ax in (plan, tracking):
        ax.grid(color="#D7E0E7", lw=0.7)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    save(fig, "05_tracking.png")


def main():
    p = make_params()
    t, s, ref = run_flight(p)
    plot_flight(t, s, ref, p)
    error = np.linalg.norm(s[:3] - ref[:3], axis=0)
    print(f"Максимальная скорость: {np.linalg.norm(s[3:6], axis=0).max():.3f} м/с")
    print(f"Максимальная ошибка положения: {error.max():.3f} м на {t[error.argmax()]:.2f} с")
    for start, end in WAYPOINTS[1:, :2]:
        i = np.searchsorted(t, end)
        outside = np.flatnonzero((t >= start) & (t <= end) & (error > 0.05))
        if error[i] > 0.05:
            delay = "вне радиуса 5 см"
        else:
            settled = t[outside[-1] + 1] if outside.size else start
            delay = f"вход в радиус 5 см за {settled - start:.2f} с"
        print(f"Удержание {start:g}–{end:g} с: {delay}, "
              f"конечная ошибка {1000 * error[i]:.2f} мм")
    print(f"Графики сохранены в {PLOT_DIR}")


if __name__ == "__main__":
    main()
