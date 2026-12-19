"""Проверки ограничений. Запуск: python -m unittest test_limits."""

import unittest
from dataclasses import replace

import numpy as np

from model import ControlSchedule, QuadrotorModel, hover_equilibrium
from model.config import make_params
from model.control import autopilot
from model.quadrotor import simulate


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.p = make_params()
        self.limits = self.p.limits
        self.s, self.u = hover_equilibrium(self.p, y0=5.0)
        self.model = QuadrotorModel(self.p, self.s)

    def test_invalid_limits_and_hover(self):
        for values in (dict(current_max=-1), dict(tilt_max=np.pi / 2),
                       dict(altitude_max=0), dict(command_max=np.nan)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(self.limits, **values)
        for name in ("command_max", "rotor_speed_max", "voltage_max", "current_max"):
            self.p.limits = replace(self.limits, **{name: 1.0})
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                hover_equilibrium(self.p)

    def test_invalid_initial_state(self):
        for index, value in [(1, -1), (1, 101), (3, 11), (4, -5), (7, 0.7),
                             (8, -0.7), (9, 4), (13, -2), (14, 901), (16, -0.3),
                             (21, -1), (23, 13)]:
            bad = self.s.copy()
            bad[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                self.model.set_state(bad)
        np.testing.assert_array_equal(self.model.state, self.s)

    def test_command_saturation(self):
        # Обе цели выше земли. Задание высоты площадки включает режим посадки.
        q = self.s[:12].copy()
        q[1] = 10
        for height, expected in [(100, self.limits.command_max), (1, 0)]:
            u = autopilot(q, [0, height, 0, 0], self.p)
            np.testing.assert_array_equal(u, np.full(4, expected))
        # Уменьшаем верхний предел так, чтобы насыщение напряжения
        # не скрывало пропущенное ограничение входной команды.
        self.p.limits = replace(self.limits, command_max=600)
        direct = self.model.rhs(0, self.s, [-10, 590, 610, 700])
        bounded = self.model.rhs(0, self.s, [0, 590, 600, 600])
        np.testing.assert_array_equal(direct, bounded)

    def test_drive_limits_and_stop_between_samples(self):
        for sign in (-1, 1):
            u = np.full(4, sign * 1e5)
            schedule = ControlSchedule([0, 1], [u, u])
            result = self.model.simulate(1, schedule, initial_state=self.s, dt=0.01)
            self.assertEqual(result.status, 1)
            self.assertEqual(result.limit_violation, "vertical_speed_max")
            self.assertAlmostEqual(result.y[4, -1], sign * self.limits.vertical_speed_max)
            self.assertEqual(result.t[-1], result.t_events[-1][0])
            np.testing.assert_array_equal(result.y[:, -1], self.model.state)
            current = np.abs(result.y[16:20]) / self.p.cm
            self.assertAlmostEqual(current.max(), self.limits.current_max, places=5)
            self.assertGreaterEqual(result.y[20:24].min(), -1e-8)
            self.assertLessEqual(result.y[20:24].max(), self.limits.voltage_max + 1e-8)

    def test_autopilot_ceiling_and_user_event(self):
        self.p.limits = replace(self.limits, altitude_max=5.1)

        def marker(t, s, *args):
            return t - 0.01

        result = simulate(self.p, lambda t: [0, 6, 0, 0], self.s, 2,
                          method="Radau", dt=0.5, events=marker)
        self.assertAlmostEqual(result.t_events[0][0], 0.01)
        self.assertEqual(result.limit_violation, "altitude_max")
        self.assertAlmostEqual(result.y[1, -1], 5.1)

    def test_hover_at_lower_boundary(self):
        command = self.model.set_hover_state(y0=self.limits.altitude_min)
        result = self.model.simulate(0.5, lambda t: command, dt=None)
        self.assertEqual(result.status, 0)
        self.assertIsNone(result.limit_violation)

    def test_overspeed_and_disabled_limits(self):
        self.p.limits = replace(self.limits, rotor_speed_max=510)
        result = self.model.simulate(0.05, [800] * 4)
        self.assertEqual(result.limit_violation, "rotor_speed_max")
        self.assertAlmostEqual(result.y[12, -1], 510)
        self.p.limits = None
        result = self.model.simulate(0.05, [800] * 4, initial_state=self.s)
        self.assertIsNone(result.limit_violation)
        self.assertGreater(result.y[12, -1], 510)
