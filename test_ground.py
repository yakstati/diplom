"""Контакт с опорой в полной модели. Запуск: python -m unittest test_ground."""

import unittest

import numpy as np

from model import QuadrotorModel
from model.config import make_params
from model.dynamics import ground_reaction, vertical_thrust


class GroundTests(unittest.TestCase):
    def setUp(self):
        self.p = make_params()
        self.model = QuadrotorModel(self.p)

    def test_rest_and_partial_thrust(self):
        p = self.p
        self.assertAlmostEqual(float(ground_reaction(self.model.state, p)), p.m * p.g)
        result = self.model.simulate(0.5, [400] * 4)
        self.assertEqual(result.status, 0)
        self.assertEqual(result.takeoff_times.size, 0)
        np.testing.assert_array_equal(result.y[:12], 0)
        total = ground_reaction(result.y, p) + vertical_thrust(result.y, p)
        np.testing.assert_allclose(total, p.m * p.g)

    def test_free_fall_between_samples(self):
        # Эталонный случай без тяги. Время определяется корнем события,
        # несмотря на то что весь полёт проходит между отсчётами вывода.
        height = 0.1
        initial = self.model.state
        initial[1] = height
        result = self.model.simulate(1, np.zeros(4), initial_state=initial,
                                     dt=0.5, dense_output=True)
        time, = result.touchdown_times
        self.assertAlmostEqual(time, np.sqrt(2 * height / self.p.g))
        self.assertAlmostEqual(result.touchdown_states[0, 4], -self.p.g * time)
        self.assertAlmostEqual(result.sol(time)[4], 0.0)
        self.assertAlmostEqual(result.sol(time - 1e-6)[4], -self.p.g * (time - 1e-6))
        np.testing.assert_array_equal(self.model.state, 0)
        self.assertIsNone(result.limit_violation)

    def test_takeoff_twice_and_keep_user_events(self):
        def commands(t):
            return np.full(4, 620.0 if t < 0.42 or 1.5 <= t < 1.92 else 0.0)

        def marker(t, s):
            return t - 1.2

        result = self.model.simulate(3, commands, dt=None, max_step=0.02,
                                     events=marker, dense_output=True)
        self.assertEqual(result.status, 0)
        self.assertEqual(result.takeoff_times.size, 2)
        self.assertEqual(result.touchdown_times.size, 2)
        np.testing.assert_allclose(result.t_events[0], [1.2])
        self.assertTrue(np.all(np.diff(result.t) > 0))
        self.assertGreaterEqual(result.y[1].min(), 0)
        self.assertTrue(np.all(result.touchdown_states[:, 4] < 0))
        thrust = vertical_thrust(result.sol(result.takeoff_times), self.p)
        np.testing.assert_allclose(thrust, self.p.m * self.p.g)
        np.testing.assert_allclose(self.model.state, 0, atol=1e-7)

    def test_shutdown_explicit_solver(self):
        self.model.set_hover_state(y0=0.05)
        result = self.model.simulate(1.2, np.zeros(4), method="RK45")
        self.assertEqual(result.status, 0)
        self.assertEqual(result.touchdown_times.size, 1)
        np.testing.assert_allclose(self.model.state, 0, atol=1e-7)

    def test_raised_ground_without_limits(self):
        self.p.ground_y = 0.3
        self.p.limits = None
        model = QuadrotorModel(self.p)
        self.assertEqual(model.state[1], 0.3)
        with self.assertRaises(ValueError):
            model.set_state(np.zeros(24))
        result = model.simulate(0.2, np.zeros(4))
        np.testing.assert_allclose(result.y[1], 0.3)
