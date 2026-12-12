"""Deterministic tests for standalone elapsed-time accounting."""
from __future__ import absolute_import, division, print_function, unicode_literals

import unittest

from detectron.utils import timer


class TimerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, timer, '_clock', timer._clock)
        self.samples = iter([0., 2., 4., 7., 8., 7.])
        timer._clock = lambda: next(self.samples)
        self.watch = timer.Timer()

    def test_elapsed_values_and_average(self):
        self.watch.tic()
        self.assertEqual(self.watch.toc(), 2.)
        self.watch.tic()
        self.assertEqual(self.watch.toc(average=False), 3.)
        self.assertEqual(self.watch.calls, 2)
        self.assertEqual(self.watch.average_time, 2.5)
        self.assertEqual(self.watch.total_time, 5.)
        # A legacy wall clock can be adjusted backwards.
        self.watch.tic()
        self.assertEqual(self.watch.toc(average=False), 0.)

    def test_start_required_after_reset_or_finished_interval(self):
        with self.assertRaises(RuntimeError):
            self.watch.toc()
        self.watch.tic()
        self.watch.toc()
        with self.assertRaises(RuntimeError):
            self.watch.toc()
        self.assertEqual(self.watch.calls, 1)
        self.watch.tic()
        self.watch.reset()
        with self.assertRaises(RuntimeError):
            self.watch.toc()
        self.assertEqual(self.watch.total_time, 0.)
        self.assertEqual(self.watch.calls, 0)


if __name__ == '__main__':
    unittest.main()
