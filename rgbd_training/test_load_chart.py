"""Offscreen, synthetic feedback only."""
import os
import threading
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtWidgets as W
from load_chart import LoadChart, RED, STATUS, _Reports
sys.path.append(str(Path(__file__).resolve().parents[1]/'inspection_demo'))
from g2_effort import GripStop


class ChartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication(['chart_test'])

    def setUp(self):
        self.chart = LoadChart(zero_gap_mm=20.0)
        self.addCleanup(self.chart.close)

    def test_missing_age(self):
        self.assertIsNone(self.chart.readout(1.)[2])
        self.chart.sample(42.3, 17.2, '', True, 1.)
        self.assertEqual(self.chart.readout(1.05)[2], (17.2, 42.3, 62.3))
        self.assertIsNone(self.chart.readout(1.5)[2])
        self.assertIsNone(self.chart.readout(.99)[2])

    def test_threshold_alone_is_not_a_hold(self):
        for i, state in enumerate(('', 'closing', 'adjusting', 'grip', 'miss', 'hold_fault', 'holding')):
            self.chart.sample(40, GripStop.HOLD_TARGET, state, True, i)
            self.assertEqual(self.chart.readout(i)[:2], STATUS[state])
        self.chart.sample(40, GripStop.HOLD_TARGET, 'holding', False, 100.)
        self.assertEqual(self.chart.readout(100.)[0], 'G2 OFF')
        self.chart.sample(40, GripStop.HOLD_TARGET, 'holding', None, 101.)
        self.assertEqual(self.chart.readout(101.)[0], '제어 상태 미확인')

    def test_invalid(self):
        self.chart.sample(42, 17., 'holding', True, 1)
        for stroke, effort in [(None, 0), (True, 6), (-.01, 0), (72.1, 0), (float('nan'), 0),
                               (37, float('inf')), (45, 10**1000), (50, None), (41, '45')]:
            self.chart.sample(stroke, effort, 'holding', True, 1.1)
            self.assertEqual(self.chart.readout(1.1)[1:], (RED, None))
        self.chart.sample(41, -3.1, '', True, 1.2)
        self.assertEqual(len(self.chart.rows), 2)
        self.assertTrue(self.chart.rows[-1][-1])
        self.assertEqual(self.chart.readout(1.2)[2][0], -3.1)
        with self.assertRaises(ValueError):
            LoadChart(zero_gap_mm=float('inf'))

    def test_duplicate_and_past(self):
        self.chart.sample(43, 17, 'miss', True, 2)
        for stamp in [1., 2.]:
            self.chart.sample(55, GripStop.HOLD_TARGET, 'holding', True, stamp)
        self.assertEqual(len(self.chart.rows), 1)
        self.assertEqual(self.chart.readout(2)[0], '파지 미확인')

    def test_thread(self):
        worker = threading.Thread(target=self.chart.sample, args=(43, 15.2, 'closing', True, 0.))
        worker.start()
        worker.join()
        self.app.processEvents()
        self.assertEqual(self.chart.readout(.02)[2][0], 15.2)

    @staticmethod
    def msg(stamp, name='g2_joint', load=None):
        if load is None:
            load = GripStop.THRESHOLD + .2 if name == 'grip' else GripStop.HOLD_TARGET
        return NS(name=[name], position=[.034], effort=[load],
                  header=NS(stamp=NS(sec=stamp//10**9, nanosec=stamp%10**9)))

    def test_joint_age_and_missing(self):
        feed = _Reports(self.chart, GripStop)
        with patch('load_chart.time.time_ns', return_value=2_000_000_000):
            for ns in (0, -1, 2_000_000_001, 1_899_999_999):
                feed.joints(self.msg(ns))
            self.assertFalse(self.chart.rows)
            feed.joints(self.msg(1_999_999_999))
            feed.joints(self.msg(1_999_999_999))
            self.assertEqual(len(self.chart.rows), 1)
            feed.joints(self.msg(2_000_000_000, name='wrong'))
            self.assertTrue(self.chart.invalid)

    def test_feedback_lifetime(self):
        feed = _Reports(self.chart, GripStop)
        ns = 2_000_000_000
        with patch('load_chart.time.time_ns', return_value=ns+10), patch('load_chart.time.monotonic') as clock:
            clock.return_value = 2.
            feed.enabled(NS(data=True))
            feed.grip(self.msg(ns-600_000_000, 'closing'))
            feed.grip(self.msg(ns, 'holding'))
            self.assertIsNone(feed.trial)
            for name in ('closing', 'grip', 'holding'):
                feed.grip(self.msg(ns, name))
            feed.joints(self.msg(ns+1))
            self.assertEqual(self.chart.readout(2.)[0], STATUS['holding'][0])
            clock.return_value = 2.15
            feed.joints(self.msg(ns+2))
            self.assertEqual(self.chart.readout(2.15)[0], STATUS[''][0])
            clock.return_value = 3.1
            feed.joints(self.msg(ns+3))
            self.assertEqual(self.chart.readout(3.1)[0], '제어 상태 미확인')

    def test_fixed_position_reports_are_telemetry_not_load_regulation(self):
        feed = _Reports(self.chart, GripStop)
        ns = 2_000_000_000
        with patch('load_chart.time.time_ns', return_value=ns+10):
            feed.grip(self.msg(ns, 'closing'))
            for load in (17.76, 0., 25.):
                feed.grip(self.msg(ns, 'fixed', load))
                self.assertEqual(feed.trial[1], 'fixed')
            feed.grip(self.msg(ns, 'cancelled'))
            feed.grip(self.msg(ns, 'fixed'))
            self.assertEqual(feed.trial[1], 'cancelled')

    def test_miss_sticky_and_invalid_state(self):
        feed = _Reports(self.chart, GripStop)
        ns = 2_000_000_000
        with patch('load_chart.time.time_ns', return_value=ns+10):
            for name in ('closing', 'miss', 'grip', 'holding'):
                feed.grip(self.msg(ns, name))
            self.assertEqual(feed.trial[1], 'miss')
            for name in ('closing', 'holding'):
                feed.grip(self.msg(ns+1, name))
            self.assertEqual(feed.trial[1], 'fault')
            for offset, load in enumerate((17.99, 18.), 2):
                feed.grip(self.msg(ns+offset, 'closing'))
                feed.grip(self.msg(ns+offset, 'grip', load=load))
                self.assertEqual(feed.trial[1], 'fault')

    def test_contact_is_separate_from_hold(self):
        feed = _Reports(self.chart, GripStop)
        ns = 2_000_000_000
        with patch('load_chart.time.time_ns', return_value=ns+10):
            for offset, load in enumerate((17., 17.7, 18.)):
                stamp = ns+offset
                feed.grip(self.msg(stamp, 'closing'))
                feed.grip(self.msg(stamp, 'grip', load=18.01))
                self.assertEqual(feed.trial[1], 'grip')
                feed.grip(self.msg(stamp, 'holding', load=load))
                self.assertEqual(feed.trial[1], 'holding')
                feed.grip(self.msg(stamp, 'adjusting', load=load))
                self.assertEqual(feed.trial[1], 'fault')

    def test_hold_band_and_retained_load(self):
        feed = _Reports(self.chart, GripStop)
        ns = 2_000_000_000
        with patch('load_chart.time.time_ns', return_value=ns+10):
            for offset, load in enumerate((15., 16.99)):
                stamp = ns+offset
                feed.grip(self.msg(stamp, 'closing'))
                feed.grip(self.msg(stamp, 'grip', 18.2))
                for state in ('adjusting', 'holding'):
                    feed.grip(self.msg(stamp, state, load))
                    self.assertEqual(feed.trial[1], state)
                feed.grip(self.msg(stamp, 'holding', 19.))
                self.assertEqual(feed.trial[1], 'holding')
                feed.grip(self.msg(stamp, 'adjusting', 19.1))
                self.assertEqual(feed.trial[1], 'adjusting')
                feed.grip(self.msg(stamp, 'holding', 19.1))
                self.assertEqual(feed.trial[1], 'fault')
            for offset, state in enumerate(('holding', 'adjusting'), 2):
                stamp = ns+offset
                feed.grip(self.msg(stamp, 'closing'))
                feed.grip(self.msg(stamp, 'grip', 18.2))
                feed.grip(self.msg(stamp, state, 14.99))
                self.assertEqual(feed.trial[1], 'fault')

    def test_window_and_reference_colors(self):
        for i in range(501):
            self.chart.sample(42, 17., 'miss', True, i*.05)
        self.assertEqual(len(self.chart.rows), 401)
        for size in ((500,160), (700,200), (800,220)):
            self.chart.resize(*size)
            with patch('load_chart.time.monotonic', return_value=25.):
                frame = self.chart.grab().toImage()
            self.assertEqual((frame.width(), frame.height()), size)
            colors = [frame.pixelColor(100, y) for y in range(47, size[1]-26)]
            self.assertTrue(any(c.green() > 180 and c.blue() > 140 for c in colors))
            self.assertTrue(any(c.red() > 40 and c.red() > c.blue() for c in colors))

    def test_negative_and_high_load(self):
        self.chart.resize(500,160)
        for i, value in enumerate((-50.5, -5., .1, 33.5, 339.)):
            self.chart.sample(45, value, 'closing', True, i)
            with patch('load_chart.time.monotonic', return_value=i+.01):
                self.assertFalse(self.chart.grab().isNull())


if __name__ == '__main__':
    unittest.main()
