"""Offline tests for the bottom-label stop. No camera, ROS or motors."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from transfer_preview import (CATALOG, TransferPreview, grasp, postures, remaining_seconds,
                              settings, tall_objects)


class TransferTests(unittest.TestCase):
    def test_tall_sides(self):
        cfg, _, _ = settings(235)
        self.assertEqual(len(CATALOG), 13)
        self.assertEqual(len(set(postures())), 26)
        rows = list(tall_objects(cfg))
        self.assertEqual([k for k, *_ in rows], ['B6', 'C3', 'H3'])
        expected = [[60, 66.8, 20.56], [72, 66.8, 20.56], [138/np.sqrt(3), 46.8, .56]]
        np.testing.assert_allclose([row[1:] for row in rows], expected)
        self.assertEqual(grasp(cfg, 'B6', 60).width_mm, 60)
        with self.assertRaisesRegex(ValueError, '4.5 mm'):
            grasp(cfg, 'H1', 51)

    def test_label_then_station(self):
        for model, tip in [('B6', 46.8), ('C3', 46.8), ('H3', 26.8)]:
            for bottom in (235, 165):
                p = TransferPreview(model, bottom).points
                np.testing.assert_allclose(p.label_tcp_mm, [237.907592, -162.350954, bottom + tip])
                np.testing.assert_allclose(p.station_high_tcp_mm, [298.105808, -82.5, bottom + tip])
                np.testing.assert_allclose(p.release_tcp_mm, [298.105808, -82.5, 135 + 3 + tip])
        with self.assertRaises(ValueError):
            TransferPreview(bottom_z=135)

    def test_mock_settings(self):
        data = yaml.safe_load(Path(__file__).with_name('transfer_preview.yaml').read_text())
        self.assertTrue(data['preview_only'])
        self.assertEqual(data['frame'], 'base_link')
        cfg, xy, _ = settings(235)
        data['measured']['label_tcp_xyz_mm'] = [50, 50, 50]
        data['measured']['station_input_xyz_mm'] = [9, 9, 9]
        data['label_wait_seconds'] = 4.5
        with patch('transfer_preview.yaml.safe_load', side_effect=[data, cfg.copy()]):
            sim = TransferPreview()
        self.assertEqual(sim.wait_seconds, 4.5)
        np.testing.assert_allclose(sim.points.label_tcp_mm[:2], xy)
        np.testing.assert_allclose(sim.points.station_high_tcp_mm[:2], cfg['station_alignment_xyz_mm'][:2])
        tray = np.array(cfg['station_alignment_xyz_mm'][:2])
        direction = np.array(cfg['supply_xyz_mm'][:2]) - tray
        np.testing.assert_allclose(xy, tray + 100*direction/np.linalg.norm(direction), atol=1e-6, rtol=0)

    def test_only_one_pause_from_confirmed_stop(self):
        sim = TransferPreview()
        with self.assertRaises(RuntimeError):
            sim.advance(99)
        sim.wait_seconds = 3.0
        sim.confirm_stop(100)
        with self.assertRaises(RuntimeError):
            sim.confirm_stop(101)
        self.assertAlmostEqual(sim.advance(102.999), .001)
        self.assertEqual(sim.state, 'waiting')
        with self.assertRaises(RuntimeError):
            sim.confirm_placed()
        self.assertEqual(sim.advance(103), 0)
        self.assertEqual(sim.state, 'ready_to_place')
        sim.confirm_placed()
        self.assertEqual(sim.state, 'placed')
        with self.assertRaises(RuntimeError):
            sim.advance(110)

    def test_cancel_or_lost_grip_wins_over_timer(self):
        for now in (101, 103, 105):
            for error, state in [(dict(cancelled=True), 'stopped'), (dict(holding=False), 'grip_lost')]:
                sim = TransferPreview()
                sim.confirm_stop(100)
                self.assertIsNone(sim.advance(now, **error))
                self.assertEqual(sim.state, state)
                with self.assertRaises(RuntimeError):
                    sim.confirm_stop(106)
                with self.assertRaises(RuntimeError):
                    sim.advance(107)

    def test_stop_after_timer_before_release(self):
        sim = TransferPreview()
        sim.confirm_stop(100)
        sim.advance(100 + sim.wait_seconds)
        sim.stop()
        with self.assertRaises(RuntimeError):
            sim.confirm_placed()

    def test_invalid_clock_or_duration(self):
        for value in (0, -1, True, None, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                remaining_seconds(1, value, 3)
        self.assertEqual(remaining_seconds(1, 4.5, 3), 2.5)
        sim = TransferPreview()
        sim.confirm_stop(100)
        with self.assertRaises(ValueError):
            sim.advance(99)
        self.assertEqual(sim.state, 'stopped')


if __name__ == '__main__':
    unittest.main()
