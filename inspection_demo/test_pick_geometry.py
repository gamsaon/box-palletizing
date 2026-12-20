"""Offline vertical pick geometry checks. No camera, ROS or motors."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import yaml

from hover_target import CATALOG, ZONES, Proposal
from g2_effort import GripStop
from pick_geometry import geometry


def example(code, height, *, zone=4, side=False, center=False):
    obs = dict(zone=zone, code=code, height_mm=height, posture='side' if side else 'upright')
    # The offset belongs to the hover waypoint and must not be applied twice.
    return Proposal(obs, np.array([-28., -420., 3.5 + height/2]),
                    np.array([-28., -412., 103.5 + height]), .63,
                    3.5 + height, np.empty((0, 3)), center, {})


class PickGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load(Path(__file__).with_name('field_setup.yaml').read_text())
        cls.cfg.update(pick_bottom_z_mm=235, station_input_xyz_mm=None)

    def test_catalogue(self):
        count = 0
        for code, dims in CATALOG.items():
            heights = [dims[-1]] if code[0] == 'C' else sorted(set(dims))
            for h in heights:
                side = h != dims[-1]
                count += 1
                for zone in ZONES:
                    with self.subTest(code=code, height=h, zone=zone):
                        p = example(code, h, side=side, zone=zone)
                        if code == 'H1' and side:
                            with self.assertRaisesRegex(ValueError, '4[.]5 mm'):
                                geometry(p, self.cfg)
                            continue
                        g = geometry(p, self.cfg)
                        inset = 15 if code.startswith('H') else 5
                        self.assertAlmostEqual(GripStop.fixed_stroke(g.width_mm, self.cfg, family=g.family) * 1000,
                                               g.width_mm - inset - 26.44)
                        name, sizes = g.collision()
                        if code[0] == 'C':
                            self.assertEqual(name, 'CYLINDER')
                            np.testing.assert_allclose(sizes, [h/1000, dims[0]/2000])
                        else:
                            self.assertEqual(name, 'BOX')
                            if code[0] == 'B':
                                edges = list(dims)
                                edges.remove(h)
                                expected = [*edges, h]
                            else:
                                expected = [2*dims[0]/np.sqrt(3), dims[int(side)], h]
                            np.testing.assert_allclose(np.array(sizes) * 1000, expected)
                        target = g.center_pose()
                        np.testing.assert_allclose(target[:3, 3]*1000, [-28., -412., 3.5 + h/2])
                        np.testing.assert_allclose(target[:3, 0], p.pose()[:3, 0])
                        lower = side and code in ('H2', 'H3')
                        self.assertEqual(g.side_hex, lower)
                        self.assertEqual(g.extra_depth_mm, 7. if lower else 0.)
                        if lower:
                            self.assertAlmostEqual(g.tcp_z_mm - g.floor_z_mm, 3.5 if h == 61 else 7.5)
                        else:
                            self.assertGreaterEqual(g.tcp_z_mm - g.floor_z_mm, 10.)
                        self.assertGreaterEqual(g.tcp_z_mm + 140.5 - 67.3, p.top_mm + 10.)
                        self.assertGreaterEqual(71 + 26.44 - g.width_mm, 8.)
        self.assertEqual(count, 26)

    def test_lying_hexagons_lower_only_tcp(self):
        for code, h, end in [('H2', 61, 3.5), ('H3', 69, 7.5)]:
            p = example(code, h, side=True)
            for bottom in (165., 235.):
                g = geometry(p, dict(self.cfg, pick_bottom_z_mm=bottom))
                self.assertAlmostEqual(g.center_z_mm - g.floor_z_mm, h/2)
                self.assertAlmostEqual(g.center_z_mm - (g.tcp_z_mm + 20.), 7.)
                for flip in (False, True):
                    hover = p.pose(flip)
                    for lift, origin in [(False, g.floor_z_mm), (True, bottom)]:
                        goal = hover.copy()
                        goal[2, 3] = (origin + end)/1000
                        np.testing.assert_allclose(g.goal(hover, lift=lift), goal)

    def test_lying_hexagons_recheck_tool_and_support(self):
        for code, h in [('H2', 61), ('H3', 69)]:
            p = example(code, h, side=True)
            with self.assertRaisesRegex(ValueError, '공급판'):
                geometry(p, dict(self.cfg, tip_contact_to_end_mm=20.1))
            with self.assertRaisesRegex(ValueError, '본체'):
                geometry(p, dict(self.cfg, tcp_z_mm=134.3))
            with self.assertRaisesRegex(ValueError, '팁 홈'):
                geometry(replace(p, pick_trim=(0, 0, -.1, 0)), self.cfg)

    def test_vertical_only(self):
        p = example('C3', 110, center=True)
        g = geometry(p, self.cfg)
        self.assertAlmostEqual(g.tcp_z_mm, 50.3)
        self.assertAlmostEqual(g.lift_z_mm, 281.8)
        for flip in (True, False):
            hover = p.pose(flip)
            for lift in (True, False):
                expected = p.pose(flip)
                expected[2, 3] = .2818 if lift else .0503
                np.testing.assert_allclose(g.goal(hover, lift=lift), expected)
            np.testing.assert_array_equal(hover, p.pose(flip))

    def test_invalid_contact(self):
        for p in (example('B4', 70, center=True), example('H2', 61, side=True, center=True),
                  example('C2', 63, side=True), example('B5', 40), example('B3', 72, zone=3)):
            with self.assertRaises(ValueError):
                geometry(p, self.cfg)
        top_mm = self.cfg['station_alignment_xyz_mm'][2]
        for change in (dict(pick_bottom_z_mm=None), dict(pick_bottom_z_mm=top_mm),
                       dict(station_input_xyz_mm=[0, 0, 250]), dict(jaw_zero_gap_mm=15),
                       dict(tcp_z_mm=85), dict(tip_above_support_mm=float('nan'))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                geometry(example('C4', 45), dict(self.cfg, **change))


if __name__ == '__main__':
    unittest.main()
