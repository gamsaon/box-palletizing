"""Camera-only grasp regression tests. No camera, robot, ROS or datasets written."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import grasp_preview as gp
import grasp_review as review
from supply_scene import catalogue


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = gp.PreviewFrame.load()

    def target(self, key, h, angle, side=False, z=2, frame=None):
        xy = gp.QUADS[gp.ZONES.index(z)].mean(0, keepdims=True)
        # The sheet centroid is a foot pixel. The 3-D centre projects onto
        # a different ray away from the principal point.
        center = gp.pose._xyz(xy, 0)[0] + gp.normal * (h/2)
        return gp.targets(frame or self.frame, key, 'side' if side else 'upright', h, center, angle)

    def test_catalogue(self):
        cases = list(catalogue())
        self.assertEqual(len(cases), 26)
        for key, stance, dims in cases:
            side = stance != 'upright'
            lying_hex = side and key.startswith('hex')
            span = 2*dims[0]/np.sqrt(3) if key.startswith('hex') else dims[0]
            h = dims[0] if lying_hex else dims[-1]
            for z in gp.ZONES:
                for yaw in (0, 29, 44.9, 90, 151, 179.9, 281):
                    with self.subTest(key=key, stance=stance, z=z, yaw=yaw):
                        r = self.target(key, h, yaw, side, z)
                        self.assertAlmostEqual(r['span_mm'], span)
                        self.assertTrue(0 <= r['closing_deg'] < 180)
                        review.invariants(dict(r, status='candidate', **gp.FLAGS), self.frame)
                        np.testing.assert_allclose(r['floor_mm'], self.frame.sheet_center(z), atol=1e-8)
                        self.assertLessEqual(r['groove_section_mm'], r['span_mm'])
                        if lying_hex and key in ('hex', 'hex3'):
                            self.assertEqual(r['extra_depth_mm'], 7.)
                            self.assertAlmostEqual(r['groove_height_mm'], h/2 - 7.)
                            self.assertAlmostEqual(r['tip_height_mm'], 3.5 if key == 'hex' else 7.5)
                        else:
                            self.assertEqual(r.get('extra_depth_mm', 0.), 0.)
                            self.assertGreaterEqual(r['groove_height_mm'], h/2)
                        if not key.startswith('cyl'):
                            angles = [yaw]
                            if not side and key.startswith('hex'):
                                angles = [yaw+x for x in (0, 60, 120)]
                            elif not side and dims[0] == dims[1]:
                                angles.append(yaw+90)
                            a = self.frame.rotation.T @ r['closing_axis_base']
                            self.assertAlmostEqual(max(abs(a @ gp.basis(d)[0]) for d in angles), 1.)
                        else:
                            self.assertIsNone(r['shape_mat_deg'])

    def test_lying_hexagon_outer_span(self):
        r = self.target('hex1', 51, 0, True)
        self.assertAlmostEqual(r['span_mm'], 58.88972745734)
        self.assertLess(r['groove_section_mm'], r['span_mm'])
        self.assertAlmostEqual(r['ridge_height_mm'], 25.5)
        self.assertAlmostEqual(r['groove_above_ridge_mm'], 4.5)
        self.assertEqual(r['tip_height_mm'], self.frame.floor_clearance)
        self.assertAlmostEqual(self.target('hex1', 70, 0)['span_mm'], r['span_mm'])

    def test_hex_grip_hits_mesh_edges(self):
        from supply_scene import _solid
        # Each point must lie on a longitudinal edge of the independent
        # rendered solid. A face-normal grip would fail this test.
        for key, width in [('hex1', 58.88972746), ('hex', 70.43673284), ('hex3', 79.67433715)]:
            for posture in ('upright', '_side'):
                mesh = _solid(key, posture)[0]
                h = round(np.ptp(mesh[:, 2]))
                for yaw in (0., 29.99, 30., 30.01, 59., 61., 118., 185., 360.):
                    with self.subTest(key=key, posture=posture, yaw=yaw):
                        r = self.target(key, h, yaw, side=posture == '_side')
                        self.assertEqual(r['grasp_feature'], 'opposite_ridges')
                        self.assertAlmostEqual(r['span_mm'], width)
                        self.assertEqual(r['across_flats_mm'], gp.size[key][0])
                        world = np.array(r['ridge_lines_base_mm'])
                        camera = (world-self.frame.translation) @ self.frame.rotation
                        local = (world-r['floor_mm']) @ self.frame.rotation @ np.stack((*gp.basis(yaw), gp.normal)).T
                        for line in local:
                            for vertex in line:
                                self.assertLess(np.linalg.norm(mesh-vertex, axis=1).min(), 1e-7)
                        expected_axis = 2 if posture == 'upright' else 1
                        np.testing.assert_allclose(np.abs(np.diff(local, axis=1)[:, 0]),
                            np.tile(np.eye(3)[expected_axis]*gp.size[key][1], (2, 1)), atol=1e-7)
                        np.testing.assert_allclose(gp.pixels(camera), r['ridge_lines_px'])
                        if posture == 'upright':
                            self.assertEqual(r['groove_above_ridge_mm'], 0.)
                            self.assertAlmostEqual(r['ridge_height_mm'], r['groove_height_mm'])
                        else:
                            self.assertAlmostEqual(r['ridge_height_mm'], h/2)
                            self.assertAlmostEqual(r['groove_above_ridge_mm'], 4.5 if key == 'hex1' else -7.)

    def test_ridges_follow_both_v_grooves_in_tip_cad(self):
        # Binary STL in mm. Derive the four principal faces of the working
        # band from triangle geometry, independent of the parcel generator.
        mesh = np.fromfile(gp.FIELD / 'g2_pick_tip.stl', offset=84,
                           dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('tag', '<u2')])
        tri = mesh['v'].astype(float)
        band = tri.mean(axis=1)[:, 2] > 25.
        faces = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        # The mounted tip has X towards the parcel, Z along the fingers.
        for across, side in [(1, False), (2, True)]:
            flanks = []
            for sign in [-1, 1]:
                mask = band & (faces[:, 0] > 0) & (sign*faces[:, across] > abs(faces[:, 3-across]))
                ns = faces[mask]
                largest = ns[np.linalg.norm(ns, axis=1).argmax()]
                flanks.append(largest / np.linalg.norm(largest))
            self.assertAlmostEqual(180 - np.degrees(np.arccos(flanks[0] @ flanks[1])), 120., places=4)
            groove = np.cross(*flanks)
            groove /= np.linalg.norm(groove)
            for key in ('hex1', 'hex', 'hex3'):
                r = self.target(key, gp.size[key][0 if side else 1], 72., side)
                tool = Rotation.from_quat(r['orientation_xyzw']).as_matrix()
                for a, b in np.asarray(r['ridge_lines_base_mm']):
                    ridge = (b - a) / np.linalg.norm(b - a)
                    self.assertAlmostEqual(abs(ridge @ tool @ groove), 1.)

    def test_do_not_apply_translation_to_normals(self):
        t = self.frame
        delta = [100, -30, 33]
        original = self.target('cyl2', 60, None)
        shifted = self.target('cyl2', 60, None, frame=replace(t, translation=t.translation+delta))
        for k in ('closing_axis_base', 'up_base', 'orientation_xyzw'):
            np.testing.assert_allclose(original[k], shifted[k])
        for k in ('base_center_mm', 'tcp_mm', 'hover_mm'):
            np.testing.assert_allclose(np.subtract(shifted[k], original[k]), delta)

    def test_rolled_frame(self):
        other = replace(self.frame, rotation=Rotation.from_euler('xy', [21, 13], degrees=True).as_matrix())
        r = self.target('box6', 110, 21, frame=other)
        review.invariants(dict(r, status='candidate', **gp.FLAGS), other)
        self.assertFalse(np.allclose(r['tcp_mm'][:2], r['base_center_mm'][:2]))

    def test_wrapped_angle(self):
        for period in (60, 90, 180):
            self.assertAlmostEqual(gp.circular_median([period-1, 1, 0], period) % period, 0.)
            self.assertAlmostEqual(gp.circular_median([period+5, 5, 4], period), 5.)

    def test_invalid_geometry(self):
        for args in [('cyl1', 50, None, True), ('box2', 80, None, False),
                     ('hex', 77, 0., False), ('box4', 70, float('nan'), False)]:
            with self.assertRaises(ValueError):
                self.target(*args)
        with self.assertRaises(ValueError):
            self.target('box1', 70, 35, frame=replace(self.frame, tcp=68.))
        for key, h in [('hex', 61), ('hex3', 69)]:
            with self.assertRaisesRegex(ValueError, '공급판'):
                self.target(key, h, 35, True, frame=replace(self.frame, groove=20.1))
            with self.assertRaisesRegex(ValueError, '본체'):
                self.target(key, h, 35, True, frame=replace(self.frame, tcp=134.3))

    def test_bad_time(self):
        for times in ([1]*15, list(range(20, 5, -1)), list(range(1, 15)) + [10**9], [3, 4]):
            with self.assertRaises(ValueError):
                gp.check_time(times)
