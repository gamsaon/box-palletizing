"""Offline checks for field-only NERO settings. All positive cases use synthetic data."""
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
from io import StringIO
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import yaml

from field_batch_config import main, require_setup, require_teach, stationary_feedback, tcp_text
from object_identity import MODELS


def fixture():
    # Deliberately local to this test. Never written to the field configuration.
    return dict(
        field_batch=dict(frame='base_link', label_tcp_xyz_mm=[211, -178, 281.8],
                         label_tcp_rpy_deg=[180, 0, -52], cylinder_diameter_mm=72,
                         cylinder_height_mm=110, bottom_mm=235,
                         camera_obstacle='camera', support_obstacle='post',
                         tf_verified=True, g2_hold_verified=True, workspace_verified=True),
        station_input_xyz_mm=[305, -92, 134], station_input_rpy_deg=[0, 0, 0],
        station_alignment_xyz_mm=[298.105808, -82.5, 135],
        extra_obstacles=[
            dict(name='camera', xyz_mm=[211, -178, 123], size_mm=[35, 26, 15], rpy_deg=[0, 0, 0]),
            dict(name='post', xyz_mm=[211, -178, 50], size_mm=[18, 18, 100], rpy_deg=[0, 0, 0])],
        g2_effort=dict(samples_per_event=3, release=dict(empty=[-.3, -.1], held=None)))


class FieldSetup(unittest.TestCase):
    def test_recessed_requires_explicit_mode_and_still_checks_other_obstacles(self):
        cfg = fixture()
        f = cfg['field_batch']
        cfg['extra_obstacles'] = []
        f.update(camera_obstacle=None, support_obstacle=None)
        for mode in ('external', 'recess', None, False):
            f['camera_mount'] = mode
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                require_teach(cfg)
        f['camera_mount'] = 'recessed'
        require_teach(cfg)
        self.assertEqual(require_setup(cfg).code, 'C3')
        other = dict(name='rack', xyz_mm=[250, 80, 40], size_mm=[30, 40, 80])
        cfg['extra_obstacles'] = [other]
        require_teach(cfg)
        for invalid in (None, [other, other], [dict(other, size_mm=[1, 0, 3])]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'extra_obstacles'):
                require_teach(dict(cfg, extra_obstacles=invalid))
        for key in ('camera_obstacle', 'support_obstacle'):
            with self.subTest(key=key), patch.dict(f, {key:'rack'}), self.assertRaisesRegex(ValueError, 'camera_mount'):
                require_setup(cfg)
        with patch.dict(f, tf_verified=None, g2_hold_verified=None, workspace_verified=None):
            before = yaml.safe_dump(cfg)
            require_teach(cfg)
            self.assertEqual(yaml.safe_dump(cfg), before)
            with self.assertRaises(ValueError) as blocked:
                require_setup(cfg)
            for key in ('tf_verified', 'g2_hold_verified', 'workspace_verified'):
                self.assertIn(key, str(blocked.exception))
        cfg['station_input_xyz_mm'] = None
        require_teach(cfg)
        with self.assertRaisesRegex(ValueError, 'station_input_xyz_mm'):
            require_setup(cfg)

    def test_teach_before_survey_and_release(self):
        cfg = fixture()
        cfg['field_batch'].update(label_tcp_xyz_mm=None, label_tcp_rpy_deg=None,
                                  tf_verified=None, g2_hold_verified=None, bottom_mm=None, workspace_verified=None)
        cfg.update(station_input_xyz_mm=None, g2_effort={})
        require_teach(cfg)
        self.assertIsNone(cfg['station_input_xyz_mm'])
        with self.assertRaises(ValueError):
            require_setup(cfg)

    def test_teach_needs_real_setup(self):
        for key, bad in [('frame', 'tool'),
                         ('cylinder_diameter_mm', 63), ('cylinder_height_mm', 60),
                         ('camera_obstacle', 'post'), ('support_obstacle', 'none')]:
            cfg = fixture()
            cfg['field_batch'][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                require_teach(cfg)
        for key, bad in [('extra_obstacles', []), ('station_input_rpy_deg', [0, None, 0]),
                         ('station_input_xyz_mm', [float('nan'), 0, 0])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                require_teach(dict(fixture(), **{key:bad}))

    def test_all_missing_values_reported_together(self):
        with self.assertRaises(ValueError) as failure:
            require_setup({})
        for key in ('field_batch.frame', 'label_tcp_xyz_mm', 'label_tcp_rpy_deg',
                    'station_input_xyz_mm', 'station_input_rpy_deg', 'bottom_mm',
                    'cylinder_diameter_mm', 'cylinder_height_mm',
                    'g2_effort.release.empty', 'g2_effort.samples_per_event', 'tf_verified',
                    'workspace_verified', 'g2_hold_verified', 'camera_obstacle',
                    'support_obstacle', 'extra_obstacles'):
            self.assertIn(key, str(failure.exception))

    def test_mock_configuration_cannot_enable_field(self):
        mock = yaml.safe_load(Path(__file__).with_name('transfer_preview.yaml').read_text())
        with self.assertRaisesRegex(ValueError, 'field_batch'):
            require_setup(mock)

    def test_immutable_result_and_all_registered_cylinders(self):
        for code, (diameter, height) in MODELS['C'].items():
            for bottom in (165, 235):
                cfg = fixture()
                cfg['field_batch'].update(cylinder_diameter_mm=diameter,
                                          cylinder_height_mm=height, bottom_mm=bottom)
                item = require_setup(cfg, code, bottom)
                self.assertEqual(item.code, code)
                self.assertEqual(item.bottom_mm, bottom)
                self.assertEqual(item, require_setup(cfg))
                cfg['field_batch']['label_tcp_xyz_mm'][0] = 0
                self.assertEqual(item.label_tcp_xyz_mm, (211., -178., 281.8))
                self.assertEqual(item.label_tcp_rpy_deg, (180., 0., -52.))
                with self.assertRaises(FrozenInstanceError):
                    item.code = 'C2'

    def test_observation_and_plan_must_match_setup(self):
        for code in ('C2', 'B6', 'H3', 'unknown'):
            with self.assertRaisesRegex(ValueError, '두 칸'):
                require_setup(fixture(), code)
        for z in (165, 235.01, '235', False, float('nan')):
            with self.assertRaisesRegex(ValueError, 'bottom_mm'):
                require_setup(fixture(), 'C3', z)

    def test_frame_dimensions_and_explicit_validation(self):
        for key, value in [('frame', 'world'), ('cylinder_height_mm', 110.2),
                           ('cylinder_diameter_mm', True), ('bottom_mm', 200),
                           ('bottom_mm', '235'), ('tf_verified', 'true'),
                           ('g2_hold_verified', 1), ('workspace_verified', False)]:
            cfg = fixture()
            cfg['field_batch'][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                require_setup(cfg)

    def test_vectors_are_finite_real_numbers(self):
        for key in ('label_tcp_xyz_mm', 'label_tcp_rpy_deg',
                    'station_input_xyz_mm', 'station_input_rpy_deg'):
            for value in (None, [1, 2], [0, '0', 0], [0, False, 0],
                          [1, 2, float('nan')], [1, 2, float('inf')]):
                cfg = fixture()
                target = cfg if key.startswith('station') else cfg['field_batch']
                target[key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    require_setup(cfg)

    def test_design_or_preview_coordinates_rejected(self):
        cfg = fixture()
        cfg['station_input_xyz_mm'] = cfg['station_alignment_xyz_mm']
        cfg['field_batch']['label_tcp_xyz_mm'] = [237.907592, -162.350954, 281.8]
        with self.assertRaises(ValueError) as failure:
            require_setup(cfg)
        self.assertIn('label_tcp_xyz_mm', str(failure.exception))
        self.assertIn('station_input_xyz_mm', str(failure.exception))
        cfg['station_input_xyz_mm'] = [310, -93, 235]
        cfg['field_batch']['label_tcp_xyz_mm'] = [237.91, -162.35, 281.8]
        with self.assertRaisesRegex(ValueError, '받침 상면이'):
            require_setup(cfg)

    def test_obstacles_must_be_named_and_distinct(self):
        for key, value in [('camera_obstacle', 'missing'), ('support_obstacle', 'camera')]:
            cfg = fixture()
            cfg['field_batch'][key] = value
            with self.assertRaisesRegex(ValueError, key):
                require_setup(cfg)
        cfg = fixture()
        cfg['extra_obstacles'].append(cfg['extra_obstacles'][0])
        with self.assertRaisesRegex(ValueError, '중복'):
            require_setup(cfg)

    def test_camera_and_support_geometry_checked(self):
        for index in (0, 1):
            for key, value in [('size_mm', [2, 3, 0]), ('rpy_deg', None),
                               ('xyz_mm', [True, 1, 2]), ('name', ' ')]:
                cfg = fixture()
                cfg['extra_obstacles'][index][key] = value
                with self.subTest(index=index, key=key), self.assertRaisesRegex(ValueError, key):
                    require_setup(cfg)

    def test_release_reference_and_nonoverlap(self):
        for count in (None, False, -3, 1.5):
            cfg = fixture()
            cfg['g2_effort']['samples_per_event'] = count
            with self.assertRaisesRegex(ValueError, 'samples_per_event'):
                require_setup(cfg)
        for release in ({}, {'empty': [float('nan')]}, {'empty': [True]},
                        {'empty': [-.4, 0.], 'held': [-.2, 12.]}):
            cfg = fixture()
            cfg['g2_effort']['release'] = release
            with self.assertRaisesRegex(ValueError, 'release'):
                require_setup(cfg)


def header(ns=200_000_000):
    return NS(stamp=NS(sec=10, nanosec=ns), frame_id='base_link')


def readings():
    flags = '[false,false,false,false,false,false,false]'
    fields = dict(motion_status='0', err_status='0', ctrl_mode='1', teach_status='0',
                  arm_status='0', joint_angle_limit=flags, communication_status_joint=flags)
    status = NS(level=b'\x00', OK=b'\x00', values=[NS(key=k, value=v) for k, v in fields.items()])
    names = [f'joint{i}' for i in range(1, 8)]
    motors = [NS(level=b'\x00', OK=b'\x00', name=n, message='enabled') for n in names]
    return dict(arm_status=NS(header=header(), status=[status]),
                joint_states=NS(header=header(), name=names, position=[0.] * 7),
                motor_status=NS(header=header(), status=motors))


class TcpReader(unittest.TestCase):
    def pose(self):
        from scipy.spatial.transform import Rotation
        x, y, z, w = Rotation.from_euler('xyz', [120, -25, 43], degrees=True).as_quat().tolist()
        return NS(header=header(123), child_frame_id='tcp_link',
                  transform=NS(translation=NS(x=.21, y=-.179, z=.2818),
                               rotation=NS(x=x, y=y, z=z, w=w)))

    def test_fixed_xyz_order_mm_and_measurement_stamp(self):
        shown = tcp_text(self.pose())
        self.assertIn('10.000000123', shown)
        self.assertIn('받침 티칭', shown)
        values = yaml.safe_load('\n'.join(line for line in shown.splitlines() if line.startswith('label_')))
        self.assertEqual(values['label_tcp_xyz_mm'], [210., -179., 281.8])
        for actual, expected in zip(values['label_tcp_rpy_deg'], (120, -25, 43)):
            self.assertAlmostEqual(actual, expected)

    def test_wrong_frames_bad_quaternion_and_nonfinite_position_rejected(self):
        for change in ('parent', 'child', 'quaternion', 'position'):
            tf = self.pose()
            if change == 'parent':
                tf.header.frame_id = 'world'
            elif change == 'child':
                tf.child_frame_id = 'tool0'
            elif change == 'quaternion':
                tf.transform.rotation = NS(x=0., y=0., z=0., w=0.)
            else:
                tf.transform.translation.z = float('nan')
            with self.subTest(change=change), self.assertRaises(ValueError):
                tcp_text(tf)

    def test_motion_and_incomplete_or_old_feedback_refused(self):
        start, now = 10_000_000_000, 10_300_000_000
        stationary_feedback(readings(), False, start, now)
        for case in ('moving', 'busy', 'flags', 'motor', 'missing', 'joint', 'stale', 'before'):
            data = readings()
            if case == 'moving':
                data['arm_status'].status[0].values[0].value = '1'
            elif case == 'flags':
                data['arm_status'].status[0].values.pop()
            elif case == 'motor':
                data['motor_status'].status[0].message = 'disabled'
            elif case == 'missing':
                del data['motor_status']
            elif case == 'joint':
                data['joint_states'].position[0] = float('inf')
            elif case == 'stale':
                data['arm_status'].header = header(49_999_999)
            elif case == 'before':
                data['motor_status'].header = header(0)
            with self.subTest(case=case), self.assertRaises(ValueError):
                stationary_feedback(data, case == 'busy', start, now)

    def test_check_does_not_call_reader_and_wrong_domain_exits_before_ros(self):
        for args in ([], ['--check']):
            with patch('field_batch_config.read_tcp') as reader, redirect_stdout(StringIO()):
                with patch.object(Path, 'read_text', return_value='{}'), \
                        patch('field_batch_config.require_setup', side_effect=ValueError('test')):
                    self.assertEqual(main(args), 2)
                reader.assert_not_called()
        with patch.dict(os.environ, ROS_DOMAIN_ID='0'), redirect_stdout(StringIO()) as output:
            self.assertEqual(main(['--tcp']), 2)
            self.assertIn('도메인 32', output.getvalue())


if __name__ == '__main__':
    unittest.main()
