"""Offline transfer checks. No ROS, hardware, recorded poses or network."""
from itertools import product
import math
import unittest
from unittest.mock import Mock

import numpy as np

from local_route import YAW_FIRST, stand_path
from local_transfer import example, mock_reply, replay
from transfer_preview import grasp, settings


class TransferTests(unittest.TestCase):
    def test_four_reports_per_object_and_plate_order(self):
        peer = Mock(side_effect=mock_reply)
        results = replay(*example(), peer)
        self.assertEqual([(r['object_id'], r['plate'], r['next_plate']) for r in results],
                         [('NERO_01_4', 'PLATE_1', 'PLATE_3'), ('NERO_01_2', 'PLATE_3', 'PLATE_2')])
        requests = [call.args[0] for call in peer.call_args_list]
        self.assertEqual([r['event'] for r in requests],
                         ['INPUT_READY', 'GRIP_VERIFIED', 'PLACEMENT_VERIFIED', 'TRAY_CLEAR'] * 2)
        self.assertEqual([r['zone'] for r in requests], [4]*4 + [2]*4)
        self.assertEqual(len({r['token'] for r in requests}), 8)
        self.assertEqual(len({r['session'] for r in requests}), 2)

    def test_hold_before_first_request(self):
        for change in (dict(status='empty'), dict(status='pending'), dict(zone=4),
                       dict(object_id='NERO_02_2'), dict(code='H1', height_mm=51)):
            with self.subTest(change=change):
                first, remaining = example()
                first[2].update(change)
                peer = Mock()
                with self.assertRaises(ValueError):
                    replay(first, remaining, peer)
                peer.assert_not_called()

    def test_changed_second_or_refilled_fourth(self):
        for zone, change in ((2, dict(code='C1')), (2, dict(status='empty')), (4, dict(status='pending'))):
            first, remaining = example()
            remaining[zone].update(change)
            peer = Mock(side_effect=mock_reply)
            with self.assertRaises(ValueError):
                replay(first, remaining, peer)
            self.assertEqual(peer.call_count, 4)

    def test_reused_report_cannot_confirm_another_stage(self):
        saved = []

        def stale(request):
            if not saved:
                saved.append(mock_reply(request))
            return saved[0]

        peer = Mock(side_effect=stale)
        with self.assertRaisesRegex(ValueError, 'lift'):
            replay(*example(), peer)
        self.assertEqual(peer.call_count, 2)

    def test_missing_evidence_wrong_plate_or_changed_board(self):
        for change in (dict(released=False), dict(board_session='c'*32), dict(tray_stopped=1)):
            def invalid(request):
                report = mock_reply(request)
                if request['event'] == 'PLACEMENT_VERIFIED':
                    report['evidence'].update(change)
                return report

            peer = Mock(side_effect=invalid)
            with self.assertRaises(ValueError):
                replay(*example(), peer)
            self.assertEqual(peer.call_count, 3)
        with self.assertRaises(ValueError):
            replay(*example(), lambda req: dict(mock_reply(req), plate='PLATE_2'))


class StandTests(unittest.TestCase):
    def test_roll_keeps_lowest_corner_on_plane(self):
        self.assertEqual(YAW_FIRST.progress(.5), (.25, .75))
        cfg, _, _ = settings(165)
        for code, height, length in [('H2', 61, 50), ('H3', 69, 90)]:
            g = grasp(cfg, code, height)
            corners = np.array(list(product((-.5, .5), repeat=3))) * [g.width_mm, length, height]
            for sign in (-1, 1):
                path = list(stand_path(g, sign, math.radians(170), math.radians(-170)))
                self.assertEqual(len(path), 31)
                self.assertAlmostEqual(path[0][1], height/2)
                self.assertAlmostEqual(path[-1][1], length/2)
                self.assertAlmostEqual(path[-1][0][2, 1], sign)
                self.assertGreater(max(z for _, z in path), max(height, length)/2)
                for orientation, z in path:
                    self.assertLess(orientation[0, 0], -.98)  # shortest yaw through 180°
                    self.assertAlmostEqual((corners @ orientation.T)[:, 2].min() + z, 0.)

    def test_roll_requires_side_prism_and_direction(self):
        cfg, _, _ = settings(165)
        for code, height, sign in [('B2', 80, 1), ('H3', 90, -1), ('H3', 69, 0)]:
            with self.assertRaises(ValueError):
                list(stand_path(grasp(cfg, code, height), sign, 0., 0.))


if __name__ == '__main__':
    unittest.main()
