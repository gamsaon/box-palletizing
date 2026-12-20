"""Read-only grip monitor tests. Run in the isolated --network none container."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

if set(os.listdir('/sys/class/net')) != {'lo'}:
    raise RuntimeError('Run only in a --network none container')
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import can
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from PyQt5.QtWidgets import QApplication
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String

from g2_effort import GripStop
from grip_feedback import GripFeedback


class FakeBus:
    def __init__(self):
        self.frames = []

    def feed(self, enabled):
        self.frames = [
            can.Message(timestamp=time.time(), arbitration_id=0x707, is_extended_id=False,
                        data=[0x17 if enabled else 0x07, 15, 120, 0, 0, 0, 0, 0]),
            can.Message(timestamp=time.time(), arbitration_id=0x707, is_extended_id=False,
                        data=[7, 0, 0x33, 0, 0, 0, 0, 0]),
        ]

    def recv(self, timeout=None):
        return self.frames.pop(0) if self.frames else None


class GripFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(args=[], domain_id=96)
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        rclpy.try_shutdown()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'samples.jsonl'
        self.node = rclpy.create_node('test', enable_rosout=False, start_parameter_services=False)
        self.addCleanup(self.node.destroy_node)
        self.publishers = tuple(self.node.publishers)
        self.bus = FakeBus()
        self.ui = GripFeedback(self.node, self.bus, self.path)
        self.ui.timer.stop()
        self.addCleanup(self.ui.deleteLater)

    def tearDown(self):
        self.assertEqual(tuple(self.node.publishers), self.publishers)
        self.assertFalse(tuple(self.node.clients))

    def refresh(self, enabled=True):
        self.ui.motor(Bool(data=enabled))
        self.ui.health(String(data='G2 enabled' if enabled else 'G2 feedback OK / disabled'))
        self.bus.feed(True)
        self.ui.refresh()

    def samples(self, width, effort, *, command=False):
        self.refresh()
        if command:
            target = JointState(name=['g2_joint'], position=[.03356])
            target.header.stamp = self.node.get_clock().now().to_msg()
            self.ui.command(target)
        for _ in range(6):
            msg = JointState(name=['g2_joint'], position=[width], velocity=[0.], effort=[effort])
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.ui.state(msg)
        self.refresh()

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_hardware_on_software_off(self):
        self.samples(.03356, .1, command=True)
        self.refresh(enabled=False)
        self.assertIn('불일치', self.ui.warning.text())
        self.assertFalse(self.ui.start.isEnabled())
        self.assertFalse(self.ui.empty.isEnabled())
        self.assertIsNone(self.ui.trial)
        self.assertFalse(self.path.exists() and self.path.stat().st_size)

    def test_manual_empty_and_moveit_phases(self):
        self.samples(.03356, .1, command=True)
        self.assertIsNone(self.ui.trial)
        self.ui.save_empty()
        self.samples(.03656, -1.2, command=True)
        self.ui.begin()
        self.assertIsNotNone(self.ui.trial)
        self.ui.goal(GoalStatusArray(status_list=[GoalStatus(status=2)]))
        self.samples(.03656, -1.5)
        self.ui.goal(GoalStatusArray(status_list=[GoalStatus(status=4)]))
        self.samples(.03656, -1.1)
        self.ui.finish('유지')
        empty, grip = self.records()
        self.assertEqual((empty['kind'], grip['kind'], grip['label']), ('empty', 'grip', '유지'))
        self.assertEqual((empty['model'], grip['model']), ('C2', 'C2'))
        self.assertAlmostEqual(empty['before']['gap_mm'], 60.)
        self.assertAlmostEqual(grip['before']['gap_mm'], 63.)
        self.assertGreater(grip['motion']['n'], 0)
        self.assertAlmostEqual(grip['motion']['effort'], -1.5)
        self.assertGreater(grip['after']['n'], 0)
        self.assertAlmostEqual(grip['after']['effort'], -1.1)
        self.assertFalse(grip['faults'])
        self.assertIsNone(self.ui.trial)

    def test_motor_loss_marks_trial_invalid(self):
        self.samples(.03656, -1.2, command=True)
        self.ui.begin()
        self.assertIsNotNone(self.ui.trial)
        self.refresh(enabled=False)
        self.ui.finish('미확인')
        self.assertTrue(self.records()[-1]['faults'])
        self.assertIsNone(self.records()[-1]['after'])

    def test_model_face_or_goal_change_has_no_matching_reference(self):
        self.ui.model.setCurrentIndex(self.ui.model.findData('B1'))
        self.assertIn('40 mm', self.ui.side.currentText())
        self.samples(.03356, .1, command=True)
        self.ui.save_empty()
        self.ui.side.setCurrentIndex(1)
        self.assertIn('44 mm', self.ui.side.currentText())
        self.assertNotIn(self.ui.key(), self.ui.refs)
        self.ui.side.setCurrentIndex(0)
        self.assertIn(self.ui.key(), self.ui.refs)
        cmd = JointState(name=['g2_joint'], position=[.035])
        cmd.header.stamp = self.node.get_clock().now().to_msg()
        self.ui.requested(cmd)
        self.assertIsNone(self.ui.target)
        self.ui.command(cmd)
        self.assertNotIn(self.ui.key(), self.ui.refs)
        self.ui.model.setCurrentIndex(self.ui.model.findData('H3'))
        self.assertIn('평행한 두 면', self.ui.side.currentText())
        self.samples(.040, .6, command=True)
        self.ui.begin()
        self.ui.finish('미끄러짐')
        grip = self.records()[-1]
        self.assertIsNone(grip['empty_ns'])
        self.assertEqual(grip['label'], '미끄러짐')
        self.assertIsNone(grip['motion'])

    def test_new_target_invalidates_comparison_but_preserves_observation(self):
        self.samples(.03656, -1.2, command=True)
        self.ui.begin()
        self.samples(.03356, .1, command=True)
        self.ui.finish('놓침')
        grip = self.records()[-1]
        self.assertEqual(grip['label'], '놓침')
        self.assertTrue(grip['faults'])
        self.assertIsNone(grip['after'])

    def test_stale_can_excludes_empty(self):
        self.samples(.03656, -1.2, command=True)
        self.ui.can_at -= 1
        self.ui.refresh()
        self.ui.save_empty()
        self.assertFalse(self.ui.empty.isEnabled())
        self.assertFalse(self.path.exists())

    def request(self, width):
        msg = JointState(name=['g2_joint'], position=[width])
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.ui.requested(msg)
        return msg

    def start_closure(self):
        self.refresh()
        self.ui.command(self.request(.05456))
        self.samples(.05456, .1)
        self.assertTrue(self.ui.capture.isEnabled())
        self.ui.capture.click()
        self.assertIsNotNone(self.ui.trial)

    def mark_closure(self, width=.03656, effort=-1.2):
        self.ui.command(self.request(.03356))
        self.samples(width, -.4)
        self.assertTrue(self.ui.mark.isEnabled())
        self.ui.mark.click()
        self.refresh()
        self.assertFalse({'빈손', '양쪽 접촉', '유지'} & self.enabled_labels())
        self.samples(width, effort)

    def enabled_labels(self):
        return {button.text() for button in self.ui.buttons if button.isEnabled()}

    def check_invalid_closure(self):
        self.ui.refresh()
        self.assertEqual(self.enabled_labels(), {'미확인'})
        self.ui.finish('빈손')
        self.assertIsNotNone(self.ui.trial)
        self.ui.finish('미확인')
        row = self.records()[-1]
        self.assertEqual(row['label'], '미확인')
        self.assertTrue(row['faults'])
        self.assertIsNone(row['hold'])
        self.assertIsNone(row['after'])
        self.assertFalse(self.ui.refs)

    def test_closure_empty_reference_and_moveit_phases(self):
        self.start_closure()
        self.mark_closure(.03356, .2)
        self.assertIn('빈손', self.enabled_labels())
        self.ui.finish('빈손')
        self.start_closure()
        self.mark_closure()
        self.ui.goal(GoalStatusArray(status_list=[GoalStatus(status=2)]))
        self.samples(.03656, -1.5)
        self.ui.goal(GoalStatusArray(status_list=[GoalStatus(status=4)]))
        self.samples(.03656, -1.1)
        self.assertIn('유지', self.enabled_labels())
        self.ui.finish('유지')
        empty, grip = self.records()
        self.assertEqual((empty['kind'], empty['label']), ('closure', '빈손'))
        self.assertAlmostEqual(empty['hold']['effort'], .2)
        self.assertEqual(grip['empty_ns'], empty['start_ns'])
        self.assertEqual((grip['kind'], grip['label'], grip['model']), ('closure', '유지', 'C2'))
        self.assertLess(grip['start_ns'], grip['mark_ns'])
        self.assertAlmostEqual(grip['before']['gap_mm'], 81.)
        self.assertAlmostEqual(grip['closing']['effort'], -.4)
        self.assertAlmostEqual(grip['hold']['effort'], -1.2)
        self.assertAlmostEqual(grip['delta_vs_empty']['gap_mm'], 3.)
        self.assertAlmostEqual(grip['delta_vs_empty']['effort'], -1.4)
        self.assertAlmostEqual(grip['motion']['effort'], -1.5)
        self.assertAlmostEqual(grip['after']['effort'], -1.1)
        self.assertTrue(grip['samples'])
        self.assertTrue(grip['events'])
        self.assertFalse(grip['faults'])

    def test_closure_last_target_and_model_specific_reference(self):
        self.start_closure()
        self.mark_closure(.03356, .2)
        self.ui.finish('빈손')
        for model in ('B1', 'H3'):
            self.ui.model.setCurrentIndex(self.ui.model.findData(model))
            self.start_closure()
            previous = self.request(.04356)
            self.ui.command(self.request(.03356))
            self.ui.command(previous)
            self.samples(.03656, -.4)
            self.ui.mark.click()
            self.samples(.03656, -1.2)
            self.assertIn('양쪽 접촉', self.enabled_labels())
            self.ui.finish('양쪽 접촉')
            row = self.records()[-1]
            self.assertEqual((row['model'], row['label']), (model, '양쪽 접촉'))
            self.assertAlmostEqual(row['target_mm'], 33.56)
            self.assertIsNone(row['empty_ns'])
            self.assertFalse(row['faults'])

    def test_closure_rejects_command_after_mark(self):
        self.start_closure()
        self.mark_closure()
        self.ui.command(self.request(.030))
        self.samples(.03656, -1.4)
        self.check_invalid_closure()

    def test_closure_rejects_motion_before_mark(self):
        self.start_closure()
        self.ui.command(self.request(.03356))
        self.samples(.03656, -1.2)
        self.ui.goal(GoalStatusArray(status_list=[GoalStatus(status=2)]))
        self.ui.goal(GoalStatusArray(status_list=[GoalStatus(status=4)]))
        self.samples(.03656, -1.1)
        self.check_invalid_closure()

    def test_closure_rejects_motor_off(self):
        self.start_closure()
        self.mark_closure()
        self.ui.motor(Bool(data=False))
        self.ui.health(String(data='G2 feedback OK / disabled'))
        self.bus.feed(False)
        self.check_invalid_closure()

    def test_closure_blocks_capture_on_control_mismatch(self):
        self.samples(.05456, .1)
        self.refresh(enabled=False)
        self.assertIn('불일치', self.ui.warning.text())
        self.assertFalse(self.ui.capture.isEnabled())
        self.ui.capture.click()
        self.assertIsNone(self.ui.trial)
        self.assertFalse(self.path.exists())

    def test_all_models_in_one_session(self):
        models = [f'{family}{n+1}' for family, count in [('C', 4), ('B', 6), ('H', 3)]
                  for n in range(count)]
        for model in models:
            self.ui.model.setCurrentIndex(self.ui.model.findData(model))
            self.start_closure()
            self.mark_closure()
            self.assertFalse(self.ui.model.isEnabled())
            self.assertFalse(self.ui.side.isEnabled())
            next(b for b in self.ui.buttons if b.text()=='양쪽 접촉').click()
            self.refresh()
            self.assertTrue(self.ui.model.isEnabled())
            self.assertNotIn(model, self.ui.remaining.text())
        self.assertEqual([r['model'] for r in self.records()], models)
        self.assertEqual(self.ui.counts, dict.fromkeys(models, 1))
        self.assertIn('13 / 13', self.ui.progress.text())

    def test_closure_reordered_and_unmatched_ack(self):
        self.start_closure()
        self.request(.04356)
        req = JointState(name=['g2_joint'], position=[.03356])
        req.header.stamp = self.node.get_clock().now().to_msg()
        ack = JointState(name=['g2_joint'], position=[.03356])
        ack.header.stamp = self.node.get_clock().now().to_msg()
        self.ui.command(ack)
        self.samples(.03656, -.4)
        self.assertFalse(self.ui.mark.isEnabled())
        self.ui.requested(req)
        self.refresh()
        self.assertTrue(self.ui.mark.isEnabled())
        self.ui.mark.click()
        self.samples(.03656, -1.1)
        self.ui.finish('한쪽 접촉')
        self.assertEqual(self.records()[0]['label'], '한쪽 접촉')

    def test_closure_fault_even_if_software_still_enabled(self):
        self.start_closure()
        self.mark_closure()
        self.ui.health(String(data='G2 control OFF / motor ON | G2 OFF unconfirmed | G2 PVT write rejected'))
        self.check_invalid_closure()
        self.assertIn('G2 PVT write rejected', self.records()[0]['faults'])

    def mark_effort_trial(self, *efforts, hold=-1.2):
        req = self.request(.03356)
        for effort in efforts:
            self.samples(.044, effort)
        self.ui.command(req)
        self.samples(.03656, -1.2)
        self.assertTrue(self.ui.mark.isEnabled())
        self.ui.mark.click()
        self.samples(.03656, hold)

    def test_effort_stop_keeps_first_hit_and_tracks_peak(self):
        self.start_closure()
        self.mark_effort_trial(18., 18.01, 21.5, 4.)
        self.ui.finish('양쪽 접촉')
        row = self.records()[-1]
        stop = row['effort_stop']
        self.assertEqual(stop['threshold'], 18.)
        self.assertEqual(stop['decision'], 'grip')
        self.assertEqual(stop['peak'], 21.5)
        first = next(r for r in row['samples'] if r['effort'] == 18.01)
        self.assertEqual(stop['hit']['t'], first['t'])
        self.assertEqual(stop['hit']['effort'], 18.01)
        self.assertAlmostEqual(stop['hit']['gap_mm'], 70.44)

    def test_effort_stop_ignores_negative_subthreshold_and_hold(self):
        self.start_closure()
        self.mark_effort_trial(17.99, 18., -20., hold=19.)
        self.ui.finish('양쪽 접촉')
        stop = self.records()[-1]['effort_stop']
        self.assertEqual(stop['decision'], 'miss')
        self.assertIsNone(stop['hit'])
        self.assertEqual(stop['peak'], 18.)

    def test_effort_stop_ignores_before_request_and_while_opening(self):
        self.start_closure()
        self.samples(.05456, 21.)
        opening = self.request(.06456)
        self.samples(.060, 22.)
        self.ui.command(opening)
        self.samples(.06456, 21.)
        self.mark_effort_trial(8.)
        self.ui.finish('양쪽 접촉')
        stop = self.records()[-1]['effort_stop']
        self.assertEqual(stop['decision'], 'miss')
        self.assertIsNone(stop['hit'])
        self.assertEqual(stop['peak'], 8.)

    def test_effort_stop_fault_overrides_hit(self):
        self.start_closure()
        self.mark_effort_trial(21.)
        self.refresh(enabled=False)
        self.check_invalid_closure()
        self.assertEqual(self.records()[-1]['effort_stop']['decision'], 'invalid')

    def test_effort_stop_resets_for_next_closure(self):
        for effort in (18.01, 5.):
            self.start_closure()
            self.mark_effort_trial(effort)
            self.ui.finish('양쪽 접촉')
        first, second = [row['effort_stop'] for row in self.records()]
        self.assertEqual(first['decision'], 'grip')
        self.assertEqual(first['hit']['effort'], 18.01)
        self.assertEqual(second['decision'], 'miss')
        self.assertIsNone(second['hit'])
        self.assertEqual(second['peak'], 5.)

    def start_driver_trial(self):
        self.refresh()
        self.ui.command(self.request(.071))
        self.samples(.07098, .05)
        self.ui.capture.click()
        request = JointState(name=['g2_joint'], effort=[GripStop.THRESHOLD])
        request.header.stamp = self.node.get_clock().now().to_msg()
        self.ui.trial_request(request)
        self.samples(.05, 5.)
        self.assertFalse(self.ui.mark.isEnabled())
        return request

    def test_driver_grip_ack_and_passive_recording(self):
        request = self.start_driver_trial()
        # An unrelated old result cannot complete this trial.
        response = JointState(name=['grip'], position=[.034], effort=[18.7])
        self.ui.trial_state(response)
        self.samples(.036, 10.)
        self.assertFalse(self.ui.mark.isEnabled())
        response.header.stamp = request.header.stamp
        self.ui.trial_state(response)
        self.samples(.036, 8.)
        self.assertTrue(self.ui.mark.isEnabled())
        self.ui.mark.click()
        self.samples(.036, 6.)
        self.ui.finish('양쪽 접촉')
        row = self.records()[0]
        self.assertEqual(row['label'],'양쪽 접촉')
        stop = row['effort_stop']
        self.assertTrue(stop['initial_max_command'])
        self.assertEqual(stop['decision'],'grip')
        self.assertEqual(stop['driver']['setpoint_mm'],34.)
        self.assertEqual(stop['driver']['effort'], 18.7)
        self.assertEqual(row['hold']['effort'],6.)

    def test_driver_exact_threshold_is_not_contact(self):
        request = self.start_driver_trial()
        response = JointState(name=['grip'], position=[.034], effort=[18.])
        response.header.stamp = request.header.stamp
        self.ui.trial_state(response)
        self.check_invalid_closure()
        self.assertEqual(self.records()[0]['effort_stop']['decision'], 'invalid')

    def test_invalid_hold_at_3mm_excludes_new_comparison(self):
        request = self.start_driver_trial()
        response = JointState(name=['grip'], position=[.003], effort=[18.7])
        response.header.stamp = request.header.stamp
        self.ui.trial_state(response)
        self.check_invalid_closure()
        self.assertEqual(self.records()[0]['effort_stop']['decision'],'invalid')

    def test_driver_stop_fault_excludes_new_comparison(self):
        request = self.start_driver_trial()
        self.samples(.045, 21.)
        response = JointState(name=['fault'], position=[.045])
        response.header.stamp = request.header.stamp
        self.ui.trial_state(response)
        self.check_invalid_closure()
        self.assertEqual(self.records()[0]['effort_stop']['decision'],'invalid')


if __name__ == '__main__':
    unittest.main(verbosity=2)
