"""Pure in-process G2 message tests. No ROS imports, transport or devices."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest

from g2_effort import GRIP_STATE, GRIP_TRIAL, GripStop


def joint(*, name, position=(), effort=(), stamp=0):
    return NS(name=name, position=position, effort=effort, header=NS(stamp=stamp))


# Keep these fake modules local to this import, even in a ROS test suite.
with patch.dict(sys.modules, {
        'rclpy': NS(ok=lambda: True, spin_once=lambda node, **kw: node.spin()),
        'rclpy.time': NS(Time=NS(from_msg=lambda t: NS(nanoseconds=t))),
        'sensor_msgs.msg': NS(JointState=joint),
        'field_runtime': NS(G2='state', G2_SENT='sent', dimension=lambda cfg, key: cfg[key] / 1000)
}):
    sys.modules.pop('pick_gripper', None)
    from pick_gripper import PickGripper


class Cell(PickGripper):
    def __init__(self):
        self.guarding = self.gripper_required = self.reviewing = True
        self.cfg = {'jaw_zero_gap_mm': 26.44}
        self.clock = 1
        self.command = NS(get_subscription_count=lambda: 1)
        self.actions = []
        self.status, self.setpoint, self.trigger = 'grip', .036, GripStop.THRESHOLD + .1
        self.opened, self.closed = .07096, .03656
        self.fault = False
        self.sample(.011)
        self.init_gripper()

    def sample(self, stroke):
        self.clock += 1
        self.gripper = joint(stamp=self.clock, name=['g2_joint'], position=[stroke], effort=[-.1])

    def create_publisher(self, cls, topic, depth):
        assert topic == GRIP_TRIAL
        return NS(publish=self.actions.append, get_subscription_count=lambda: 1)

    def create_subscription(self, cls, topic, callback, depth):
        assert topic == GRIP_STATE
        self.reply = callback

    def count_publishers(self, topic):
        return 1

    def get_clock(self):
        self.clock += 1
        return NS(now=lambda: NS(nanoseconds=self.clock, to_msg=lambda: self.clock))

    def current_gap(self):
        if self.fault:
            raise RuntimeError('stale')
        return .02644 + self.gripper.position[0]

    def monitor(self):
        if self.status == 'interrupted' and len(self.actions) > 1:
            raise RuntimeError('interrupted')

    def ready_arm(self):
        pass

    def jaws(self, target):
        self.clock += 1
        self.sent = joint(stamp=self.clock, name=['g2_joint'],
                          position=[GripStop.stroke_for_gap(target, .02644)])
        self.actions.append(self.sent)
        self.sample(self.opened)

    def spin(self):
        stamp = self.actions[1].header.stamp
        if len(self.actions) == 3:
            self.reply(joint(name=['cancelled'], stamp=stamp))
        elif self._reply is None:
            self.reply(joint(name=['miss'], stamp=stamp - 200))
            self.reply(joint(name=['closing'], position=[.070], stamp=stamp))
            if self.status != 'interrupted':
                self.reply(joint(name=[self.status], position=[self.setpoint],
                                 effort=[self.trigger], stamp=stamp))
        else:
            self.sample(self.closed)
            self.gripper.effort = [GripStop.HOLD_TARGET + .2]
            self.reply(joint(name=['holding'], stamp=stamp, position=[self.setpoint], effort=self.gripper.effort))


class PickTests(unittest.TestCase):
    def fixed_cell(self, load=17.76, *, reported=None):
        node = Cell()
        node.cfg['camera_close_inset_mm'] = 5.
        node.reviewing, node.awaiting_arrival = True, False
        node.open71()
        node.setpoint = GripStop.fixed_stroke(72., node.cfg, family='C')
        node.closed = .04556   # Rigid 72 mm object, nominal target gap 67 mm.
        def spin():
            if len(node.actions) == 3:
                node.reply(joint(name=['cancelled'], stamp=node._trial_request))
                return
            node.sample(node.closed)
            node.gripper.effort = [load]
            node.reply(joint(name=['fixed'], stamp=node._trial_request, effort=[load],
                             position=[node.setpoint if reported is None else reported]))
        node.spin = spin
        return node

    def test_fixed_command_can_end_before_measured_gap_reaches_target(self):
        node = self.fixed_cell()
        self.assertAlmostEqual(node.grip_and_hold(fixed_target=node.setpoint), .072)
        self.assertAlmostEqual(node.actions[1].position[0], .04056)
        self.assertFalse(node.actions[1].effort)
        node.confirm_support()
        self.assertAlmostEqual(node.check_hold(in_band=True), .072)
        for gap in (70.15, 71.4, 72.):
            node.closed = (gap - 26.44)/1000
            node.spin()
            self.assertAlmostEqual(node.check_hold(), gap/1000)
        self.assertEqual(len(node.actions), 2)
        node.stop_adjustment()
        self.assertEqual(node._hold_error, 'cancelled')
        self.assertFalse(node.actions[-1].position or node.actions[-1].effort)
        self.assertRaises(RuntimeError, node.check_hold)

    def test_fixed_manual_support_is_required_independent_of_load(self):
        for load in (0., 2.4, 2.986, 14.9, 17.76, 21.):
            with self.subTest(load=load):
                node = self.fixed_cell(load)
                node.grip_and_hold(fixed_target=node.setpoint)
                self.assertAlmostEqual(node.check_hold(waiting_for_lift=True), .072)
                self.assertRaises(RuntimeError, node.check_hold, in_band=True)
                node.confirm_support()
                self.assertAlmostEqual(node.check_hold(in_band=True), .072)
                self.assertRaises(RuntimeError, node.confirm_support)
                node._trial_request += 1
                self.assertRaises(RuntimeError, node.check_hold)
                self.assertEqual(len(node.actions), 2)

    def test_no_support_confirmation_on_missing_motion_or_stale_fixed_trial(self):
        for issue in ('open', 'moving', 'cancelled', 'stale'):
            with self.subTest(issue=issue):
                node = self.fixed_cell(2.986)
                node.grip_and_hold(fixed_target=node.setpoint)
                if issue == 'open':
                    node.sample(node.opened)
                elif issue == 'moving':
                    node.awaiting_arrival = True
                elif issue == 'cancelled':
                    node.stop_adjustment()
                else:
                    node._hold_time -= .2
                self.assertRaises(RuntimeError, node.confirm_support)
                self.assertIsNone(node._support_trial)

    def test_fixed_target_echo_mismatch_and_driver_health_block_motion(self):
        node = self.fixed_cell(reported=.044)
        self.assertRaisesRegex(RuntimeError, '명령 응답 불일치', node.grip_and_hold, fixed_target=node.setpoint)
        self.assertFalse(node.actions[-1].position or node.actions[-1].effort)
        node = self.fixed_cell()
        node.grip_and_hold(fixed_target=node.setpoint)
        with patch('time.monotonic', return_value=node._hold_time + .11):
            self.assertRaises(RuntimeError, node.check_hold, waiting_for_lift=True)
        node.reply(joint(name=['fault'], stamp=node._trial_request))
        self.assertRaises(RuntimeError, node.check_hold, waiting_for_lift=True)

    def test_fixed_target_range_is_checked_before_sending(self):
        cfg = dict(camera_close_inset_mm=5., close_inset_mm=3., jaw_zero_gap_mm=26.44)
        for width in (0, 32., 34., 97.44, float('nan')):
            self.assertRaises(ValueError, GripStop.fixed_stroke, width, cfg, family='C')
        for inset in (None, 3., 6.):
            with self.assertRaisesRegex(ValueError, 'camera_close_inset_mm 총 5 mm'):
                GripStop.fixed_stroke(72., dict(cfg, camera_close_inset_mm=inset), family='C')
        self.assertAlmostEqual(GripStop.fixed_stroke(72., dict(cfg, close_inset_mm=4.), family='C'), .04056)
        node = self.fixed_cell()
        for target in (0., .003, .071, float('nan')):
            self.assertRaises(ValueError, node.grip_and_hold, fixed_target=target)
        self.assertEqual(len(node.actions), 1)

    def test_inset_requires_known_shape_and_explicit_hex_setting(self):
        cfg = dict(camera_close_inset_mm=5., jaw_zero_gap_mm=26.44)
        for bad in ({}, dict(camera_hex_close_inset_mm=5.), dict(camera_hex_close_inset_mm=10.)):
            with self.assertRaisesRegex(ValueError, 'camera_hex_close_inset_mm'):
                GripStop.fixed_stroke(72., dict(cfg, **bad), family='H')
        cfg.update(camera_hex_close_inset_mm=15.)
        for family in ('B', 'C', 'H'):
            self.assertAlmostEqual(GripStop.fixed_stroke(72., cfg, family=family),
                                   .03056 if family == 'H' else .04056)
        self.assertRaises(ValueError, GripStop.fixed_stroke, 72., cfg, family='unknown')
        self.assertRaises(ValueError, GripStop.fixed_stroke, 44., cfg, family='H')

    def test_hold_report_limits_after_contact(self):
        self.assertEqual((GripStop.THRESHOLD, GripStop.HOLD_TARGET, GripStop.TRIM_MM), (18., 18., .5))
        for value, holding, adjusting in [
                (None, False, False), (float('inf'), False, False), (float('nan'), False, False),
                (-1., False, False), (14.99, False, False), (15., True, True), (16.99, True, True),
                (17., True, False), (17.7, True, False), (18., True, False),
                (19., True, False), (19.01, False, True)]:
            with self.subTest(effort=value):
                self.assertEqual(GripStop.valid_hold_report('holding', value), holding)
                self.assertEqual(GripStop.valid_hold_report('adjusting', value), adjusting)
                self.assertFalse(GripStop.valid_hold_report('grip', value))

    def test_first_hit_latched_across_lower_values(self):
        score = GripStop()
        for i, value in enumerate((17.76, 18., 18.01, 17., 2.4, 21.), 1):
            score.observe(i, 70.15, value, closing=True)
            if i <= 2:
                self.assertIsNone(score.hit)
            else:
                self.assertEqual(score.hit['effort'], 18.01)
        self.assertEqual(score.result(True, [])['decision'], 'grip')
        self.assertFalse(GripStop.contact(float('inf')))
        self.assertFalse(GripStop.contact(-20.))

    def test_contact_record_survives_immediate_hold_fault(self):
        node = Cell()
        node.open71()
        send = node.spin
        def feedback():
            send()
            node.reply(joint(name=['hold_fault'], stamp=node._trial_request,
                             position=[node.setpoint], effort=[2.4]))
        node.spin = feedback
        with self.assertRaisesRegex(RuntimeError, 'hold_fault'):
            node.grip_and_hold()
        self.assertEqual(node._reply.name, ['grip'])
        self.assertEqual(node._reply.effort, [18.1])
        self.assertRaises(RuntimeError, node.check_hold, in_band=True)
        self.assertEqual(len(node.actions), 2)

    def test_one_contact_with_driver_regulation_without_release(self):
        node = Cell()
        self.assertAlmostEqual(node.open71(), .0974)
        self.assertEqual(node.actions[0].position, [.071])
        self.assertAlmostEqual(node.grip_and_hold(), .063)
        self.assertAlmostEqual(node.check_hold(), .063)
        self.assertEqual(node.actions[1].effort, [18.])
        self.assertFalse(node.actions[1].position)
        for operation in (node.check_open, node.grip_and_hold, node.open71):
            self.assertRaises(RuntimeError, operation)
        self.assertEqual(len(node.actions), 2)

    def test_contact_does_not_confirm_holding(self):
        node = Cell()
        node.open71()
        node.trigger = 18.01
        spin = node.spin
        def feedback():
            if node._reply is None:
                spin()
            elif node._hold_state is None:
                node.sample(node.closed)
                node.gripper.effort = [16.5]
                node.reply(joint(name=['adjusting'], stamp=node._trial_request,
                                 position=[node.setpoint-.0001], effort=node.gripper.effort))
            else:
                self.assertEqual(node._hold_state, 'adjusting')
                self.assertRaises(RuntimeError, node.check_hold, in_band=True)
                spin()
        node.spin = feedback
        self.assertAlmostEqual(node.grip_and_hold(), .063)
        self.assertEqual(node._hold_state, 'holding')
        self.assertAlmostEqual(node.check_hold(in_band=True), .063)

    def test_no_motion_without_monitoring_or_no_open(self):
        node = Cell()
        self.assertRaises(RuntimeError, node.grip_and_hold)
        self.assertRaises(RuntimeError, node.check_hold)
        node.reviewing = False
        self.assertRaises(RuntimeError, node.open71)
        self.assertEqual(node.actions, [])

    def test_no_measured_open(self):
        node = Cell()
        node.opened = .011
        with patch('time.monotonic', side_effect=[0., 30.]):
            self.assertRaisesRegex(RuntimeError, '개도 변화', node.open71)
        self.assertRaises(RuntimeError, node.grip_and_hold)
        self.assertEqual(len(node.actions), 1)

    def test_open_while_already_near_setpoint_waits_for_travel(self):
        node = Cell()
        node.sample(.07104)
        node.opened = .07105
        node.spin = lambda: node.sample(.07097)
        self.assertAlmostEqual(node.open71(), .09741)
        node.sample(.07108)
        self.assertAlmostEqual(node.check_open(), .09752)
        self.assertEqual(len(node.actions), 1)

    def test_preload(self):
        node = Cell()
        node.open71()
        node.gripper.effort = [17.]
        self.assertRaises(RuntimeError, node.grip_and_hold)
        self.assertEqual(len(node.actions), 1)

    def test_bad_terminal_replies_or_no_closure(self):
        for key, value in [('status', x) for x in ('fault', 'miss', 'cancelled', 'rejected', 'hold_fault')] + [
                ('trigger', -20.), ('trigger', float('nan')), ('trigger', 16.99), ('trigger', 17.76), ('trigger', 18.),
                ('setpoint', .003), ('setpoint', .071), ('closed', .07096)]:
            with self.subTest(key=key, value=value):
                node = Cell()
                setattr(node, key, value)
                node.open71()
                self.assertRaises(RuntimeError, node.grip_and_hold)
                self.assertRaises(RuntimeError, node.check_hold)
                self.assertEqual(len(node.actions), 3 if node.status == 'grip' else 2)

    def test_trim_and_loss_do_not_authorize_lift(self):
        node = Cell()
        node.open71()
        node.grip_and_hold()
        def state(event, effort=GripStop.HOLD_TARGET, target=.036):
            node.reply(joint(name=[event], stamp=node._trial_request, position=[target], effort=[effort]))
        state('adjusting', 16.5, .0356)
        node.check_hold()
        self.assertRaises(RuntimeError, node.check_hold, in_band=True)
        node.gripper.effort = [GripStop.HOLD_MIN]
        state('holding', GripStop.HOLD_MIN, .0355)
        node.check_hold(in_band=True)
        node.gripper.effort = [GripStop.HOLD_MIN - .1]
        self.assertRaises(RuntimeError, node.check_hold)
        self.assertRaises(RuntimeError, node.check_hold, in_band=True)
        node.gripper.effort = [GripStop.HOLD_TARGET]
        state('hold_fault')
        state('holding')
        self.assertRaises(RuntimeError, node.check_hold)

    def test_weak_contact_can_wait_only_before_lift_approval(self):
        node = Cell()
        node.open71()
        node.grip_and_hold()
        node.awaiting_arrival = False
        def state(event, effort):
            node.reply(joint(name=[event], stamp=node._trial_request, position=[.036], effort=[effort]))
        node.gripper.effort = [14.8]  # Raw and controller messages may arrive in either order.
        node.check_hold(waiting_for_lift=True)
        state('hold_pending', 14.8)
        self.assertRaises(RuntimeError, node.check_hold)
        self.assertRaises(RuntimeError, node.check_hold, in_band=True, waiting_for_lift=True)
        node.check_hold(waiting_for_lift=True)
        node.awaiting_arrival = True
        self.assertRaises(RuntimeError, node.check_hold, waiting_for_lift=True)
        node.awaiting_arrival = False
        node.gripper.effort = [18.]
        self.assertRaises(RuntimeError, node.check_hold, in_band=True)
        state('holding', 18.)
        node.check_hold(in_band=True)
        state('hold_pending', 14.)
        state('hold_fault', 14.)
        state('holding', 18.)
        self.assertRaises(RuntimeError, node.check_hold, waiting_for_lift=True)
        self.assertEqual(len(node.actions), 2)

    def test_fresh_report_and_trim_bound_required(self):
        for error in ('out_of_range','too_far','lost','late','wrong_id'):
            with self.subTest(error=error):
                node = Cell()
                node.open71()
                node.grip_and_hold()
                if error in ('late', 'wrong_id'):
                    node._hold_time -= .11
                if error == 'lost':
                    node.gripper.effort = [0.]
                node.reply(joint(name=['holding'], stamp=node._trial_request-int(error=='wrong_id'),
                                 position=[.03651 if error=='too_far' else .036],
                                 effort=[GripStop.HOLD_MAX + 1 if error=='out_of_range' else GripStop.HOLD_TARGET]))
                if error=='late':
                    node._hold_time -= .11
                self.assertRaises(RuntimeError, node.check_hold)

    def test_cancel_regulation_does_not_open(self):
        node = Cell()
        node.open71()
        node.grip_and_hold()
        node.stop_adjustment()
        self.assertEqual(len(node.actions), 3)
        self.assertEqual(node._hold_error, 'cancelled')
        self.assertFalse(node.actions[-1].position or node.actions[-1].effort)
        self.assertRaises(RuntimeError, node.check_hold)

    def test_rejected_foreign_request_does_not_block_close_cancellation(self):
        node = Cell()
        node.open71()
        node.status = 'interrupted'
        spin = node.spin

        def competing_request():
            spin()
            if len(node.actions) == 2:
                node.reply(joint(name=['rejected'], stamp=node.get_clock().now().nanoseconds))

        node.spin = competing_request
        self.assertRaisesRegex(RuntimeError, 'interrupted', node.grip_and_hold)
        self.assertEqual(len(node.actions), 3)
        self.assertFalse(node.actions[-1].position or node.actions[-1].effort)
        self.assertEqual(node._reply.name, ['cancelled'])

    def test_rejected_foreign_request_does_not_block_hold_cancellation(self):
        node = Cell()
        node.open71()
        node.grip_and_hold()
        node.reply(joint(name=['rejected'], stamp=node.get_clock().now().nanoseconds))
        node.check_hold(in_band=True)
        node.stop_adjustment()
        self.assertEqual(node._hold_error, 'cancelled')
        self.assertEqual(len(node.actions), 3)

    def test_invalid_hold_still_waits_for_driver_cancellation(self):
        node = Cell()
        node.open71()
        node.grip_and_hold()
        node.reply(joint(name=['holding'], stamp=node._trial_request, position=[.036], effort=[22.]))
        self.assertRaises(RuntimeError, node.check_hold)
        node.stop_adjustment()
        self.assertEqual(node._hold_error, 'cancelled')
        self.assertRaises(RuntimeError, node.check_hold)

    def test_cancel_only(self):
        node = Cell()
        node.open71()
        node.status = 'interrupted'
        self.assertRaisesRegex(RuntimeError, 'interrupted', node.grip_and_hold)
        self.assertEqual(len(node.actions), 3)
        stop = node.actions[2]
        self.assertFalse(stop.position or stop.effort)
        self.assertGreater(stop.header.stamp, node.actions[1].header.stamp)
        self.assertRaises(RuntimeError, node.check_hold)

    def test_bad_message_cancels(self):
        node = Cell()
        node.open71()
        node.status = 'unknown'
        self.assertRaisesRegex(RuntimeError, '응답 형식 오류', node.grip_and_hold)
        self.assertEqual(len(node.actions), 3)
        self.assertFalse(node.actions[2].effort or node.actions[2].position)
        self.assertRaises(RuntimeError, node.check_hold)

    def test_stale_or_changed_after_stop(self):
        for reason in ('stale', 'command', 'trial', 'open'):
            with self.subTest(reason=reason):
                node = Cell()
                node.open71()
                node.grip_and_hold()
                if reason == 'stale':
                    node.fault = True
                elif reason == 'command':
                    node.sent.header.stamp += 1
                elif reason == 'trial':
                    node.reply(joint(name=['closing'], stamp=node.clock + 1))
                else:
                    node.sample(.071)
                self.assertRaises(RuntimeError, node.check_hold)
                self.assertEqual(len(node.actions), 2)


if __name__ == '__main__':
    unittest.main()
