"""Run only inside the isolated Humble test container, with no CAN devices."""
import math
import os
import select
import socket
import tempfile
import time
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

if set(os.listdir('/sys/class/net')) != {'lo'}:
    raise RuntimeError('Run in a --network none test container only')

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from action_msgs.msg import GoalStatus, GoalStatusArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, String, UInt8
from std_srvs.srv import SetBool, Trigger
from PyQt5.QtWidgets import QApplication
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from g2_startup import StartupPanel, JOINTS, DIAGNOSTICS, HoldWindow
from g2_effort import GripStop
from power_on import FRESH_START


class HoldTest(unittest.TestCase):
    def test_independent_measurements(self):
        h = HoldWindow()
        for i in range(151):
            t = (i+1)*20_000_000
            h.observe(t, .050)
            h.observe(t, .050)
        self.assertEqual(h.count, 151)
        self.assertEqual(h.max_gap, 20_000_000)
        h.observe(t+101_000_000, .051)
        self.assertEqual(h.count, 152)
        self.assertEqual(h.max_gap, 101_000_000)
        self.assertAlmostEqual(h.spread_mm, 1.)
        self.assertFalse(hasattr(h, 'stable'))


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(domain_id=93)
        cls.app = QApplication([])

    @classmethod
    def tearDownClass(cls):
        rclpy.try_shutdown()

    def setUp(self):
        self.node = Node('g2_test_fixture')
        self.panel = StartupPanel()
        self.panel.timer.stop()
        self.cmd = []
        self.enabled = False
        self.motor_override = None
        self.g2_fault = ''
        self.confirm_success = True
        self.confirm_requests = 0
        self.actual = self.target = .071
        self.requests = []
        self.normal = True
        self.arm_on = True
        self.arm_success = True
        self.arm_requests = []
        self.pause_arm_status = False
        self.pause_motor_status = False
        self.arm_commands = []
        self.joint_positions = None
        self.joint4 = 1.9
        self.joint7 = .5
        self.arm_diagnostics = {}
        self.reports = []
        self.node.create_subscription(DiagnosticArray, DIAGNOSTICS, self.reports.append, 1)
        self.feed = True
        self.sim_speed, self.sim_effort = .005, -3.22
        self.hold = False
        self.arm_offset = 0.
        self.pending_send = False
        self.sent = self.node.create_publisher(JointState, '/airbot/gripper/command_sent', 1)
        self.state = self.node.create_publisher(JointState, '/airbot/gripper/joint_states', 1)
        self.active = self.node.create_publisher(Bool, '/airbot/gripper/enabled', 1)
        self.g2_motor = self.node.create_publisher(UInt8, '/airbot/gripper/motor_status', 1)
        self.g2_status = self.node.create_publisher(String, '/airbot/gripper/status', 1)
        self.arm = self.node.create_publisher(JointState, '/feedback/joint_states', 1)
        self.diag = self.node.create_publisher(DiagnosticArray, '/feedback/arm_status', 1)
        self.motors = self.node.create_publisher(DiagnosticArray, '/feedback/motor_status', 1)
        self.node.create_service(SetBool, '/enable_agx_arm', self.enable_arm)
        self.node.create_subscription(JointState, '/control/joint_states', self.arm_commands.append, 1)
        self.node.create_service(SetBool, '/airbot/gripper/set_enabled', self.enable)
        self.node.create_service(Trigger, '/airbot/gripper/confirm_off', self.confirm_off)
        self.node.create_subscription(JointState, '/airbot/gripper/command', self.command, 1)
        self.tf = TransformBroadcaster(self.node)
        self.pump(1.4)
        self.assertEqual((self.requests, self.cmd), ([], []))
        self.assertTrue(self.panel.start.isEnabled(), self.panel.details.text())
        self.assertIn('902.5', self.panel.pose.text())

    def tearDown(self):
        if getattr(self.panel, 'power', None) is not None:
            self.panel.power.close()
        self.panel.node.destroy_node()
        self.panel.deleteLater()
        self.node.destroy_node()

    def enable_arm(self, req, reply):
        self.arm_requests.append(req.data)
        reply.success = self.arm_success
        if self.arm_success:
            self.arm_on = req.data
        return reply

    def confirm_off(self, req, reply):
        self.confirm_requests += 1
        reply.success = self.confirm_success
        if self.confirm_success:
            self.motor_override = 0
            self.g2_fault = ''
            reply.message = 'G2 OFF confirmed'
        else:
            reply.message = 'G2 OFF unconfirmed'
        return reply

    def enable(self, req, reply):
        self.requests.append(req.data)
        self.enabled = req.data
        self.target = self.actual
        reply.success = True
        return reply

    def command(self, msg):
        self.cmd.append(msg.position[0])
        self.target = self.cmd[-1]
        self.pending_send = True

    def pump(self, duration, until=None):
        start = last = time.monotonic()
        while time.monotonic()-start < duration:
            now = time.monotonic()
            dt = now-last
            last = now
            stamp = self.node.get_clock().now().to_msg()
            angles = self.joint_positions or [1.4, -.2, -1.3, self.joint4, .4, .43, self.joint7]
            arm = JointState(name=list(JOINTS), position=[x+self.arm_offset for x in angles])
            arm.header.stamp = stamp
            self.arm.publish(arm)
            code = '3' if not self.normal else ('0' if self.arm_on else '6')
            status = {'0': 'NORMAL(0x0)', '3': 'SINGULARITY_POINT(0x3)',
                      '6': 'JOINT_BRAKE_NOT_RELEASED(0x6)'}[code]
            fields = dict(ctrl_mode='1', teach_status='0', arm_status=code, err_status='0',
                          motion_status='1' if self.arm_offset else '0')
            fields.update(self.arm_diagnostics)
            d = DiagnosticArray(status=[DiagnosticStatus(
                name='arm', message='arm_status='+status+', err_status=0',
                level=DiagnosticStatus.OK if code == '0' else DiagnosticStatus.ERROR,
                values=[KeyValue(key=k, value=v) for k, v in fields.items()])])
            d.header.stamp = stamp
            if not self.pause_arm_status:
                self.diag.publish(d)
            motors = DiagnosticArray(status=[
                DiagnosticStatus(name=j, level=DiagnosticStatus.OK,
                                 message='enabled' if self.arm_on else 'disabled') for j in JOINTS])
            motors.header.stamp = stamp
            if not self.pause_motor_status:
                self.motors.publish(motors)
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = 'base_link', 'tcp_link'
            tf.header.stamp = stamp
            tf.transform.translation.z = .9025
            tf.transform.rotation.w = 1.
            self.tf.sendTransform(tf)
            self.active.publish(Bool(data=self.enabled))
            motor = int(self.enabled) if self.motor_override is None else self.motor_override
            self.g2_motor.publish(UInt8(data=motor))
            status = 'G2 enabled' if self.enabled else 'G2 feedback OK / disabled'
            if self.g2_fault:
                status += ' | '+self.g2_fault
            self.g2_status.publish(String(data=status))
            if self.feed:
                step = self.sim_speed*dt
                delta = max(-step, min(step, self.target-self.actual)) if self.enabled and not self.hold else 0.
                self.actual += delta
                m = JointState(name=['g2_joint'], position=[self.actual],
                               velocity=[delta/max(dt,1e-6)], effort=[self.sim_effort])
                m.header.stamp = stamp
                self.state.publish(m)
                if self.pending_send and self.actual == self.target:
                    self.sent.publish(m)
                    self.pending_send = False
            for _ in range(4):
                rclpy.spin_once(self.node, timeout_sec=0.)
            self.panel.poll()
            self.app.processEvents()
            if until and until():
                break
            time.sleep(.015)

    def cycle(self, mode, low, seconds):
        self.panel.mode.setCurrentIndex(mode)
        self.panel.start.click()
        self.pump(seconds, lambda: self.panel.finished)
        self.assertTrue(self.panel.finished, self.panel.notice.text())
        self.assertEqual(self.requests, [True])
        self.assertEqual(len(self.cmd), 2)
        self.assertAlmostEqual(self.cmd[0], low)
        self.assertAlmostEqual(self.cmd[1], .071)
        self.assertAlmostEqual(self.actual, .071)
        self.panel.begin()
        self.pump(.15)
        self.assertEqual(len(self.cmd), 2)

    def test_quick(self):
        self.cycle(0, .066, 5.)

    def test_manual_limits_and_held_opening(self):
        self.assertEqual((self.panel.width.minimum(), self.panel.width.maximum()), (3.1, 71.0))
        self.assertEqual((self.panel.slider.minimum(), self.panel.slider.maximum()), (31, 710))
        self.actual = self.target = .07199
        self.pump(.25)
        self.assertFalse(self.panel.start.isEnabled())
        self.panel.motor.click()
        self.pump(1.5, lambda: self.panel.active and self.panel.owns_enable)
        self.assertTrue(self.panel.active and self.panel.owns_enable)
        self.assertEqual((self.panel.measured, self.panel.target), (.07199, .07199))
        for invalid in (0., 3., 71.1, 72., math.nan, math.inf):
            self.panel.change_width(invalid)
        self.pump(.15)
        self.assertEqual(self.cmd, [])
        self.panel.slider.setValue(31)
        self.pump(.35, lambda: len(self.cmd)==1)
        self.panel.width.setValue(71.)
        self.pump(.35, lambda: len(self.cmd)==2)
        self.assertEqual(self.cmd, [.0031, .071])

    def test_no_automatic_correction_of_narrow_start(self):
        self.actual = self.target = .00031
        self.pump(.25)
        self.panel.motor.click()
        self.pump(1.5, lambda: self.panel.active and self.panel.owns_enable)
        self.assertTrue(self.panel.active and self.panel.owns_enable)
        self.assertEqual((self.panel.measured, self.panel.target), (.00031, .00031))
        self.assertFalse(self.panel.start.isEnabled())
        self.assertEqual(self.cmd, [])

    def test_quick_check_limits_after_display_rounding(self):
        for width in (.008, .00801, .071001):
            self.actual = self.target = width
            self.pump(.2)
            self.assertFalse(self.panel.start.isEnabled())
            self.panel.begin()
        self.assertEqual((self.requests, self.cmd), ([], []))
        self.actual = self.target = .0081
        self.pump(.2)
        self.assertTrue(self.panel.start.isEnabled())
        self.assertEqual(self.panel.check_targets(), (.0031, .0081))

    def assert_grip_action(self, action):
        self.assertEqual(self.panel.grip_action, action, self.panel.grip_info.text())
        self.assertEqual(self.panel.grip.isEnabled(), bool(action), self.panel.grip_info.text())

    def wait_grip_action(self, action):
        self.pump(1.5, lambda: self.panel.grip_action == action and
                  self.panel.grip.isEnabled() == bool(action))
        self.assert_grip_action(action)

    def connect_grip(self):
        self.trials = []
        self.trial_sub = self.node.create_subscription(
            JointState, '/airbot/gripper/grip_trial', self.trials.append, 1)
        self.trial_state = self.node.create_publisher(JointState, '/airbot/gripper/grip_trial_state', 10)
        self.pump(1., lambda: self.panel.trial_pub.get_subscription_count() == 1 and
                  self.trial_state.get_subscription_count() == 1)
        self.assertEqual(self.panel.trial_pub.get_subscription_count(), 1)
        self.assertEqual(self.trial_state.get_subscription_count(), 1)

    def enable_for_grip(self):
        self.wait_grip_action('enable')
        self.pump(.25, lambda: self.panel.measured == self.actual)
        held = self.actual
        requests, commands, trials = list(self.requests), list(self.cmd), len(self.trials)
        self.panel.grip.click()
        self.panel.grip.click()  # Same event turn, before the service can respond.
        self.wait_grip_action('open')
        self.pump(.15)
        self.assert_grip_action('open')
        self.assertIn('71 mm', self.panel.grip.text())
        self.assertTrue(self.panel.active and self.panel.owns_enable)
        self.assertEqual((self.actual, self.panel.target), (held, held))
        self.assertEqual(self.requests, requests + [True])
        self.assertEqual((self.cmd, len(self.trials)), (commands, trials))
        self.assertEqual((self.arm_requests, self.arm_commands), ([], []))

    def prepare_grip(self, *, delay_ack=False):
        if delay_ack:
            self.actual = self.target = .070
            self.hold = True
        self.connect_grip()
        self.enable_for_grip()
        self.panel.grip.click()
        self.panel.grip.click()  # Opening must not issue a second target or start closing.
        if delay_ack:
            self.pump(.5, lambda: self.pending_send)
            self.assertTrue(self.pending_send)
            self.assert_grip_action('')
            # Feedback alone at maximum width must not replace command_sent.
            self.pending_send = self.hold = False
            self.actual = self.target
            self.pump(.15)
            self.assert_grip_action('')
            self.panel.grip.click()
            ack = JointState(name=['g2_joint'], position=[.071])
            ack.header.stamp = self.node.get_clock().now().to_msg()
            self.sent.publish(ack)
            self.panel.poll()
            self.assert_grip_action('')
        self.wait_grip_action('close')
        self.pump(.15)
        self.assert_grip_action('close')
        self.assertEqual((self.cmd, self.trials), ([.071], []))

    def grip_reply(self, status, position, effort=None, *, wait=.15):
        if effort is None:
            effort = GripStop.THRESHOLD + .2 if status == 'grip' else GripStop.HOLD_TARGET
        msg = JointState(name=[status], position=[position],
                         effort=[effort] if status in ('grip', 'holding', 'adjusting', 'hold_pending') else [])
        msg.header.stamp = self.trials[0].header.stamp
        self.actual = self.target = position
        self.trial_state.publish(msg)
        self.pump(wait)

    def start_grip(self):
        self.assert_grip_action('close')
        self.assertIn('+18', self.panel.grip.text())
        self.panel.grip.click()
        self.pump(.5, lambda: bool(self.trials))
        self.assertEqual(len(self.trials), 1)
        req = self.trials[0]
        self.assertEqual(list(req.name), ['g2_joint'])
        self.assertEqual((list(req.position), list(req.velocity), list(req.effort)), ([], [], [GripStop.THRESHOLD]))
        self.grip_reply('closing', .070)
        self.assertIn('+18 초과 1회', self.panel.grip_info.text())
        self.assert_grip_action('cancel')

    def test_grip_manual_open_confirm_close_and_hit(self):
        self.prepare_grip(delay_ack=True)
        self.start_grip()
        self.grip_reply('grip', .036)
        self.assertIn('파지 신호', self.panel.grip_info.text())
        self.assert_grip_action('open')
        self.pump(.15)
        self.assertEqual(len(self.trials), 1)
        self.assertEqual(self.cmd, [.071])
        self.panel.grip.click()
        self.pump(.5, lambda: len(self.cmd) == 2)
        self.assertEqual(self.cmd, [.071, .071])
        self.actual = self.target
        self.wait_grip_action('close')
        self.assertEqual(len(self.trials), 1)

    def test_grip_miss_requires_reopening(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('miss', .0031)
        self.assertIn('+18 초과 없음', self.panel.grip_info.text())
        self.assert_grip_action('open')
        self.assertEqual(self.cmd, [.071])

    def test_grip_hold_readout_and_manual_release(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('adjusting', .036, 16.5, wait=.06)
        self.assert_grip_action('cancel')
        self.assertIn('파지 확인 대기', self.panel.grip_info.text())
        self.grip_reply('grip', .036, wait=.06)
        self.assertIn('유지 응답 대기', self.panel.grip_info.text())
        for load in (17., 18., 19.):
            self.grip_reply('holding', .036, load, wait=.06)
            self.assertIn('부하 유지 중', self.panel.grip_info.text())
            self.assertIn(f'{load:+.2f}', self.panel.grip_info.text())
        self.grip_reply('adjusting', .0356, 16.5, wait=.06)
        self.assertIn('부하 보정 중', self.panel.grip_info.text())
        self.assertIn('35.60 mm', self.panel.grip_info.text())
        self.panel.change_width(30.)
        self.pump(.04)
        self.assertIsNotNone(self.panel.hold_seen_at)
        self.assertIn('부하 보정 중', self.panel.grip_info.text())
        self.assertEqual(self.cmd, [.071])
        self.assert_grip_action('open')
        self.assertEqual((self.cmd, len(self.trials), self.arm_commands), ([.071], 1, []))
        self.panel.grip.click()
        self.pump(.5, lambda: len(self.cmd) == 2)
        self.assertEqual(self.cmd, [.071, .071])
        self.grip_reply('holding', .036)
        self.assertIsNone(self.panel.hold_seen_at)
        self.assertNotIn('부하 유지 중', self.panel.grip_info.text())
        self.assertEqual(len(self.trials), 1)

    def test_pending_load_recovery_and_confirmed_open_reset(self):
        self.prepare_grip()
        self.start_grip()
        p = self.panel
        self.grip_reply('grip', .036, wait=.06)
        self.grip_reply('holding', .036, wait=.06)
        self.grip_reply('hold_pending', .036, 14.9, wait=.06)
        self.assertIn('3초', p.grip_info.text())
        self.assertFalse(p.load_holding)
        self.assertIsNotNone(p.hold_seen_at)
        self.grip_reply('holding', .036, wait=.06)
        self.assertTrue(p.load_holding)
        self.grip_reply('hold_pending', .036, 14., wait=.06)
        self.grip_reply('hold_fault', .036, wait=.06)
        self.assertIsNone(p.hold_seen_at)
        self.assertFalse(p.load_holding)
        p.grip.click()
        self.pump(.5, lambda: len(self.cmd) == 2)
        self.assertEqual(p.hold_target, .036)
        self.actual = self.target
        self.wait_grip_action('close')
        self.assertIsNone(p.hold_target)
        self.assertIsNone(p.hold_output)
        self.assertFalse(p.load_holding)
        self.assertEqual((self.cmd, self.arm_commands), ([.071, .071], []))

    def test_grip_hold_fault_is_latched_to_request(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('grip', .036, wait=.06)
        self.grip_reply('holding', .036, wait=.06)
        msg = JointState(name=['hold_fault'])
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.panel.trial_result(msg)
        self.assertIn('부하 유지 중', self.panel.grip_info.text())
        self.grip_reply('hold_fault', .0355, wait=.06)
        failure = self.panel.grip_info.text()
        self.assertIn('자동 재개 없음', failure)
        self.assertIn('파지 확정 이력', failure)
        for state in ('grip', 'adjusting', 'holding'):
            self.grip_reply(state, .036, wait=.06)
            self.assertEqual(self.panel.grip_info.text(), failure)
        self.assert_grip_action('open')
        self.assertEqual((self.cmd, len(self.trials), self.arm_commands), ([.071], 1, []))

    def test_grip_hold_stale_response_clears_readout(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('grip', .036, wait=.06)
        self.grip_reply('holding', .036, wait=.06)
        self.pump(.32)
        self.assertIn('응답 지연', self.panel.grip_info.text())
        self.grip_reply('holding', .036)
        self.assertNotIn('부하 유지 중', self.panel.grip_info.text())
        self.assert_grip_action('open')
        self.assertEqual(self.cmd, [.071])

    def test_grip_hold_rejects_bad_load(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('grip', .036, wait=.06)
        self.grip_reply('adjusting', .0356, 15., wait=.06)
        self.assertIn('부하 보정 중', self.panel.grip_info.text())
        self.grip_reply('holding', .0355, 15., wait=.06)
        self.assertIn('부하 유지 중', self.panel.grip_info.text())
        self.grip_reply('holding', .0355, 14.99, wait=.06)
        self.assertIn('부하 유지 미확인', self.panel.grip_info.text())
        self.grip_reply('holding', .036, GripStop.HOLD_TARGET, wait=.06)
        self.assertNotIn('부하 유지 중', self.panel.grip_info.text())
        self.assertEqual((self.cmd, self.arm_commands), ([.071], []))

    def test_grip_hold_camera_fault_after_reservation_release(self):
        self.connect_grip()
        self.enable_for_grip()
        p = self.panel
        old = JointState(name=['closing'])
        old.header.stamp = self.node.get_clock().now().to_msg()
        self.assertTrue(p.reserve_cycle(SetBool.Request(data=True), SetBool.Response()).success)
        p.trial_result(old)
        self.assertFalse(p.external_closing)
        # Model the independent pick client's responses, never a panel click.
        now = self.node.get_clock().now().to_msg()

        def reply(state, effort=GripStop.HOLD_TARGET):
            msg = JointState(name=[state], position=[.036], effort=[effort])
            msg.header.stamp = now
            self.trial_state.publish(msg)
            self.pump(.06)

        reply('grip', 18.2)
        self.assertIsNone(p.hold_seen_at)
        reply('closing')
        self.assertTrue(p.external_closing)
        reply('grip', 18.2)
        reply('holding')
        self.assertIn('부하 유지 중', p.grip_info.text())
        self.assert_grip_action('')
        self.assertEqual(p.phase, '')
        self.assertTrue(p.reserve_cycle(SetBool.Request(data=False), SetBool.Response()).success)
        # The child GUI is gone, the driver still owns the original trial.
        reply('adjusting', 16.5)
        self.assertIn('보정 중', p.grip_info.text())
        self.assert_grip_action('open')
        reply('hold_fault', 0.)
        self.assertIn('자동 재개 없음', p.grip_info.text())
        self.assertEqual(p.failed_pick_ns, 0)  # The camera reservation already ended.
        reply('holding')
        self.assertIn('부하 유지 미확인', p.grip_info.text())
        self.assert_grip_action('open')
        self.assertEqual((self.cmd, self.trials, self.arm_commands), ([], [], []))

    def fixed_camera_reply(self):
        p = self.panel
        self.assertTrue(p.reserve_cycle(SetBool.Request(data=True), SetBool.Response()).success)
        stamp = self.node.get_clock().now().to_msg()

        def reply(event, load=17.76, target=.04056):
            msg = JointState(name=[event], position=[target], effort=[load])
            msg.header.stamp = stamp
            self.trial_state.publish(msg)
            self.pump(.06)

        reply('fixed')
        self.assertIsNone(p.hold_seen_at)
        reply('closing')
        self.assertTrue(p.external_closing)
        self.assertNotIn('+18', p.grip_info.text())
        # A rigid 72 mm cylinder can stop the tips 5 mm short of the 67 mm target.
        self.actual = self.target = .04556
        reply('fixed')
        self.assertTrue(p.fixed_command)
        self.assertFalse(p.load_holding)
        self.assertAlmostEqual(p.measured, .04556)
        self.assertAlmostEqual(p.hold_output, .04056)
        self.assertIn('고정 개도 40.56 mm', p.grip_info.text())
        return reply

    def test_fixed_camera_command_is_not_a_load_hold(self):
        self.connect_grip()
        self.enable_for_grip()
        p = self.panel
        reply = self.fixed_camera_reply()
        self.assertTrue(p.reserve_cycle(SetBool.Request(data=False), SetBool.Response()).success)
        for load in (2.4, 0., 18.1):
            reply('fixed', load)
            self.assertIn('파지 명령 완료', p.grip_info.text())
            self.assertNotIn('파지 확정', p.grip_info.text())
            self.assertFalse(p.load_holding)
            self.assert_grip_action('open')
        self.assertEqual((self.cmd, self.trials, self.arm_commands), ([], [], []))
        self.sim_speed = .25
        p.grip.click()
        reply('fixed')
        self.wait_grip_action('close')
        self.assertFalse(p.fixed_command)
        self.assertIsNone(p.hold_seen_at)
        self.assertEqual((self.cmd, self.trials, self.arm_commands), ([.071], [], []))

    def test_fixed_camera_command_end_and_late_reports(self):
        self.connect_grip()
        self.enable_for_grip()
        p = self.panel
        for event, label in [('cancelled', '명령 종료'), ('fault', 'G2 오류'),
                             ('fixed', '응답 확인 필요'), ('timeout', '응답 지연')]:
            with self.subTest(event=event):
                reply = self.fixed_camera_reply()
                if event == 'timeout':
                    self.pump(.35)
                else:
                    reply(event, target=.041)
                self.assertIn(label, p.grip_info.text())
                self.assertIsNone(p.hold_seen_at)
                self.assertFalse(p.fixed_command)
                self.assertEqual(p.failed_pick_ns, 0)
                reply('fixed')
                self.assertIn(label, p.grip_info.text())
                self.assertTrue(p.reserve_cycle(SetBool.Request(data=False), SetBool.Response()).success)
        self.assertEqual((self.cmd, self.trials, self.arm_commands), ([], [], []))

    def test_grip_hold_loses_enable_and_drops_late_replies(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('grip', .036, wait=.06)
        self.grip_reply('holding', .036, wait=.06)
        self.enabled = False
        self.wait_grip_action('enable')
        self.grip_reply('holding', .036)
        self.assertIn('G2 비활성', self.panel.grip_info.text())
        self.assertIsNone(self.panel.hold_seen_at)
        self.assertEqual((self.requests, self.cmd), ([True], [.071]))

    def test_grip_invalid_hold_is_not_a_hit(self):
        self.prepare_grip()
        self.start_grip()
        self.grip_reply('grip', .003)
        self.assertIn('파지 미확인', self.panel.grip_info.text())
        self.assertEqual(self.cmd, [.071])

    def test_grip_cancel_uses_original_trial_stamp(self):
        self.prepare_grip()
        self.start_grip()
        self.panel.grip.click()
        self.panel.grip.click()
        self.pump(.5, lambda: len(self.trials) == 2)
        self.assert_grip_action('')
        self.pump(.15)
        self.assertEqual(len(self.trials), 2)
        cancel = self.trials[1]
        self.assertEqual(list(cancel.name), ['g2_joint'])
        self.assertFalse(cancel.position or cancel.velocity or cancel.effort)
        self.grip_reply('cancelled', .060)
        self.assert_grip_action('open')
        self.assertEqual(self.cmd, [.071])

    def test_grip_blocks_close_on_arm_motion_or_g2_fault(self):
        self.prepare_grip()
        self.arm_offset = .01
        self.pump(.2)
        self.assert_grip_action('')
        self.panel.grip.click()
        self.arm_offset = 0.
        self.g2_fault = 'G2 PVT write rejected'
        self.pump(.2)
        self.assert_grip_action('')
        self.panel.grip.click()
        self.pump(.15)
        self.assertEqual((self.cmd, self.trials, self.arm_commands), ([.071], [], []))

    def test_grip_cancel_on_arm_motion_and_ignore_late_hit(self):
        self.prepare_grip()
        self.start_grip()
        self.arm_offset = .01
        self.pump(.5, lambda: len(self.trials) == 2)
        self.assertEqual(len(self.trials), 2)
        self.assertFalse(self.trials[1].effort)
        self.grip_reply('grip', .030)
        self.grip_reply('holding', .030)
        self.assertNotIn('파지 신호', self.panel.grip_info.text())
        self.assertEqual(self.panel.phase, 'trial_cancel')
        self.assertIsNone(self.panel.hold_seen_at)
        self.assert_grip_action('')
        self.grip_reply('cancelled', .030)
        self.assertEqual(self.panel.phase, '')
        self.assertIn('닫기 취소', self.panel.grip_info.text())
        self.assertEqual((self.cmd, self.arm_commands), ([.071], []))

    def test_grip_overshoot_and_subthreshold_are_not_a_stop(self):
        self.prepare_grip()
        # Actual width can be slightly above the maximum command after opening.
        self.actual = self.target = .0710821
        self.pump(.2)
        self.assertAlmostEqual(self.panel.measured, .0710821)
        self.panel.effort = 16.99
        self.start_grip()
        self.grip_reply('grip', .034, effort=18.)
        self.assertIn('파지 미확인', self.panel.grip_info.text())
        self.assertIsNone(self.panel.hold_seen_at)
        self.assertEqual(self.cmd, [.071])

    def test_grip_preloaded_does_not_close(self):
        self.prepare_grip()
        self.panel.effort = 17.
        self.panel.grip.click()
        self.pump(.15)
        self.assertNotEqual(self.panel.grip_action, 'close')
        self.assertFalse(self.trials)

    def test_grip_requires_arm_and_both_driver_connections(self):
        self.assert_grip_action('')
        self.arm_on = False
        self.connect_grip()
        self.pump(.2)
        self.assert_grip_action('')
        self.panel.grip.click()
        self.arm_on = True
        self.wait_grip_action('enable')
        self.node.destroy_publisher(self.trial_state)
        self.wait_grip_action('')
        self.panel.grip.click()
        self.trial_state = self.node.create_publisher(JointState, '/airbot/gripper/grip_trial_state', 10)
        self.wait_grip_action('enable')
        self.node.destroy_subscription(self.trial_sub)
        self.wait_grip_action('')
        self.panel.grip.click()
        self.pump(.15)
        self.assert_no_control(0)
        self.assertFalse(self.trials)

    def test_grip_normal_off_waits_for_click_and_only_holds_current_width(self):
        self.actual = self.target = .00031
        self.connect_grip()
        self.pump(.35)
        self.assert_grip_action('enable')
        self.assert_no_control(0)
        self.enable_for_grip()
        self.assertEqual((self.requests, self.cmd, self.trials), ([True], [], []))

    def test_grip_off_with_driver_fault_requires_explicit_recovery(self):
        self.g2_fault = 'G2 PVT write rejected'
        self.connect_grip()
        self.pump(.25)
        self.assert_grip_action('')
        self.panel.grip.click()
        self.pump(.15)
        self.assert_no_control(0)
        self.assertTrue(self.panel.recover.isEnabled())
        self.panel.recover.click()
        self.pump(.4)
        self.assert_no_control(1)
        self.assert_grip_action('enable')
        self.motor_override = None
        self.enable_for_grip()
        self.assertEqual((self.requests, self.cmd, self.trials), ([True], [], []))

    def test_grip_off_during_close_discards_old_action_and_late_result(self):
        self.prepare_grip()
        self.start_grip()
        self.panel.grip.pressed.emit()  # Pressed as cancel, released after OFF.
        self.enabled = False
        self.wait_grip_action('enable')
        self.panel.grip.clicked.emit(False)
        self.grip_reply('grip', .070)
        self.assertNotIn('파지 신호', self.panel.grip_info.text())
        self.assert_grip_action('enable')
        self.assertEqual((self.requests, self.cmd, len(self.trials)), ([True], [.071], 1))
        self.enable_for_grip()
        self.grip_reply('grip', .070)
        self.assertNotIn('파지 신호', self.panel.grip_info.text())
        self.assert_grip_action('open')
        self.assertEqual((self.requests, self.cmd, len(self.trials)), ([True, True], [.071], 1))

    def assert_no_control(self, confirms):
        self.assertEqual(self.confirm_requests, confirms)
        self.assertEqual((self.arm_requests, self.arm_commands, self.requests, self.cmd),
                         ([], [], [], []))

    def mismatch(self):
        self.motor_override = 1
        self.g2_fault = 'G2 PVT write failed'
        self.pump(.4)
        self.assertFalse(self.panel.start.isEnabled())
        self.assertFalse(self.panel.motor.isEnabled())
        self.panel.start.click()
        self.panel.motor.click()
        self.pump(.1)
        self.assert_no_control(0)

    def test_recover_confirms_off_then_waits_for_manual_quick(self):
        self.mismatch()
        self.assertTrue(self.panel.recover.isEnabled())
        self.panel.recover.click()
        self.panel.recover.click()
        self.pump(.6)
        self.assert_no_control(1)
        self.assertEqual((self.motor_override, self.g2_fault), (0, ''))
        self.assertFalse(self.panel.phase)
        self.assertFalse(self.panel.active or self.panel.owns_enable)
        self.assertTrue(self.panel.start.isEnabled(), self.panel.details.text())
        self.assertTrue(self.panel.motor.isEnabled())
        self.motor_override = None  # Subsequent motor reports follow the simulated drive.
        self.cycle(0, .066, 5.)
        self.assertEqual((self.confirm_requests, self.arm_requests, self.arm_commands), (1, [], []))

    def test_recover_refused_stays_locked(self):
        self.confirm_success = False
        self.mismatch()
        self.panel.recover.click()
        self.pump(.6)
        self.assert_no_control(1)
        self.assertFalse(self.panel.start.isEnabled())
        self.assertFalse(self.panel.motor.isEnabled())

    def test_recover_unknown_motor_sends_nothing(self):
        self.motor_override = 255
        self.pump(.4)
        for control in (self.panel.start, self.panel.motor, self.panel.recover):
            self.assertFalse(control.isEnabled())
            control.click()
        self.pump(.25)
        self.assert_no_control(0)

    def test_negative_endpoint_displays_motor_and_excludes_motion(self):
        self.feed = False
        self.g2_fault = 'width outside 0-72 mm: -0.010660 mm | G2 measured width out of range'
        self.pump(.6)
        for state, label in ((0, 'OFF'), (1, 'ON'), (255, '미확인')):
            self.motor_override = state
            self.pump(.2)
            self.assertIn(label, self.panel.telemetry.text())
            self.assertIn('-0.010660 mm', self.panel.telemetry.text())
            self.assertFalse(self.panel.live_feedback(time.monotonic()))
            for control in (self.panel.start, self.panel.motor, self.panel.recover):
                self.assertFalse(control.isEnabled())
                control.click()
            self.assert_no_control(0)
        self.g2_fault = ''
        self.pump(.2)
        self.assertNotIn('-0.010660', self.panel.telemetry.text())

    def setup_power(self, *, arm_success=True, valid=True):
        from grasp_model import build_model
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene, GetStateValidity
        from power_on import PowerOn

        self.arm_on = False
        self.arm_success = arm_success
        self.actual = self.target = .0326
        self.validations = []
        self.heartbeats = []

        def validate(req, reply):
            self.validations.append(req.robot_state.joint_state)
            reply.valid = valid
            if getattr(self, 'colliding_finger', False):
                # Inside the sweep, clear at both endpoints and the initial pose.
                q = req.robot_state.joint_state.position[-1]
                reply.valid = not .020 < q < .024
            if self.pick_model is not None:
                reply.contacts = self.pick_contacts(req.robot_state.joint_state.position[-1])
                reply.valid = not reply.contacts
            return reply

        self.obstacles = ['field_worktable', 'field_supply', 'field_nero_overhead_rail']
        self.attached = []
        self.pick_model = None

        def world(req, reply):
            reply.scene.world.collision_objects = [CollisionObject(id=k) for k in self.obstacles]
            if self.pick_model is not None:
                part = self.pick_model
                if not req.components.components & PlanningSceneComponents.WORLD_OBJECT_GEOMETRY:
                    part = CollisionObject(id=part.id)
                reply.scene.world.collision_objects.append(part)
            if req.components.components & PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS:
                reply.scene.robot_state.attached_collision_objects = [
                    AttachedCollisionObject(object=CollisionObject(id=k)) for k in self.attached]
            return reply

        self.node.create_service(GetPlanningScene, '/get_planning_scene', world)
        self.node.create_service(GetStateValidity, '/check_state_validity', validate)
        self.node.create_subscription(Empty, '/airbot/gripper/heartbeat', self.heartbeats.append, 1)
        desc = self.node.create_publisher(String, '/robot_description',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        desc.publish(String(data=ET.tostring(build_model(jaw_travel=.036), encoding='unicode')))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, 'power.sock')
        self.panel.power = PowerOn(self.panel, path=self.path)
        self.pump(.8)
        self.assertEqual((self.arm_requests, self.requests, self.cmd, self.arm_commands),
                         ([], [], [], []))

    def power_request(self, command, expected):
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(command)
            self.pump(3., lambda: bool(select.select([client], [], [], 0)[0]))
            client.settimeout(.1)
            result = client.recv(4096)
        self.assertTrue(result.startswith(expected), result)
        self.assertEqual(result == FRESH_START.encode(), expected == FRESH_START.encode(), result)
        self.pump(.25)
        self.assertEqual((self.arm_commands, self.cmd), ([], []))
        return result

    def test_power_check_only(self):
        self.setup_power()
        self.power_request(b'status', b'OK ')
        self.power_request(b'check', b'OK ')
        self.assertEqual((self.arm_requests, self.requests), ([], []))

    def setup_console(self):
        self.arm_diagnostics = dict(joint_angle_limit='[0,0,0,0,0,0,0]',
                                    communication_status_joint='[0,0,0,0,0,0,0]')
        self.setup_power()
        self.assertFalse(self.panel.isVisible())

    def test_console_separate_power_sequence(self):
        self.setup_console()
        self.power_request(b'g2-on', b'BLOCK ')
        self.power_request(b'arm-on', b'OK NERO 7/7')
        self.assertEqual((self.arm_requests, self.requests), ([True], []))
        self.power_request(b'arm-on', b'BLOCK ')
        self.power_request(b'g2-on', b'OK NERO 7/7')
        self.assertTrue(self.heartbeats)
        self.assertTrue(self.panel.owns_enable)
        self.power_request(b'arm-off', b'BLOCK ')
        self.power_request(b'g2-off', b'OK G2 ')
        self.assertFalse(self.enabled or self.panel.owns_enable)
        self.assertTrue(self.arm_on)
        self.power_request(b'arm-off', b'OK NERO 0/7')
        self.assertEqual((self.arm_requests, self.requests), ([True, False], [True, False]))

    def test_console_recover_does_not_restart(self):
        self.setup_console()
        self.mismatch()
        self.power_request(b'arm-on', b'BLOCK ')
        self.power_request(b'g2-off', b'BLOCK ')
        self.power_request(b'g2-recover', b'OK G2 ')
        self.assert_no_control(1)
        self.assertEqual((self.panel.g2_motor, self.panel.active), (0, False))
        self.power_request(b'g2-recover', b'BLOCK ')
        self.assert_no_control(1)

    def test_console_no_recovery_unknown_or_busy(self):
        self.setup_console()
        self.mismatch()
        self.panel.power.busy_goals.add('/execute_trajectory')
        self.power_request(b'g2-recover', b'BLOCK ')
        self.panel.power.busy_goals.clear()
        self.motor_override = 255
        self.pump(.2)
        self.power_request(b'g2-recover', b'BLOCK ')
        self.assert_no_control(0)
        self.motor_override = 1
        self.confirm_success = False
        self.pump(.2)
        self.power_request(b'g2-recover', b'BLOCK ')
        self.assert_no_control(1)

    def test_console_off_requires_motor_confirmation(self):
        self.setup_console()
        self.power_request(b'on', FRESH_START.encode())
        self.motor_override = 1
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(b'g2-off')
            self.pump(.8)
            self.assertFalse(select.select([client], [], [], 0)[0])
            self.panel.power.deadline = time.monotonic()
            self.pump(.1)
            client.settimeout(.2)
            self.assertTrue(client.recv(4096).startswith(b'BLOCK '))
        self.assertEqual((self.arm_requests, self.requests, self.cmd), ([True], [True, False], []))

    def test_console_manual_grip_requires_live_hold(self):
        self.setup_console()
        self.connect_grip()
        self.power_request(b'on', FRESH_START.encode())
        self.sim_speed = .12
        self.power_request(b'g2-grip', b'BLOCK ')
        self.assertEqual(self.trials, [])
        self.colliding_finger = True
        self.power_request(b'g2-open', b'BLOCK ')
        self.colliding_finger = False
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(b'g2-open')
            self.stroke_reply(client, b'OK G2 ')
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(b'g2-grip')
            self.pump(2.5, lambda: bool(self.trials))
            self.assertEqual(len(self.trials), 1)
            self.grip_reply('grip', .045, 18.7, wait=.06)
            self.assertFalse(select.select([client], [], [], 0)[0])
            self.grip_reply('adjusting', .045, 16.5, wait=.06)
            self.assertFalse(select.select([client], [], [], 0)[0])
            self.grip_reply('hold_pending', .045, 14., wait=.06)
            self.assertFalse(select.select([client], [], [], 0)[0])
            self.grip_reply('holding', .045, GripStop.HOLD_TARGET, wait=.1)
            client.settimeout(.2)
            self.assertTrue(client.recv(4096).startswith(b'OK G2 '))
        self.assertEqual((self.requests, self.cmd, self.arm_commands), ([True], [.071], []))

    def pick_contacts(self, q):
        from moveit_msgs.msg import ContactInformation as Contact
        first, second = 'nero_g2_finger_1', 'nero_g2_finger_2'
        part = self.pick_model.id
        # Either order is possible. Initial overlap decreases with jaw travel.
        travel = q - self.contact_stroke / 2
        depth = .00277 - travel
        if .0002 < travel < .0015:
            # The sampled CAD triangles can switch while the jaws separate.
            depth = .002770008
        if self.interference == 'never_clear':
            depth = .00277
        contacts = []
        if depth > 0.:
            contacts = [
                Contact(contact_body_1=first, body_type_1=Contact.ROBOT_LINK,
                        contact_body_2=part, body_type_2=Contact.WORLD_OBJECT, depth=depth),
                Contact(contact_body_1=part, body_type_1=Contact.WORLD_OBJECT,
                        contact_body_2=second, body_type_2=Contact.ROBOT_LINK, depth=depth)]
        if self.interference == 'other' or (self.interference == 'recontact' and .006 < travel < .008):
            body = 'field_worktable' if self.interference == 'other' else part
            contacts.append(Contact(contact_body_1=first, body_type_1=Contact.ROBOT_LINK,
                                    contact_body_2=body, body_type_2=Contact.WORLD_OBJECT, depth=.0002))
        if self.interference == 'attached_body' and contacts:
            contacts[0].body_type_2 = Contact.ROBOT_ATTACHED
        if self.interference == 'palm' and contacts:
            contacts[0].contact_body_1 = 'tcp_link'
        return contacts

    def setup_release(self):
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import SolidPrimitive
        self.setup_console()
        self.connect_grip()
        self.power_request(b'on', FRESH_START.encode())
        self.sim_speed = .12
        self.contact_stroke = .04144
        self.actual = self.target = self.contact_stroke
        self.interference = None
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = -.04, -.3982, .055
        pose.orientation.w = 1.
        cylinder = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[.11, .036])
        self.pick_model = CollisionObject(id='field_d435i_pick', primitives=[cylinder], primitive_poses=[pose])
        self.pick_model.header.frame_id = 'base_link'
        self.pick_model.pose.orientation.w = 1.
        self.pump(.2)

    def camera_hold_fault(self):
        p = self.panel
        self.assertTrue(p.reserve_cycle(SetBool.Request(data=True), SetBool.Response()).success)
        stamp = self.node.get_clock().now().to_msg()
        for event, load in [('closing', 1.), ('grip', 18.7), ('hold_fault', 14.9)]:
            msg = JointState(name=[event], position=[self.contact_stroke], effort=[load])
            msg.header.stamp = stamp
            self.sim_effort = load
            self.trial_state.publish(msg)
            self.pump(.06)
            if event != 'hold_fault':
                self.assertEqual(p.failed_pick_ns, 0)
        self.assertEqual(p.failed_pick_ns, stamp.sec*10**9 + stamp.nanosec)
        self.assertEqual(p.failed_pick_ns, p.trial_ns)
        self.assertTrue(p.reserve_cycle(SetBool.Request(data=False), SetBool.Response()).success)
        self.assertFalse(p.cycle_active)
        self.assertGreater(p.failed_pick_ns, 0)
        self.assertEqual((self.cmd, self.arm_commands, self.trials), ([], [], []))

    def test_console_release_after_camera_hold_fault_once(self):
        self.setup_release()
        self.power_request(b'check-release', b'BLOCK ')
        self.camera_hold_fault()
        for command in (b'check', b'g2-open', b'g2-release'):
            self.power_request(command, b'BLOCK ')
        self.validations.clear()
        self.power_request(b'check-release', 'OK 복구 개방 점검 완료'.encode())
        self.assertAlmostEqual(min(q.position[-1] for q in self.validations), self.contact_stroke/2)
        self.assertAlmostEqual(max(q.position[-1] for q in self.validations), .071/2)
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(b'g2-release')
            self.stroke_reply(client, b'OK G2 ')
        self.assertEqual((self.cmd, self.trials, self.panel.failed_pick_ns), ([.071], [], 0))
        self.cmd.clear()
        self.power_request(b'g2-release', b'BLOCK ')

    def test_console_release_rejects_other_or_persistent_contacts(self):
        self.setup_release()
        self.camera_hold_fault()
        self.attached.append('carried')
        self.power_request(b'check-release', b'BLOCK ')
        self.attached.clear()
        for reason in ('other', 'palm', 'attached_body', 'recontact', 'never_clear'):
            with self.subTest(reason=reason):
                self.interference = reason
                self.power_request(b'check-release', b'BLOCK ')
        self.interference = None
        self.power_request(b'check-release', 'OK 복구 개방 점검 완료'.encode())
        self.interference = 'recontact'
        self.power_request(b'g2-release', b'BLOCK ')

    def test_console_release_rechecks_object_before_open(self):
        self.setup_release()
        self.camera_hold_fault()
        self.power_request(b'check-release', 'OK 복구 개방 점검 완료'.encode())
        self.pick_model.primitive_poses[0].position.x += .01
        self.power_request(b'g2-release', b'BLOCK ')

    def test_power_mismatch_never_enables_arm_or_gripper(self):
        self.setup_power()
        self.mismatch()
        for command in (b'status', b'check', b'on'):
            with self.subTest(command=command):
                self.power_request(command, b'BLOCK ')
                self.assert_no_control(0)
        self.assertFalse(self.arm_on)
        self.assertTrue(self.panel.recover.isEnabled())
        self.panel.recover.click()
        self.pump(.6)
        self.power_request(b'check', b'OK ')
        self.assert_no_control(1)
        self.assertFalse(self.panel.start.isEnabled())

    def test_no_recovery_during_trajectory(self):
        self.arm_offset = .01
        self.mismatch()
        self.assertFalse(self.panel.recover.isEnabled())
        self.panel.recover.click()
        self.pump(.25)
        self.assert_no_control(0)

    def test_power_no_world(self):
        self.setup_power()
        self.obstacles.clear()
        self.power_request(b'on', b'WAIT ')
        self.assertEqual((self.arm_requests, self.requests), ([], []))

    def test_power_on_holds_actual_width(self):
        self.setup_power()
        self.power_request(b'status', b'OK NERO 0/7')
        self.power_request(b'check', 'OK 점검만 완료 · NERO 0/7, G2 OFF'.encode())
        self.power_request(b'on', FRESH_START.encode())
        self.assertTrue(self.validations)
        self.assertEqual((self.arm_requests, self.requests), ([True], [True]))
        self.assertTrue(self.panel.active and self.panel.owns_enable)
        self.assertFalse(self.panel.phase)
        self.assertAlmostEqual(self.panel.target, .0326)
        self.assertTrue(self.heartbeats)
        self.power_request(b'status', b'OK NERO 7/7')
        self.power_request(b'check', b'OK ')
        self.power_request(b'on', 'OK NERO 7/7 · G2 이미 ON'.encode())
        self.assertEqual((self.arm_requests, self.requests), ([True], [True]))

    def start_stroke(self, command=b'stroke'):
        if command == b'home-stroke':
            self.setup_console()
        else:
            self.setup_power()
        self.power_request(b'on', FRESH_START.encode())
        self.validations.clear()
        self.sim_speed = .12  # Accelerate only the simulated jaw feedback.
        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(client.close)
        client.connect(self.path)
        client.sendall(command)
        return client

    def stroke_reply(self, client, expected):
        self.pump(4., lambda: bool(select.select([client], [], [], 0)[0]))
        self.assertTrue(select.select([client], [], [], 0)[0], self.panel.notice.text())
        reply = client.recv(4096)
        self.assertTrue(reply.startswith(expected), reply)
        if expected == b'OK G2 ':
            self.assertAlmostEqual(self.panel.measured, .071)
        self.pump(.2)
        self.assertIsNone(self.panel.power.peer)
        self.assertEqual((self.arm_requests, self.arm_commands), ([True], []))
        self.assertEqual(self.requests.count(True), 1)

    def test_power_stroke_once_from_measured_width(self):
        with self.start_stroke() as client:
            self.stroke_reply(client, b'OK G2 ')
        self.assertTrue(self.validations, 'Stroke must recheck MoveIt after power-on')
        self.assertEqual((self.requests, self.cmd), ([True], [.0031, .071]))
        self.assertTrue(self.panel.active and self.panel.owns_enable)

    def home_stroke(self):
        import yaml
        from field_runtime import CONFIG
        self.joint_positions = [math.radians(q) for q in yaml.safe_load(CONFIG.read_text())['home_deg']]
        return self.start_stroke(b'home-stroke')

    def test_home_stroke_at_saved_home(self):
        with self.home_stroke() as client:
            self.stroke_reply(client, b'OK G2 ')
        self.assertGreater(len(self.validations), 2)
        self.assertEqual((self.requests, self.cmd), ([True], [.0031, .071]))

    def test_home_stroke_away_rejected_before_sweep(self):
        with self.start_stroke(b'home-stroke') as client:
            self.stroke_reply(client, 'BLOCK 저장 HOME 관절 편차'.encode())
        self.assertEqual((self.validations, self.cmd), ([], []))

    def test_home_stroke_drift_during_scene(self):
        with self.home_stroke() as client:
            self.panel.power.poll(time.monotonic())
            self.assertEqual(self.panel.power.stage, 'scene')
            self.joint_positions[2] += math.radians(2.)
            self.stroke_reply(client, 'BLOCK 저장 HOME 관절 편차'.encode())
        self.assertEqual(self.cmd, [])

    def test_home_stroke_drift_prevents_open(self):
        with self.home_stroke() as client:
            self.pump(1.5, lambda: bool(self.cmd))
            self.assertEqual(self.cmd, [.0031])
            self.joint_positions[0] -= math.radians(2.)
            self.stroke_reply(client, 'BLOCK 저장 HOME 관절 편차'.encode())
        self.assertFalse(self.panel.phase)
        self.assertEqual(self.cmd, [.0031])

    def test_power_stroke_sweep_collision(self):
        with self.start_stroke() as client:
            self.colliding_finger = True
            self.stroke_reply(client, b'BLOCK ')
        self.assertGreater(len(self.validations), 2)
        self.assertEqual(self.cmd, [])

    def test_power_stroke_command_ack_is_not_arrival(self):
        with self.start_stroke() as client:
            self.pump(1.5, lambda: self.cmd and self.actual < .025)
            self.assertEqual(self.cmd, [.0031])
            self.hold = True
            self.assertGreater(self.actual, .0031)
            sent = JointState(name=['g2_joint'], position=[.0031])
            sent.header.stamp = self.node.get_clock().now().to_msg()
            self.sent.publish(sent)
            self.stroke_reply(client, b'BLOCK ')
        self.assertEqual(self.cmd, [.0031])

    def test_power_stroke_blocked_before_any_width_command(self):
        self.setup_power()
        self.power_request(b'stroke', b'BLOCK ')
        self.assert_no_control(0)
        self.power_request(b'on', FRESH_START.encode())
        with self.subTest('pending pick'):
            self.obstacles.append('field_d435i_pick')
            self.power_request(b'stroke', b'BLOCK ')
            self.obstacles.pop()
        with self.subTest('attached object'):
            self.attached.append('held_object')
            self.power_request(b'stroke', b'BLOCK ')
            self.attached.clear()
        with self.subTest('trajectory'):
            self.panel.power.busy_goals.add('/move_action')
            self.power_request(b'stroke', b'BLOCK ')
            self.panel.power.busy_goals.clear()
        with self.subTest('holding'), patch.object(self.panel, 'trial_connected', return_value=True):
            with patch.multiple(self.panel, hold_target=self.actual, hold_output=self.actual,
                                hold_seen_at=time.monotonic()):
                self.power_request(b'stroke', b'BLOCK ')
        for width in (.0031, .0030):
            with self.subTest(width=width):
                self.actual = self.target = width
                self.pump(.15)
                self.power_request(b'stroke', b'BLOCK ')
        self.assertEqual((self.arm_requests, self.requests, self.cmd), ([True], [True], []))

    def fail_stroke_while_closing(self, fault):
        with self.start_stroke() as client:
            self.pump(1., lambda: bool(self.cmd))
            self.assertEqual(self.cmd, [.0031])
            if fault == 'feedback':
                self.feed = False
            else:
                self.sim_effort = 20.
            self.stroke_reply(client, b'BLOCK ')
        self.feed, self.sim_effort = True, -3.22
        self.pump(.5)
        self.assertEqual(self.cmd, [.0031])
        self.assertFalse(self.panel.phase)
        self.assertEqual((self.arm_requests, self.arm_commands), ([True], []))

    def test_power_stroke_feedback_loss_does_not_open(self):
        self.fail_stroke_while_closing('feedback')

    def test_power_stroke_contact_does_not_open(self):
        self.fail_stroke_while_closing('contact')

    def test_power_stroke_disconnect_during_recheck(self):
        with self.start_stroke():
            # Accept the request but do not service the MoveIt futures yet.
            self.panel.power.poll(time.monotonic())
            self.assertIsNotNone(self.panel.power.peer)
        self.pump(.5)
        self.assertIsNone(self.panel.power.peer)
        self.assertEqual((self.arm_requests, self.arm_commands, self.requests, self.cmd),
                         ([True], [], [True], []))

    def test_power_stroke_disconnect_before_open(self):
        with self.start_stroke():
            self.pump(1., lambda: bool(self.cmd))
            self.assertEqual(self.cmd, [.0031])
        self.pump(.6)
        self.assertIsNone(self.panel.power.peer)
        self.assertFalse(self.panel.phase)
        self.assertEqual((self.arm_requests, self.arm_commands, self.cmd), ([True], [], [.0031]))
        self.assertEqual(self.requests.count(True), 1)

    def test_power_g2_only_is_not_fresh_start(self):
        self.setup_power()
        self.arm_on = True
        self.pump(.4)
        self.power_request(b'on', 'OK NERO 7/7 · G2 ON'.encode())
        self.assertEqual((self.arm_requests, self.requests), ([], [True]))

    def paused_power(self, command=b'on'):
        self.setup_console()
        if command == b'arm-off':
            self.arm_on = True
            self.pump(.2)
        client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(client.close)
        client.connect(self.path)
        client.sendall(command)
        self.pump(2., lambda: self.panel.power.stage == 'arm')
        self.assertEqual(self.panel.power.stage, 'arm')
        # The AGX service and diagnostic timer share one executor. Raw joints
        # keep arriving on a separate thread while both diagnostics are paused.
        self.pause_arm_status = self.pause_motor_status = True
        return client

    def power_response(self, client):
        self.pump(2., lambda: bool(select.select([client], [], [], 0)[0]))
        client.settimeout(.1)
        return client.recv(4096).decode()

    def test_power_diagnostic_pause_after_enable(self):
        with self.paused_power() as client:
            self.pump(1.)
            self.assertEqual((self.arm_requests, self.requests, self.cmd), ([True], [], []))
            self.assertEqual(self.panel.power.stage, 'arm')
            self.pause_arm_status = False
            self.pump(.3)
            self.assertEqual(self.requests, [])
            self.pause_motor_status = False
            self.assertEqual(self.power_response(client), FRESH_START)
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[True],[]))

    def test_power_diagnostic_pause_motors_first(self):
        with self.paused_power() as client:
            self.pause_motor_status = False
            self.pump(.45)
            self.assertEqual(self.panel.power.stage, 'arm')
            self.assertEqual(self.requests, [])
            self.pause_arm_status = False
            self.assertEqual(self.power_response(client), FRESH_START)
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[True],[]))

    def test_power_diagnostic_pause_no_recovery(self):
        with self.paused_power() as client:
            self.pump(.5)
            self.assertEqual(self.panel.power.stage, 'arm')
            self.panel.power.deadline = time.monotonic()-1.
            self.assertIn('새 관절·팔 상태·모터 진단 대기',self.power_response(client))
        self.pause_arm_status = self.pause_motor_status = False
        self.pump(.25)
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_diagnostic_pause_brake_persists(self):
        with self.paused_power() as client:
            self.arm_diagnostics['arm_status']='6'
            self.pause_arm_status = self.pause_motor_status = False
            self.pump(.45)
            self.assertEqual(self.panel.power.stage,'arm')
            self.panel.power.deadline = time.monotonic()-1.
            self.assertIn('모터 7/7 · 팔 상태 6',self.power_response(client))
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_diagnostic_pause_motion_blocks(self):
        with self.paused_power() as client:
            self.pump(.4)
            self.arm_diagnostics['motion_status']='1'
            self.pause_arm_status = False
            self.assertTrue(self.power_response(client).startswith('BLOCK '))
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_diagnostic_pause_disable(self):
        self.joint7 = math.radians(90.002)
        with self.paused_power(b'arm-off') as client:
            self.pump(.5)
            self.pause_arm_status = self.pause_motor_status = False
            self.assertIn('OK NERO 0/7',self.power_response(client))
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([False],[],[]))

    def test_power_diagnostic_pause_fault_after_recovery(self):
        with self.paused_power() as client:
            self.pump(.4)
            self.arm_diagnostics['communication_status_joint']='[0,0,1,0,0,0,0]'
            self.pause_arm_status = self.pause_motor_status = False
            self.assertIn('communication_status_joint',self.power_response(client))
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_diagnostic_pause_joint_limit_on_recovery(self):
        with self.paused_power() as client:
            self.pump(.4)
            self.joint7 = math.radians(91.01)
            self.pause_arm_status = self.pause_motor_status = False
            self.assertIn('7축',self.power_response(client))
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_diagnostic_pause_g2_loss(self):
        with self.paused_power() as client:
            self.pump(.4)
            self.feed=False
            self.assertIn('G2 최신 피드백 없음',self.power_response(client))
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_diagnostic_pause_cancel(self):
        with self.paused_power():
            self.pump(.4)
        self.pause_arm_status = self.pause_motor_status = False
        self.pump(.3)
        self.assertIsNone(self.panel.power.peer)
        self.assertEqual((self.arm_requests,self.requests,self.cmd), ([True],[],[]))

    def test_power_disconnect_does_not_resume_start(self):
        self.setup_power()
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(b'on')
            self.pump(2., lambda: self.panel.power.stage == 'arm')
            self.assertEqual(self.panel.power.stage, 'arm')
        self.pump(.5)
        self.assertIsNone(self.panel.power.peer)
        self.assertEqual((self.arm_requests, self.requests), ([True], []))
        self.power_request(b'on', 'OK NERO 7/7 · G2 ON'.encode())
        self.assertEqual((self.arm_requests, self.requests), ([True], [True]))

    def test_power_no_new_g2_sample_after_request(self):
        self.setup_power()
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.connect(self.path)
            client.sendall(b'on')
            self.pump(2., lambda: self.panel.power.stage == 'g2')
            self.assertEqual(self.panel.power.stage, 'g2')
            self.feed = False
            self.pump(3., lambda: bool(select.select([client], [], [], 0)[0]))
            client.settimeout(.1)
            self.assertTrue(client.recv(4096).startswith(b'BLOCK '))
        self.feed = True
        self.pump(.4)
        self.assertIsNone(self.panel.power.peer)
        self.assertEqual((self.arm_commands, self.cmd), ([], []))

    def test_power_stationary_joint7_uses_model_endpoint_only_in_band(self):
        self.setup_power()
        self.arm_diagnostics = {'joint_angle_limit': '[false,false,false,false,false,false,false]',
                                'communication_status_joint': '[0,0,0,0,0,0,0]'}
        for degrees in (-88.999, -89., -89.994, -90., -90.004, -91., 88.999, 89., 89.5, 90., 90.003, 90.75, 91.):
            with self.subTest(degrees=degrees):
                self.joint7 = math.radians(degrees)
                self.pump(.3)
                self.power_request(b'check', b'OK ')
                expected = self.joint7 if abs(degrees) < 89. else self.panel.power.bounds[6][int(degrees > 0)]
                self.assertEqual(self.validations[-1].position[6], expected)
                self.assertEqual(self.panel.arm[6], self.joint7)
        self.assertEqual((self.arm_requests, self.requests), ([], []))
        self.power_request(b'on', FRESH_START.encode())
        self.assertEqual((self.arm_requests, self.requests), ([True], [True]))

    def test_power_feedback_margin_does_not_change_arm_or_mask_faults(self):
        self.arm_diagnostics = {'joint_angle_limit': '[0,0,0,0,0,0,0]',
                                'communication_status_joint': '[0,0,0,0,0,0,0]'}
        self.setup_power()
        for sign, limit in zip((-1, 1), self.panel.power.bounds[3]):
            self.joint4 = limit + sign*math.radians(1.)
            self.pump(.3)
            self.power_request(b'check', b'OK ')
            self.assertEqual(self.validations[-1].position[3], limit)
            self.assertEqual(self.panel.arm[3], self.joint4)
            with patch.dict(self.panel.arm_fields, joint_angle_limit='[0,0,0,1,0,0,0]'):
                self.assertTrue(self.panel.power.range_warning())
                self.assertEqual(self.panel.power.model_angles()[3], self.joint4)
            self.joint4 = limit + sign*math.radians(1.001)
            self.pump(.3)
            self.assertIn('4축'.encode(), self.power_request(b'check', b'BLOCK '))
        self.assertEqual((self.arm_requests, self.requests, self.arm_commands, self.cmd), ([], [], [], []))

    def test_power_joint7_requires_verified_rest(self):
        self.joint7 = math.radians(90.5)
        self.setup_power()
        self.pump(.3)
        self.assertEqual(self.panel.power.model_angles()[6], self.joint7)
        self.arm_diagnostics = {'joint_angle_limit': '[0,0,0,0,0,0,0]',
                                'communication_status_joint': '[0,0,0,0,0,0,0]'}
        self.pump(.3)
        self.assertEqual(self.panel.power.model_angles()[6], self.panel.power.bounds[6][1])
        for key, value in [('motion_status', '1'), ('teach_status', '1'), ('ctrl_mode', '2'),
                           ('err_status', '64'), ('joint_angle_limit', '[0,0,0,0,0,0,1]'),
                           ('communication_status_joint', '[0,0,0,0,0,0,1]')]:
            with self.subTest(key=key), patch.dict(self.panel.arm_fields, {key: value}):
                self.assertEqual(self.panel.power.model_angles()[6], self.joint7)
        for key, value in [('health_at', 0.), ('joint_at', 0.), ('running', True)]:
            with self.subTest(key=key), patch.object(self.panel, key, value):
                self.assertEqual(self.panel.power.model_angles()[6], self.joint7)
        self.panel.power.busy_goals.add('/move_action')
        self.assertEqual(self.panel.power.model_angles()[6], self.joint7)
        self.assertEqual((self.validations, self.arm_requests, self.requests), ([], [], []))

    def test_power_joint7_above_band_or_moving_stays_blocked(self):
        self.arm_diagnostics = {'joint_angle_limit': '[0,0,0,0,0,0,0]',
                                'communication_status_joint': '[0,0,0,0,0,0,0]'}
        self.setup_power()
        for degrees, offset in ((91.001, 0.), (-91.001, 0.), (-90.5, math.radians(.001)), (90.5, math.radians(.001))):
            with self.subTest(degrees=degrees, offset=offset):
                self.joint7, self.arm_offset = math.radians(degrees), offset
                self.pump(.3)
                self.assertIn('7축'.encode(), self.power_request(b'on', b'BLOCK '))
        self.assertEqual((self.validations, self.arm_requests, self.requests), ([], [], []))

    def test_power_joint7_normalization_never_masks_faults(self):
        self.joint7 = math.radians(90.75)
        self.setup_power()
        for field, value in [('err_status', '64'), ('joint_angle_limit', '[0,0,0,0,0,0,1]'),
                             ('communication_status_joint', '[0,0,0,0,0,0,1]')]:
            with self.subTest(field=field):
                self.arm_diagnostics = {field: value}
                self.pump(.3)
                self.power_request(b'on', b'BLOCK ')
        self.assertEqual((self.validations, self.arm_requests, self.requests), ([], [], []))

    def test_power_blocked_at_joint_limit_does_not_retry(self):
        self.joint4 = math.radians(125.783)
        self.setup_power()
        self.assertIn(b'125.783', self.power_request(b'on', b'BLOCK '))
        self.joint4 = 1.9
        self.pump(.4)
        self.assertEqual((self.arm_requests, self.requests), ([], []))
        self.power_request(b'on', FRESH_START.encode())
        self.assertEqual((self.arm_requests, self.requests), ([True], [True]))

    def test_power_arm_refused(self):
        self.setup_power(arm_success=False)
        self.power_request(b'on', b'BLOCK ')
        self.assertEqual((self.arm_requests, self.requests), ([True], []))

    def test_power_collision(self):
        self.setup_power(valid=False)
        self.power_request(b'on', b'BLOCK ')
        self.assertTrue(self.validations)
        self.assertEqual((self.arm_requests, self.requests), ([], []))

    def test_power_stale_gripper(self):
        self.setup_power()
        self.feed = False
        self.pump(.6)
        self.power_request(b'on', b'BLOCK ')
        self.assertEqual((self.arm_requests, self.requests), ([], []))

    def test_stationary_feedback_no_width_command(self):
        self.panel.motor.click()
        self.pump(3.6)
        self.assertEqual((self.requests, self.cmd), ([True], []))
        status = self.reports[-1].status[0]
        fields = {p.key: p.value for p in status.values}
        self.assertEqual(status.level, DiagnosticStatus.OK)
        self.assertNotIn('hold_stable', fields)
        self.assertEqual(float(fields['width_mm']), 71.)
        self.assertEqual(float(fields['sdk_effort']), -3.22)
        self.assertEqual(float(fields['speed_mm_s']), 0.)
        self.assertGreater(int(fields['hold_samples']), 30)
        self.assertIn('Observed', self.panel.hold_info.text())
        self.panel.arm_goal(GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_EXECUTING)]))
        self.pump(.2)
        self.assertEqual(self.panel.hold.count, 0)
        moving = {p.key: p.value for p in self.reports[-1].status[0].values}
        self.assertEqual(moving['nero_trajectory'], 'True')
        self.assertIn('sample_gap_ms', moving)
        self.feed = False
        self.pump(.3)
        stale = self.reports[-1].status[0]
        self.assertEqual(stale.level, DiagnosticStatus.STALE)
        self.assertNotIn('width_mm', {p.key for p in stale.values})
        self.assertEqual(self.cmd, [])

    def test_full(self):
        self.cycle(1, .0031, 35.)

    def test_singular(self):
        self.normal = False
        self.pump(.25)
        self.panel.start.click()
        self.assertFalse(self.panel.start.isEnabled())
        self.assertFalse(self.panel.motor.isEnabled())
        self.panel.motor.click()
        self.pump(.1)
        self.assertEqual((self.requests, self.cmd), ([], []))

    def inject_fault(self, mode):
        self.panel.start.click()
        self.pump(.35)
        if mode == 'lost':
            self.feed = False
        elif mode == 'moved':
            self.arm_offset = .01
        else:
            self.hold = True
        self.pump(1.)
        self.assertEqual(self.requests, [True, False])
        self.assertFalse(self.panel.finished)
        self.assertEqual(len(self.cmd), 1)

    def test_lost_feedback(self):
        self.inject_fault('lost')

    def test_lost_enable(self):
        self.panel.start.click()
        self.pump(.35)
        self.enabled = False
        self.pump(.4)
        self.assertFalse(self.panel.finished)
        self.assertEqual(self.requests, [True, False])
        self.assertEqual(len(self.cmd), 1)

    def test_moving_arm(self):
        self.inject_fault('moved')

    def test_stall(self):
        self.inject_fault('stall')


if __name__ == '__main__':
    unittest.main()
