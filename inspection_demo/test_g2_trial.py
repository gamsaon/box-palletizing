"""Mock ROS and CAN only. The launcher runs with --network none."""
import json
import math
import tempfile
import time
from pathlib import Path
import unittest
import can
import rclpy
from PyQt5.QtWidgets import QApplication
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from g2_effort import GripStop
from g2_trial import TrialPanel, ArmMonitor, ARM_IDS, G2, G2_SENT, gaps


class TargetChecks(unittest.TestCase):
    def test_tip_gap_limits(self):
        for zero in (0., .02644):
            upper = zero + .071
            self.assertEqual(GripStop.stroke_for_gap(upper, zero), .071)
            self.assertGreater(GripStop.stroke_for_gap(zero + .0031, zero), .003)
            for gap in (zero, zero + .003, math.nextafter(upper, math.inf), zero + .072):
                with self.subTest(zero=zero, gap=gap), self.assertRaises(ValueError):
                    GripStop.stroke_for_gap(gap, zero)

    def test_invalid_trial_configuration(self):
        cfg = dict(jaw_zero_gap_mm=26.44, close_inset_mm=3., open_margin_mm=18.)
        for change in (dict(close_inset_mm=34.), dict(open_margin_mm=35.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gaps({**cfg, **change})


class Frames:
    def __init__(self):
        self.offline = False
        self.state = 0
        self.frames = []
        self.busy = False

    def recv(self, timeout):
        if self.offline:
            return None
        if not self.frames:
            if self.busy:
                self.busy = False
                return None
            self.busy = True
            for ident in ARM_IDS:
                data = bytearray(8)
                data[5] = 0x40
                if ident == 0x2a1:
                    data[0:2] = [1, self.state]
                self.frames.append(can.Message(timestamp=time.time(), arbitration_id=ident,
                                               is_extended_id=False, data=data))
        return self.frames.pop()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(Path('/sys/class/net').glob('can*')):
            raise RuntimeError('No physical CAN allowed in test')
        rclpy.init(args=[])
        cls.app = QApplication([])

    @classmethod
    def tearDownClass(cls):
        rclpy.try_shutdown()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'sample.jsonl'
        self.node = rclpy.create_node('trial_test_peer')
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.node.destroy_node)
        self.cmd, self.req = [], []
        self.ack = None
        self.width, self.load = .05456, .1
        self.feed = True
        self.driver = self.node.create_publisher(JointState, G2, 10)
        self.sent = self.node.create_publisher(JointState, G2_SENT, 1)
        self.on = self.node.create_publisher(Bool, '/airbot/gripper/enabled', 1)
        self.node.create_service(SetBool, '/airbot/gripper/set_enabled', self.switch)
        self.node.create_subscription(JointState, '/airbot/gripper/command', self.command, 1)
        self.bus = Frames()
        self.p = TrialPanel(ArmMonitor(self.bus), self.path)
        self.p.show()
        self.addCleanup(self.p.node.destroy_node)
        self.addCleanup(self.p.timer.stop)
        self.addCleanup(self.p.hide)
        self.pump(.45)
        self.assertEqual((self.req, self.cmd), ([], []))
        self.assertFalse(self.p.motor.isEnabled())

    def command(self, msg):
        self.cmd.append(msg.position[0])
        self.ack = msg

    def switch(self, req, reply):
        self.req.append(req.data)
        reply.success = True
        return reply

    def pump(self, duration):
        end = time.monotonic()+duration
        while time.monotonic()<end:
            for _ in range(5):
                rclpy.spin_once(self.node, timeout_sec=0.)
            if self.ack is not None:
                self.ack.header.stamp = self.node.get_clock().now().to_msg()
                self.sent.publish(self.ack)
                self.width = max(.03656, self.ack.position[0])
                self.load = -1.35 if self.width < .05 else .03
                self.ack = None
            self.on.publish(Bool(data=bool(self.req and self.req[-1])))
            if self.feed:
                msg = JointState(name=['g2_joint'], position=[self.width], velocity=[0.], effort=[self.load])
                msg.header.stamp = self.node.get_clock().now().to_msg()
                self.driver.publish(msg)
            self.p.poll()
            self.app.processEvents()
            time.sleep(.015)

    def enable(self):
        self.p.clear.click()
        self.pump(.1)
        self.assertTrue(self.p.motor.isEnabled(), self.p.note.text())
        self.p.motor.click()
        self.pump(.2)
        self.assertEqual((self.req,self.cmd), ([True],[]))
        self.assertTrue(self.p.actions['close'].isEnabled(), self.p.note.text())

    def test_manual(self):
        self.enable()
        for key, mark in [('close','contact'), ('open','release')]:
            self.p.actions[key].click()
            self.p.actions[key].click()
            self.pump(.42)
            self.assertIsNotNone(self.p.record, self.p.status_line.text())
            self.assertEqual(len(self.p.record['readings']), 5)
            self.assertFalse(self.p.labels['contact' if key=='open' else 'release'].isEnabled())
            self.p.labels[mark].click()
            self.pump(.1)
        self.assertEqual(len(self.cmd), 2)
        self.assertAlmostEqual(self.cmd[0], .03356)
        self.assertAlmostEqual(self.cmd[1], .05456)
        a,b,c,d = map(json.loads, self.path.read_text().splitlines())
        self.assertEqual((a['median'],b['label'],c['median'],d['label']),(-1.35,'contact',.03,'release'))
        self.assertTrue(all(r['stamp_ns'] > a['sent_ns'] for r in a['readings']))
        self.p.stop.click()
        self.pump(.15)
        self.assertEqual(self.req, [True,False])

    def test_plot_readonly(self):
        from g2_plot import Plot
        chart = Plot(self.node)
        chart.show()
        self.addCleanup(chart.hide)
        self.addCleanup(chart.timer.stop)
        self.pump(.18)
        self.assertTrue(chart.rows)
        self.assertFalse(chart.rows[-1][-1])
        self.assertEqual((self.req, self.cmd), ([], []))
        self.enable()
        self.p.actions['close'].click()
        self.pump(.35)
        self.assertTrue(chart.rows[-1][-1])
        self.assertAlmostEqual(chart.rows[-1][1], -1.35)
        self.assertAlmostEqual(chart.rows[-1][2], 63.)
        self.assertIn('닫기', chart.marks[-1][1])
        self.assertIn('KST', chart.values.text())
        chart.pause.click()
        self.pump(.1)
        fixed_end = chart.chart.view[2]
        self.p.actions['open'].click()
        self.pump(.32)
        self.assertIn('열기',chart.marks[-1][1])
        self.assertEqual(fixed_end,chart.chart.view[2])
        chart.pause.click()
        self.pump(.1)
        self.assertGreater(chart.chart.view[2], fixed_end)
        self.assertAlmostEqual(chart.rows[-1][2],81.)
        self.assertEqual((self.req,len(self.cmd)),([True],2))

    def test_arm_issue(self):
        self.bus.state = 3
        self.p.clear.click()
        self.pump(.13)
        self.p.motor.click()
        self.p.actions['close'].click()
        self.pump(.15)
        self.assertEqual((self.req,self.cmd), ([], []))

    def test_loss(self):
        self.enable()
        self.bus.offline = True
        self.pump(.34)
        self.p.actions['close'].click()
        self.pump(.1)
        self.assertFalse(self.cmd)
        self.assertFalse(self.path.exists())

    def test_g2_stale(self):
        self.enable()
        self.feed = False
        self.pump(.18)
        self.p.actions['close'].click()
        self.pump(.1)
        self.assertFalse(self.cmd)
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
