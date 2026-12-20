"""Offline MoveIt tests for station alignment and one simulated transfer."""
import argparse
import json
import os
from pathlib import Path
import signal
import tempfile
from threading import Thread
from types import SimpleNamespace
from subprocess import TimeoutExpired
from unittest.mock import patch

import numpy as np
import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from moveit_msgs.msg import PlanningSceneComponents as Scene
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool
from tf2_ros import StaticTransformBroadcaster

from field_runtime import (ARM, ARM_JOINTS, CONFIG, G2, G2_SENT, OPTICAL, calibration, transform_message)
from g2_effort import check_effort
from one_cycle import OneCycle, RESERVE
from side_entry import StationAlignment
from shape_hover import VISION_TOPIC
from test_field import start_background


# A single accepted observation on 2026-12-13. Repeated stamps below are
# synthetic. This tests the control sequence, not camera stability or accuracy.
def sample():
    item = dict(identity={'status': 'matched', 'id': 'C2'}, slot='A',
                metric_valid=True, height_valid=True, height_mm=59.3, diameter_mm=62.5,
                grasp_width_mm=62.5, grasp_height_mm=29.65,
                grasp_center_camera_mm=[6.22, -63.31, 812.46],
                ground_center_camera_mm=[9.33, -63.38, 841.97],
                support_normal_camera=[-.104768, .002508, -.994494],
                grasp_closing_axis_camera=[.994497, .000262, -.104767])
    item['class'] = 'C'
    return dict(frame_id=OPTICAL, objects=[item],
                slots={'A': {'status': 'ready', 'object_index': 0}, 'B': {'status': 'empty'}},
                work_area_corners_camera_mm=[[-267.84, -179.94, 874.68], [243.13, -168.71, 820.08],
                                             [240.77, 195.28, 812.11], [-265.07, 208.14, 865.62]])


class SyntheticCell(Node):
    def __init__(self, cfg):
        super().__init__('cycle_test_cell')
        self.q = np.array([-1.570028, .016354, -.123657, -.039218, -.070372, -.043878, -.036495])
        self.goal = self.q.copy()
        self.stroke = .071984
        self.request = None
        self.commands = []
        self.reserved = self.gate = False
        self.writes = 0
        self.tf = StaticTransformBroadcaster(self)
        self.tf.sendTransform(transform_message(OPTICAL, calibration(cfg), self.get_clock().now().to_msg()))
        pub = self.create_publisher
        self.vision = pub(String, VISION_TOPIC, 1)
        self.joints, self.gripper, self.sent = [pub(JointState, topic, 5) for topic in (ARM, G2, G2_SENT)]
        self.arm = pub(DiagnosticArray, '/feedback/arm_status', 1)
        self.motors = pub(DiagnosticArray, '/feedback/motor_status', 1)
        self.enabled = pub(Bool, '/airbot/gripper/enabled', 1)
        self.busy = pub(Bool, '/inspection/g2_check_active', 1)
        self.create_service(SetBool, RESERVE, self.reserve)
        self.create_service(SetBool, '/control_enable', self.control)
        self.create_subscription(JointState, '/control/joint_states', self.drive, 1)
        self.create_subscription(JointState, '/airbot/gripper/command', self.jaws, 1)
        self.create_timer(.0125, self.tick)
        self.create_timer(.08, self.frame)

    def frame(self):
        now = self.get_clock().now().nanoseconds
        msg = dict(sample(), stamp_ns=now, depth_stamp_ns=now)
        self.vision.publish(String(data=json.dumps(msg)))

    def drive(self, msg):
        self.writes += 1
        if self.gate:
            self.goal = np.array([msg.position[msg.name.index(j)] for j in ARM_JOINTS])

    def jaws(self, msg):
        assert self.reserved
        self.commands.append(msg.position[0])
        self.request = msg.position[0]

    def reserve(self, req, res):
        assert self.reserved != req.data
        self.reserved = req.data
        res.success = True
        return res

    def control(self, req, res):
        self.gate = req.data
        res.success = True
        return res

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        diff = np.clip(self.goal-self.q, -.025, .025)
        self.q += diff
        msg = JointState(name=list(ARM_JOINTS), position=self.q.tolist(), velocity=(diff*80).tolist())
        msg.header.stamp = stamp
        self.joints.publish(msg)
        arm = DiagnosticArray(status=[DiagnosticStatus(name='arm', message='arm_status=NORMAL(0x0), err_status=0',
            values=[KeyValue(key='motion_status', value='0' if np.array_equal(self.q, self.goal) else '1')])])
        motors = DiagnosticArray(status=[DiagnosticStatus(name=j, message='enabled') for j in ARM_JOINTS])
        arm.header.stamp = motors.header.stamp = stamp
        self.arm.publish(arm)
        self.motors.publish(motors)
        self.enabled.publish(Bool(data=True))
        self.busy.publish(Bool(data=False))
        if self.request is not None:
            self.stroke = max(self.request, .063-.02644)
            command = JointState(name=['g2_joint'], position=[self.request])
            command.header.stamp = stamp
            self.sent.publish(command)
            self.request = None
        effort = -3. if len(self.commands) == 2 else -.2
        msg = JointState(name=['g2_joint'], position=[self.stroke], effort=[effort])
        msg.header.stamp = stamp
        self.gripper.publish(msg)


def run_alignment(node, peer):
    plan = node.make_plan()
    assert plan is node.approved and len(plan.paths) == 2 and plan.checks > 0
    assert not (peer.commands or peer.writes or peer.reserved)
    assert np.allclose([goal[:3, 3]*1000 for goal in plan.targets],
                       [[298.105808, -82.5, 235.], [298.105808, -82.5, 145.]])
    node.execute_review(plan)
    assert not (peer.commands or peer.reserved or node.approved) and peer.writes
    scene = node.read(Scene.WORLD_OBJECT_NAMES)
    ids = {o.id for o in scene.world.collision_objects}
    assert 'alignment_supply_volume' not in ids
    assert {'field_bench', 'field_d435_supply', 'field_d435_pallet',
            'field_d435_carousel_overview', 'field_d435_side_label'} <= ids
    print('PASS 검사대 135 mm 정렬, 임시 충돌체 회수, G2 명령 없음')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--station', action='store_true')
    args = parser.parse_args()
    if os.environ.get('ROS_DOMAIN_ID') != '119' or set(os.listdir('/sys/class/net')) != {'lo'}:
        raise RuntimeError('test-cycle requires the isolated network')
    cfg = yaml.safe_load(CONFIG.read_text())
    # These values never leave the temporary offline configuration.
    cfg.update(station_input_xyz_mm=[298.105808, -82.5, 135.], station_input_rpy_deg=[0, 0, 0],
               station_alignment_xyz_mm=[298.105808, -82.5, 135.],
               g2_effort=dict(samples_per_event=3, grip=dict(empty=[-.3, -.1], held=[-4., -2.]),
                              release=dict(empty=[-.4, 0.])))
    rclpy.init(args=[])
    peer = SyntheticCell(cfg)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(peer)
    thread = Thread(target=executor.spin, daemon=True)
    thread.start()
    with tempfile.TemporaryDirectory() as tmp:
        path, log = Path(tmp)/'offline.yaml', Path(tmp)/'moveit.log'
        path.write_text(yaml.safe_dump(cfg))
        with log.open('w') as sink:
            moveit = start_background(path, 'moveit', sink)
        # Exercise alignment before a measured station center has been entered.
        mission = (StationAlignment(dict(cfg, station_input_xyz_mm=None), '') if args.station
                   else OneCycle(cfg, 'A'))
        try:
            if not mission.plan.wait_for_service(timeout_sec=25.):
                raise RuntimeError('Offline MoveIt unavailable')
            if args.station:
                run_alignment(mission, peer)
                return
            tray, effort = mission.tray, cfg['g2_effort']
            mission.tray = cfg['g2_effort'] = None
            issues = mission.preflight(True)
            assert any('station_input_xyz_mm' in x for x in issues)
            assert sum('g2_effort' in x for x in issues) == 2
            assert not (peer.commands or peer.writes or peer.reserved)
            print('PASS 미입력 부하·투입 위치 동시 검출, 명령 없음')
            mission.tray, cfg['g2_effort'] = tray, effort
            # An edited station in a running cell must not silently diverge
            # from the active collision model.
            mission.tray = tray.copy()
            mission.tray[2, 3] -= .022
            assert any('받침 TF' in x for x in mission.preflight(True))
            assert not (peer.commands or peer.writes or peer.reserved)
            print('PASS 실행 모델과 받침 TF 불일치 차단')
            mission.tray = tray
            mission.run_once()
            assert not (peer.commands or peer.writes or peer.reserved)
            print('PASS 준비 검사만 실행, 명령 없음')
            # The initial 71.984 mm reading is valid feedback, never a new target.
            zero = cfg['jaw_zero_gap_mm']/1000
            for gap in (zero+.003, zero+.072):
                try:
                    mission.jaws(gap)
                except ValueError:
                    pass
                else:
                    raise AssertionError('out-of-range G2 target accepted')
            for plan in (SimpleNamespace(width=31., gap=zero+.071),
                         SimpleNamespace(width=63., gap=zero+.072)):
                try:
                    mission.grasp_widths(plan)
                except ValueError:
                    pass
                else:
                    raise AssertionError('invalid G2 preflight accepted')
            assert not (peer.commands or peer.writes or peer.reserved)
            with patch('field_pick.check_effort', wraps=check_effort) as judge:
                mission.run_once(True)
                assert [c.args[0] for c in judge.call_args_list] == ['grip', 'release']
            assert len(peer.commands) == 3 and peer.writes and not peer.reserved
            assert all(.003 < stroke <= .071 for stroke in peer.commands)
            mission.verify_part(False)
            assert any('이전 물체' in x for x in mission.preflight(True))
            print('PASS 원기둥 이송·개방·퇴피·복귀, 부하 2회, 중복 투입 차단')
        except BaseException:
            print('\n'.join(log.read_text(errors='replace').splitlines()[-10:]))
            raise
        finally:
            if moveit.poll() is None:
                os.killpg(moveit.pid, signal.SIGINT)
                try:
                    moveit.wait(timeout=6)
                except TimeoutExpired:
                    os.killpg(moveit.pid, signal.SIGKILL)
                    moveit.wait()
            mission.destroy_node()
            executor.shutdown()
            thread.join(timeout=1.)
            peer.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
