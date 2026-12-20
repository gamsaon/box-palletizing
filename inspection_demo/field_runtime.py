"""Bring up the physical B1 demo on Humble. All motion is requested separately."""

import argparse
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus, GoalStatusArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import TransformStamped
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteProcess, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit, OnProcessIO
from launch_ros.actions import Node as LaunchNode
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from tf2_ros import StaticTransformBroadcaster

from grasp_model import ARM_JOINTS, CELL, CLOSED_GAP, JAWS, TCP_Z, VENDOR, build_model
from nero_g2_calibration.publish import CalibrationPublisher
from nero_g2_calibration.solve import parse_transform
from prepare_sim import fixed, grasp_semantics, local_meshes, origin, shape, values as urdf_values
from start_moveit import configuration

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'field_setup.yaml'
BASE = 'base_link'
OPTICAL = 'd435_color_optical_frame'
FLOOR = 'supply_surface'
TRAY = 'station_input'
FINGERS = ['nero_g2_finger_1', 'nero_g2_finger_2']
ARM = '/feedback/joint_states'
G2 = '/airbot/gripper/joint_states'
G2_SENT = '/airbot/gripper/command_sent'
MAX_STROKE = .072
# The installed NERO URDF stores ±90° at this precision. Keep the model limits.
J7_UPPER = 1.5707963
# Operator-approved ±90° classification only at confirmed rest. The URDF,
# commanded angles, raw encoders and trajectory tolerances are unchanged.
J7_HOME_BAND = (math.radians(89.), math.radians(91.))
# Only normalize the planning copy at verified rest. Trajectory monitoring
# continues to use the smaller allowance and unmodified encoder readings.
REST_MARGIN = math.radians(1.)
FEEDBACK_MARGIN = math.radians(.5)


def inside_feedback_limit(angle, lo, hi):
    return lo - FEEDBACK_MARGIN <= angle <= hi + FEEDBACK_MARGIN


def normalize_arm_feedback(arm, *, stationary=False, bounds=None):
    """Use a bounded model copy at verified rest. Leave larger errors visible."""
    q = np.array(arm, dtype=float, copy=True)
    if not stationary:
        return q
    if J7_HOME_BAND[0] <= abs(q[6]) <= J7_HOME_BAND[1]:
        q[6] = math.copysign(J7_UPPER, q[6])
    if bounds is not None:
        for i, (lo, hi) in enumerate(bounds):
            if not lo <= q[i] <= hi and lo - REST_MARGIN <= q[i] <= hi + REST_MARGIN:
                q[i] = min(hi, max(lo, q[i]))
    return q


def resting_arm(node, report):
    """Use the same fresh device stop indication and error bits as the panel."""
    from power_on import stopped_for_endpoint
    if not fresh(node, report, .25) or len(report.status) != 1:
        return False
    s = report.status[0]
    fields = {v.key: v.value for v in s.values}
    return stopped_for_endpoint(fields, healthy=s.level == DiagnosticStatus.OK)


def vector(value, count, key):
    data = np.asarray(value, dtype=float)
    if data.shape != (count,) or not np.isfinite(data).all():
        raise ValueError(f'field_setup.yaml · {key}: 실측 숫자 {count}개를 입력하세요.')
    return data


def dimension(cfg, key):
    value = cfg[key]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'field_setup.yaml · {key}: 실측값(mm)을 입력하세요.')
    if value < 0 or (value == 0 and key != 'jaw_zero_gap_mm'):
        raise ValueError(f'field_setup.yaml · {key}: 치수(mm)를 확인하세요.')
    return value / 1000


def frame_pose(cfg, prefix):
    matrix = np.eye(4)
    matrix[:3, 3] = vector(cfg[prefix+'_xyz_mm'], 3, prefix+'_xyz_mm') / 1000
    matrix[:3, :3] = Rotation.from_euler('xyz', vector(cfg[prefix+'_rpy_deg'], 3, prefix+'_rpy_deg'),
                                         degrees=True).as_matrix()
    return matrix


def workspace_layout(cfg, cad):
    """Resolve the tabletop, carousel pivot and mat top in NERO base_link."""
    chain = {joint.find('child').get('link'): joint for joint in cad.findall('joint')}
    base = np.linalg.inv(origin('nero_base_link', chain))
    table = base @ origin('tabletop', chain)
    pivot = base @ origin('turntable_base', chain)
    input_offset = np.linalg.inv(pivot) @ base @ origin('station_input', chain)
    target = cfg.get('station_input_xyz_mm')
    if target is None:
        target = cfg.get('station_alignment_xyz_mm')
    if target is not None:
        tray = frame_pose(dict(cfg, station_input_xyz_mm=target), 'station_input')
        pivot = tray @ np.linalg.inv(input_offset)
        # Keep the base on the table. The swept solid must extend all the
        # way down to the tabletop, even for a taller-than-CAD tray.
        axis, normal = pivot[:3, 2], table[:3, 2]
        if normal @ axis <= 0:
            raise ValueError('검사대 상면 방향을 확인하세요.')
        rise = (normal @ (pivot[:3, 3]-table[:3, 3])) / (normal @ axis)
        pivot[:3, 3] -= rise * axis
        input_offset[2, 3] += rise
        if input_offset[2, 3] <= 0:
            raise ValueError('검사대 상면이 작업대보다 낮습니다.')
    if cfg.get('supply_xyz_mm') is not None:
        surface = frame_pose(cfg, 'supply')
    else:
        surface = base @ origin('supply_board', chain)
        box = cad.find("link[@name='supply_board']/collision/geometry/box")
        surface[:3, 3] += surface[:3, 2] * float(box.get('size').split()[2]) / 2
    return table, pivot, surface, input_offset


def add_workspace_visuals(robot, cfg):
    """Show the CAD table and carrier at home. MoveIt checks their swept volumes separately."""
    cad = ET.parse(CELL / 'photo_cell.urdf').getroot()
    chain = {joint.find('child').get('link'): joint for joint in cad.findall('joint')}
    table, pivot, _, anchor = workspace_layout(cfg, cad)
    base_to_input = pivot @ anchor
    fixed(robot, 'field_station_input', BASE, urdf_values(base_to_input[:3, 3]),
          urdf_values(Rotation.from_matrix(base_to_input[:3, :3]).as_euler('xyz')))
    nominal = np.linalg.inv(origin('turntable_base', chain)) @ origin('station_input', chain)
    for reference, pose, names in (
        ('tabletop', table, ('cell_table', 'nero_mount_plate')),
        ('turntable_base', pivot, ('turntable_base', 'turntable_disk',
                                   'inspection_slot_1', 'inspection_slot_2', 'inspection_slot_3')),
    ):
        transform = pose @ np.linalg.inv(origin(reference, chain))
        for name in names:
            local = transform @ origin(name, chain)
            if name == 'turntable_disk' or name.startswith('inspection_slot_'):
                local[:3, 3] += pivot[:3, 2]*(anchor[2, 3]-nominal[2, 3])
            angles = Rotation.from_matrix(local[:3, :3]).as_euler('xyz')
            link = fixed(robot, 'field_'+name, BASE, urdf_values(local[:3, 3]), urdf_values(angles))
            if name.startswith('inspection_slot_'):
                # RViz cannot load the ASCII plate STL. Its datum is the disk underside.
                shape(link, 'cylinder', {'radius': '0.065', 'length': '0.008'},
                      xyz='0 0 0.004', collision=False, color='0.82 0.10 0.065 1')
            else:
                link.extend(cad.findall(f"link[@name='{name}']/visual"))


def calibration(cfg):
    filename = cfg['calibration_file']
    if not filename or not Path(filename).is_absolute() or not Path(filename).is_file():
        raise ValueError('field_setup.yaml · calibration_file에 solve가 저장한 calibration.json의 절대 경로를 입력하세요.')
    data = json.loads(Path(filename).read_text())
    if (data['schema_version'], data['base_frame'], data['optical_frame']) != (1, BASE, OPTICAL):
        raise ValueError(f'보정 파일의 좌표계가 {BASE} ← {OPTICAL}인지 확인하세요.')
    return parse_transform(data['base_to_optical'])


def cad_camera_origin(base_optical):
    path = CELL / 'photo_cell.urdf'
    chain = {j.find('child').get('link'): j for j in ET.parse(path).getroot().findall('joint')}
    joint = chain['d435_supply']
    optical_mount = np.linalg.inv(origin('d435_supply', chain)) @ origin('d435_supply_color_optical_frame', chain)
    base_bracket = np.linalg.inv(origin('nero_base_link', chain)) @ origin(joint.find('parent').get('link'), chain)
    mount = np.linalg.inv(base_bracket) @ base_optical @ np.linalg.inv(optical_mount)
    if not np.allclose(base_bracket @ mount @ optical_mount, base_optical, atol=1e-8):
        raise ValueError('CAD 기준 프레임 재합성 오류')
    return mount


def fresh(node, msg, max_seconds=.5):
    if msg is None:
        return False
    stamp = msg.header.stamp
    age = node.get_clock().now().nanoseconds * 1e-9 - (stamp.sec + stamp.nanosec * 1e-9)
    return -.04 <= age <= max_seconds


def values(msg, names):
    if not msg or len(msg.position) != len(msg.name) or len(set(msg.name)) != len(msg.name):
        raise ValueError('잘못된 JointState')
    positions = dict(zip(msg.name, msg.position))
    return vector([positions.get(n) for n in names], len(names), 'JointState.position')


def transform_message(name, matrix, stamp):
    msg = TransformStamped()
    msg.header.frame_id, msg.child_frame_id, msg.header.stamp = BASE, name, stamp
    t, q = msg.transform.translation, msg.transform.rotation
    t.x, t.y, t.z = matrix[:3, 3].tolist()
    q.x, q.y, q.z, q.w = Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()
    return msg


def perception(cfg):
    from detect_b1 import BoxCamera
    calibration(cfg)
    frames = {FLOOR: frame_pose(cfg, 'supply')}
    if cfg['station_input_xyz_mm'] is not None:
        frames[TRAY] = frame_pose(cfg, 'station_input')
    size = vector(cfg['supply_size_mm'], 2, 'supply_size_mm') / 1000
    if np.any(size <= 0):
        raise ValueError('공급 영역의 폭은 양수여야 합니다.')
    rclpy.init(args=['--ros-args', '-p', 'calibration_file:='+cfg['calibration_file'],
                     '-p', 'camera_link_frame:=d435_link'])
    node = CalibrationPublisher()
    detector = BoxCamera(surface_size=size)
    try:
        node.start()
        existing = yaml.safe_load(node.buffer.all_frames_as_yaml()) or {}
        for name in frames:
            if name in existing:
                raise RuntimeError(f'{name} TF가 이미 발행 중입니다. 기존 셀·보정 발행기를 확인하세요.')
        broadcaster = StaticTransformBroadcaster(detector)
        broadcaster.sendTransform([transform_message(k, v, node.get_clock().now().to_msg())
                                   for k, v in frames.items()])
        print('보정 파일', cfg['calibration_file'], '| ROS 서비스 /inspection/measure_b1 준비', flush=True)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(detector)
        executor.spin()
    finally:
        detector.destroy_node()
        node.destroy_node()
        rclpy.try_shutdown()


def measured_positions(node, arm_msg, g2_msg, *, stationary=False, bounds=None):
    if not (fresh(node, arm_msg) and fresh(node, g2_msg)):
        raise ValueError("NERO 또는 G2의 최신 실측 피드백 대기")
    arm = normalize_arm_feedback(values(arm_msg, ARM_JOINTS), stationary=stationary, bounds=bounds)
    width = values(g2_msg, ("g2_joint",))[0]
    if not 0 <= width <= MAX_STROKE:
        raise ValueError("G2 피드백이 집기 모델의 0~72 mm 스트로크 밖입니다.")
    return arm, float(width)


class Feedback(Node):
    """Publish only measured arm/jaw positions. Forward setpoints only during an arm goal."""

    def __init__(self, bounds):
        super().__init__('nero_field_feedback')
        self.bounds = bounds
        self.arm = self.g2 = self.report = None
        self.active = self.busy = False
        self.create_subscription(DiagnosticArray, '/feedback/arm_status',
                                 lambda m: setattr(self, 'report', m), qos_profile_sensor_data)
        self.create_subscription(JointState, ARM, self.arm_state, qos_profile_sensor_data)
        self.create_subscription(JointState, G2, self.g2_state, qos_profile_sensor_data)
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.commands = self.create_publisher(JointState, '/control/joint_states', 1)
        self.create_subscription(JointState, '/inspection/controller_setpoint', self.forward, 1)
        self.create_subscription(GoalStatusArray, '/arm_controller/follow_joint_trajectory/_action/status',
                                 self.status, 10)
        self.create_timer(.02, self.publish)

    def arm_state(self, msg):
        self.arm = msg

    def g2_state(self, msg):
        self.g2 = msg

    def status(self, msg):
        self.active = any(s.status == GoalStatus.STATUS_EXECUTING for s in msg.status_list)
        self.busy = any(s.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING,
                                     GoalStatus.STATUS_CANCELING) for s in msg.status_list)

    def positions(self):
        return measured_positions(self, self.arm, self.g2, bounds=self.bounds,
                                  stationary=(not self.busy and fresh(self, self.arm, .25)
                                              and resting_arm(self, self.report)))

    def publish(self):
        try:
            arm, width = self.positions()
        except ValueError:
            return
        msg = JointState()
        msg.header.stamp = min((self.arm.header.stamp, self.g2.header.stamp), key=lambda s: (s.sec, s.nanosec))
        msg.name, msg.position = list(ARM_JOINTS + JAWS), [*arm.tolist(), width / 2, width / 2]
        self.pub.publish(msg)

    def forward(self, msg):
        if self.active and fresh(self, msg) and fresh(self, self.arm) and fresh(self, self.g2):
            try:
                values(msg, ARM_JOINTS)
                self.positions()
            except ValueError:
                return
            self.commands.publish(msg)


def launch_all(processes, stop_on):
    launch = LaunchService()
    shutdown = [RegisterEventHandler(OnProcessExit(target_action=p, on_exit=[
        Shutdown(reason='Field component exited')])) for p in stop_on if isinstance(p, ExecuteProcess)]
    launch.include_launch_description(LaunchDescription(shutdown + processes))
    return launch.run()


def named_joints(cfg, robot, pose):
    """Return the arm-only named state in radians, checked against this NERO URDF."""
    key = pose + '_deg'
    degrees = vector(cfg.get(key), len(ARM_JOINTS), key)
    if pose == 'home' and not degrees.any():
        raise ValueError('상부 판 주의 · 전 관절 0°는 NERO 홈으로 사용할 수 없습니다.')
    target = dict(zip(ARM_JOINTS, np.deg2rad(degrees).tolist()))
    if pose == 'home' and degrees[6] == 90.:
        target['joint7'] = J7_UPPER
    for name, angle in target.items():
        limit = robot.find(f"joint[@name='{name}']/limit")
        if limit is None or not float(limit.get('lower')) <= angle <= float(limit.get('upper')):
            raise ValueError(f'{pose} · {name} 관절 범위를 확인하세요.')
    return target


def camera_ready_joints(cfg, robot):
    return named_joints(cfg, robot, 'camera_ready')


def field_semantics(robot, cfg, *, pickup_tips=True):
    """Replace only the field arm's named home, never its measured initial state."""
    srdf = ET.fromstring(grasp_semantics(robot))
    homes = srdf.findall("group_state[@group='arm'][@name='home']")
    if len(homes) != 1:
        raise ValueError('MoveIt arm/home 정의를 확인하세요.')
    home = homes[0]
    home[:] = []
    for name, angle in named_joints(cfg, robot, 'home').items():
        ET.SubElement(home, 'joint', name=name, value=str(angle))
    if pickup_tips:
        if srdf.find("group_state[@group='arm'][@name='camera_ready']") is not None:
            raise ValueError('중복된 MoveIt 준비 자세 이름 camera_ready')
        ready = ET.SubElement(srdf, 'group_state', name='camera_ready', group='arm')
        for name, angle in camera_ready_joints(cfg, robot).items():
            ET.SubElement(ready, 'joint', name=name, value=str(angle))
    return ET.tostring(srdf, encoding='unicode')


def model(cfg, stage, *, pickup_tips=True):
    if pickup_tips:
        robot = build_model(dimension(cfg, 'tcp_z_mm'), dimension(cfg, 'jaw_zero_gap_mm'), MAX_STROKE/2)
    else:
        robot = build_model(jaw_travel=MAX_STROKE/2, pickup_tips=False)
    add_workspace_visuals(robot, cfg)
    local_meshes(robot, stage)
    return robot, field_semantics(robot, cfg, pickup_tips=pickup_tips)


def slot_tip_config(cfg):
    # CAD is only a preview when either installed dimension is unmeasured.
    defaults = {'tcp_z_mm': TCP_Z*1000, 'jaw_zero_gap_mm': CLOSED_GAP*1000}
    return {**cfg, **{k: v for k, v in defaults.items() if cfg.get(k) is None}}


def start_moveit(cfg, gui, *, pickup_tips=True, plan_only=False):
    from power_on import limits
    with tempfile.TemporaryDirectory(prefix='nero-field-') as scratch:
        stage = Path(scratch)
        robot, semantic = model(cfg, stage, pickup_tips=pickup_tips)
        rclpy.init(args=[])
        feedback = Feedback(limits(robot, ARM_JOINTS))
        try:
            deadline = time.monotonic() + 12
            while True:
                rclpy.spin_once(feedback, timeout_sec=.08)
                try:
                    arm, stroke = feedback.positions()
                    # Do not seed a controller with an out-of-model reading
                    # before diagnostics confirm a stationary, healthy arm.
                    for name, angle, (lo, hi) in zip(ARM_JOINTS, arm, feedback.bounds):
                        if not lo <= angle <= hi:
                            raise ValueError(f'{name} {math.degrees(angle):.4f}° · 정지 진단과 관절 범위 확인 필요')
                    print('NERO 실측 시작각(rad)', np.round(arm, 4),
                          'G2 스트로크(mm)', round(stroke*1000, 1), flush=True)
                    break
                except ValueError as error:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(str(error)) from error
        finally:
            feedback.destroy_node()
            rclpy.try_shutdown()
        system = ET.SubElement(robot, 'ros2_control', name='NeroPhysical', type='system')
        hw = ET.SubElement(system, 'hardware')
        ET.SubElement(hw, 'plugin').text = 'topic_based_ros2_control/TopicBasedSystem'
        for key, val in [('joint_states_topic', ARM), ('joint_commands_topic', '/inspection/controller_setpoint'),
                         ('trigger_joint_command_threshold', '-1')]:
            ET.SubElement(hw, 'param', name=key).text = val
        for name, pos in zip(ARM_JOINTS, arm):
            limits = robot.find(f"joint[@name='{name}']/limit")
            if not float(limits.get('lower')) <= pos <= float(limits.get('upper')):
                raise ValueError(f'{name}={pos:.5f} rad, URDF 범위 밖입니다. 시작 자세를 확인하세요.')
            joint = ET.SubElement(system, 'joint', name=name)
            ET.SubElement(joint, 'command_interface', name='position')
            state = ET.SubElement(joint, 'state_interface', name='position')
            ET.SubElement(state, 'param', name='initial_value').text = str(pos)
            ET.SubElement(joint, 'state_interface', name='velocity')
        params = configuration(ET.tostring(robot, encoding='unicode'), semantic, use_sim_time=False)
        if plan_only:
            params['allow_trajectory_execution'] = False
        description = {'robot_description': params['robot_description']}
        control = {'controller_manager': {'ros__parameters': {'update_rate': 100,
            'arm_controller': {'type': 'joint_trajectory_controller/JointTrajectoryController'}}},
            'arm_controller': {'ros__parameters': {'joints': list(ARM_JOINTS),
                'command_interfaces': ['position'], 'state_interfaces': ['position', 'velocity']}}}
        path = stage / 'controllers.yaml'
        path.write_text(yaml.safe_dump(control))
        core = [ExecuteProcess(cmd=[sys.executable, __file__, '_feedback', str(CONFIG)], output='screen'),
                LaunchNode(package='robot_state_publisher', executable='robot_state_publisher',
                           parameters=[description], output='screen'),
                LaunchNode(package='moveit_ros_move_group', executable='move_group', parameters=[params],
                           output='screen')]
        extra = []
        if not plan_only:
            core += [ExecuteProcess(cmd=['/opt/nero/control_gate'], output='screen'),
                     LaunchNode(package='controller_manager', executable='ros2_control_node',
                                parameters=[description, str(path)], output='screen')]
            extra.append(LaunchNode(package='controller_manager', executable='spawner',
                                    arguments=['arm_controller', '--controller-manager-timeout', '20']))
        if gui:
            rviz = yaml.safe_load((VENDOR.parent / 'agx_arm_moveit/config/moveit.rviz').read_text())
            rviz['Visualization Manager']['Global Options']['Fixed Frame'] = BASE
            view = rviz['Visualization Manager']['Views']['Current']
            view.update({'Distance': 2.25, 'Pitch': .64, 'Yaw': -1.94,
                         'Focal Point': {'X': .30, 'Y': -.12, 'Z': .23}})
            rviz['Window Geometry']['Width'] = 1640
            path = stage / 'field.rviz'
            path.write_text(yaml.safe_dump(rviz))
            extra.append(LaunchNode(package='rviz2', executable='rviz2',
                                    additional_env={'LIBGL_ALWAYS_SOFTWARE': '1', 'LP_NUM_THREADS': '4'},
                                    arguments=['-d', str(path)], parameters=[params]))
        return launch_all(core+extra, core)


def command(*args):
    os.execvp(args[0], args)


def check_existing(names):
    rclpy.init(args=[])
    node = Node('nero_field_start_check')
    try:
        deadline = time.monotonic()+1.4
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.08)
            active = {ns.rstrip('/')+'/'+n for n, ns in node.get_node_names_and_namespaces()}
            duplicates = active.intersection(names)
            if duplicates:
                raise RuntimeError('기존 실행 터미널을 확인하세요: '+', '.join(sorted(duplicates)))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def require_can_interface(interface):
    try:
        socket.if_nametoindex(interface)
        device = Path("/sys/class/net") / interface
        kind = int((device / "type").read_text())
        flags = int((device / "flags").read_text(), 16)
    except OSError as error:
        raise ValueError(f"CAN 인터페이스 {interface}을 찾을 수 없습니다.") from error
    if kind != 280:  # Linux ARPHRD_CAN
        raise ValueError(f"{interface}은 SocketCAN 인터페이스가 아닙니다.")
    if not flags & 1:  # Linux IFF_UP
        raise ValueError(f"{interface}이 내려가 있습니다. 실제 CAN 어댑터 설정을 확인하세요.")


def nero_driver_command(interface):
    return ['ros2', 'launch', 'agx_arm_ctrl', 'start_single_agx_arm.launch.py',
            'arm_type:=nero', 'effector_type:=none', f'can_port:={interface}',
            'auto_enable:=false', 'control_enabled:=false', 'fast_mode:=false', 'speed_percent:=10']


def g2_nodes(options):
    interface = options.sdk_can or options.g2_can
    binary = HERE/'build'/'gripper_node'
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f'G2 드라이버가 없습니다. {HERE}/run_field.sh build-g2')
    driver = ExecuteProcess(cmd=[str(binary), '--ros-args', '-p', f'can_interface:={interface}'],
                            output='screen')
    panel_cmd = [sys.executable, '-u', str(HERE/'g2_startup.py')]
    if not hasattr(options, 'arm_can'):
        panel_cmd.append('--standalone')
    elif getattr(options, 'headless', False):
        panel_cmd.append('--headless')
    panel = ExecuteProcess(cmd=panel_cmd, output='screen')
    if not options.sdk_can:
        return [driver, panel]

    bridge = ExecuteProcess(cmd=[sys.executable, '-u', str(HERE / 'g2_can_bridge.py'),
                                 options.g2_can, options.sdk_can, '--motor-id', str(options.motor_id),
                                 '--feedback-id', str(options.feedback_id)], output='screen')
    # The driver sends initialization packets immediately upon startup.
    # Launch it only after the adapter has verified the configured physical addresses.
    buffer = bytearray()
    started = False

    def start_when_ready(event):
        nonlocal started
        if started:
            return
        buffer.extend(event.text)
        while b'\n' in buffer:
            end = buffer.index(b'\n')
            line = bytes(buffer[:end]).rstrip(b'\r')
            del buffer[:end + 1]
            if line == b'G2_BRIDGE_READY':
                started = True
                return [driver, panel]

    def finish_control(event, context):
        if event.returncode and not context.is_shutdown:
            raise RuntimeError(f'G2 제어 구성요소가 종료 코드 {event.returncode}로 중단됐습니다.')
        return [Shutdown(reason='G2 control exited')]

    exits = [RegisterEventHandler(OnProcessExit(target_action=node, on_exit=finish_control))
             for node in (bridge, driver, panel)]
    return [*exits, RegisterEventHandler(OnProcessIO(target_action=bridge, on_stdout=start_when_ready)), bridge]


def check_g2_bus(interface):
    """Refuse the active NERO bus before the AIRBOT SDK can transmit."""
    can_frame = struct.Struct("=IB3x8s")
    seen = set()
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind((interface,))
        deadline = time.monotonic()+.35
        while (remaining := deadline-time.monotonic()) > 0:
            bus.settimeout(remaining)
            try:
                can_id, _, _ = can_frame.unpack(bus.recv(can_frame.size))
            except socket.timeout:
                break
            seen.add(can_id)
            if 0x2A1 in seen and seen.intersection(range(0x251, 0x258)):
                raise RuntimeError(f"{interface}에서 NERO 피드백을 받았습니다. G2 전용 CAN 경로를 사용하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode')
    args, rest = parser.parse_known_args()
    mode = args.mode
    cfg = yaml.safe_load(CONFIG.read_text())
    owners = {'camera': {'/nero_supply/d435'}, 'driver': {'/agx_arm_ctrl_single_node'},
              'moveit': {'/move_group', '/controller_manager', '/robot_state_publisher'},
              'g2': {'/airbot_g2_control'}, 'perception': {'/nero_g2_calibrated_tf', '/measure_b1'}}
    if mode in owners:
        check_existing(owners[mode])
    if mode == 'cad-origin':
        mount = cad_camera_origin(calibration(cfg))
        pos = ' '.join(f'{v:.9f}' for v in mount[:3, 3])
        angles = Rotation.from_matrix(mount[:3, :3]).as_euler('xyz')
        rpy = ' '.join(f'{v:.9f}' for v in angles)
        print(CELL/'photo_cell.urdf', '· d435_supply_joint (d435_supply_bracket → d435_supply)')
        print(f'<origin xyz="{pos}" rpy="{rpy}" />  (m / rad)')
        return 0
    if mode == 'check':
        from detect_b1 import Detector
        from field_pick import FieldMission
        from agx_arm_ctrl import agx_arm_ctrl_single_node
        from can.interfaces.socketcan import SocketcanBus
        with tempfile.TemporaryDirectory() as staging:
            model(dict(cfg, tcp_z_mm=140.5, jaw_zero_gap_mm=26.44), Path(staging))
        Detector(HERE / 'b1_head.onnx')
        for pkg in ('topic_based_ros2_control', 'joint_trajectory_controller', 'realsense2_camera',
                    'airbot_gripper_control', 'agx_arm_ctrl', 'parcel_interfaces', 'nero_g2_calibration'):
            subprocess.run(['ros2', 'pkg', 'prefix', pkg], check=True)
        print('Humble 모델·YOLO·드라이버 설치 확인. 현재 보정 파일:', cfg['calibration_file'])
        return 0
    if mode == 'test':
        command(sys.executable, '-u', str(HERE / 'test_field.py'))
    if mode == '_feedback':
        from field_pick import initialize_workspace
        from power_on import installed_arm_limits
        if rest:
            cfg = yaml.safe_load(Path(rest[0]).read_text())
        rclpy.init(args=[])
        node = Feedback(installed_arm_limits())
        try:
            initialize_workspace(node, cfg)
            rclpy.spin(node)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    elif mode == 'perception':
        perception(cfg)
    elif mode in ('moveit', '_bare-moveit', '_pickup-moveit'):
        if rest not in ([], ['--rviz']):
            parser.error('moveit [--rviz]')
        if mode == '_pickup-moveit':
            preview = any(cfg.get(k) is None for k in ('tcp_z_mm', 'jaw_zero_gap_mm', 'tip_contact_to_end_mm'))
            if preview:
                print('팁 실측 대기 · CAD를 포함한 계획 전용 MoveIt을 시작합니다.', flush=True)
            return start_moveit(slot_tip_config(cfg), bool(rest), plan_only=preview)
        return start_moveit(cfg, bool(rest), pickup_tips=mode == 'moveit')
    elif mode == 'wrist-plan':
        wrist = argparse.ArgumentParser(prog='run_field.sh wrist-plan')
        wrist.add_argument('can')
        wrist.add_argument('--stroke-mm', required=True, type=float)
        wrist.add_argument('--rviz', action='store_true')
        options = wrist.parse_args(rest)
        if not 0 <= options.stroke_mm <= MAX_STROKE * 1000:
            wrist.error('--stroke-mm: G2 모델 스트로크는 0~72 mm입니다.')
        require_can_interface(options.can)
        check_existing(owners['moveit'] | {'/nero_wrist_planning_state'})
        from wrist_moveit import launch_wrist_plan
        return launch_wrist_plan(cfg, options.can, options.stroke_mm / 1000, options.rviz)
    elif mode == 'driver':
        if len(rest) > 1:
            parser.error('driver [CAN]')
        command(*nero_driver_command((rest or ['can0'])[0]))
    elif mode == 'camera-view':
        command('ros2', 'run', 'rqt_image_view', 'rqt_image_view', '/nero_supply/d435/color/image_raw')
    elif mode == 'camera':
        command('ros2', 'launch', 'realsense2_camera', 'rs_launch.py', 'camera_namespace:=nero_supply',
                'camera_name:=d435', 'serial_no:=_'+str(cfg['camera_serial']), 'enable_depth:=true',
                'enable_color:=true', 'enable_sync:=true', 'align_depth.enable:=true')
    elif mode in ('g2-view', '_g2-view-joints'):
        if rest not in ([], ['--live']):
            parser.error('g2-view [--live]')
        from g2_view import launch_view, run_feedback
        if mode == '_g2-view-joints':
            return run_feedback(bool(rest))
        check_existing({'/nero_g2_view_state', '/nero_g2_view_joints'})
        return launch_view(bool(rest))
    elif mode in ('g2', 'nero-g2', 'nero-g2-moveit'):
        gripper = argparse.ArgumentParser(prog=f'run_field.sh {mode}')
        if mode != 'g2':
            gripper.add_argument('arm_can')
        if mode == 'nero-g2':
            gripper.add_argument('--headless', action='store_true',
                                 help='통합 제어창용 · 모터 제어판과 RViz 창 생략')
        if mode == 'nero-g2-moveit':
            gripper.add_argument('--pickup-tips', action='store_true', help='65 mm 연장 팁 모델')
        gripper.add_argument('g2_can', help='G2 전용 CAN')
        gripper.add_argument('--sdk-can', help='주소 변환 시 SDK 전용으로 준비한 vcan')
        gripper.add_argument('--motor-id', type=lambda v: int(v, 0), default=7)
        gripper.add_argument('--feedback-id', type=lambda v: int(v, 0), default=0x707)
        options = gripper.parse_args(rest)
        if not options.sdk_can and (options.motor_id, options.feedback_id) != (7, 0x707):
            gripper.error('사용자 지정 주소에는 --sdk-can 가상 인터페이스가 필요합니다.')
        interfaces = [options.g2_can]
        if options.sdk_can:
            interfaces.append(options.sdk_can)
        if mode != 'g2':
            interfaces.append(options.arm_can)
        if len(set(interfaces)) != len(interfaces):
            gripper.error('각 CAN 역할에는 서로 다른 인터페이스가 필요합니다.')
        for interface in interfaces:
            require_can_interface(interface)
        check_g2_bus(options.g2_can)
        nodes = g2_nodes(options)
        if mode == 'g2':
            return launch_all(nodes, nodes)
        in_use = owners['driver'] | owners['g2'] | {'/nero_g2_view_state', '/nero_g2_view_joints'}
        if mode == 'nero-g2-moveit':
            in_use |= owners['moveit'] | {'/nero_field_feedback', '/control_gate'}
        check_existing(in_use)
        arm_driver = ExecuteProcess(cmd=nero_driver_command(options.arm_can), output='screen')
        if mode == 'nero-g2-moveit':
            if not options.sdk_can:
                import can
                from g2_can_bridge import verify_g2
                with can.Bus(interface='socketcan', channel=options.g2_can, ignore_config=True) as bus:
                    verify_g2(bus, options.motor_id, options.feedback_id)
            model_mode = '_pickup-moveit' if options.pickup_tips else '_bare-moveit'
            moveit = ExecuteProcess(cmd=[sys.executable, '-u', __file__, model_mode, '--rviz'],
                                    output='screen')
            print(f'NERO {options.arm_can} · G2 {options.g2_can} · {model_mode} 실측 피드백으로 MoveIt 시작',
                  flush=True)
            processes = [arm_driver, *nodes, moveit]
            return launch_all(processes, processes)
        if options.headless:
            processes = [arm_driver, *nodes]
            print(f'NERO {options.arm_can} · G2 {options.g2_can} · 통합 제어창용 드라이버', flush=True)
            return launch_all(processes, processes)
        from g2_view import launch_view
        print(f'NERO {options.arm_can} · G2 {options.g2_can} · 두 장비 피드백과 결합 RViz 시작', flush=True)
        return launch_view(True, drivers=[arm_driver, *nodes])
    elif mode in ('enable-arm', 'disable-arm'):
        data = '{data: true}' if mode == 'enable-arm' else '{data: false}'
        command('ros2', 'service', 'call', '/enable_agx_arm', 'std_srvs/srv/SetBool', data)
    elif mode in ('measure', 'hover', 'transfer'):
        from field_pick import run
        return run(cfg, mode, rest)
    else:
        parser.error('알 수 없는 명령: '+mode)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyError, TimeoutError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
