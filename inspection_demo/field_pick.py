"""Measured RGB-D → NERO MoveIt → real G2 for one B1 on a stationary inspection tray."""

import argparse
import math
import os
import select
import signal
import sys
import time
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from action_msgs.srv import CancelGoal
from builtin_interfaces.msg import Duration
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (AllowedCollisionEntry, AttachedCollisionObject, BoundingVolume,
                             CollisionObject, Constraints, DisplayTrajectory, MoveItErrorCodes, ObjectColor,
                             OrientationConstraint, PlanningScene, PlanningSceneComponents,
                             PositionConstraint, RobotState)
from moveit_msgs.srv import (ApplyPlanningScene, GetCartesianPath, GetMotionPlan, GetPlanningScene,
                             GetStateValidity)
from parcel_interfaces.srv import MeasureBox
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, ColorRGBA, Header
from unique_identifier_msgs.msg import UUID
from tf2_ros import Buffer, TransformException, TransformListener

from detect_b1 import transform_matrix
from field_runtime import (ARM_JOINTS, BASE, FINGERS, FLOOR, G2, G2_SENT, JAWS, MAX_STROKE, OPTICAL, TRAY, calibration,
                           dimension, frame_pose, fresh, origin, values, vector, workspace_layout)
from g2_effort import EffortWindow, GripStop, check_effort, reference
from grasp_model import CELL, CLOSED_GAP, JAW_DATUM, TCP_Z

BOX, PLACED = 'field_b1', 'field_b1_on_tray'
SUPPORT = 'field_supply'
SPEED = .10


def pose(matrix):
    xyz = matrix[:3, 3].tolist()
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()
    return Pose(position=Point(**dict(zip('xyz', xyz))), orientation=Quaternion(**dict(zip('xyzw', q))))


def xyz(v):
    return np.array([v.x, v.y, v.z])


def matrix(p):
    out = np.eye(4)
    q = p.orientation
    out[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    out[:3, 3] = xyz(p.position)
    if not np.isfinite(out).all():
        raise ValueError('자세에 유한하지 않은 값이 있습니다.')
    return out


def offset(frame, displacement):
    out = frame.copy()
    out[:3, 3] += frame[:3, :3] @ displacement
    return out


def angle_error(a, b):
    return (Rotation.from_matrix(a[:3, :3]).inv()*Rotation.from_matrix(b[:3, :3])).magnitude()


def collision(name, kind, dims, location, frame=BASE):
    item = CollisionObject(id=name, header=Header(frame_id=frame), operation=CollisionObject.ADD)
    item.pose.orientation.w = 1.
    item.primitives = [SolidPrimitive(type=kind, dimensions=np.asarray(dims, dtype=float).tolist())]
    item.primitive_poses = [pose(location)]
    return item


def remove(name):
    return CollisionObject(id=name, operation=CollisionObject.REMOVE)


def supply_surface(cfg):
    cad = ET.parse(CELL / 'photo_cell.urdf').getroot()
    return workspace_layout(cfg, cad)[2]


def camera_obstacles(cfg, cad):
    """Use the calibrated supply camera and the other fixed fixtures in the cell URDF."""
    chain = {j.find('child').get('link'): j for j in cad.findall('joint')}
    base = np.linalg.inv(origin('nero_base_link', chain))
    extrinsic = cfg['camera_link_in_optical']
    optical_link = np.eye(4)
    optical_link[:3, 3] = vector(extrinsic['translation_m'], 3, 'camera_link translation_m')
    optical_link[:3, :3] = Rotation.from_quat(
        vector(extrinsic['quaternion_xyzw'], 4, 'camera_link quaternion_xyzw')).as_matrix()
    supply = calibration(cfg) @ optical_link
    fixtures = ('d435_supply', 'd435_carousel_overview', 'd435_side_label', 'd435_pallet',
                'd435_supply_bracket', 'd435_carousel_overview_bracket', 'd435_top_bracket_cad',
                'd435_side_label_bracket', 'd435_pallet_bracket', 'nero_overhead_rail',
                'nero_front_post', 'nero_rear_post', 'panda_overhead_rail', 'panda_front_post',
                'panda_rear_post', 'front_end_tie', 'rear_end_tie')
    objects = []
    for name in fixtures:
        link = cad.find(f"link[@name='{name}']")
        parts = link.findall('collision')
        if not parts:
            raise ValueError('누락된 카메라 충돌 형상 · '+name)
        frame = supply if name == 'd435_supply' else base @ origin(name, chain)
        for i, part in enumerate(parts):
            local = np.eye(4)
            datum = part.find('origin')
            if datum is not None:
                local[:3, 3] = np.fromstring(datum.get('xyz', '0 0 0'), sep=' ')
                local[:3, :3] = Rotation.from_euler(
                    'xyz', np.fromstring(datum.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            box = part.find('geometry/box')
            if box is not None:
                dims = np.fromstring(box.get('size'), sep=' ')
            elif name == 'd435_top_bracket_cad':
                # Local bounding box of the binary top-bracket STL, before
                # the URDF collision origin rotates it into the bracket frame.
                mesh = part.find('geometry/mesh')
                data = Path(unquote(urlsplit(mesh.get('filename')).path)).read_bytes()
                triangles = np.frombuffer(data, dtype=[('normal', '<3f4'), ('corners', '<9f4'),
                                                       ('flag', '<u2')], offset=84)
                points = triangles['corners'].reshape(-1, 3)*np.fromstring(mesh.get('scale'), sep=' ')
                dims = np.ptp(points, axis=0)
                local = offset(local, points.min(axis=0)+dims/2)
            else:
                raise ValueError('지원하지 않는 고정 구조물 형상 · '+name)
            if dims.shape != (3,) or not np.isfinite(dims).all() or min(dims) <= 0:
                raise ValueError('카메라 충돌체 크기 오류 · '+name)
            key = 'field_'+name+(f'_{i+1}' if len(parts) > 1 else '')
            objects.append(collision(key, SolidPrimitive.BOX, dims, frame @ local))
    return objects


def workspace_objects(cfg):
    cad = ET.parse(CELL / 'photo_cell.urdf').getroot()
    table, pivot, surface, anchor = workspace_layout(cfg, cad)
    span = vector(cfg['supply_size_mm'], 2, 'supply_size_mm') / 1000
    if np.any(span <= 0):
        raise ValueError('공급 영역의 폭은 양수여야 합니다.')
    mat = cad.find("link[@name='supply_board']/collision/geometry/box")
    thickness = float(mat.get('size').split()[2])
    # Table mesh bounds rounded outwards. Reserve the space below the worktop too.
    # The 165 mm carousel arm carries a 65 mm radius plate. The 15 mm
    # planning margin exceeds the ~7 mm apparent CAD offset in the RGB view.
    height = anchor[2, 3]
    radius = np.linalg.norm(anchor[:2, 3]) + .065 + .015
    objects = [
        collision('field_worktable', SolidPrimitive.BOX, [1.202, 1.052, .700],
                  offset(table, [0, 0, -.350])),
        collision('field_bench', SolidPrimitive.CYLINDER, [height, radius],
                  offset(pivot, [0, 0, height/2])),
        collision(SUPPORT, SolidPrimitive.BOX, [*span, thickness],
                  offset(surface, [0, 0, -thickness/2])),
    ]
    objects.extend(camera_obstacles(cfg, cad))
    for item in cfg.get('extra_obstacles', []):
        extra = dict(extra_xyz_mm=item['xyz_mm'], extra_rpy_deg=item.get('rpy_deg', [0, 0, 0]))
        dims = vector(item['size_mm'], 3, 'size_mm')/1000
        if min(dims) <= 0:
            raise ValueError('추가 충돌체의 치수를 확인하세요.')
        objects.append(collision('field_fixture_'+item['name'], SolidPrimitive.BOX, dims, frame_pose(extra, 'extra')))
    return objects


def world_update(objects):
    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    scene.world.collision_objects = list(objects)
    colors = {'field_worktable': (.46, .52, .57, .14), 'field_bench': (.99, .56, .12, .23),
              SUPPORT: (.05, .43, .38, 1.), 'field_home_ceiling': (.98, .38, .12, .07),
              'field_hover_supply_volume': (.03, .57, .76, .18)}
    for obj in objects:
        if obj.id.startswith('field_d435_'):
            colors[obj.id] = (.14, .48, .96, .85)
        elif obj.id.endswith(('_rail', '_tie', '_post_1', '_post_2')):
            colors[obj.id] = (.45, .52, .60, .55)
        if obj.id in colors and obj.operation == CollisionObject.ADD:
            r, g, b, a = colors[obj.id]
            scene.object_colors.append(ObjectColor(id=obj.id, color=ColorRGBA(r=r, g=g, b=b, a=a)))
    return scene


def initialize_workspace(node, cfg):
    """Install collision bodies at MoveIt startup, including manual RViz planning."""
    client = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    deadline = time.monotonic()+20.
    while not client.service_is_ready():
        if time.monotonic() > deadline:
            raise RuntimeError('작업대 등록 실패 · MoveIt 계획 장면 서비스 대기 시간 초과')
        rclpy.spin_once(node, timeout_sec=.05)
    scene = world_update(workspace_objects(cfg))
    future = client.call_async(ApplyPlanningScene.Request(scene=scene))
    rclpy.spin_until_future_complete(node, future, timeout_sec=5.)
    if not future.done() or not future.result().success:
        raise RuntimeError('탁상·검사대·공급판 충돌체 등록 실패')
    node.destroy_client(client)
    node.get_logger().info('탁상·검사대·공급판·카메라 및 지지대 충돌체 등록 완료')


def jaw_down(top):
    # Local +X is the closing axis, ±along the short side. Local +Z points down.
    long_sign = math.pi if top[0, 0] < 0 else 0.
    result = top.copy()
    result[:3, :3] = top[:3, :3] @ Rotation.from_euler(
        'ZX', [long_sign+math.pi/2, math.pi]).as_matrix()
    return result


def geometry(top, size, cfg):
    clearance = dimension(cfg, 'tip_above_support_mm')
    if size.shape != (3,) or not np.isfinite(size).all() or min(size) <= 0 or not clearance < size[2]:
        raise ValueError('B1 높이·파지 깊이를 확인하세요.')
    center = offset(top, [0, 0, -size[2]/2])
    down = jaw_down(top)
    pick = offset(down, [0, 0, size[2]-clearance])
    hover = offset(down, [0, 0, -dimension(cfg, 'hover_above_top_mm')])
    return center, pick, hover


class NoPath(RuntimeError):
    """The current scene has no planned path for this target pose."""


class FieldMission(Node):
    def __init__(self, cfg, *, observed_support=False):
        super().__init__('nero_slot_pick' if observed_support else 'nero_b1_field_task')
        self.cfg = cfg
        self.expected_camera = calibration(cfg)
        self.floor = None if observed_support else frame_pose(cfg, 'supply')
        self.tray = None if cfg['station_input_xyz_mm'] is None else frame_pose(cfg, 'station_input')
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.measure = self.create_client(MeasureBox, '/inspection/measure_b1')
        self.plan = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.cartesian = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.valid = self.create_client(GetStateValidity, '/check_state_validity')
        self.scene = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.read_scene = self.create_client(GetPlanningScene, '/get_planning_scene')
        self.execute = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
        self.cancel = self.create_client(CancelGoal, '/execute_trajectory/_action/cancel_goal')
        arm_action = '/arm_controller/follow_joint_trajectory/_action/'
        self.arm_cancel = self.create_client(CancelGoal, arm_action+'cancel_goal')
        self.arm_goals = ()
        self.create_subscription(GoalStatusArray, arm_action+'status',
            lambda m: setattr(self, 'arm_goals', m.status_list),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.preview = self.create_publisher(DisplayTrajectory, '/display_planned_path', 1)
        if os.environ.get('NERO_CONSOLE') == '1':
            from preview_digest import Preview
            self.preview = Preview(self.preview)
        self.command = self.create_publisher(JointState, '/airbot/gripper/command', 1)
        self.joints = self.gripper = None
        self.enabled = False
        self.enabled_time = 0.
        self.gripper_required = False
        self.sent = self.arm_report = None
        self.create_subscription(JointState, G2_SENT, lambda m: setattr(self, 'sent', m), 1)
        self.create_subscription(DiagnosticArray, '/feedback/arm_status',
                                 lambda m: setattr(self, 'arm_report', m), qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', lambda m: setattr(self, 'joints', m), qos_profile_sensor_data)
        self.create_subscription(JointState, G2, lambda m: setattr(self, 'gripper', m), qos_profile_sensor_data)
        self.create_subscription(Bool, '/airbot/gripper/enabled', self.enable_feedback, 1)

    def confirm(self, word, instruction):
        print(instruction+' · '+word+' 입력 > ', end='', flush=True)
        while not select.select([sys.stdin], [], [], 0)[0]:
            rclpy.spin_once(self, timeout_sec=.05)
            if self.gripper_required:
                self.monitor()
        if sys.stdin.readline().strip() != word:
            raise RuntimeError('현장 확인 단계에서 중지했습니다.')

    def enable_feedback(self, msg):
        self.enabled, self.enabled_time = msg.data, time.monotonic()

    def wait(self, future, timeout, monitor=None):
        end = time.monotonic()+timeout
        while not future.done() and time.monotonic() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.025)
            if monitor:
                monitor()
        if not future.done():
            raise TimeoutError('ROS 응답 시간 초과')
        return future.result()

    def call(self, client, request, timeout=8.):
        if not client.wait_for_service(timeout_sec=4.):
            raise RuntimeError('서비스 연결을 확인하세요: '+client.srv_name)
        monitor = self.monitor if self.gripper_required else None
        return self.wait(client.call_async(request), timeout, monitor)

    def transform(self, name, stamp=None, recent=False):
        end = time.monotonic()+3.
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.02)
            try:
                tf = self.tf.lookup_transform(BASE, name, stamp or Time())
                if not recent or fresh(self, tf):
                    return transform_matrix(tf)
            except TransformException:
                pass
        raise RuntimeError('최신 TF 대기 실패: '+name)

    def observe(self):
        result = self.call(self.measure, MeasureBox.Request())
        if not result.success:
            raise RuntimeError(result.message)
        if result.top.header.frame_id != BASE or not fresh(self, result.top, 2.):
            raise ValueError('B1 관측의 기준 프레임 또는 시각이 유효하지 않습니다.')
        self.observation_stamp = result.top.header.stamp
        stamp = Time.from_msg(result.top.header.stamp)
        expected = {OPTICAL: self.expected_camera, FLOOR: self.floor}
        if self.tray is not None:
            expected[TRAY] = self.tray
        for name, reference in expected.items():
            actual = self.transform(name, stamp)
            if np.linalg.norm(actual[:3, 3]-reference[:3, 3]) > .0001 or angle_error(actual, reference) > .001:
                raise ValueError(name+'의 TF가 설정과 다릅니다. 발행기와 보정 세션을 확인하세요.')
        top, size = matrix(result.top.pose), xyz(result.size)
        center, pick, hover = geometry(top, size, self.cfg)
        closing_axis = pick[:3, 0]
        yaw = math.degrees(math.atan2(closing_axis[1], closing_axis[0])) % 180
        print(f'B1 신뢰도 {result.confidence:.3f} · {BASE} / mm · 파지축 yaw {yaw:.1f}° (180° 주기)')
        for label, p in [('윗면 중심', top), ('물체 중심', center), ('파지 TCP', pick), ('접근 TCP', hover)]:
            print(label, np.round(p[:3, 3]*1000, 1))
        print('긴 변 · 짧은 변 · 바닥 대비 높이 mm', np.round(size*1000, 1), flush=True)
        return top, size, center, pick, hover, yaw

    def state(self):
        if not fresh(self, self.joints):
            raise RuntimeError('NERO·G2 실측 관절 피드백이 끊겼습니다.')
        values(self.joints, ARM_JOINTS + JAWS)
        return RobotState(joint_state=self.joints, is_diff=True)

    def current_gap(self):
        if not self.enabled or time.monotonic()-self.enabled_time > .25:
            raise RuntimeError('G2 모터가 꺼졌거나 활성 상태 수신이 지연됐습니다.')
        if not fresh(self, self.gripper, .1):
            raise RuntimeError('G2 활성 중 개도 측정값이 없거나 100 ms 이상 지연됐습니다.')
        width = values(self.gripper, ('g2_joint',))[0]
        if list(self.gripper.name) != ['g2_joint'] or not 0 <= width <= MAX_STROKE:
            raise RuntimeError('G2 실측 개도가 허용 범위를 벗어났습니다.')
        return dimension(self.cfg, 'jaw_zero_gap_mm') + width

    def monitor(self):
        self.state()
        # Monitor device health and mechanical limits only. No in-flight grasp inference.
        if self.gripper_required:
            self.current_gap()

    def wait_arm_report(self, after_ns, deadline):
        # Ask for a new NERO status following the action result. Never infer
        # arrival from an application-defined joint or TCP error band.
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.025)
            self.monitor()
            msg = self.arm_report
            if not fresh(self, msg) or Time.from_msg(msg.header.stamp).nanoseconds <= after_ns:
                continue
            if len(msg.status) != 1 or msg.status[0].level != DiagnosticStatus.OK:
                raise RuntimeError('NERO 상태 오류. 도착을 확인하지 못했습니다.')
            status = dict((kv.key, kv.value) for kv in msg.status[0].values)
            if status.get('motion_status') == '0':
                return
        raise RuntimeError('NERO 자체 도착 신호를 확인하지 못했습니다.')

    def read(self, flags):
        req = GetPlanningScene.Request()
        req.components.components = flags
        return self.call(self.read_scene, req).scene

    def apply(self, world=(), attached=(), acm=None):
        scene = world_update(world)
        scene.robot_state.attached_collision_objects = list(attached)
        if acm is not None:
            scene.allowed_collision_matrix = acm
        if not self.call(self.scene, ApplyPlanningScene.Request(scene=scene)).success:
            raise RuntimeError('MoveIt 계획 장면 반영 실패')

    def support_contact(self, allow, box=BOX, support=SUPPORT):
        acm = self.read(PlanningSceneComponents.ALLOWED_COLLISION_MATRIX).allowed_collision_matrix
        for name in (box, support):
            if name not in acm.entry_names:
                acm.entry_names.append(name)
                for row in acm.entry_values:
                    row.enabled.append(False)
                acm.entry_values.append(AllowedCollisionEntry(enabled=[False]*len(acm.entry_names)))
        i, j = map(acm.entry_names.index, (box, support))
        acm.entry_values[i].enabled[j] = acm.entry_values[j].enabled[i] = allow
        self.apply(acm=acm)

    def verify_model(self):
        # SideEntry already has this client. Do not accumulate DDS endpoints
        # while checking the model before each proposed and approved path.
        if not hasattr(self, 'params'):
            self.params = self.create_client(GetParameters, '/move_group/get_parameters')
        result = self.call(self.params, GetParameters.Request(names=['robot_description', 'use_sim_time']))
        description, sim = result.values
        root = ET.fromstring(description.string_value)
        tcp = root.find("joint[@name='tcp_joint']/origin")
        plugin = root.find("ros2_control/hardware/plugin")
        if (sim.bool_value or tcp is None or plugin is None or
                plugin.text != 'topic_based_ros2_control/TopicBasedSystem'):
            raise ValueError('집기 팁과 실측 제어기를 쓰는 field MoveIt을 시작하세요.')
        expected_z = dimension(self.cfg, 'tcp_z_mm')
        expected_jaw = JAW_DATUM + (dimension(self.cfg, 'jaw_zero_gap_mm')-CLOSED_GAP)/2
        def matches(element, key, expected):
            if element is None:
                return False
            vals = np.fromstring(element.get(key, ''), sep=' ')
            return vals.shape == (3,) and np.allclose(vals, expected, atol=1e-5, rtol=0)

        if not matches(tcp, 'xyz', [0, 0, expected_z]) or not matches(tcp, 'rpy', [0, 0, 0]):
            raise ValueError('MoveIt TCP가 field_setup.yaml과 다릅니다. moveit을 다시 시작하세요.')
        for finger in FINGERS:
            tip = root.find(f"link[@name='{finger}']/collision[@name='pickup_tip_collision']")
            if (tip is None or not matches(tip.find('origin'), 'xyz', [.012+expected_z-TCP_Z, 0, expected_jaw]) or
                    not matches(tip.find('origin'), 'rpy', [0, math.pi/2, 0]) or
                    not matches(tip.find('geometry/mesh'), 'scale', [.001]*3)):
                raise ValueError('MoveIt의 연장 팁 장착 위치·방향·충돌 메시가 설정과 다릅니다.')

    def prepare_scene(self, center, size, transfer):
        self.verify_model()
        old = self.read(PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS | PlanningSceneComponents.WORLD_OBJECT_NAMES)
        if old.robot_state.attached_collision_objects:
            raise RuntimeError('기존 부착 물체가 있습니다. 실제 파지 상태와 계획 장면을 먼저 대조하세요.')
        if transfer and any(o.id == PLACED for o in old.world.collision_objects):
            raise RuntimeError('투입 받침에 이전 상자가 기록되어 있습니다. 받침을 비우고 MoveIt을 다시 시작하세요.')
        self.apply(world=workspace_objects(self.cfg) + [collision(BOX, SolidPrimitive.BOX, size, center)])
        self.support_contact(False)

    def valid_start(self):
        state = self.state()
        result = self.call(self.valid, GetStateValidity.Request(robot_state=state))
        if not result.valid:
            contacts = [(c.contact_body_1, c.contact_body_2) for c in result.contacts[:4]]
            raise RuntimeError('실측 시작 자세가 충돌 중입니다: '+str(contacts))
        return state

    def plan_pose(self, target, straight, state=None, *, publish=True, path_constraints=None, via=()):
        if state is None:
            state = self.valid_start()
        goal = pose(target)
        header = Header(frame_id=BASE)
        if straight:
            if path_constraints is not None:
                raise ValueError('OMPL 경로 제약은 직선 서비스에 전달할 수 없습니다.')
            req = GetCartesianPath.Request(header=header, start_state=state, group_name='arm',
                    link_name='tcp_link', waypoints=[pose(p) for p in via]+[goal], max_step=.004, jump_threshold=3.,
                    revolute_jump_threshold=.15, avoid_collisions=True)
            result = self.call(self.cartesian, req, 12.)
            if result.error_code.val != MoveItErrorCodes.SUCCESS or result.fraction < .999999:
                raise NoPath(f'충돌 검사 직선 경로 {result.fraction:.1%}, 코드 {result.error_code.val}')
            traj = result.solution
            # Humble GetCartesianPath does not take velocity scaling. Stretch its timed trajectory.
            for p in traj.joint_trajectory.points:
                ns = round((p.time_from_start.sec*10**9+p.time_from_start.nanosec)/SPEED)
                p.time_from_start = Duration(sec=ns//10**9, nanosec=ns%10**9)
                p.velocities = [v*SPEED for v in p.velocities]
                p.accelerations = [a*SPEED*SPEED for a in p.accelerations]
        else:
            if via:
                raise ValueError('경유점은 직선 구간 서비스에만 전달할 수 있습니다.')
            position = PositionConstraint(header=header, link_name='tcp_link', weight=1.,
                constraint_region=BoundingVolume(primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE,
                dimensions=[.0015])], primitive_poses=[goal]))
            orient = OrientationConstraint(header=header, link_name='tcp_link', weight=1.,
                orientation=goal.orientation, absolute_x_axis_tolerance=.02,
                absolute_y_axis_tolerance=.02, absolute_z_axis_tolerance=.025)
            req = GetMotionPlan.Request()
            m = req.motion_plan_request
            m.start_state, m.group_name, m.pipeline_id = state, 'arm', 'ompl'
            m.goal_constraints = [Constraints(position_constraints=[position], orientation_constraints=[orient])]
            if path_constraints is not None:
                m.path_constraints = path_constraints
            m.allowed_planning_time, m.num_planning_attempts = 5., 4
            m.max_velocity_scaling_factor = m.max_acceleration_scaling_factor = SPEED
            result = self.call(self.plan, req, 15.).motion_plan_response
            if result.error_code.val != MoveItErrorCodes.SUCCESS:
                raise NoPath(f'MoveIt 계획 실패: {result.error_code.val}')
            traj = result.trajectory
        points = traj.joint_trajectory.points
        times = [p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in points]
        if not times or times[-1] <= 0 or any(b <= a for a, b in zip(times, times[1:])):
            raise RuntimeError('실행 가능한 시간 정보가 있는 궤적을 얻지 못했습니다.')
        if publish:
            self.preview.publish(DisplayTrajectory(trajectory_start=state, trajectory=[traj]))
        return traj, times[-1]

    def running_goals(self):
        return [s for s in self.arm_goals if s.status in
                (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)]

    def cancel_motion(self, goal_id, started_ns, accepted):
        # MoveIt may block its cancel service until the controller returns.
        # Scope both requests to a UUID. Never issue an all-goals cancel.
        request = CancelGoal.Request()
        request.goal_info.goal_id = goal_id
        arm_reply = None
        # Take one snapshot at the fault. Never select a new goal while
        # waiting for the cancellation replies.
        running = self.running_goals()
        if accepted and len(running) == 1:
            info = running[0].goal_info
            if (Time.from_msg(info.stamp).nanoseconds >= started_ns
                    and any(info.goal_id.uuid) and self.arm_cancel.service_is_ready()):
                stop = CancelGoal.Request()
                stop.goal_info.goal_id = info.goal_id
                try:
                    arm_reply = self.arm_cancel.call_async(stop)
                except RuntimeError as err:
                    print(f'팔 궤적 취소 요청 실패 · {err}', flush=True)
        moveit_reply = self.cancel.call_async(request)
        deadline = time.monotonic()+2.
        while time.monotonic() < deadline and rclpy.ok():
            if moveit_reply.done() and not self.running_goals() and (arm_reply is None or arm_reply.done()):
                break
            rclpy.spin_once(self, timeout_sec=.01)
        for name, reply in [('arm_controller', arm_reply), ('MoveIt', moveit_reply)]:
            if reply is not None:
                code = reply.result().return_code if reply.done() else 'timeout'
                print(f'{name} 취소 응답 {code}', flush=True)
        print('실물 정지 상태를 현장에서 확인하세요.', flush=True)

    def move(self, label, target, *, straight=False, execute=True, planned=None, before_send=None):
        self.monitor()
        traj, duration = planned if planned is not None else self.plan_pose(target, straight)
        print(f'{label} · MoveIt 계획 {duration:.1f} s', flush=True)
        if not execute:
            return
        self.monitor()
        if not self.execute.wait_for_server(timeout_sec=3.):
            raise RuntimeError('MoveIt 실행 서버 연결 실패')
        if self.running_goals():
            raise RuntimeError('진행 중인 팔 궤적이 있습니다.')
        self.monitor()
        if before_send is not None:
            # This check must still run after waiting for the action server.
            before_send()
        goal_id = UUID(uuid=list(uuid4().bytes))
        started_ns = self.get_clock().now().nanoseconds
        goal = None
        try:
            goal = self.wait(self.execute.send_goal_async(ExecuteTrajectory.Goal(trajectory=traj),
                                                         goal_uuid=goal_id), 4., self.monitor)
            self.monitor()
            if not goal.accepted:
                raise RuntimeError('MoveIt 실행 거절')
            deadline = time.monotonic()+duration*2+8
            result = self.wait(goal.get_result_async(), duration*2+8, self.monitor)
        except (RuntimeError, ValueError, KeyboardInterrupt, TimeoutError):
            try:
                self.cancel_motion(goal_id, started_ns, goal is not None and goal.accepted)
            except Exception as err:
                print(f'취소 응답 미확인 · 현장에서 실제 정지 확인 필요 · {err}', flush=True)
            raise
        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'{label} 실물 제어기 실패: {result.result.error_code.val}')
        self.wait_arm_report(self.get_clock().now().nanoseconds, deadline)
        actual = self.transform('tcp_link', recent=True)
        delta = np.linalg.norm(actual[:3, 3]-target[:3, 3])
        degrees = math.degrees(angle_error(actual, target))
        print(f'{label} · 관절 피드백 기반 TCP 목표차 {delta*1000:.1f} mm / {degrees:.1f}°', flush=True)

    def jaws(self, target, contact=None, *, clear_width=None, release=False):
        if release and (contact is not None or clear_width is None):
            raise ValueError('놓기에는 통과 폭만 지정하세요.')
        event = 'release' if release else 'grip' if contact is not None else None
        checked_ns = None
        if event:
            count, ranges = reference(self.cfg, event)
            window = EffortWindow(count)
        zero = dimension(self.cfg, 'jaw_zero_gap_mm')
        stroke = GripStop.stroke_for_gap(target, zero)
        initial = self.current_gap()
        if contact is not None and not target < contact < initial:
            raise RuntimeError('물체 폭과 열린 팁 간격을 먼저 확인하세요.')
        if not self.command.get_subscription_count() or not self.count_publishers(G2_SENT):
            raise RuntimeError('G2 통합 드라이버의 명령 또는 전송 상태 토픽이 없습니다.')
        self.sent = None
        cmd = JointState(name=['g2_joint'], position=[stroke])
        cmd.header.stamp = self.get_clock().now().to_msg()
        self.gripper_required = True
        requested = Time.from_msg(cmd.header.stamp).nanoseconds
        self.monitor()
        self.command.publish(cmd)
        deadline = time.monotonic()+18
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            self.monitor()
            gap = self.current_gap()
            if self.sent is None:
                continue
            sent_ns = Time.from_msg(self.sent.header.stamp).nanoseconds
            if sent_ns <= requested:
                continue
            # Compare two command messages, never a measured width to a setpoint.
            if self.sent.name != cmd.name or self.sent.position != cmd.position:
                raise RuntimeError('다른 G2 명령이 전송됐습니다.')
            stamp_ns = Time.from_msg(self.gripper.header.stamp).nanoseconds
            if stamp_ns <= sent_ns:
                continue
            if event and checked_ns is None:
                # Evaluate exactly once, independently of opening clearance or retreat.
                score = window.feed(sent_ns, stamp_ns, self.gripper.effort)
                if score is None:
                    continue
                check_effort(event, score, ranges)
                checked_ns = sent_ns
            elif checked_ns is not None and sent_ns != checked_ns:
                raise RuntimeError('놓기 확인 후 다른 G2 명령이 전송됐습니다.')
            if clear_width is not None and gap <= clear_width:
                continue
            print(f'G2 명령 전송 후 실측 팁 간격 {gap*1000:.2f} mm · 실제 접촉·개방은 현장 확인', flush=True)
            return gap
        raise RuntimeError('G2 전송 이후 새 피드백, 필요한 부하 표본 또는 물체 통과 공간을 확인하지 못했습니다.')

    def transfer(self, top, size, center, pick, hover):
        if self.tray is None:
            raise ValueError('field_setup.yaml에 station_input_xyz_mm 실측값을 입력하세요.')
        # Validate both actions before opening or moving, including the eventual release.
        reference(self.cfg, 'grip')
        reference(self.cfg, 'release')
        clearance = dimension(self.cfg, 'tip_above_support_mm')
        margin = dimension(self.cfg, 'open_margin_mm')
        close = dimension(self.cfg, 'close_inset_mm')
        release = dimension(self.cfg, 'release_gap_mm')
        width = size[1]
        zero = dimension(self.cfg, 'jaw_zero_gap_mm')
        if not width-close < width < width+margin:
            raise ValueError('B1과 실측 팁의 개도 범위를 확인하세요.')
        GripStop.stroke_for_gap(width-close, zero)
        self.jaws(width+margin, clear_width=width)
        observed = self.observe()
        new_top = observed[0]
        shift = np.linalg.norm(new_top[:3, 3]-top[:3, 3])
        aligned = abs(float(np.dot(new_top[:3, 0], top[:3, 0])))
        if shift > .003 or aligned < math.cos(math.radians(4)):
            raise RuntimeError('개방 후 B1이 움직였거나 인식이 불안정합니다. 다시 측정하세요.')
        self.move('공급면 위 접근', hover)
        self.move('수직 하강', pick, straight=True)
        self.jaws(width-close, contact=width)
        self.confirm('GRIP', '양쪽 팁이 실제 상자를 잡았는지 확인')
        actual = self.transform('tcp_link', recent=True)
        relative_box = np.linalg.inv(actual) @ center
        held = collision(BOX, SolidPrimitive.BOX, size, relative_box, 'tcp_link')
        self.support_contact(True)
        attached = AttachedCollisionObject(link_name='tcp_link', object=held, touch_links=FINGERS+['tcp_link'])
        # Attaching the named object removes its world copy in MoveIt.
        # Allow only the carried box to touch its original support during breakaway.
        try:
            self.apply(attached=[attached])
            self.move('시험 들기 25 mm', offset(pick, [0, 0, -.025]), straight=True)
        finally:
            self.support_contact(False)
        self.confirm('LIFT', '상자가 양 팁에 있고 바닥에서 함께 들렸는지 확인')
        self.move('공급면 수직 상승', hover, straight=True)
        # The circular tray accepts any box yaw. Rotate around its normal while
        # retaining the measured rigid relationship between the gripper and box.
        local_top = np.linalg.inv(self.floor) @ top
        for yaw_offset in (0, 90, -90, 180, 45, -45, 135, -135):
            place_top = self.tray.copy()
            turn = Rotation.from_euler('z', yaw_offset, degrees=True).as_matrix()
            place_top[:3, :3] = self.tray[:3, :3] @ turn @ local_top[:3, :3]
            desired_box = offset(place_top, [0, 0, size[2]/2 + release])
            place = desired_box @ np.linalg.inv(relative_box)
            if (place[:3, 3]-self.tray[:3, 3]) @ self.tray[:3, 2] < clearance-.005:
                raise RuntimeError('투입 받침과 팁의 높이 관계를 확인하세요.')
            approach = place.copy()
            approach[:3, 3] += self.tray[:3, 2]*dimension(self.cfg, 'hover_above_top_mm')
            try:
                planned = self.plan_pose(approach, straight=False)
                end_state = deepcopy(self.state())
                arm_path = planned[0].joint_trajectory
                positions = list(end_state.joint_state.position)
                for name, value in zip(arm_path.joint_names, arm_path.points[-1].positions):
                    positions[end_state.joint_state.name.index(name)] = value
                end_state.joint_state.position = positions
                # Check the descent at this yaw before moving the held parcel across.
                self.plan_pose(place, straight=True, state=end_state)
            except NoPath:
                print(f'받침 위 배치 방위 {yaw_offset:+}° 경로 없음', flush=True)
                continue
            print(f'받침 위 배치 방위 {yaw_offset:+}°', flush=True)
            self.move('투입 받침 위 접근', approach, planned=planned)
            break
        else:
            raise NoPath('받침 위 접근 경로가 없습니다. 팔은 현재 위치에 정지했습니다.')
        self.move('투입 받침 수직 하강', place, straight=True)
        actual_box = self.transform('tcp_link', recent=True) @ relative_box
        self.confirm('OPEN', '받침이 상자 바로 아래에 정지해 있는지 확인')
        self.monitor()
        self.jaws(width+margin, clear_width=width, release=True)
        self.confirm('PLACED', '상자가 받침 위에 놓였고 두 팁이 벌어졌는지 확인')
        local = np.linalg.inv(self.tray) @ actual_box
        local[2, 3] = size[2]/2
        self.apply(attached=[AttachedCollisionObject(link_name='tcp_link', object=remove(BOX))],
                   world=[remove(BOX), collision(PLACED, SolidPrimitive.BOX, size, self.tray @ local)])
        # The open jaws must also be present in the measured planning state before retreat.
        until = time.monotonic()+2.
        while time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=.02)
            if fresh(self, self.joints) and values(self.joints, JAWS).sum()+zero > width:
                break
        else:
            raise RuntimeError('MoveIt에 실제 개방 폭이 반영되지 않았습니다.')
        self.move('놓은 상자를 장면에 둔 채 수직 퇴피', approach, straight=True)
        self.move('빈 그리퍼를 공급면 상공으로 복귀', hover)
        print('검사대 투입 완료 · 받침 위 상자는 현장 확인, 팔 퇴피는 관절 피드백으로 확인')


def run(cfg, mode, args):
    parser = argparse.ArgumentParser(prog='run_field.sh '+mode)
    if mode == 'measure':
        parser.add_argument('--view', action='store_true')
        parser.add_argument('--reference-mm', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
        parser.add_argument('--reference-yaw-deg', type=float)
    else:
        parser.add_argument('--execute', action='store_true')
    options = parser.parse_args(args)
    if mode == 'transfer' and not options.execute:
        parser.error('실물 이송은 transfer --execute, 접근 계획만 보려면 hover')
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = FieldMission(cfg)
        overlay = []
        if mode == 'measure' and options.view:
            node.create_subscription(Image, '/inspection/b1_measurement_image', overlay.append,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if mode != 'measure' and options.execute:
            node.confirm('START', '검사대 정지, 장착 팁, 작업 공간과 실제 제어기 확인')
        top, size, center, pick, hover, yaw = node.observe()
        if mode == 'measure':
            if options.reference_mm is not None:
                error = top[:3, 3]*1000 - vector(options.reference_mm, 3, 'reference-mm')
                print('윗면 중심 (관측−실측) XYZ mm', np.round(error, 1), '거리 mm', round(np.linalg.norm(error), 1))
            if options.reference_yaw_deg is not None:
                delta = (yaw-options.reference_yaw_deg+90)%180-90
                print(f'파지축 각도 (관측−실측) {delta:.1f}°')
            if options.view:
                import cv2
                from cv_bridge import CvBridge
                deadline = time.monotonic()+2.
                def matching():
                    return next((m for m in overlay if m.header.stamp == node.observation_stamp), None)

                while matching() is None and time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=.04)
                if matching() is None:
                    raise RuntimeError('측정 영상이 도착하지 않았습니다. measure --view를 다시 실행하세요.')
                cv2.imshow('B1 | green: top center  cyan: closing axis  | press any key',
                           CvBridge().imgmsg_to_cv2(matching(), 'bgr8'))
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return
        node.prepare_scene(center, size, mode == 'transfer')
        if mode == 'hover':
            node.move('윗면 위 접근', hover, execute=options.execute)
        else:
            node.transfer(top, size, center, pick, hover)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
