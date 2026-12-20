"""One supervised supply-to-station cycle. Default mode only checks inputs."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
import signal
from threading import Event
import time
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticStatus
from moveit_msgs.msg import (AttachedCollisionObject, Constraints, JointConstraint,
                             MoveItErrorCodes, PlanningSceneComponents as Scene)
from moveit_msgs.srv import GetMotionPlan, GetPositionFK
from rcl_interfaces.srv import GetParameters
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool, Header, String
from std_srvs.srv import SetBool

from field_pick import (PLACED, SPEED, SUPPORT, NoPath, angle_error, matrix, offset, remove, workspace_objects)
from field_runtime import (ARM_JOINTS, BASE, CELL, CONFIG, FINGERS, OPTICAL, camera_ready_joints, dimension,
                           frame_pose, fresh, values, workspace_layout)
from g2_effort import GripStop, reference
from side_entry import Review, SideEntry, display_path, model_for_target, show_panel
from object_identity import MODELS
from slot_pick import MAX_AGE_NS, SLOTS, Snapshot, endpoint

RESERVE = '/inspection/reserve_g2'


class OneCycle(SideEntry):
    def __init__(self, cfg, slot):
        super().__init__(cfg, slot, '')
        self.part = 'slot_object_'+slot
        self.reservation = self.create_client(SetBool, RESERVE)
        self.guarding = False
        self.last_check = None
        self.create_subscription(Bool, '/inspection/g2_check_active', self.startup_status, 1)

    def startup_status(self, msg):
        self.last_check = time.monotonic(), msg.data

    def panel_ready(self):
        if not self.last_check or time.monotonic()-self.last_check[0] > .5:
            raise RuntimeError('G2 점검 패널 신호 없음')
        if self.last_check[1] or self.checking_g2:
            raise RuntimeError('G2 Quick 또는 Full 진행 중')

    def monitor(self):
        super().monitor()
        if self.guarding:
            self.panel_ready()
            self.check_hardware()

    def validate_support(self, snap):
        super().validate_support(snap)
        if set(snap.items) != {self.key}:
            raise ValueError('한 개 이송은 반대쪽 자리를 비워 두세요.')

    def empty_station(self):
        scene = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_NAMES)
        if scene.robot_state.attached_collision_objects:
            raise RuntimeError('MoveIt에 이미 부착된 물체가 있습니다.')
        if PLACED in {o.id for o in scene.world.collision_objects}:
            raise RuntimeError('받침에 이전 물체가 기록돼 있습니다. 현장에서 상태를 대조하세요.')

    def station(self):
        if self.tray is None:
            raise ValueError('station_input_xyz_mm 미입력 · 정지한 투입 받침 상면 중심 실측 필요')
        # The fixed TF for the physical turntable base is part of the loaded
        # field model. A config edit alone must not move the destination.
        _, _, _, anchor = workspace_layout(self.cfg, ET.parse(CELL/'photo_cell.urdf').getroot())
        actual = self.transform('field_turntable_base') @ anchor
        self.match_transform(actual, self.tray, '받침')

    @staticmethod
    def match_transform(actual, expected, label):
        # Same TF file/active-model comparison as SlotMission.observe_slots.
        if np.linalg.norm(actual[:3, 3]-expected[:3, 3]) > .0005 or angle_error(actual, expected) > .002:
            raise ValueError(label+' TF와 설정 불일치 · 실측값과 실행 중인 모델을 확인하세요.')

    def ready_arm(self):
        self.check_hardware()
        arm = self.health['arm_status'].status
        if (self.running_goals() or len(arm) != 1 or
                dict((v.key, v.value) for v in arm[0].values).get('motion_status') != '0'):
            raise RuntimeError('정지한 NERO의 자체 도착 신호 대기')

    def plan_arm_joints(self, start, q, label):
        """Plan a named arm pose without changing either measured finger joint."""
        end = deepcopy(start)
        for joint, angle in q.items():
            end.joint_state.position[end.joint_state.name.index(joint)] = angle
        fk = self.call(self.fk, GetPositionFK.Request(header=Header(frame_id=BASE),
                       fk_link_names=['tcp_link'], robot_state=end))
        if fk.error_code.val != MoveItErrorCodes.SUCCESS or not fk.pose_stamped:
            raise NoPath(label+' TCP 계산 실패')
        goal = matrix(fk.pose_stamped[0].pose)
        request = GetMotionPlan.Request()
        m = request.motion_plan_request
        m.start_state, m.group_name, m.pipeline_id = start, 'arm', 'ompl'
        m.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=v, weight=1.) for j, v in q.items()])]
        m.allowed_planning_time, m.num_planning_attempts = 5., 4
        m.max_velocity_scaling_factor = m.max_acceleration_scaling_factor = SPEED
        result = self.call(self.plan, request, 15.).motion_plan_response
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise NoPath(f'{label} 경로 계산 실패 · {result.error_code.val}')
        return goal, result.trajectory

    def preflight(self, execute):
        # Report all independent causes together. A failed check never arms
        # a queued action when a missing sensor or motor later comes online.
        end = time.monotonic()+(3. if execute else 25.)
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.03)
            if (self.plan.service_is_ready() and self.health.keys() >= {'motor_status','arm_status'}
                    and fresh(self, self.joints) and fresh(self, self.gripper) and self.last_check
                    and self.enabled_time and self.tf.can_transform('base_link', OPTICAL, rclpy.time.Time())
                    and self.reservation.service_is_ready()):
                break
        issues = []
        def test(name, callback):
            try:
                return callback()
            except (KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as exc:
                issues.append(f'{name} · {exc}')

        for key in ('tcp_z_mm', 'tip_contact_to_end_mm', 'jaw_zero_gap_mm', 'release_gap_mm',
                    'open_margin_mm', 'close_inset_mm', 'tip_above_support_mm', 'hover_above_top_mm'):
            test(key, lambda: dimension(self.cfg, key))
        test('공급판', lambda: frame_pose(self.cfg, 'supply'))
        test('검사대', self.station)
        for event in ('grip', 'release'):
            test('G2 '+event, lambda: reference(self.cfg, event))
        if not self.reservation.service_is_ready():
            issues.append('G2 연동 패널 연결 대기 · 통합 드라이버 실행 확인')
        test('G2 패널', self.panel_ready)
        if self.plan.service_is_ready():
            test('모델', self.verify_model)
            test('장면', self.empty_station)
            reason = test('MoveIt', self.preview_only)
            if reason:
                issues.append(reason)
            test('시작 자세', self.valid_start)
        else:
            issues.append('MoveIt 계획 서비스 미연결')
        test('카메라', lambda: self.match_transform(self.transform(OPTICAL), self.expected_camera, 'D435'))
        if not (self.execute.server_is_ready() and self.command.get_subscription_count()):
            issues.append('팔 실행 서버 또는 G2 명령 구독 미연결')
        arm = self.health.get('arm_status')
        motors = self.health.get('motor_status')
        on = {s.name for s in motors.status if s.message == 'enabled'} if fresh(self, motors) else set()
        print('NERO', arm.status[0].message if fresh(self, arm) and arm.status else '상태 미수신',
              f'· 모터 {len(on)}/7 ON')
        if not fresh(self, arm) or len(arm.status) != 1 or arm.status[0].level != DiagnosticStatus.OK:
            issues.append('NERO 정상 상태 필요')
        if on != set(ARM_JOINTS):
            issues.append('NERO 7축 활성 상태 미확인')
        if fresh(self, self.gripper):
            print(f'G2 실측 개도 {values(self.gripper, ("g2_joint",))[0]*1000:.3f} mm')
        test('G2', self.current_gap)
        if execute and issues:
            return issues
        snap = test('RGB-D', lambda: self.observe_slots(require_tf=True))
        if snap:
            desc, item = self.fixed_object(snap.items[self.key])
            print(self.key, desc, '· RGB-D 및 TF 확인')
        if not issues:
            test('실물 준비', self.ready_arm)
        return issues

    def install_scene(self, snap, *args, **kwargs):
        self.empty_station()
        self.item = snap.items[self.key]
        result = super().install_scene(snap, *args, **kwargs)
        self.center = result[0]
        return result

    def opening(self, width, margin):
        return super().opening(width, dimension(self.cfg, 'open_margin_mm'))

    def grasp_widths(self, plan):
        """Check both G2 goals before sending the first approach command."""
        width = plan.width/1000
        closed = width-dimension(self.cfg, 'close_inset_mm')
        if not closed < width < plan.gap:
            raise ValueError('실측 팁으로 이 물체를 잡을 수 없습니다.')
        zero = dimension(self.cfg, 'jaw_zero_gap_mm')
        GripStop.stroke_for_gap(closed, zero)
        GripStop.stroke_for_gap(plan.gap, zero)
        return width, closed

    def checked_segment(self, state, goal, previous=None):
        path = self.retime(self.plan_pose(goal, previous is not None, state=state, publish=False))
        self.check_path(state, path, goal, previous)
        return path

    def go(self, label, target, *, vertical=True):
        previous = self.transform('tcp_link', recent=True) if vertical else None
        segment = self.checked_segment(self.valid_start(), target, previous)
        self.ready_arm()
        self.move(label, target, planned=segment)

    def destination(self, relative, start):
        # Keep the part's grasp transform. Rotate about the tray normal only.
        local = np.linalg.inv(self.floor) @ self.center
        for yaw in (0, 90, -90, 180, 45, -45, 135, -135):
            desired = self.tray.copy()
            turn = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
            desired[:3, :3] = self.tray[:3, :3] @ turn @ local[:3, :3]
            drop = dimension(self.cfg, 'release_gap_mm')
            # PrismTarget's local +Z points down the tool. The object center
            # is above the tray along the tray's own (upward) normal.
            desired[:3, 3] += self.tray[:3, 2]*(self.item.target.height/2000.+drop)
            place = desired @ np.linalg.inv(relative)
            tip_height = self.tray[:3, 2] @ (place[:3, 3]-self.tray[:3, 3])
            if tip_height < dimension(self.cfg, 'tip_above_support_mm'):
                raise RuntimeError('팁과 받침 사이 공간 부족')
            high = place.copy()
            high[:3, 3] += self.tray[:3, 2]*dimension(self.cfg, 'hover_above_top_mm')
            try:
                across = self.checked_segment(start, high)
                approach = endpoint(start, across[0])
                down = self.checked_segment(approach, place, high)
                # Reject a wrist orientation that cannot get back up before
                # transferring. The measured open-hand path is planned again
                # with the placed object in the world after release.
                self.checked_segment(endpoint(approach, down[0]), high, place)
                print(f'받침 방위 {yaw:+}° · 놓기 직전 TCP mm', np.round(place[:3, 3]*1000, 2))
                return high, place, across
            except NoPath as exc:
                print(f'받침 방위 {yaw:+}° 제외 · {exc}')
        raise NoPath('물체를 부착한 상태에서 받침 접근·하강 경로 없음')

    def carry(self, plan, width, closed, *, hold_above=False):
        # Allow contact with the supply only while the part breaks away.
        self.clear_width = None
        self.ready_arm()
        self.jaws(closed, contact=width)
        actual = self.transform('tcp_link', recent=True)
        relative = np.linalg.inv(actual) @ self.center
        held = self.item.solid(self.part, relative, 'tcp_link')
        attached = AttachedCollisionObject(link_name='tcp_link', object=held,
                                           touch_links=FINGERS+['tcp_link'])
        self.support_contact(True, self.part, SUPPORT)
        try:
            self.apply(attached=[attached])
            self.verify_part(True)
            self.go('25 mm 시험 들기', offset(actual, [0, 0, -.025]))
        finally:
            self.support_contact(False, self.part, SUPPORT)
        hover = plan.targets[0]
        self.go('공급판 상공까지 상승', hover)
        self.station()
        if hold_above:
            # Alignment stops with the object bottom one full hover distance
            # above the intended tray. It never enters a place/release path.
            goal = self.hold_target(relative)
            self.go('물체를 잡은 채 정렬점 상공 정지', goal, vertical=False)
            self.verify_part(True)
            return
        high, place, across = self.destination(relative, self.valid_start())
        self.ready_arm()
        self.move('검사대 투입 받침 상공', high, planned=across)
        self.station()
        self.go('받침으로 수직 하강', place)
        self.ready_arm()
        actual = self.transform('tcp_link', recent=True)
        self.checked_segment(self.valid_start(), high, actual)
        self.ready_arm()
        actual = self.transform('tcp_link', recent=True)
        local = np.linalg.inv(self.tray) @ actual @ relative
        # Check the footprint against the physical 130 mm disk before opening.
        size = self.item.target
        radius = (size.width if self.item.family == 'C' else np.hypot(size.width, size.length))/2000.
        if np.linalg.norm(local[:2, 3])+radius > .065 or local[2, 3] < size.height/2000.:
            raise RuntimeError('물체 밑면이 투입 받침 범위를 벗어났습니다.')
        self.jaws(plan.gap, clear_width=width, release=True)
        self.clear_width = width
        self.wait_gap()
        local[2, 3] = size.height/2000.
        placed = self.item.solid(PLACED, self.tray @ local)
        self.apply(attached=[AttachedCollisionObject(link_name='tcp_link', object=remove(self.part))],
                   world=[remove(self.part), placed])
        self.verify_part(False)
        self.go('받침 위 물체를 유지한 채 수직 퇴피', high)
        self.go('빈 그리퍼 공급판 상공 복귀', hover, vertical=False)
        print('한 개 이송 명령 완료 · 안착은 현장 확인 필요. 자동 반복·회전 없음.')

    def verify_part(self, carrying):
        scene = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_NAMES)
        attached = {o.object.id for o in scene.robot_state.attached_collision_objects}
        world = {o.id for o in scene.world.collision_objects}
        if (attached != ({self.part} if carrying else set()) or self.part in world
                or (PLACED in world) == carrying):
            raise RuntimeError('MoveIt 부착·배치 장면 불일치')

    def run_once(self, execute=False):
        issues = self.preflight(execute)
        if issues:
            raise RuntimeError('한 개 이송 시작 전 중단\n• '+'\n• '.join(dict.fromkeys(issues)))
        if not execute:
            print('입력 확인 완료 · 기동 점검만 수행, 실물 명령 없음')
            return
        if not self.call(self.reservation, SetBool.Request(data=True)).success:
            raise RuntimeError('G2 수동 조작과 동시 실행할 수 없습니다.')
        try:
            self.guarding = True
            plan = self.make_plan()
            width, closed = self.grasp_widths(plan)
            if len(plan.paths) != 2:
                raise RuntimeError('상공과 수직 하강 두 경로가 필요합니다.')
            # Check station reachability with open jaws before the first
            # command, without fabricating a grasp in the live scene. Never
            # execute these paths. Replan with the attached part after lift.
            _, opened = self.opening(width, dimension(self.cfg, 'open_margin_mm'))
            hover_state = endpoint(opened, plan.paths[0][0])
            print('구동 전 투입 받침 접근·하강 계획 확인')
            self.destination(np.linalg.inv(plan.targets[1]) @ self.center, hover_state)
            self.ready_arm()
            self.station()
            self.empty_station()
            self.execute_review(plan)
            self.carry(plan, width, closed)
        finally:
            self.gripper_required = self.guarding = False
            # Never open the gripper or move the arm as an error recovery.
            try:
                if not self.call(self.reservation, SetBool.Request(data=False)).success:
                    print('수동 패널 잠금 해제 미확인')
            except (RuntimeError, TimeoutError) as exc:
                print('수동 패널 상태 확인 필요', exc)


class ObjectApproach(OneCycle):
    """Single real RGB-D part, independent of placement marks or carousel vision."""

    def __init__(self, cfg, hold_above=False):
        super().__init__(dict(cfg), 'object')
        self.hold_above = hold_above
        self.start_ready = False
        self.reason = '물체 한 개의 RGB-D 대기'
        self.watch = self.create_publisher(String, '/inspection/watch_cylinder', 1)
        self.prompt_lower = None
        self.capture_after = 0
        self.report = None
        self.tracking = None
        self.lower_view = None
        self.changed = False
        self.arm_power = self.create_client(SetBool, '/enable_agx_arm')
        scene = {o.id: o for o in workspace_objects(cfg)}
        table = scene['field_worktable']
        x, y, h = table.primitives[0].dimensions
        p = table.primitive_poses[0].position
        self.span = np.array([x, y])
        self.floor = np.eye(4)
        self.floor[:3, 3] = [p.x, p.y, p.z+h/2]
        self.minimum_z = self.floor[2, 3] + scene[SUPPORT].primitives[0].dimensions[2]
        if hold_above:
            reference(cfg, 'grip')
            if self.tray is None:
                self.tray = frame_pose(dict(cfg, station_input_xyz_mm=cfg['station_alignment_xyz_mm']),
                                       'station_input')

    def received(self, msg):
        self.report = None
        try:
            report = json.loads(msg.data)
            stamp, depth = int(report['stamp_ns']), int(report['depth_stamp_ns'])
            now = self.get_clock().now().nanoseconds
            if (report['frame_id'] != OPTICAL or report.get('target_mode') != 'single_object'
                    or report.get('status') or abs(stamp-depth) > 50_000_000
                    or any(not -50_000_000 <= now-s <= MAX_AGE_NS for s in (stamp, depth))):
                raise ValueError
            objs = report['objects']
            if self.capture_after and len(objs) == 1 and objs[0].get('metric_valid'):
                if not self.capture_after < int(objs[0].get('oldest_depth_ns', 0)) <= depth:
                    self.window.clear()
                    self.reason = '계획 요청 이후 새 깊이 영상 대기'
                    return
            self.report = report
        except (KeyError, IndexError, ValueError, TypeError, OverflowError):
            self.window.clear()
            self.reason = '동기화된 물체 전용 RGB-D 대기'
            return
        super().received(msg)
        if self.tracking is not None:
            matched = [o for o in objs if o.get('identity', {}).get('status') == 'matched']
            if matched:
                # Extra 2-D wrist masks neither prove a moved object nor count
                # as positive detection. Compare every identified part and
                # keep the original strict window for authorizing motion.
                try:
                    seen = Snapshot.parse(dict(report, objects=matched), now, self.key)
                    if not self.tracking.consistent(seen):
                        self.changed = True
                except (KeyError, TypeError, ValueError, IndexError):
                    self.changed = True

    def monitor(self):
        super().monitor()
        if self.tracking is not None:
            if self.changed:
                raise RuntimeError('물체 또는 주변 변화 감지 · 접근 취소')
            if (not self.report or self.get_clock().now().nanoseconds -
                    min(self.report['stamp_ns'], self.report['depth_stamp_ns']) > MAX_AGE_NS):
                raise RuntimeError('접근 중 동기화된 RGB-D 수신 중단')

    def validate_support(self, snap):
        super().validate_support(snap)
        item = snap.items[self.key]
        # The current operator setup is for the one measured cylinder only.
        if item.family != 'C' or MODELS['C'].get(item.identity) != (63, 60):
            raise ValueError('지름 63 mm, 높이 60 mm 원기둥 한 개 대기')
        cam = self.expected_camera
        samples = snap.corners @ cam[:3, :3].T/1000 + cam[:3, 3]
        if np.any(np.abs(samples[:, :2] - self.floor[:2, 3]) > self.span/2):
            raise ValueError('물체 주변이 작업대 범위를 벗어납니다.')
        if (cam[:3, :3] @ item.target.up)[2] < np.cos(np.deg2rad(12)):
            raise ValueError('물체 주변 기울기와 작업대 방향을 확인하세요.')

    def fixed_object(self, item):
        label, width, length, height = model_for_target(item)
        t, cam = item.target, self.expected_camera
        # Keep the actual grasp center X,Y. Vertical approach in the robot
        # base frame, with no projection to a preconfigured A/B position.
        center = cam[:3, :3] @ (t.center/1000) + cam[:3, 3]
        center[2] = self.floor[2, 3] + height/2000
        up = cam[:3, :3].T[:, 2]
        fixed = replace(t, center=cam[:3, :3].T @ (center-cam[:3, 3])*1000,
                        up=up, width=width, length=length, height=height)
        return label, replace(item, target=fixed)

    def observe_slots(self, expected=None, *, require_tf):
        snap = super().observe_slots(expected, require_tf=require_tf)
        if expected is None:
            cam, t = self.expected_camera, snap.items[self.key].target
            base = t.center-t.up*t.height/2.
            measured_z = np.vstack([snap.corners, base]) @ cam[2, :3]/1000 + cam[2, 3]
            self.floor[2, 3] = max(self.minimum_z, float(measured_z.max()))
            print('실물 검출 · 물체 주변 4개 깊이와 작업대 기준 보호 높이 mm',
                  np.round(measured_z*1000, 2), round(self.floor[2, 3]*1000, 2), flush=True)
        return snap

    def hold_target(self, relative):
        desired = self.center.copy()
        desired[:3, 3] = self.tray[:3, 3] + self.tray[:3, 2]*(
            self.item.target.height/2000. + dimension(self.cfg, 'hover_above_top_mm'))
        return desired @ np.linalg.inv(relative)

    def make_plan(self):
        self.approved = None
        self.stop_requested = False
        self.panel_ready_after_feedback()
        if not self.hold_above:
            # A previous observation, including temporal depth samples from
            # before the operator returned Home, cannot seed a new target.
            self.capture_after = self.get_clock().now().nanoseconds
            self.window.clear()
        plan = super().make_plan()
        if not self.hold_above:
            self.approved = None
            t = plan.observation.items[self.key].target
            top = (t.center + t.up*t.height/2) / 1000.
            self.watch.publish(String(data=json.dumps(dict(stamp_ns=plan.observation.stamp,
                top_m=top.tolist(), radius_m=plan.width/2000.))))
            # Confirm that the vision node is following this exact review.
            self.observe_slots(plan.observation, require_tf=True)
            self.view_depth(plan)
            if not plan.reason and not self.stop_requested and not self.running_goals():
                self.approved = plan
        if self.hold_above:
            self.approved = None
            self.station()
            goal = self.hold_target(np.linalg.inv(plan.targets[-1]) @ self.center)
            _, opened = self.opening(plan.width/1000, dimension(self.cfg, 'open_margin_mm'))
            self.checked_segment(endpoint(opened, plan.paths[0][0]), goal)
            if not plan.reason:
                self.approved = plan
        return plan

    def view_depth(self, plan):
        report = self.report or {}
        view = report.get('cylinder_view') or {}
        now = self.get_clock().now().nanoseconds
        if (view.get('stamp_ns') != plan.observation.stamp
                or any(not -50_000_000 <= now-report.get(k, 0) <= MAX_AGE_NS
                       for k in ('stamp_ns', 'depth_stamp_ns'))):
            raise RuntimeError('이 계획에 대응하는 원기둥 위치의 실시간 깊이 없음')
        depth = float(view.get('depth_m', 0))
        if not np.isfinite(depth) or depth <= 0:
            raise RuntimeError('원기둥 위치의 깊이가 유효하지 않습니다.')
        return depth

    def live_observation(self, plan):
        if plan.camera_ready:
            # No location is reused for this joint-space motion. The camera
            # must be streaming, even if there is no part on the table.
            if (not self.report or self.get_clock().now().nanoseconds -
                    min(self.report['stamp_ns'], self.report['depth_stamp_ns']) > MAX_AGE_NS):
                return 'D435 동기화 영상 대기'
            return ''
        issue = super().live_observation(plan)
        if not issue and not self.hold_above:
            self.view_depth(plan)
        return issue

    def ready_scene(self):
        """Keep the empty tool clear even if the arm obscures the supply area."""
        if self.hold_above or self.running_goals() or self.stop_requested:
            raise RuntimeError('정지한 빈 그리퍼의 준비 경로만 허용됩니다.')
        self.verify_model()
        self.empty_station()
        self.match_transform(self.transform(OPTICAL), self.expected_camera, 'D435')
        world = {obj.id: obj for obj in self.read(Scene.WORLD_OBJECT_GEOMETRY).world.collision_objects}
        if not {obj.id for obj in workspace_objects(self.cfg)} <= world.keys():
            raise RuntimeError('작업대와 카메라 충돌 모델을 확인하세요.')
        support = world[SUPPORT]
        surface = matrix(support.pose) @ matrix(support.primitive_poses[0])
        if support.header.frame_id != BASE:
            surface = self.transform(support.header.frame_id) @ surface
        top = surface[2, 3] + support.primitives[0].dimensions[2]/2
        height = max(max(d) for models in MODELS.values() for d in models.values())/1000.
        above = max(self.minimum_z, top) + height
        if self.transform('tcp_link', recent=True)[2, 3] <= above:
            raise RuntimeError('팁이 물체 높이 안에 있습니다. 낮은 위치에서는 준비 자세로 전환할 수 없습니다.')
        return above

    def make_ready_plan(self):
        self.approved = None
        self.stop_requested = False
        self.clear_width = None
        self.panel_ready_after_feedback()
        reason = self.preview_only()
        above = self.ready_scene()
        desc = self.call(self.params, GetParameters.Request(names=['robot_description']))
        q = camera_ready_joints(self.cfg, ET.fromstring(desc.values[0].string_value))
        start = self.valid_start()
        gap, _ = self.measured_opening(start)
        goal, trajectory = self.plan_arm_joints(start, q, '준비 자세')
        leg = self.retime((trajectory, 0.))
        checks = self.check_path(start, leg, goal, above_z=above)
        plan = Review(None, start, gap, (goal,), (leg,), display_path(start, start, (leg,)),
                      checks, reason, 'camera_ready', 0., 0., camera_ready=True)
        if not reason and not self.stop_requested and not self.running_goals():
            self.approved = plan
        print('camera_ready · J1–J7 deg', self.cfg['camera_ready_deg'], 'TCP mm',
              np.round(goal[:3, 3]*1000, 2), 'states', checks, 'plan only', flush=True)
        return plan

    def execute_ready(self, plan):
        if (plan is not self.approved or not plan.camera_ready or plan.observation is not None
                or len(plan.paths) != 1 or len(plan.targets) != 1 or plan.reason or self.preview_only()):
            raise RuntimeError('준비 자세 경로를 다시 확인하세요.')
        self.approved = None
        above = self.ready_scene()
        current = self.valid_start()
        self.measured_opening(current)
        self.check_path(current, plan.paths[0], plan.targets[0], above_z=above)
        self.panel_ready()
        self.ready_arm()
        if self.live_observation(plan):
            raise RuntimeError('준비 이동 전 D435 영상 확인 실패')
        self.move('camera_ready', plan.targets[0], planned=plan.paths[0])
        self.window.clear()
        self.capture_after = self.get_clock().now().nanoseconds

    def before_leg(self, plan, index):
        if self.hold_above:
            return
        self.ready_arm()
        self.monitor()
        if index == 0 or self.lower_view is None:
            if self.live_observation(plan):
                raise RuntimeError('이동 직전 동일 원기둥 재확인 실패')
        elif (self.view_depth(plan) >= self.lower_view
                or self.report['valid_3d'] or self.report['valid_height']):
            raise RuntimeError('하강 직전 시야 변화')

    def check_lower_scene(self, plan):
        self.ready_arm()
        self.match_transform(self.transform(OPTICAL), self.expected_camera, 'D435')
        self.empty_station()
        scene = self.read(Scene.WORLD_OBJECT_GEOMETRY)
        world = {o.id: o for o in scene.world.collision_objects}
        if not {o.id for o in workspace_objects(self.cfg)} <= world.keys() or self.part not in world:
            raise RuntimeError('작업대 또는 물체 충돌 모델이 사라졌습니다.')
        obj = world[self.part]
        expected = self.item.solid(self.part, self.center)
        if obj.primitives != expected.primitives or len(obj.primitive_poses) != 1:
            raise RuntimeError('원기둥 충돌 형상이 바뀌었습니다.')
        center = matrix(obj.pose) @ matrix(obj.primitive_poses[0])
        if obj.header.frame_id != 'base_link':
            center = self.transform(obj.header.frame_id) @ center
        self.match_transform(center, self.center, '원기둥 충돌 모델')
        if self.changed or self.stop_requested:
            raise RuntimeError('물체나 주변 변화 또는 중단 요청 · 하강 취소')
        self.view_depth(plan)

    def review_leg(self, plan, index):
        if self.hold_above:
            return super().review_leg(plan, index)
        if index == 0:
            part = super().review_leg(plan, index)
            self.check_lower_scene(plan)
            self.tracking = plan.observation
            return part
        if index != 1 or self.tracking is not plan.observation:
            raise RuntimeError('상공 접근과 연결된 경로가 없습니다.')
        # The wrist crosses the camera ray at hover. No automatic retry on
        # missing data and no automatic use of the last target through a blind spot.
        self.check_lower_scene(plan)
        tcp = self.transform('tcp_link', recent=True)
        tcp_z = float((self.expected_camera[:3, :3].T @
                       (tcp[:3, 3]-self.expected_camera[:3, 3]))[2])
        self.window.clear()
        after = last = self.get_clock().now().nanoseconds
        obscured = 0
        confirm = None
        deadline = time.monotonic()+10.
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.025)
            self.monitor()
            self.ready_arm()
            depth = self.view_depth(plan)
            if self.changed:
                raise RuntimeError('원기둥 또는 주변의 변화 감지 · 하강 취소')
            if confirm is None and time.monotonic() >= deadline:
                raise RuntimeError('상공에서 원기둥과 가림 상태를 확인하지 못했습니다.')
            stamp = min(self.report['stamp_ns'], self.report['depth_stamp_ns'])
            if stamp <= last:
                continue
            last = stamp
            if (len(self.window) == self.window.maxlen and self.window[0].stamp > after
                    and all(plan.observation.consistent(s) for s in self.window)):
                if confirm is not None:
                    raise RuntimeError('확인 대기 중 시야가 바뀌었습니다. 새 경로를 확인하세요.')
                print('상공에서 동일 원기둥을 다시 확인했습니다.', flush=True)
                break
            # A fresh surface in front of the measured TCP is evidence of
            # occlusion only. It cannot establish that the part is still there.
            covered = (0 < depth < tcp_z and not self.report['valid_3d']
                       and not self.report['valid_height'])
            if confirm is None:
                obscured = obscured+1 if covered else 0
                if obscured == self.window.maxlen:
                    if self.prompt_lower is None:
                        raise RuntimeError('시야 가림 · 현장 확인 창이 필요합니다.')
                    print('상공 정지 · 원기둥 위치 시야 가림 · 직접 확인 대기', flush=True)
                    confirm = Event()
                    self.prompt_lower(confirm)
            elif not covered:
                raise RuntimeError('현장 확인 중 시야 변화 · 하강 취소')
            elif confirm.is_set():
                print('현장 하강 확인 접수 · 실측 자세로 직선 재계산', flush=True)
                break
        else:
            raise RuntimeError('ROS 연결 종료')
        # Start the straight segment at measured joints, not the nominal end
        # of the previous trajectory. The side-entry straightness check still
        # uses the original reviewed hover and lower poses.
        part = self.checked_segment(self.valid_start(), plan.targets[1], plan.targets[0])
        self.check_lower_scene(plan)
        self.lower_view = None if confirm is None else tcp_z
        return part

    def panel_ready_after_feedback(self):
        # The window can open before the real drivers and MoveIt. Wait here
        # only for planning. A power or motion command is never held for later.
        deadline = time.monotonic()+25.
        while not self.stop_requested and time.monotonic() < deadline and rclpy.ok():
            if (self.last_check and self.plan.service_is_ready() and self.valid.service_is_ready()
                    and self.reservation.service_is_ready() and fresh(self, self.joints)
                    and fresh(self, self.gripper) and self.tf.can_transform('base_link', OPTICAL, rclpy.time.Time())):
                break
            rclpy.spin_once(self, timeout_sec=.03)
        if self.stop_requested:
            raise RuntimeError('경로 계산 중단')
        self.panel_ready()
        if self.running_goals():
            raise RuntimeError('진행 중인 팔 궤적이 있습니다.')

    def power_available(self):
        motors, arm = self.health.get('motor_status'), self.health.get('arm_status')
        if (not fresh(self, motors) or not fresh(self, arm) or len(arm.status) != 1 or
                not self.arm_power.service_is_ready() or self.running_goals() or self.checking_g2 or
                not fresh(self, self.joints) or not fresh(self, self.gripper)):
            return False
        if len(motors.status) != len(ARM_JOINTS) or {s.name for s in motors.status} != set(ARM_JOINTS):
            return False
        if any(s.message != 'disabled' or s.level != DiagnosticStatus.OK for s in motors.status):
            return False
        # Normal startup service only. No separate brake, reset or error-clear commands.
        state = {v.key: v.value for v in arm.status[0].values}
        return (state.get('motion_status') == '0' and state.get('err_status') == '0'
                and state.get('arm_status') in ('0', '6'))

    def enable_from_panel(self, plan):
        if plan is None or self.approved is not plan or plan.reason or self.preview_only():
            raise RuntimeError('실물용 경로를 먼저 확인하세요.')
        self.approved = None
        if plan.camera_ready:
            self.ready_scene()
            if self.live_observation(plan):
                raise RuntimeError('준비 자세 기동 전 D435 영상 확인 실패')
        else:
            self.observe_slots(plan.observation, require_tf=True)
        self.valid_start()
        self.panel_ready()
        if self.stop_requested or not self.power_available():
            raise RuntimeError('NERO 정지·기동 가능 상태를 확인하세요.')
        result = self.call(self.arm_power, SetBool.Request(data=True), timeout=40.)
        if not result.success:
            raise RuntimeError(result.message or 'NERO 기동 응답을 확인하세요.')

    def execute_review(self, plan):
        if plan is None or plan is not self.approved or plan.reason:
            raise RuntimeError('새 실물 경로가 필요합니다.')
        self.panel_ready()
        self.ready_arm()
        self.empty_station()
        if self.hold_above:
            self.station()
            reference(self.cfg, 'grip')
        if not self.call(self.reservation, SetBool.Request(data=True)).success:
            raise RuntimeError('G2 수동 제어가 진행 중입니다.')
        try:
            self.guarding = True
            self.tracking, self.changed = None, False
            if plan.camera_ready:
                self.execute_ready(plan)
                return
            if self.hold_above:
                width, closed = self.grasp_widths(plan)
            super().execute_review(plan)
            if self.hold_above:
                self.carry(plan, width, closed, hold_above=True)
        finally:
            self.tracking = self.lower_view = None
            self.guarding = self.gripper_required = False
            self.clear_width = None
            if not self.call(self.reservation, SetBool.Request(data=False)).success:
                raise RuntimeError('G2 수동 패널 잠금 해제 미확인')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot', choices=(*SLOTS, 'object'))
    parser.add_argument('--panel', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--hold-above', action='store_true')
    mode.add_argument('--ready', action='store_true', help='준비 자세 경로만 먼저 표시')
    parser.add_argument('--execute', action='store_true',
                        help='현장에서 작업 구역, 정지한 빈 받침, 빈 그리퍼 확인 후 한 번만 실물 실행')
    args = parser.parse_args()
    if (args.slot == 'object' and (args.execute or not args.panel) or
            args.slot != 'object' and (args.panel or args.hold_above or args.ready)):
        parser.error('물체 단독 접근은 object --panel에서 직접 실행하세요.')
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        cfg = yaml.safe_load(CONFIG.read_text())
        if args.slot == 'object':
            node = ObjectApproach(cfg, args.hold_above)
            node.start_ready = args.ready
            show_panel(node)
            return
        node = OneCycle(cfg, args.slot)
        node.run_once(args.execute)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except (KeyError, ValueError, RuntimeError, TimeoutError, KeyboardInterrupt) as exc:
        raise SystemExit(str(exc) or '사용자 중단')
