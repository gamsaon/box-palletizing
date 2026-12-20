"""Supervised NERO entry points. G2 is reserved for explicit pick, open or field-batch GUI use."""
import argparse
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import sys
import termios
import time
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
import yaml
from moveit_msgs.msg import DisplayTrajectory, PlanningSceneComponents as Scene
from moveit_msgs.srv import GetPositionFK
from shape_msgs.msg import SolidPrimitive
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from std_srvs.srv import SetBool

from detect_b1 import transform_matrix
from power_on import limits
from field_pick import NoPath, PLACED, collision, matrix, offset, remove
from field_runtime import parse_transform, ARM, ARM_JOINTS, BASE, CONFIG, fresh, values, resting_arm
from g2_effort import GripStop
from hover_target import FRAME, MAX_HEIGHT, hover_transform, propose, record
from nero_home import CEILING, Home, overhead_guard
from slot_pick import MAX_AGE_NS

VOLUME = 'field_hover_supply_volume'
INBOX = Path('/run/nero-hover')
OUT = Path('/trial-results/hover_pairs.jsonl')


def read_watch(folder, obs, now_ns=None):
    data = json.loads((folder/'watch.json').read_text())
    if now_ns is None:
        now_ns = time.time_ns()
    if (data['zone'] != obs['zone'] or data['start'] != obs['stamp_ns']
            or data['reason'] != '' or type(data['last']) is not int
            or data['last'] < obs['stamp_ns'] or not 0 <= now_ns-data['last'] <= MAX_AGE_NS):
        raise RuntimeError('선택한 위치 무효 · '+(data['reason'] or '연속 영상과 물체를 다시 확인하세요.'))
    return data['last']


def protected_board(cfg, floor, proposal):
    # Blanket the complete board, including the other sheet, up to the tallest
    # catalogue part. Use the higher support estimate, regardless of its cause.
    support = max(proposal.top_mm-proposal.observation['height_mm'], proposal.sheets_mm[:, 2].max())
    top = (support+MAX_HEIGHT)/1000.
    rise = top-floor[2, 3]
    if rise <= 0 or top >= proposal.xyz_mm[2]/1000:
        raise ValueError('상공과 공급판 모델 높이가 양립하지 않습니다.')
    xy = (proposal.sheets_mm/1000.-floor[:3, 3]) @ floor[:3, :2]
    half = np.asarray(cfg['supply_size_mm'])/2000.
    low, high = np.minimum(-half, xy.min(0)), np.maximum(half, xy.max(0))
    mid = offset(floor, [*((low+high)/2), rise/2])
    return collision(VOLUME, SolidPrimitive.BOX, [*(high-low), rise], mid), top


def save_pair(path, row):
    data = (json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n').encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600), 'ab') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


class Hover(Home):
    def __init__(self, cfg, *, with_gripper=False):
        super().__init__(cfg)
        self.hover_only = True
        self.expected_camera = parse_transform(hover_transform(cfg))
        if not with_gripper:
            self.destroy_publisher(self.command)
        self.raw = None
        self.create_subscription(JointState, ARM, lambda m: setattr(self, 'raw', m), qos_profile_sensor_data)
        self.watching = None
        self.completed = False
        self.sent_path = False

    def jaws(self, *args, **kwargs):
        raise RuntimeError('상공 보정에서는 G2 명령을 사용할 수 없습니다.')

    def monitor(self):
        super().monitor()
        if self.watching:
            self.watching()

    def scene_ready(self, installed):
        self.check_scene(installed)
        ids = {o.id for o in self.read(Scene.WORLD_OBJECT_NAMES).world.collision_objects}
        if (VOLUME in ids) != installed:
            raise RuntimeError('이전 상공 시험의 공급판 보호 영역을 확인하세요.')

    @contextmanager
    def workspace(self, proposal):
        self.scene_ready(False)
        volume, top = protected_board(self.cfg, self.floor, proposal)
        try:
            self.apply(world=[overhead_guard(self.fixtures), volume])
            self.scene_ready(True)
            yield top
        finally:
            # Never remove fixtures owned by other tasks.
            self.watching = None
            self.reviewing = self.guarding = self.gripper_required = False
            self.apply(world=[remove(VOLUME), remove(CEILING)])

    @contextmanager
    def panel(self, enabled):
        if enabled:
            reply = self.call(self.reservation, SetBool.Request(data=True))
            if not reply.success:
                raise RuntimeError('G2 제어판 대기 확인 필요 · '+reply.message)
        try:
            self.reviewing = self.guarding = self.gripper_required = True
            self.monitor()
            yield
        finally:
            self.watching = None
            self.reviewing = self.guarding = self.gripper_required = False
            if enabled and not self.call(self.reservation, SetBool.Request(data=False)).success:
                raise RuntimeError('G2 제어판 반환 확인 필요')

    def fk_pose(self, state):
        ans = self.call(self.fk, GetPositionFK.Request(header=Header(frame_id=BASE),
                        fk_link_names=['tcp_link'], robot_state=state))
        if ans.error_code.val != 1 or len(ans.pose_stamped) != 1:
            raise RuntimeError('TCP 실측각 기준 위치 계산 실패')
        return matrix(ans.pose_stamped[0].pose)

    def read_stationary(self):
        # Record fresh raw encoders for calibration. J7 endpoint classification
        # is for startup/model bounds, never a replacement for a measured angle.
        now = self.get_clock().now().nanoseconds
        end = time.monotonic()+4.
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.03)
            if all(fresh(self, m) and m.header.stamp.sec*10**9+m.header.stamp.nanosec > now
                   for m in (self.raw, self.health.get('arm_status'), self.joints)):
                self.panel_ready()
                self.ready_arm()
                self.monitor()
                raw = values(self.raw, ARM_JOINTS)
                state = deepcopy(self.state())
                for joint, q in zip(ARM_JOINTS, raw):
                    state.joint_state.position[state.joint_state.name.index(joint)] = float(q)
                return self.fk_pose(state), raw
        raise RuntimeError('정지 후 새 실측 관절·진단 수신 실패')

    def plan_hover(self, start, proposal, top):
        actual = self.fk_pose(start)
        # Only the same two contacts with fingers interchanged are equivalent.
        options = sorted([proposal.pose(), proposal.pose(True)],
                         key=lambda goal: -np.trace(actual[:3, :3].T @ goal[:3, :3]))
        errors = []
        # OMPL's random joint-space solution can graze a bound or dip below
        # the hover plane. Discard a rejected trajectory, never clamp it.
        for goal in (options[0], options[0], options[1], options[1]):
            try:
                leg = self.retime(self.plan_pose(goal, False, state=start, publish=False))
                line = leg[0].joint_trajectory
                if len(line.joint_names) != 7 or leg[0].multi_dof_joint_trajectory.points:
                    raise NoPath('팔 7축 경로만 지원합니다.')
                for i, point in enumerate(line.points):
                    try:
                        self.check_bounds(line.joint_names, point.positions)
                    except ValueError as exc:
                        bad = [(name, q, self.bounds[name]) for name, q in zip(line.joint_names, point.positions)
                               if not self.bounds[name][0] <= q <= self.bounds[name][1]]
                        raise NoPath(f'{i}번째 경로점 한계 밖 {bad}') from exc
                count = self.check_path(start, leg, goal, above_z=top)
                return goal, leg, count
            except NoPath as err:
                print('후보 폐기 ·', err)
                errors.append(str(err))
        if not proposal.center_only:
            print('선택한 방향으로는 경로 보류. 위치 대조만 원하면 --center-only로 별도 검토하세요.')
        raise NoPath('상공까지 확인된 경로 없음 · '+' / '.join(errors))

    def show_hover(self, proposal, top):
        start = self.valid_start()
        self.check_bounds(ARM_JOINTS, values(start.joint_state, ARM_JOINTS))
        _, start = self.measured_opening(start)
        goal, leg, count = self.plan_hover(start, proposal, top)
        self.monitor()
        self.preview.publish(DisplayTrajectory(trajectory_start=start, trajectory=[leg[0]]))
        print(f'{proposal.zone}번 · base_link 기준 팁 끝 XYZ {proposal.xyz_mm.tolist()} mm')
        if proposal.center_only:
            print(f'위치만 대조 · 인식한 파지축 {np.degrees(proposal.yaw)%180:.1f}°는 적용하지 않습니다.')
        print(f'상공 100 mm · 닫힘축 {np.degrees(proposal.heading)%180:.1f}° · '
              f'{leg[1]:.1f}초 · 경로 검사 {count}개 상태 · 그리퍼 개도 유지')
        return goal, leg

    def review_hover(self, proposal, top, execute, watch):
        self.watching = watch
        self.monitor()
        self.target()  # Verify current tool, fresh HOME model and bounds. Never move home.
        goal, leg = self.show_hover(proposal, top)
        if not execute:
            print('RViz 경로 검토 전용 · 이동 명령 없음')
            return None
        self.confirm(proposal.signature,
                     '외부 TF 보정 전입니다. 실제 위치·높이, 빈손, 상부 판과 작업 범위, RViz 경로 확인 후 '
                     '표시한 한 점만 승인하세요. Enter로 취소')
        if self.sent_path or not self.preview.get_subscription_count():
            raise RuntimeError('경로 사용 여부 또는 RViz 연결을 확인하세요.')
        self.target()
        self.scene_ready(True)
        current = self.valid_start()
        self.measured_opening(current)
        self.check_path(current, leg, goal, above_z=top)
        self.move('선택 물체 상공 1회', goal, planned=leg, before_send=self.commit_hover)
        arrived, raw = self.read_stationary()
        self.completed = True
        print('도착 · 정지 후 실측각 기준 XYZ mm', (arrived[:3, 3]*1000).round(2).tolist())
        return goal, arrived, raw

    def commit_hover(self):
        if (self.sent_path or not self.reviewing or not self.watching
                or not self.preview.get_subscription_count() or not self.execute.server_is_ready()):
            raise RuntimeError('현장 승인·카메라·RViz·MoveIt 연결 변경')
        self.monitor()
        # The arm may now occlude the parcel. Never retarget during motion.
        self.watching = None
        self.reviewing = False
        self.sent_path = True

    def ask_save(self):
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        print('자동 경로 종료. MoveIt에서 같은 높이로 직접 중심을 맞춘 후 정지하세요.')
        print('물체가 움직였거나 기록하지 않을 때는 Enter · 보정점 기록은 SAVE 입력 > ', end='', flush=True)
        while rclpy.ok() and not select.select([sys.stdin], [], [], 0)[0]:
            rclpy.spin_once(self, timeout_sec=.04)
        return rclpy.ok() and sys.stdin.readline().strip() == 'SAVE'

    def manual_pair(self, proposal, result, path):
        if not self.completed:
            raise RuntimeError('정지한 도착점이 없습니다.')
        if not self.ask_save():
            print('보정점 기록 생략')
            return
        self.guard_read()
        self._write_pair(proposal, result, path, self.read_stationary())

    def _write_pair(self, proposal, result, path, measured):
        planned, arrived, raw = result
        adjusted, raw2 = measured
        row = record(proposal, planned, arrived, adjusted)
        row.update(saved_at=datetime.now().astimezone().isoformat(), arrival_rad=raw.tolist(),
                   manual_rad=raw2.tolist())
        save_pair(path, row)
        print('수동 보정점 − 목표 XYZ mm', np.round(row['manual_minus_plan_mm'], 2).tolist())
        print('수동 보정점 − 도착 XYZ mm', np.round(row['manual_minus_arrival_mm'], 2).tolist())
        print('한 점의 차이만 저장 · TF 자동 변경 없음')
        print('저장 위치', CONFIG.parent.parent/'log'/path.name if path == OUT else path)

    def guard_read(self):
        self.guarding = self.gripper_required = self.reviewing = True
        self.monitor()
        self.scene_ready(True)

    def run_one(self, proposal, *, execute, watch, save_to=None):
        if self.sent_path:
            raise RuntimeError('이미 실행한 경로입니다. 새로 측정하세요.')
        self.connect()
        watch()
        self.target()
        with self.workspace(proposal) as top:
            with self.panel(execute):
                result = self.review_hover(proposal, top, execute, watch)
            # The operator can use RViz after our sole arm goal has ended.
            # The temporary overhead and board obstacles stay during alignment.
            if result is not None and save_to is not None:
                self.manual_pair(proposal, result, save_to)
            return result


class GuiApproval:
    """The GUI may answer only the current, freshly generated prompt."""

    awaiting_arrival = False

    def monitor(self):
        super().monitor()
        # Any extra input (including EOF) after a GUI approval revokes it.
        # During execution FieldMission.move cancels only this goal.
        if self.awaiting_arrival and select.select([sys.stdin], [], [], 0)[0]:
            self.awaiting_arrival = False
            raise RuntimeError('이동 취소 요청 또는 GUI 연결 끊김')

    def prompt(self, event, signature=''):
        token = secrets.token_hex(16)
        request = dict(event=event, token=token, signature=signature)
        print('NERO_GUI '+json.dumps(request), flush=True)
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.025)
            if self.gripper_required:
                self.monitor()
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline(512)
                if not line or line.strip() == 'cancel':
                    return False
                return json.loads(line) == request
        return False

class GuiHome(GuiApproval, Home):
    """Use the same monitored project HOME as the terminal, never a camera goal."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.destroy_publisher(self.command)
        self.sent_path = False

    def confirm(self, word, instruction):
        signature = 'HOME '+json.dumps(self.cfg['home_deg'], separators=(',', ':'))
        if (word != 'HOME' or self.sent_path or self.awaiting_arrival
                or not self.prompt('home', signature)):
            raise RuntimeError('홈 이동 취소 · 팔 명령 없음')
        self.awaiting_arrival = True

    def commit_home(self):
        if (not self.awaiting_arrival or self.sent_path or not self.guarding
                or not self.gripper_required or not self.preview.get_subscription_count()
                or not self.execute.server_is_ready()):
            raise RuntimeError('홈 승인 또는 RViz·제어기 상태 변경')
        self.ready_arm()
        self.monitor()
        self.sent_path = True
        print('NERO_GUI {"event":"started"}', flush=True)

    def move(self, label, target, *, planned):
        if label != 'HOME' or planned is None:
            raise RuntimeError('홈 경로만 실행할 수 있습니다.')
        try:
            super().move(label, target, planned=planned, before_send=self.commit_home)
        finally:
            self.awaiting_arrival = False


class ResetHome(GuiHome):
    """One operator-confirmed recovery. Only a stale supply pick can be retired."""

    part_id = 'field_d435i_pick'

    def __init__(self, cfg):
        super().__init__(cfg)
        self.snapshot = None
        self.gap_needed = None
        self.approved = False

    def monitor(self):
        super().monitor()
        if self.guarding and self.gap_needed is not None:
            if self.current_gap() <= self.gap_needed:
                raise RuntimeError('G2 팁이 이전 물체를 벗어나지 못했습니다. 인양·자동 개방 없음')

    def check_scene(self, guarded):
        scene = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_GEOMETRY)
        items = scene.world.collision_objects
        ids = {o.id for o in items}
        if scene.robot_state.attached_collision_objects or PLACED in ids:
            raise RuntimeError('부착 또는 안착한 물체가 있습니다. 자동 해제·초기화 불가')
        if (not self.fixtures.keys() <= ids or (CEILING in ids) != guarded
                or {'field_hover_supply_volume', 'field_d435i_other_sheet', 'field_d435i_mat'} & ids):
            raise RuntimeError('이전 작업이 끝나지 않았거나 작업대·상부 판이 바뀌었습니다.')
        parts = [obj for obj in items if obj.id == self.part_id]
        if len(parts) > 1:
            raise RuntimeError('이전 집기 물체 중복')
        if parts:
            obj = parts[0]
            if (len(obj.primitives) != 1 or len(obj.primitive_poses) != 1 or obj.meshes or obj.planes):
                raise RuntimeError('집기 물체 형상 확인 필요')
            shape = obj.primitives[0]
            dims = list(shape.dimensions)
            if not all(np.isfinite(x) and x > 0 for x in dims):
                raise RuntimeError('집기 물체 치수 확인 필요')
            if shape.type == SolidPrimitive.CYLINDER and len(dims) == 2:
                width = 2*dims[1]
            elif shape.type == SolidPrimitive.BOX and len(dims) == 3:
                width = dims[0]
            else:
                raise RuntimeError('인식한 집기 물체 형상이 아닙니다.')
            # Same finger clearance as Pick.run_pick; never change the gripper.
            self.gap_needed = width + .008
        if self.snapshot is None:
            self.snapshot = deepcopy(parts)
        elif self.snapshot != parts:
            raise RuntimeError('계획 중 이전 집기 물체가 바뀌었습니다.')
        self.monitor()

    def prompt(self, event, signature=''):
        field_channel()
        req = dict(event=event, token=secrets.token_hex(16), signature=signature)
        return FieldApprovals.exchange(self, req) == req

    def unchanged(self):
        if yaml.safe_load(CONFIG.read_text()) != self.cfg:
            raise RuntimeError('실행 중 설정 변경')

    def confirm(self, word, instruction):
        if word != 'HOME' or self.sent_path or self.approved or self.awaiting_arrival:
            raise RuntimeError('HOME 중복 승인 거부')
        self._ask_once('reset_home')

    def _ask_once(self, event):
        signature = 'RESET HOME '+json.dumps(self.cfg['home_deg'], separators=(',', ':'))
        if not self.prompt(event, signature):
            raise RuntimeError('초기화 취소 · 팔 이동 및 기록 삭제 없음')
        self.approved = self.awaiting_arrival = True

    def commit_home(self):
        self.unchanged()
        super().commit_home()

    def review(self, target):
        # Keep the original world obstacle for the entire move, including
        # post-approval collision checks. Never detach a held body.
        super().review(target)
        self.reviewing = True
        if not self.sent_path:
            if self.approved:
                raise RuntimeError('HOME 실행 확인 실패')
            if not self.snapshot:
                return
            self._ask_once('reset_only')
        self.awaiting_arrival = True
        try:
            self.monitor()
            self.ready_arm()
            self.check_scene(True)
            self.valid_start()
            if not self.approved or self.target() != target:
                raise RuntimeError('HOME 승인 또는 목표 변경')
            if self.snapshot:
                self.unchanged()
                self.monitor()
                self.apply(world=[remove(self.part_id)])
                Home.check_scene(self, True)
        finally:
            self.awaiting_arrival = False


class GuiHover(GuiApproval, Hover):
    def manual_pair(self, proposal, result, path):
        if (INBOX/'console.json').is_file():
            from console_jog import align
            config = CONFIG.read_bytes()
            request = field_input('console.json')
            if (json.loads(request, object_pairs_hook=unique_object) !=
                    {'alignment': proposal.signature, 'config_sha256': hashlib.sha256(config).hexdigest()}
                    or yaml.safe_load(config) != self.cfg):
                raise RuntimeError('상공 정렬 설정 불일치')
            def unchanged():
                if CONFIG.read_bytes() != config or field_input('console.json') != request:
                    raise RuntimeError('상공 정렬 설정 변경')
            def save(measured):
                # Write the checked encoders before releasing the G2 reservation.
                field_channel()
                self._write_pair(proposal, result, path, measured)
            self.unchanged = unchanged
            self.awaiting_arrival = False
            top = protected_board(self.cfg, self.floor, proposal)[1]
            align(self, proposal, result[1], top, FieldApprovals.exchange, unchanged, save=save)
            return
        super().manual_pair(proposal, result, path)

    def confirm(self, word, instruction):
        if not self.prompt('execute', word):
            raise RuntimeError('상공 이동 취소 · 팔 명령 없음')
        self.awaiting_arrival = True

    def ask_save(self):
        self.awaiting_arrival = False
        return self.prompt('save')

    def commit_hover(self):
        super().commit_hover()
        print('NERO_GUI {"event":"started"}', flush=True)

    def wait_camera(self, obs):
        end = time.monotonic()+10.
        while rclpy.ok() and time.monotonic() < end:
            read_watch(INBOX, obs)
            rclpy.spin_once(self, timeout_sec=.025)
            if self.tf.can_transform(BASE, FRAME, rclpy.time.Time()):
                self.match_camera()
                return
        raise RuntimeError('D435i 정적 TF 수신 대기 실패')

    def match_camera(self):
        # Use the existing static model/TF consistency check, including at dispatch.
        tf = self.tf.lookup_transform(BASE, FRAME, rclpy.time.Time())
        self.match_transform(transform_matrix(tf), self.expected_camera, 'D435i')

    viewing = False

    def state(self):
        state = super().state()
        if self.viewing:
            if self.running_goals():
                raise RuntimeError('다른 팔 경로가 진행 중입니다.')
            if not resting_arm(self, self.health.get('arm_status')):
                raise RuntimeError('NERO 정지 진단 갱신 필요 · RViz 표시 취소')
        return state

    def view_only(self, proposal, watch):
        """Plan only. No arm goal, G2 reservation or use of a legacy HOME pose."""
        self.wait_feedback()
        self.verify_model()
        desc = self.call(self.params, GetParameters.Request(names=['robot_description'])).values[0]
        self.bounds = dict(zip(ARM_JOINTS, limits(ET.fromstring(desc.string_value), ARM_JOINTS)))
        # The driver can be discovered after MoveIt and the first JointState.
        # Wait for actual feedback, not a guessed state or a new tolerance.
        end = time.monotonic()+6.
        while rclpy.ok() and time.monotonic() < end:
            watch()
            rclpy.spin_once(self, timeout_sec=.025)
            if (self.preview.get_subscription_count() and fresh(self, self.joints, .25)
                    and fresh(self, self.gripper) and resting_arm(self, self.health.get('arm_status'))):
                break
        else:
            raise RuntimeError('RViz 연결과 정지한 NERO·G2 피드백을 확인하세요.')
        self.viewing = True
        try:
            self.state()
            with self.workspace(proposal) as top:
                self.watching = watch
                self.show_hover(proposal, top)
                print('RViz 경로 표시 전용 · 실행 권한 없음')
        finally:
            self.viewing = False


def unique_object(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError('실물 세션 JSON의 중복 항목')
    return data


def field_input(name):
    path = INBOX/name
    if path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid():
        raise ValueError('실물 세션 파일 확인 필요 · '+name)
    return path.read_bytes()


def field_request():
    raw = field_input('field.json')
    meta = json.loads(raw, object_pairs_hook=unique_object)
    if (not isinstance(meta, dict) or set(meta) != {'ticket', 'zone', 'stamp_ns', 'config_sha256'}
            or not isinstance(meta['ticket'], str) or not re.fullmatch('[0-9a-f]{32}', meta['ticket'])
            or type(meta['zone']) is not int or meta['zone'] not in (2, 4)
            or type(meta['stamp_ns']) is not int or meta['stamp_ns'] <= 0
            or not isinstance(meta['config_sha256'], str)
            or not re.fullmatch('[0-9a-f]{64}', meta['config_sha256'])):
        raise ValueError('실물 묶음 작업 키·위치·촬영 시각·설정 해시 형식 오류')
    return raw, meta


def field_session(raw, meta, *, teach=False):
    camera = field_input('camera.json')
    obs = json.loads(camera, object_pairs_hook=unique_object)
    if (not isinstance(obs, dict) or obs.get('source') != 'live'
            or obs.get('zone') != meta['zone'] or obs.get('stamp_ns') != meta['stamp_ns']
            or obs.get('posture') != 'upright' or obs.get('code') not in ('C1', 'C2', 'C3', 'C4')):
        raise ValueError('실시간 세운 원기둥 관측과 실물 작업의 칸·시각이 일치해야 합니다.')
    config = CONFIG.read_bytes()
    if hashlib.sha256(config).hexdigest() != meta['config_sha256']:
        raise RuntimeError('field_setup.yaml이 바뀌었습니다. 실측 설정을 다시 확인하세요.')
    cfg = yaml.safe_load(config)
    proposal = propose(obs, cfg, center_only=True, pick=True)
    read_watch(INBOX, obs)
    from field_batch_config import require_setup, require_teach
    if teach:
        require_teach(cfg)
        if obs['zone'] != 4 or obs['code'] != 'C3':
            raise ValueError('위치 찾기에는 ④ 세운 지름 72 × 높이 110 mm 원기둥이 필요합니다.')
        bottom = None  # The actual pick plan determines the teaching plane.
    else:
        bottom = require_setup(cfg, obs['code']).bottom_mm

    def unchanged():
        # Once the arm occludes the camera, the original job remains immutable.
        # Stop consulting the visible-object watch only at Pick.commit_hover.
        if (field_input('field.json') != raw or field_input('camera.json') != camera
                or CONFIG.read_bytes() != config):
            raise RuntimeError('실물 작업·카메라 관측·설정 변경 · 이동 중단')
    return cfg, proposal, bottom, unchanged


def field_channel():
    # A cancellation or closed GUI must also block the gaps between approvals.
    if select.select([sys.stdin], [], [], 0)[0]:
        raise RuntimeError('실물 묶음 취소 또는 GUI 연결 종료')


class FieldApprovals:
    """One fresh GUI token per phase, bound to the originally selected height."""

    def prompt(self, event, signature=''):
        field_channel()
        self.unchanged()
        expected = self.pending[0] if self.pending else None
        alternative = expected == 'lift' and event == 'miss_check'
        if not expected or (event != expected and not alternative) or signature != self.batch_signature:
            raise RuntimeError('실물 단계 순서 또는 물체·높이 서명 불일치')
        request = dict(event=event, token=secrets.token_hex(16), signature=signature)
        if self.exchange(request) != request:
            return False
        self.pending = () if event == 'miss_check' else self.pending[1:]
        self.last_approval = event
        return True

    def exchange(self, request, *, pending=None):
        print('NERO_GUI '+json.dumps(request), flush=True)
        # Match Inspection.tick in the console. A stalled GUI may not turn a
        # delayed camera acknowledgement into permission to resume travel.
        deadline = time.monotonic()+12. if request['event'] == 'capture' else None
        # Read directly. A second line in one pipe write (including a cancel)
        # must never sit in a buffered reader until a later motion.
        data = bytearray()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.025)
            if self.gripper_required:
                self.monitor()
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError('검사 PC 촬영 응답 시간 초과 · 안착 진행 중지')
            if pending and pending():
                field_channel()
                return None
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
            chunk = os.read(sys.stdin.fileno(), 1024)
            if not chunk:
                return False
            data.extend(chunk)
            if len(data) > 1024:
                return False
            if b'\n' not in data:
                continue
            if not data.endswith(b'\n') or data.count(b'\n') != 1 or data.strip() == b'cancel':
                return False
            reply = json.loads(data, object_pairs_hook=unique_object)
            field_channel()
            self.unchanged()
            return reply
        return False


class ConsoleCapture:
    """Hold one specific transfer at its label pose until its own capture returns."""

    def _wait_label(self):
        super()._wait_label()
        if os.environ.get('NERO_CONSOLE') != '1':
            return
        if (not self.carrying or not self.awaiting_arrival or not self.gripper_required
                or self.last_approval != 'transfer' or self.pending[:1] != ('release',)
                or self.pick_signature != self.batch_signature
                or not re.fullmatch('[0-9a-f]{32}', self.ticket)):
            raise RuntimeError('하부 촬영 대상 또는 이송 승인 상태 불일치')
        field_channel()
        self.unchanged()
        self.awaiting_arrival = False
        req = dict(event='capture', token=secrets.token_hex(16),
                   signature=self.batch_signature, ticket=self.ticket)
        if self.exchange(req) != req:
            raise RuntimeError('검사 PC 촬영 대기 취소 또는 대상 불일치 · 안착 진행 중지')
        self.awaiting_arrival = True
        self.monitor()
        self.ready_arm()
        self.check_hold(in_band=True)
        self.check_pose(self.fk_pose(self.state()), self.label)


def field_miss(node):
    reply = node._reply
    if (not getattr(node, 'miss_confirmed', False) or node.last_approval != 'miss_check'
            or node.carrying or node.returned_home or node._foreign_trial
            or node._hold_after or node._hold_error or node._hold_state
            or reply is None or list(reply.name) != ['miss']
            or not 0 < node._open_sent < node._trial_request):
        return False
    # The physical driver sends only the final commanded position on miss.
    # A load, if supplied, must not contradict the terminal miss event.
    stamp = reply.header.stamp
    return (stamp.sec*10**9+stamp.nanosec == node._trial_request
            and len(reply.position) == 1 and GripStop.valid_target(reply.position[0])
            and (len(reply.effort) == 0 or len(reply.effort) == 1
                 and np.isfinite(reply.effort[0]) and not GripStop.contact(reply.effort[0])))


def run_field_batch(cfg, proposal, bottom, unchanged, ticket):
    from field_transfer import FieldTransfer

    class LiveTransfer(FieldApprovals, ConsoleCapture, FieldTransfer):
        pass

    obs = proposal.observation
    node = None
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = LiveTransfer(cfg)
        node.ticket = ticket
        node.unchanged = unchanged
        node.pending = ('open', 'execute', 'down', 'grip', 'lift', 'transfer', 'release', 'return', 'empty')
        node.batch_signature = proposal.signature+f' Z{bottom}'
        node.last_approval = None

        def watch():
            unchanged()
            read_watch(INBOX, obs)
            node.match_camera()
        node.wait_camera(obs)
        watch()
        try:
            node.run_pick(proposal, watch)
        except RuntimeError:
            if not field_miss(node):
                raise
            unchanged()
            field_channel()
            return 'miss', f'G2 +{GripStop.THRESHOLD:g} 초과 없음 · 인양 없음 · 현장 확인 후 같은 ID로 다시 측정', 3
        unchanged()
        field_channel()
        if (not node.returned_home or node.carrying or node.pending or node.last_approval != 'empty'):
            raise RuntimeError('안착·수직 퇴피·저장 HOME 또는 빈 받침 확인 미완료')
        return 'home', '안착·수직 퇴피·저장 HOME 및 빈 받침 확인', 0
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def field_batch(center_only):
    ticket = ''
    try:
        if (not center_only or os.environ.get('ROS_DOMAIN_ID') != '32'
                or os.environ.get('NERO_HOVER_GUI') != '1' or sys.stdin.isatty() or sys.stdout.isatty()):
            raise RuntimeError('실물 묶음은 등록한 GUI의 원기둥 중심 모드 전용입니다.')
        raw, meta = field_request()
        ticket = meta['ticket']
        cfg, proposal, bottom, unchanged = field_session(raw, meta)
        field_channel()
        event, reason, status = run_field_batch(cfg, proposal, bottom, unchanged, ticket)
        field_channel()
    except (KeyboardInterrupt, Exception) as exc:
        reason = (str(exc) or '사용자 취소')+' · 실제 정지와 장비 상태를 확인하세요.'
        event, status = 'blocked', 2
    print('BATCH '+json.dumps(dict(ticket=ticket, event=event, reason=reason), ensure_ascii=False), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'execute', 'view', 'gui', 'home-gui', 'reset-home-gui', 'open-gui', 'pick', 'field-batch', 'teach'))
    parser.add_argument('--center-only', action='store_true')
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if args.action == 'field-batch':
        return field_batch(args.center_only)
    resetting = args.action == 'reset-home-gui'
    home = args.action == 'home-gui' or resetting
    opening = args.action == 'open-gui'
    teaching = args.action == 'teach'
    picking = args.action in ('pick', 'teach')
    if (home or opening) and args.center_only:
        parser.error('홈과 그리퍼 단독 개방에는 카메라 방향 옵션이 없습니다.')
    gui = args.action in ('gui', 'view') or home or opening or picking
    if os.environ.get('ROS_DOMAIN_ID') != '32' or not (
            os.environ.get('NERO_HOVER_GUI') == '1' and not sys.stdin.isatty() if gui
            else sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit('현장 터미널 또는 상공 GUI와 등록한 도메인에서만 사용하세요.')
    if teaching:
        if not args.center_only or sys.stdout.isatty():
            raise SystemExit('위치 찾기는 실시간 GUI의 원기둥 중심 모드 전용입니다.')
        raw, meta = field_request()
        cfg, proposal, _, unchanged = field_session(raw, meta, teach=True)
        obs = proposal.observation
        field_channel()
    else:
        cfg = yaml.safe_load(CONFIG.read_text())
    if not (home or opening or teaching):
        obs = json.loads((INBOX/'camera.json').read_text())
        if obs['source'] != 'live':
            raise SystemExit('저장 영상으로 실물 접근을 실행할 수 없습니다.')
        proposal = propose(obs, cfg, center_only=args.center_only, pick=picking)

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        if picking or opening:
            from camera_pick import Pick
            if opening:
                node = Pick(cfg)
                node.run_open()
                return 0
        if home:
            node = ResetHome(cfg) if resetting else GuiHome(cfg)
            node.run()
            if resetting:
                print('NERO_GUI '+json.dumps(dict(event='reset_done', moved=node.sent_path,
                                                   cleared=bool(node.snapshot))), flush=True)
            elif not node.sent_path:
                print('NERO_GUI {"event":"no_path_needed"}', flush=True)
            return 0

        def watch():
            if teaching:
                unchanged()
            read_watch(INBOX, obs)
            if gui and node is not None:
                node.match_camera()
        watch()
        if teaching:
            from teach_points import TeachPoints
            node = TeachPoints(cfg)
            node.unchanged = unchanged
            node.ticket = meta['ticket']
            # Older consoles cannot retire a keyboard token for an RViz move.
            node.use_rviz = (os.environ.get('NERO_CONSOLE') == '1' and (INBOX/'teach_rviz').exists()
                             and field_input('teach_rviz') == node.ticket.encode())
        else:
            node = Pick(cfg) if picking else GuiHover(cfg) if gui else Hover(cfg)
        if gui:
            node.wait_camera(obs)
        if picking:
            node.run_pick(proposal, watch)
        elif args.action == 'view':
            node.view_only(proposal, watch)
        else:
            node.run_one(proposal, execute=args.action in ('execute', 'gui'), watch=watch, save_to=OUT)
    except (KeyboardInterrupt, Exception) as error:
        print('홈 중단 ·' if home else 'G2·집기 중단 ·' if picking or opening else '상공 보정 중단 ·', str(error) or '사용자 취소', '· 실제 정지와 장비 상태를 확인하세요.',
              file=sys.stderr)
        return 1
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
