"""Operator-reviewed XY survey with a held cylinder. No descent, release or HOME after lift."""
import json
from copy import deepcopy
import os
from pathlib import Path
import re
import secrets
import stat

import numpy as np
from moveit_msgs.msg import DisplayTrajectory, PlanningSceneComponents as Scene
from scipy.spatial.transform import Rotation

from camera_hover import FieldApprovals, field_channel
from camera_pick import Pick
from field_batch_config import require_teach
from field_pick import NoPath
from field_runtime import frame_pose
from field_transfer import FieldTransfer, cylinder_pose, stationary_endpoint
from teach_motion import RvizMotion, check_survey_pose


def xyz(pose):
    return (pose[:3, 3] * 1000).tolist()


def step_goal(start, expected, cmd, yaw_offset=0.):
    """Follow the same radial wrist orientation as Proposal.heading for cylinders."""
    goal = expected.copy()
    goal[:2, 3] = start[:2, 3]
    goal['xy'.index(cmd[0]), 3] += int(cmd[1:])/1000
    yaw = np.arctan2(goal[1, 3], goal[0, 3]) + np.pi/4 + yaw_offset
    goal[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., yaw]).as_matrix()
    return goal


def command_for(req, reply):
    if (not isinstance(reply, dict) or set(reply) != {'token', 'signature', 'command'}
            or reply['token'] != req['token'] or reply['signature'] != req['signature']
            or not isinstance(reply['command'], str)):
        raise RuntimeError('키보드 요청 취소 또는 응답 불일치')
    cmd = reply['command']
    if req['stage'] == 'preview' and cmd in ('confirm', 'skip'):
        return cmd
    if req['stage'] == 'ready':
        if cmd in ('camera', 'station') or re.fullmatch(r'[xy][+-](1|5|10)', cmd):
            return cmd
        if cmd == 'finish' and (req['camera'] or req['station']):
            return cmd
    raise RuntimeError('현재 단계에서 사용할 수 없는 키보드 명령')


class TeachPoints(FieldApprovals, FieldTransfer):
    """Keep the original pick reservation, held-part model and feedback guards."""

    output = Path('/trial-results/teach_points.jsonl')
    use_rviz = False
    rviz = None

    def monitor(self):
        super().monitor()
        if self.rviz is not None:
            self.rviz.check()

    def check_segment_pose(self, previous, goal, actual):
        # Active only inside the scoped RViz action, including its pre-send recheck.
        if self.rviz is not None and self.rviz.active:
            return check_survey_pose(previous, goal, actual)
        return super().check_segment_pose(previous, goal, actual)

    def run_pick(self, p, watch):
        require_teach(self.cfg)
        if (p.zone != 4 or not p.center_only or p.observation['code'] != 'C3'
                or p.observation['posture'] != 'upright'):
            raise ValueError('④ 세운 지름 72 × 높이 110 mm 원기둥을 확인하세요.')
        if self.tray is None:
            # Only check the existing collision model against the running TF.
            # Never use this provisional alignment as a measured destination.
            model = dict(self.cfg, station_input_xyz_mm=self.cfg['station_alignment_xyz_mm'])
            self.tray = frame_pose(model, 'station_input')
        self.pending = ('open', 'execute', 'down', 'grip', 'lift')
        self.saved = {}
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(self.output, flags, 0o600), 'ab', buffering=0) as self.log_file:
            if not stat.S_ISREG(os.fstat(self.log_file.fileno()).st_mode):
                raise ValueError('위치 기록 파일 형식 확인 필요')
            # Allocate ROS endpoints before gripping. No requests are accepted
            # until the feedback-verified lift and the first recording prompt.
            if self.use_rviz:
                self.rviz = RvizMotion(self, '/nero_teach_'+self.ticket)
            try:
                Pick.run_pick(self, p, watch)
            finally:
                if self.rviz is not None:
                    self.rviz.close()
                    self.rviz = None

    def preflight(self, p, top):
        self._fixture_scene()
        result = Pick.preflight(self, p, top)
        self._fixture_scene()
        self.part_geometry = g = result[-1]
        self.height = int(round(g.lift_z_mm - g.tcp_z_mm + g.floor_z_mm))
        self.batch_signature = p.signature + f' Z{self.height}'
        return result

    def _fixture_scene(self):
        self.unchanged()
        return super()._fixture_scene()

    def grip_and_lift(self, g, down):
        Pick.grip_and_lift(self, g, down)
        self.awaiting_arrival = True
        if self.pending or self.last_approval != 'lift':
            raise RuntimeError('인양 승인 확인 필요')
        self.home_target = self.target()
        items = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS).robot_state.attached_collision_objects
        if len(items) != 1:
            raise RuntimeError('인양 후 부착 원기둥을 확인하세요.')
        self.payload = items[0]
        self.relative = cylinder_pose(self.payload.object, g)
        self.check_pose(g.center_pose() @ np.linalg.inv(self.relative), down)
        plane = g.goal(down, lift=True)
        yaw = np.arctan2(plane[1, 0], plane[0, 0])
        plane[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., yaw]).as_matrix()
        self.reset_heading(plane)
        self._sample(plane)
        if not self.use_rviz:
            return self._survey(plane)
        from teach_rviz import launch_rviz
        with launch_rviz(self.cfg, self.rviz.namespace) as process:
            self.rviz.process = process
            self._survey(plane)

    def reset_heading(self, plane):
        # After a manual move, the next small key step starts at the new heading.
        yaw = np.arctan2(plane[1, 0], plane[0, 0])
        self.yaw_offset = yaw - np.arctan2(plane[1, 3], plane[0, 3]) - np.pi/4

    def display_state(self, state):
        view = deepcopy(state)
        view.attached_collision_objects = [self.payload]
        return view

    def _sample(self, expected):
        state = self._carried()
        actual, raw = self.read_stationary()
        self.check_pose(self.fk_pose(state), expected)
        self.check_pose(actual, expected)
        self.check_hold(in_band=True)
        if not np.isfinite(actual).all() or not np.isfinite(raw).all():
            raise RuntimeError('정지 실측값 오류')
        return state, actual, raw

    def _bottom(self, tcp):
        # Estimate the bottom centre from the actual attachment (not the TCP).
        centre = tcp @ self.relative
        return ((centre[:3, 3] - centre[:3, 2]*self.part_geometry.height_mm/2000)*1000).tolist()

    def _ask(self, tcp, notice, goal=None):
        self.monitor()
        field_channel()
        self.unchanged()
        req = dict(event='teach', signature=self.pick_signature, token=secrets.token_hex(16),
                   stage='ready' if goal is None else 'preview', notice=notice, tcp_mm=xyz(tcp),
                   bottom_mm=self._bottom(tcp), goal_mm=None if goal is None else xyz(goal),
                   camera='camera' in self.saved, station='station' in self.saved)
        self.awaiting_arrival = False
        if self.rviz is not None and self.rviz.process is not None and goal is None:
            self.rviz.waiting = True
            try:
                reply = self.exchange(req, pending=self.rviz.pending)
            finally:
                self.rviz.waiting = False
            if reply is None and self.rviz.pending():
                self.awaiting_arrival = True
                print('NERO_GUI '+json.dumps(dict(event='teach_motion', token=req['token'],
                                                  signature=req['signature'])), flush=True)
                if not self.rviz.handle:
                    self.rviz.process = None
                    return 'rviz_closed'
                return 'rviz'
        else:
            reply = self.exchange(req)
        self.awaiting_arrival = True
        self.monitor()
        return command_for(req, reply)

    def _record(self, name, tcp, raw):
        pos = xyz(tcp)
        rpy = Rotation.from_matrix(tcp[:3, :3]).as_euler('xyz', degrees=True).tolist()
        bottom = self._bottom(tcp)
        data = dict(stamp_ns=self.get_clock().now().nanoseconds, tcp_xyz_mm=pos,
                    tcp_rpy_deg=rpy, raw_joints_deg=np.degrees(raw).tolist(), estimated_bottom_mm=bottom)
        row = dict(ticket=self.ticket, event=name, signature=self.pick_signature, frame='base_link',
                   cylinder_diameter_mm=self.part_geometry.width_mm,
                   cylinder_height_mm=self.part_geometry.height_mm, bottom_mm=self.height)
        if name == 'finish':
            row.update(self.saved)
        else:
            if name == 'camera':
                data.update(label_tcp_xyz_mm=pos, label_tcp_rpy_deg=rpy)
            elif name == 'station':
                data.update(station_input_xy_mm=bottom[:2], station_surface_z_mm=None,
                            station_input_rpy_deg=None)
            row[name] = data
        line = (json.dumps(row, allow_nan=False)+'\n').encode()
        if self.log_file.write(line) != len(line):
            raise OSError('좌표 기록 실패')
        os.fsync(self.log_file.fileno())
        if name in ('camera', 'station'):
            self.saved[name] = data
        print('위치 후보 기록 ·', name, self.ticket, flush=True)

    def _survey(self, expected):
        notice = '④ 지름 72 × 높이 110 mm · 인양 완료. 경로와 작업 구역을 먼저 확인하세요.'
        if self.rviz:
            notice = 'RViz · XY만 지정하면 필요시 손목 자동 회전. 방향 지정은 파란 고리. Plan & Execute는 바로 이동합니다.'
        while True:
            _, actual, _ = self._sample(expected)
            cmd = self._ask(actual, notice)
            # A key never authorizes using a stale sample or an old trajectory.
            state, start, raw = self._sample(expected)
            self.check_pose(start, actual)
            if cmd == 'rviz_closed':
                notice = 'RViz 종료 또는 표시 실패 · 통합창 방향키로 조정할 수 있습니다.'
                print(notice, flush=True)
                continue
            if cmd == 'rviz':
                expected, notice = self.rviz.perform(state, start, expected)
                print(notice, flush=True)
                continue
            if cmd in ('camera', 'station', 'finish'):
                self._record(cmd, start, raw)
                if cmd == 'finish':
                    print('위치 기록 종료 · 물체 파지 중 · 자동 개방과 복귀 없음', flush=True)
                    return
                notice = ('하부 촬영 자세' if cmd == 'camera' else '받침 중심 XY')+' 기록 완료 · 설정은 유지됩니다.'
                continue
            goal = step_goal(start, expected, cmd, self.yaw_offset)
            try:
                # Even on very short segments, compare the rotation at the
                # start as well as interpolated samples using Pick's bound.
                direction = goal.copy()
                direction[:3, 3] = start[:3, 3]
                self.check_pose(start, direction)
                leg = self.checked_segment(state, goal, start)
                stationary_endpoint(state, leg)
            except NoPath as exc:
                notice = '이동 없음 · 경로 보류 · '+str(exc)[:100]
                continue
            if not self.preview.get_subscription_count():
                raise RuntimeError('RViz 경로 표시 연결 확인 필요')
            self.preview.publish(DisplayTrajectory(trajectory_start=self.display_state(state), trajectory=[leg[0]]))
            turn = goal[:3, :3] @ start[:3, :3].T
            yaw = np.rad2deg(np.arctan2(turn[1, 0], turn[0, 0]))
            preview = f'{cmd} mm · 팁 Z축 회전 {yaw:+.2f}° · 원기둥과 팔 전체의 RViz 경로를 확인하세요.'
            if self._ask(start, preview, goal) == 'skip':
                notice = '경로를 버렸습니다. 이동 없음.'
                continue
            arrived, _ = self._travel('키보드 '+cmd+' mm', start, goal, leg, vertical=True)
            expected = goal
            change = (arrived[:3, 3]-start[:3, 3])*1000
            notice = '정지 실측 변화량 mm    X %+.2f    Y %+.2f    Z %+.2f' % tuple(change)
