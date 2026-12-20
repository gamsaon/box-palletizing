"""Supervised field transfer after a measured, upright cylinder pickup."""
from time import monotonic

import numpy as np
import rclpy
from moveit_msgs.msg import AttachedCollisionObject, DisplayTrajectory, PlanningSceneComponents as Scene
from scipy.spatial.transform import Rotation

from camera_hover import VOLUME
from camera_pick import PART, Pick, solid
from field_batch_config import recessed_camera, require_setup
from field_pick import FieldMission, NoPath, PLACED, matrix, remove
from field_runtime import ARM_JOINTS, BASE, dimension, frame_pose, normalize_arm_feedback, values
from g2_effort import GripStop
from nero_home import CEILING
from pick_geometry import geometry
from pick_gripper import _load, _stamp
from slot_pick import endpoint


# inspection_slot_1, TalkFile_Circular_Inspection_Plate.stl_7556.stl.
# The external rim is 65 mm. Only the top face at mesh Z=26 mm supports a part.
SUPPORT_RADIUS = .064


def stationary_endpoint(state, leg):
    end = endpoint(state, leg[0])
    q = values(end.joint_state, ARM_JOINTS)
    if not np.array_equal(q, normalize_arm_feedback(q, stationary=True)):
        raise NoPath('정지 시 7축 판정으로 다음 경로 시작 자세가 바뀝니다.')
    return end


def cylinder_pose(obj, g):
    if (len(obj.primitives) != 1 or len(obj.primitive_poses) != 1 or obj.meshes or obj.planes
            or obj.primitives[0].type != obj.primitives[0].CYLINDER
            or list(obj.primitives[0].dimensions) != g.collision()[1]):
        raise RuntimeError('장면의 원기둥 형상·치수가 다릅니다.')
    return matrix(obj.pose) @ matrix(obj.primitive_poses[0])


def part_pose(obj, g):
    if g.family == 'C':
        return cylinder_pose(obj, g)
    if (g.family not in ('B', 'H') or len(obj.primitives) != 1 or len(obj.primitive_poses) != 1
            or obj.meshes or obj.planes or obj.primitives[0].type != obj.primitives[0].BOX
            or list(obj.primitives[0].dimensions) != g.collision()[1]):
        raise RuntimeError('부착·안착 물체의 형상 또는 치수 불일치')
    return matrix(obj.pose) @ matrix(obj.primitive_poses[0])


class FieldTransfer(Pick):
    """One transaction. Retain the reservation and watch until the tray is cleared."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.returned_home = self.miss_confirmed = False
        self._confirmed_miss = None

    def run_pick(self, p, watch):
        if p.observation['posture'] != 'upright' or not p.observation['code'].startswith('C'):
            raise ValueError('실측한 세운 원기둥만 이송할 수 있습니다.')
        self.setup = require_setup(self.cfg, p.observation['code'])
        self.label = frame_pose(vars(self.setup), 'label_tcp')
        try:
            super().run_pick(p, watch)
        except RuntimeError as exc:
            if exc is self._confirmed_miss:
                # A cleanup or reservation failure must not look like a recoverable miss.
                self.scene_ready(False)
                self.miss_confirmed = True
            raise
        self.scene_ready(False)
        self.returned_home = True

    def _fixture_scene(self):
        """A re-taught obstacle can keep its old name in an older MoveIt."""
        self.station()
        scene = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_GEOMETRY)
        objects = {obj.id: obj for obj in scene.world.collision_objects}
        expected = {key for key in self.fixtures if key.startswith('field_fixture_')}
        recessed = recessed_camera(self.cfg['field_batch'])
        if ((not expected and not recessed)
                or expected != {key for key in objects if key.startswith('field_fixture_')}):
            raise RuntimeError('추가 충돌체 목록 변경')
        if recessed:
            # The entire camera and support are inside the swept turntable volume.
            if 'field_bench' not in self.fixtures or 'field_bench' not in objects:
                raise RuntimeError('매립 하부 카메라를 포함하는 검사대 충돌체 누락')
            bench = self.fixtures['field_bench'].primitives
            if (len(bench) != 1 or bench[0].type != bench[0].CYLINDER
                    or len(bench[0].dimensions) != 2
                    or not all(np.isfinite(d) and d > 0 for d in bench[0].dimensions)):
                raise RuntimeError('검사대 원통 형상·치수 확인 필요')
            expected.add('field_bench')
        frames = {BASE: np.eye(4)}
        for key in sorted(expected):
            obj, model = objects[key], self.fixtures[key]
            if (len(obj.primitives) != 1 or len(obj.primitive_poses) != 1 or obj.meshes or obj.planes
                    or obj.primitives[0].type != model.primitives[0].type
                    or list(obj.primitives[0].dimensions) != list(model.primitives[0].dimensions)):
                raise RuntimeError('실측 충돌체 형상·치수 변경 · '+key)
            frame = obj.header.frame_id
            if frame not in frames:
                frames[frame] = self.transform(frame)
            actual = frames[frame] @ matrix(obj.pose) @ matrix(obj.primitive_poses[0])
            if not np.isfinite(actual).all():
                raise RuntimeError('충돌체 위치·회전 확인 필요 · '+key)
            self.match_transform(actual, matrix(model.pose) @ matrix(model.primitive_poses[0]), key)
        return scene, objects

    def preflight(self, p, top):
        # Retain taught XY and yaw. Check height at the actual tip ends,
        # and require a down-facing TCP, using Pick's existing endpoint test.
        measured = geometry(p, dict(self.cfg, pick_bottom_z_mm=self.setup.bottom_mm))
        expected = self.label.copy()
        expected[2, 3] = measured.lift_z_mm/1000
        yaw = np.arctan2(self.label[1, 0], self.label[0, 0])
        expected[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., yaw]).as_matrix()
        try:
            self.check_pose(self.label, expected)
        except NoPath as exc:
            raise ValueError(f'촬영 tcp_link가 아래를 향하며 팁 끝 Z {measured.lift_z_mm:g} mm인지 확인하세요.') from exc
        self._fixture_scene()
        result = super().preflight(p, top)
        g = result[-1]
        bottom = round(g.lift_z_mm - (g.tcp_z_mm - g.floor_z_mm))
        if g.family != 'C' or self.setup != require_setup(self.cfg, p.observation['code'], bottom):
            raise ValueError('실측한 촬영 자세와 물체 규격·인양 높이가 다릅니다.')
        self.part_geometry = g
        self._fixture_scene()
        return result

    def _confirm_miss(self, down):
        self.monitor()
        self._gripper_ready()
        self.lower_scene()
        actual, _ = self.read_stationary()
        self.check_pose(actual, down)
        self._unchanged()
        if (not self.closing or self.carrying or self._hold_after or self._hold_error
                or self._hold_state or self._foreign_trial or not self._trial_request > self._open_sent > 0
                or self._reply is None
                or list(self._reply.name) != ['miss'] or _stamp(self._reply) != self._trial_request
                or len(self._reply.position) != 1 or not GripStop.valid_target(self._reply.position[0])
                or (len(self._reply.effort) and GripStop.contact(_load(self._reply)))
                or _stamp(self.gripper) <= self._trial_request or GripStop.contact(_load(self.gripper))):
            raise RuntimeError('미파지 응답·정지·개도 확인 실패 · 공급 물체 모델 유지')

    def grip_and_lift(self, g, down):
        try:
            super().grip_and_lift(g, down)
        except RuntimeError as exc:
            if self._reply is not None and list(self._reply.name) == ['miss']:
                self._confirm_miss(down)
                self.awaiting_arrival = False
                if self.prompt('miss_check', self.pick_signature):
                    self.awaiting_arrival = True
                    self._confirm_miss(down)
                    # Pick.restore_board may now restore the board over this
                    # part. No automatic open, lift, retreat or fresh attempt.
                    self.closing = False
                    self._confirmed_miss = exc
            raise
        self.awaiting_arrival = True
        self._transfer(g, down)

    def _carried(self):
        self.monitor()
        self.ready_arm()
        self.check_hold(in_band=True)
        self.lower_scene()
        scene, objects = self._fixture_scene()
        held = scene.robot_state.attached_collision_objects
        if (not self.carrying or PLACED in objects
                or len(held) != 1 or held[0].link_name != 'tcp_link' or held[0].object.id != PART
                or held[0].object.header.frame_id != 'tcp_link'):
            raise RuntimeError('집은 물체의 연결 또는 투입 받침 상태 변경')
        self.match_transform(part_pose(held[0].object, self.part_geometry), self.relative, '부착 물체')
        return self.valid_start()

    def _placed(self):
        self.monitor()
        self.ready_arm()
        scene, objects = self._fixture_scene()
        required = self.fixtures.keys() | {CEILING, PLACED} | {o.id for o in self.board_models}
        if (self.carrying or scene.robot_state.attached_collision_objects
                or not required <= objects.keys() or {PART, VOLUME} & objects.keys()):
            raise RuntimeError('안착 물체 또는 보호 장면이 바뀌었습니다.')
        item = objects[PLACED]
        location = part_pose(item, self.part_geometry)
        if item.header.frame_id != BASE:
            location = self.transform(item.header.frame_id) @ location
        self.match_transform(location, self.placed_pose, '안착 물체')
        state = self.valid_start()
        if self.measured_opening(state)[0] <= self.clear_width:
            raise RuntimeError('물체를 벗어날 팁 간격을 확인하세요.')
        return state

    def _preview(self, event, start, legs):
        self.monitor()
        if not self.preview.get_subscription_count():
            raise RuntimeError('RViz 경로 표시 연결 확인 필요')
        self.preview.publish(DisplayTrajectory(trajectory_start=start, trajectory=[leg[0] for leg in legs]))
        self.approval(event)

    def _commit(self):
        # No extra GUI "started" events. The prompt authorizes only the
        # reviewed legs and cancellation remains armed between their goals.
        if (not self.guarding or not self.gripper_required or not self.awaiting_arrival
                or not self.sent_path or not self.reviewing or not self.preview.get_subscription_count()
                or not self.execute.server_is_ready()):
            raise RuntimeError('경로 승인·제어판 예약·RViz·제어기 확인 필요')
        self.monitor()
        self.ready_arm()
        if self.carrying:
            self.check_hold(in_band=True)
        self.reviewing = False

    def _travel(self, name, start, goal, leg, *, vertical=False):
        validate = self._carried if self.carrying else self._placed
        if self.target() != self.home_target:
            raise RuntimeError('저장 HOME 변경')
        state = validate()
        actual, _ = self.read_stationary()
        self.check_pose(actual, start)
        self.check_pose(self.fk_pose(state), start)
        self.check_path(state, leg, goal, start if vertical else None)
        self.check_pose(self.fk_pose(validate()), start)
        self.move(name, goal, planned=leg, before_send=self._commit)
        arrived, raw = self.read_stationary()
        self.reviewing = True
        self.check_pose(arrived, goal)
        self.check_pose(self.fk_pose(validate()), goal)
        return arrived, raw

    def _wait_label(self):
        stopped = monotonic()
        print('하부 촬영점 정지 · 3초 대기 · 촬영 결과는 별도 확인', flush=True)
        while monotonic() - stopped < 3.:
            rclpy.spin_once(self, timeout_sec=.02)
            self.monitor()
            self.ready_arm()
            self.check_pose(self.fk_pose(self.state()), self.label)
        self.check_hold(in_band=True)
        print(f'하부 촬영점 정지 대기 완료 · {monotonic()-stopped:.3f}초', flush=True)

    def _withdrawal(self, start, top, *, home=False):
        current = self.fk_pose(start)
        step = dimension(self.cfg, 'tip_above_support_mm')
        maximum = dimension(self.cfg, 'hover_above_top_mm')
        for i in range(1, int(maximum/step)+1):
            above = current.copy()
            above[2, 3] = top + step*i
            if above[2, 3] <= current[2, 3]:
                continue
            up = self.checked_segment(start, above, current)
            try:
                raised = stationary_endpoint(start, up)
                if not home:
                    return
                goal, back = self.checked_return_home(raised, self.home_target)
                return current, above, up, goal, back
            except NoPath as exc:
                print('퇴피 후보 제외 ·', exc, flush=True)
        raise NoPath('물체 윗면을 벗어나는 수직 퇴피 경로 없음')

    def _tray_legs(self, state, g):
        # The cylinder may yaw at the tray. Never vary the taught camera pose.
        # Rotate the actual attachment about the normal of the measured tray.
        half = g.height_mm/2000
        gap = dimension(self.cfg, 'release_gap_mm')
        approach = self.setup.bottom_mm/1000 - self.tray[2, 3] - gap
        if approach <= 0:
            raise ValueError('인양 높이와 투입 받침의 높이를 확인하세요.')
        local = np.eye(4)
        local[2, 3] = half + gap
        axis = self.tray[:3, 2]
        top = self.tray[2, 3] + 2*half*axis[2] + g.width_mm/2000*np.linalg.norm(axis[:2])
        basis = self.tray[:3, :3].T @ self.label[:3, :3] @ self.relative[:3, :3]
        yaw = np.arctan2(basis[1, 0], basis[0, 0])
        for turn in (0, 0, -5, 5, -10, 10, -15, 15, -20, 20, -25, 25, 45, -45, 90, -90, 180):
            local[:3, :3] = Rotation.from_euler('z', yaw + np.deg2rad(turn)).as_matrix()
            place = self.tray @ local @ np.linalg.inv(self.relative)
            if axis @ (place[:3, 3]-self.tray[:3, 3]) < dimension(self.cfg, 'tip_above_support_mm'):
                raise NoPath('받침과 팁 사이 여유 부족')
            high = place.copy()
            high[2, 3] += approach
            try:
                across = self.checked_segment(state, high)
                high_state = stationary_endpoint(state, across)
                down = self.checked_segment(high_state, place, self.fk_pose(high_state))
                self._withdrawal(stationary_endpoint(high_state, down), top)
                return high, across, place, down
            except NoPath as exc:
                print('받침 방위 후보 제외 ·', turn, exc, flush=True)
        raise NoPath('받침 상공·안착·수직 퇴피를 모두 만족하는 방위 없음')

    def _transfer(self, g, down):
        self.home_target = self.target()
        held = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS).robot_state.attached_collision_objects
        if len(held) != 1:
            raise RuntimeError('인양 후 부착 물체 확인 필요')
        self.relative = cylinder_pose(held[0].object, g)
        self.check_pose(g.center_pose() @ np.linalg.inv(self.relative), down)
        state = self._carried()
        start = self.fk_pose(state)
        self.check_pose(start, g.goal(down, lift=True))
        for _ in range(2):
            try:
                camera = self.checked_segment(state, self.label)
                at_camera = stationary_endpoint(state, camera)
                break
            except NoPath as exc:
                print('실측 촬영점 경로 제외 ·', exc, flush=True)
        else:
            raise NoPath('실측 촬영점 경로 없음')
        high, across, place, descent = self._tray_legs(at_camera, g)
        for name, goal in [('실측 하부 촬영', self.label), ('받침 상공', high), ('안착 직전', place)]:
            print(name, 'tcp_link XYZ mm', (goal[:3, 3]*1000).round(2), flush=True)
        self._preview('transfer', state, (camera, across, descent))
        self._travel('하부 촬영점', start, self.label, camera)
        self._wait_label()
        self._travel('투입 받침 상공', self.label, high, across)
        self._travel('안착 직전', high, place, descent, vertical=True)
        self._release(g, place)
        self._return_home()

    def _release_pose(self, g, place):
        state = self._carried()
        self.check_pose(self.fk_pose(state), place)
        self.opening_state(g.width_mm/1000)
        actual, _ = self.read_stationary()
        self.check_pose(actual, place)
        local = np.linalg.inv(self.tray) @ actual @ self.relative
        radius, half = g.width_mm/2000, g.height_mm/2000
        tilt = np.linalg.norm(local[:2, 2])
        if (np.linalg.norm(local[:2, 3]) + radius + half*tilt > SUPPORT_RADIUS
                or local[2, 3] - half*local[2, 2] - radius*tilt < 0
                or local[2, 2] <= 0):
            raise NoPath('원기둥 밑면이 투입 받침을 벗어납니다.')
        self._gripper_ready()
        self.check_hold(in_band=True)
        local[2, 3] = half
        local[:3, :3] = Rotation.from_euler('z', np.arctan2(local[1, 0], local[0, 0])).as_matrix()
        return self.tray @ local

    def release_jaws(self, width):
        FieldMission.jaws(self, dimension(self.cfg, 'jaw_zero_gap_mm') + GripStop.OPEN_MM/1000,
                          clear_width=width, release=True)

    def _release(self, g, place):
        self._release_pose(g, place)
        self.approval('release')
        self.placed_pose = self._release_pose(g, place)
        self.gap_check = None
        width = (g.width_mm + 8)/1000
        self.release_jaws(width)
        self._hold_after = 0
        # The driver ends the old hold with "cancelled" on accepting the
        # larger setpoint. Require a newer confirmed command and fresh CAN.
        if self._hold_error != 'cancelled' or _stamp(self.sent) <= self._trial_request:
            raise RuntimeError('G2 해제 중 파지 오류 또는 명령 시각 불일치')
        self._open_sent = _stamp(self.sent)
        self.gap_check = self._released
        self.clear_width = width
        self.wait_gap()
        self._fixture_scene()
        self.lower_scene()
        actual, _ = self.read_stationary()
        self.check_pose(actual, place)
        self.check_pose(self.fk_pose(self.valid_start()), place)
        placed = solid(g, self.placed_pose)
        placed.id = PLACED
        self.apply(attached=[AttachedCollisionObject(link_name='tcp_link', object=remove(PART))],
                   world=[remove(PART), placed])
        self.carrying = False
        self._placed()

    def _released(self):
        self._unchanged()
        if self._hold_error != 'cancelled':
            raise RuntimeError('개방 후 파지 유지 제어 상태 변경')

    def _retreat_top(self):
        g = self.part_geometry
        axis = self.placed_pose[:3, 2]
        return self.placed_pose[2, 3] + (g.height_mm*axis[2]+g.width_mm*np.linalg.norm(axis[:2]))/2000

    def _return_home(self):
        start = self._placed()
        top = self._retreat_top()
        current, above, up, goal, back = self._withdrawal(start, top, home=True)
        self._preview('return', start, (up, back))
        raised, _ = self._travel('수직 퇴피', current, above, up, vertical=True)
        if raised[2, 3] <= top:
            raise NoPath('퇴피 후 팁이 물체 윗면을 벗어나지 못했습니다.')
        _, raw = self._travel('저장 HOME', above, goal, back)
        print('저장 HOME 정지 확인 · 실측 7축 (°)', np.degrees(raw).round(3), flush=True)
        self.monitor()
        self.awaiting_arrival = False
        if not self.prompt('empty', self.pick_signature):
            raise RuntimeError('빈 받침 미확인 · 안착 물체 모델 유지')
        self.awaiting_arrival = True
        actual, _ = self.read_stationary()
        self.check_pose(actual, goal)
        self.check_pose(self.fk_pose(self._placed()), goal)
        self.apply(world=[remove(PLACED)])
        self.empty_station()
