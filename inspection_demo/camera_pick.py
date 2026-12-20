"""One supervised supply pick. Never transfer, open after contact or return HOME."""
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
from moveit_msgs.msg import AttachedCollisionObject, DisplayTrajectory, PlanningSceneComponents as Scene
from shape_msgs.msg import SolidPrimitive

from camera_hover import GuiHover, VOLUME, protected_board
from field_pick import SUPPORT, FieldMission, NoPath, angle_error, collision, offset, remove
from field_runtime import ARM_JOINTS, BASE, FINGERS, JAWS, dimension
from g2_effort import GripStop
from hover_target import ZONES, MAX_HEIGHT
from nero_home import CEILING, overhead_guard
from pick_geometry import geometry
from pick_gripper import PickGripper
from slot_pick import SlotMission, endpoint

PART = 'field_d435i_pick'
OTHER = 'field_d435i_other_sheet'
MAT = 'field_d435i_mat'


class ContactNotApplied(RuntimeError):
    """A just-written scoped contact was removed by the planning scene."""


def solid(g, pose, frame=BASE):
    kind, dims = g.collision()
    return collision(PART, getattr(SolidPrimitive, kind), dims, pose, frame)


def attached(g, tcp):
    relative = np.linalg.inv(tcp) @ g.center_pose()
    return AttachedCollisionObject(link_name='tcp_link', touch_links=FINGERS+['tcp_link'],
                                   object=solid(g, relative, 'tcp_link'))


def board_guards(p, g, floor, span):
    # Keep the installed board. Cover the higher of the two surface estimates
    # and reserve the unused sheet, even where it extends past the CAD outline.
    sheets = p.sheets_mm.reshape(2, 4, 3)/1000
    other = sheets[1-ZONES.index(p.zone)]
    def guard(name, points, top, half):
        xy = (points-floor[:3, 3]) @ floor[:3, :2]
        lo, hi = np.minimum(-half, xy.min(0)), np.maximum(half, xy.max(0))
        if name == OTHER:
            lo, hi = xy.min(0), xy.max(0)
        rise = top-floor[2, 3]
        return collision(name, SolidPrimitive.BOX, [*(hi-lo), rise],
                         offset(floor, [*((lo+hi)/2), rise/2]))
    world = [guard(OTHER, other, max(other[:, 2].max(), floor[2, 3])+MAX_HEIGHT/1000, 0.)]
    if g.floor_z_mm/1000 > floor[2, 3]:
        world.append(guard(MAT, sheets.reshape(-1, 3), g.floor_z_mm/1000, span/2))
    return world


class Pick(PickGripper, GuiHover):
    def __init__(self, cfg):
        super().__init__(cfg, with_gripper=True)
        self.init_gripper()
        self.gap_check = None
        self.pick_signature = None
        self.closing = False
        self.carrying = False
        self.board_models = []

    def jaws(self, target):
        if target != dimension(self.cfg, 'jaw_zero_gap_mm')+GripStop.OPEN_MM/1000 or self.closing:
            raise RuntimeError('이 작업은 파지 전 71 mm 개방만 허용합니다.')
        return FieldMission.jaws(self, target)

    def monitor(self):
        super().monitor()
        if self.gap_check:
            self.gap_check()

    def scene_ready(self, installed):
        super().scene_ready(installed)
        ids = {o.id for o in self.read(Scene.WORLD_OBJECT_NAMES).world.collision_objects}
        if {PART, OTHER, MAT} & ids:
            raise RuntimeError('이전 집기 기록이 있습니다. 실물과 MoveIt 장면을 대조하세요.')

    def lower_scene(self):
        scene = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_NAMES)
        ids = {o.id for o in scene.world.collision_objects}
        held = [(o.link_name, o.object.id) for o in scene.robot_state.attached_collision_objects]
        required = self.fixtures.keys() | {CEILING} | {o.id for o in self.board_models}
        if (not required <= ids or VOLUME in ids or (PART in ids) == self.carrying
                or held != ([('tcp_link', PART)] if self.carrying else [])):
            raise RuntimeError('공급판·다른 칸·상부 판 또는 파지 물체 모델 변경')

    def approval(self, event):
        self.awaiting_arrival = False
        self.reviewing = True
        self.monitor()
        if not self.prompt(event, self.pick_signature):
            raise RuntimeError('단계 승인 취소 · '+event)
        if event == 'lift':
            if not self.carrying:
                raise RuntimeError('인양 대상 확인 필요')
            self.confirm_support()
            self.gap_check = self.check_hold
        self.awaiting_arrival = True
        self.monitor()

    def opening_state(self, width):
        # Test the entire finger sweep, including the endpoint. Standalone
        # opening also uses a positive width (the installed tip offset).
        start = self.valid_start()
        self.measured_opening(start)
        return SlotMission.opening(self, width, GripStop.OPEN_MM/1000)[1]

    def run_open(self):
        self.connect()
        self.target()
        self.scene_ready(False)
        width = dimension(self.cfg, 'jaw_zero_gap_mm')
        with self.panel(True):
            try:
                self.apply(world=[overhead_guard(self.fixtures)])
                self.opening_state(width)
                self.pick_signature = 'G2 71'
                self.approval('open')
                self.check_scene(True)
                self.opening_state(width)
                self.open71()
            finally:
                self.awaiting_arrival = False
                self.reviewing = self.gripper_required = self.guarding = False
                self.apply(world=[remove(CEILING)])

    def vertical(self, start, goal):
        prev = self.fk_pose(start)
        leg = self.retime(self.plan_pose(goal, True, state=start, publish=False))
        if start.attached_collision_objects:
            # Humble can drop a request-local body's ACM entry after the
            # Cartesian query. Restore only its initial support contact for
            # independent validation, inside the same scoped review.
            self.allow_contact(self.support_id())
        self.check_path(start, leg, goal, prev)
        line = leg[0].joint_trajectory
        for pt in line.points:
            self.check_bounds(line.joint_names, pt.positions)
        return leg

    def simulate_grasp(self, down_state, g):
        # Request-local collision body. Never publish a simulated attachment
        # to the live planning scene. Model the commanded finger sweep endpoint
        # without shrinking the object. Actual planning uses measured joints.
        test = deepcopy(down_state)
        js = test.joint_state
        stroke = GripStop.fixed_stroke(g.width_mm, self.cfg, family=g.family)
        for name in JAWS:
            js.position[js.name.index(name)] = stroke/2
        test.attached_collision_objects = [attached(g, self.fk_pose(down_state))]
        return test

    def support_id(self):
        return MAT if any(o.id == MAT for o in self.board_models) else SUPPORT

    def allow_contact(self, name):
        self.support_contact(True, PART, name)
        acm = self.read(Scene.ALLOWED_COLLISION_MATRIX).allowed_collision_matrix
        if (name not in acm.entry_names or PART not in acm.entry_names or
                not acm.entry_values[acm.entry_names.index(PART)].enabled[acm.entry_names.index(name)]):
            raise ContactNotApplied('접촉 허용 행렬 반영 실패 · '+name)

    @contextmanager
    def touch(self, names):
        enabled = []
        try:
            for name in names:
                enabled.append(name)
                self.allow_contact(name)
            yield
        finally:
            # Restore collision rules even on a lost GUI, stale feedback or
            # cancelled goal. Do not dispatch any additional motion here.
            required = self.gripper_required
            self.gripper_required = False
            try:
                for name in enabled:
                    self.support_contact(False, PART, name)
            finally:
                self.gripper_required = required

    def check_lift(self, state, g):
        # Lift along base Z from the real grip pose. The tool height can
        # differ slightly from the nominal endpoint. Translate the whole part.
        goal = self.fk_pose(state)
        goal[2, 3] += (g.lift_z_mm-g.tcp_z_mm)/1000
        return goal, self.vertical(state, goal)

    def choose_height(self, p, state):
        heights = self.cfg['pick_bottom_z_mm'], self.cfg['pick_fallback_z_mm']
        if heights != (235, 165):
            raise ValueError('승인된 두 인양 높이 설정을 확인하세요.')
        for z in heights:
            g = geometry(p, dict(self.cfg, pick_bottom_z_mm=z))
            try:
                with self.touch([self.support_id()]):
                    self.check_lift(state, g)
            except NoPath as exc:
                print(f'밑면 Z {z} mm 직선 인양 보류 · {exc}', flush=True)
                continue
            print(f'{"우선" if z == heights[0] else "대체"} 경로 · 밑면 Z {z} mm · '
                  f'팁 끝 예상 Z {g.lift_z_mm:.1f} mm · 단계별 확인 필요', flush=True)
            self.pick_signature = p.signature+f' Z{z}'
            return g
        raise NoPath('밑면 Z 235·165 mm 모두 인양 경로 없음. G2·팔 명령 없음')

    def approach_plan(self, opened, p, top):
        if not p.center_only or p.pick_trim[3]:
            return self.plan_hover(opened, p, top)
        # The cylinder has no preferred yaw. Choose the planar elbow branch
        # of this NERO URDF, then verify against the running FK and MoveIt.
        x, y, z = p.xyz_mm
        a, b = 310., 270.01
        r = np.hypot(x, y)
        v = z + 31 + 13 + self.cfg['tcp_z_mm'] - 138
        c = (r*r + v*v - a*a - b*b)/(2*a*b)
        if not -1 <= c <= 1:
            raise NoPath('수직 자세의 원기둥 상공이 팔의 도달 범위를 벗어납니다.')
        elbow = np.arccos(c)
        shoulder = np.arctan2(r, v)-np.arctan2(b*np.sin(elbow), a+b*c)
        angles = [np.arctan2(-y, -x), shoulder, 0., elbow, 0., 0., np.pi-shoulder-elbow]
        self.check_bounds(ARM_JOINTS, angles)
        goal, traj = self.plan_arm_joints(opened, dict(zip(ARM_JOINTS, angles)), '원기둥 상공')
        self.check_pose(goal, p.pose())
        for pt in traj.joint_trajectory.points:
            self.check_bounds(traj.joint_trajectory.joint_names, pt.positions)
        leg = self.retime((traj, 0.))
        return goal, leg, self.check_path(opened, leg, goal, above_z=top)

    def preflight(self, p, top):
        g = geometry(p, self.cfg)
        GripStop.fixed_stroke(g.width_mm, self.cfg, family=g.family)  # Before opening or arm travel.
        self.board_models = board_guards(p, g, self.floor, self.span)
        opened = self.opening_state(g.width_mm/1000)
        high, approach, _ = self.approach_plan(opened, p, top)
        at_high = endpoint(opened, approach[0])
        down = g.goal(high)
        print(f'집기 전 전체 경로 검사 · {p.signature} · 진입 Z {g.tcp_z_mm:.1f} mm · '
              f'폭 {g.width_mm:.1f} mm', flush=True)
        self.hover_only = False
        try:
            self.install_lower(g)
            descent = self.vertical(at_high, down)
            low = endpoint(at_high, descent[0])
            self.apply(world=[remove(PART)])
            predicted = self.simulate_grasp(low, g)
            chosen = self.choose_height(p, predicted)
        finally:
            self.hover_only = True
            self.restore_board(p)
        self.scene_ready(True)
        return high, approach, down, chosen

    def restore_board(self, p):
        # MoveIt rejects a request to remove an absent world object. Return
        # the blanket to the outer workspace only if we actually replaced it.
        ids = {o.id for o in self.read(Scene.WORLD_OBJECT_NAMES).world.collision_objects}
        owned = {o.id for o in self.board_models}
        if not self.closing:
            owned.add(PART)
        changes = [remove(name) for name in sorted(owned & ids)]
        if VOLUME not in ids:
            changes.append(protected_board(self.cfg, self.floor, p)[0])
        if changes:
            self.apply(world=changes)

    def install_lower(self, g):
        self.apply(world=[remove(VOLUME), *self.board_models, solid(g, g.center_pose())])
        self.lower_scene()

    def check_pose(self, pose, goal):
        # Same endpoint test as SideEntry.check_path, also on the arrival FK.
        if np.linalg.norm(pose[:3, 3]-goal[:3, 3]) > .002 or angle_error(pose, goal) > .04:
            raise NoPath('정지한 TCP가 검토한 경로 끝점과 다릅니다.')

    def commit_vertical(self):
        if (not self.awaiting_arrival or not self.reviewing or not self.sent_path
                or not self.preview.get_subscription_count() or not self.execute.server_is_ready()):
            raise RuntimeError('승인·정지 상태·경로 연결을 다시 확인하세요.')
        self.monitor()
        if self.carrying:
            self.check_hold(in_band=True)
        self.reviewing = False
        print('NERO_GUI {"event":"started"}', flush=True)

    def travel(self, event, label, goal, leg, *, top=None):
        self.reviewing = True
        start = self.valid_start()
        previous = None if top is not None else self.fk_pose(start)
        self.check_path(start, leg, goal, previous, above_z=top)
        self.preview.publish(DisplayTrajectory(trajectory_start=start, trajectory=[leg[0]]))
        print(f'{label} · 팁 끝 XYZ mm {(goal[:3, 3]*1000).round(2).tolist()}', flush=True)
        self.approval(event)
        self.target()
        if top is not None:
            self.scene_ready(True)
        else:
            self.lower_scene()
        current = self.valid_start()
        if previous is not None:
            self.check_pose(self.fk_pose(current), previous)
        self.check_path(current, leg, goal, previous, above_z=top)
        callback = self.commit_hover if top is not None else self.commit_vertical
        self.move(label, goal, planned=leg, before_send=callback)
        arrived, _ = self.read_stationary()
        self.awaiting_arrival = False
        self.reviewing = True
        self.check_pose(arrived, goal)
        return arrived

    def grip_and_lift(self, g, down):
        stroke = GripStop.fixed_stroke(g.width_mm, self.cfg, family=g.family)
        print(f'G2 고정 파지 · 외폭 {g.width_mm:.2f} mm → 팁 목표 '
              f'{g.width_mm-GripStop.inset_mm(g.family):.2f} mm · 개도 명령 {stroke*1000:.2f} mm', flush=True)
        self.approval('grip')
        self.lower_scene()
        self.check_pose(self.fk_pose(self.valid_start()), down)
        self.check_open()
        self.clear_width = self.gap_check = None
        with self.touch(FINGERS):
            self.closing = True
            gap = self.grip_and_hold(fixed_target=stroke)
            self.awaiting_arrival = False
            self.gap_check = lambda: self.check_hold(waiting_for_lift=True)
            print(f'대상 외폭 {g.width_mm:.1f} mm · 실측 팁 간격 {gap*1000:.2f} mm · 양쪽 지지 확인 필요',
                  flush=True)
            actual, _ = self.read_stationary()
            self.check_pose(actual, down)
            self.apply(attached=[attached(g, actual)])
            self.carrying = True
            self.lower_scene()
        with self.touch([self.support_id()]):
            goal, leg = self.check_lift(self.valid_start(), g)
            self.travel('lift', '파지 확인 후 수직 인양', goal, leg)
        self.lower_scene()
        self.valid_start()
        self.check_hold(in_band=True)
        print(f'인양 도착 · G2 고정 개도 명령 {stroke*1000:.2f} mm · 자동 해제 없음', flush=True)

    def run_pick(self, p, watch):
        if self.sent_path or self._open_started:
            raise RuntimeError('이미 사용한 집기 경로입니다.')
        self.connect()
        watch()
        self.target()
        with self.workspace(p) as top, self.panel(True):
            self.watching = watch
            try:
                high, approach, down, g = self.preflight(p, top)
                self.approval('open')
                self.scene_ready(True)
                self.opening_state(g.width_mm/1000)
                self.open71()
                self.gap_check = self.check_open
                self.clear_width = (g.width_mm+8)/1000  # SlotMission.opening · 팁 양쪽 4 mm씩
                self.wait_gap()
                self.travel('execute', '선택 물체 상공', high, approach, top=top)
                self.hover_only = False
                self.install_lower(g)
                descent = self.vertical(self.valid_start(), down)
                self.travel('down', '수직 진입', down, descent)
                # Verify the selected height again from measured low joints.
                # Never change to a different height after operator approval.
                low = self.valid_start()
                self.apply(world=[remove(PART)])
                try:
                    with self.touch([self.support_id()]):
                        self.check_lift(self.simulate_grasp(low, g), g)
                finally:
                    self.apply(world=[solid(g, g.center_pose())])
                self.grip_and_lift(g, down)
            except BaseException:
                if self._hold_after:
                    self.stop_adjustment()
                raise
            finally:
                self.awaiting_arrival = False
                self.gap_check = self.clear_width = self.watching = None
                self.reviewing = self.gripper_required = self.guarding = False
                # Keep the physical part model after a close attempt, even if
                # contact/attachment was not confirmed. Never auto-open on error.
                self.restore_board(p)
