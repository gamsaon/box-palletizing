"""Review and execute one NERO arm/home path using the live field MoveIt model."""
from copy import deepcopy
import signal
import sys
import termios
import time
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
import yaml
from moveit_msgs.msg import DisplayTrajectory, PlanningSceneComponents as Scene
from rcl_interfaces.srv import GetParameters
from rclpy.signals import SignalHandlerOptions
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import SetBool

from field_pick import PLACED, NoPath, collision, matrix, offset, remove, workspace_objects
from field_runtime import (ARM_JOINTS, CONFIG, FEEDBACK_MARGIN, fresh, inside_feedback_limit,
                           named_joints, normalize_arm_feedback, resting_arm, values)
from one_cycle import OneCycle
from power_on import arm_flags_issue, limits

CEILING = 'field_home_ceiling'


class SplineLimit(NoPath):
    """A proposed joint waypoint or interpolation control is outside the URDF."""


def overhead_guard(fixtures):
    # Extend the CAD rail's lower face over the reach of the arm for this
    # motion only. The operator still checks the actual plate and work area.
    rail = fixtures['field_nero_overhead_rail']
    if rail.primitives[0].type != SolidPrimitive.BOX:
        raise ValueError('상부 레일 형상 확인 필요')
    frame = matrix(rail.primitive_poses[0])
    bottom = frame[2, 3] - abs(frame[2, :3]) @ np.array(rail.primitives[0].dimensions)/2
    span = max(fixtures['field_worktable'].primitives[0].dimensions)
    print(f'상부 레일 CAD 하단 Z {bottom*1000:.1f} mm부터 가상 판 적용 · 실제 판 높이는 현장 확인')
    return collision(CEILING, SolidPrimitive.BOX, [2*span, 2*span, span],
                     offset(np.eye(4), [0, 0, bottom+span/2]))


class Home(OneCycle):
    def confirm(self, word, instruction):
        # Ignore keystrokes queued during startup and before this preview.
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        super().confirm(word, instruction)

    def __init__(self, cfg):
        super().__init__(cfg, 'object')
        self.bounds = None
        self.reviewing = False
        self.fixtures = {o.id: o for o in workspace_objects(cfg)}

    def connect(self):
        deadline = time.monotonic()+25.
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            if (self.health.keys() >= {'motor_status', 'arm_status'} and self.last_check
                    and self.enabled_time and fresh(self, self.joints) and fresh(self, self.gripper)
                    and self.execute.server_is_ready() and self.reservation.service_is_ready()
                    and self.plan.service_is_ready() and self.valid.service_is_ready()
                    and self.preview.get_subscription_count()):
                self.panel_ready()
                self.ready_arm()
                return
        raise RuntimeError('NERO·G2, MoveIt 실행 서버 또는 RViz 경로 표시 연결 확인 필요')

    def target(self):
        self.verify_model()
        if self.preview_only():
            raise RuntimeError('계획 전용 MoveIt에서는 HOME 실행 불가')
        desc, semantic = self.call(self.params, GetParameters.Request(
            names=['robot_description', 'robot_description_semantic'])).values
        robot = ET.fromstring(desc.string_value)
        self.bounds = dict(zip(ARM_JOINTS, limits(robot, ARM_JOINTS)))
        target = named_joints(self.cfg, robot, 'home')
        homes = ET.fromstring(semantic.string_value).findall("group_state[@group='arm'][@name='home']")
        if (len(homes) != 1 or len(homes[0]) != len(target)
                or {j.get('name'): float(j.get('value')) for j in homes[0]} != target):
            raise ValueError('실행 중인 MoveIt 홈이 다릅니다. 모터 OFF 확인 후 통합 창을 다시 시작하세요.')
        return target

    def check_bounds(self, names, angles):
        """Strict model limits for starts, targets, waypoints and spline controls."""
        if len(names) != len(self.bounds) or set(names) != set(self.bounds) or len(angles) != len(names):
            raise ValueError('HOME 7축 명령 형식 확인 필요')
        for name, angle in zip(names, angles):
            lo, hi = self.bounds[name]
            if not lo <= angle <= hi:
                excess = max(lo-angle, angle-hi)
                raise ValueError(f'계획 관절 범위 초과 · {name} {np.degrees(angle):.4f}° '
                                 f'({angle:.17g} rad · 초과 {excess:.3g} rad)')

    def check_spline(self, line):
        # A position in bounds at both knots can still overshoot between
        # them. Bound cubic/quintic Hermite interpolation by its equivalent
        # Bezier control points. Reject the candidate, never clip a command.
        def time_ns(pt):
            return pt.time_from_start.sec*10**9+pt.time_from_start.nanosec
        names = line.joint_names
        try:
            for index, pt in enumerate(line.points):
                where = f'{index+1}번째 경로점'
                self.check_bounds(names, pt.positions)
            for index, (a, b) in enumerate(zip(line.points, line.points[1:])):
                where = f'{index+1}번째 보간 구간'
                dt = (time_ns(b)-time_ns(a))/1e9
                if dt <= 0:
                    raise NoPath('경로점 시간 역전')
                if not (a.velocities and b.velocities):
                    continue
                quintic = bool(a.accelerations and b.accelerations)
                for pt, t in ((a, dt), (b, -dt)):
                    q, v = np.asarray(pt.positions), np.asarray(pt.velocities)
                    self.check_bounds(names, q+v*t/(5 if quintic else 3))
                    if quintic:
                        self.check_bounds(names, q+2*v*t/5+np.asarray(pt.accelerations)*t*t/20)
        except ValueError as exc:
            raise SplineLimit(where+' 한계 확인 · '+str(exc)) from exc

    def check_path(self, state, segment, goal, previous=None, *, above_z=None, jog_up=False):
        self.check_spline(segment[0].joint_trajectory)
        return super().check_path(state, segment, goal, previous, above_z=above_z, jog_up=jog_up)

    def checked_return_home(self, raised, target):
        """Plan only. A rejected HOME spline does not invalidate the vertical lift."""
        # The stored J7 goal is on the URDF boundary. Reject even a one-ULP
        # excursion. Ask OMPL for another whole path from the same cleared
        # pose before looking for more clearance in a constrained workspace.
        for attempt in range(3):
            if attempt:
                self.monitor()
                self.ready_arm()
                if self.target() != target:
                    raise RuntimeError('퇴피 검토 중 저장 HOME 변경')
            goal, trajectory = self.plan_arm_joints(raised, target, '저장 HOME')
            back = self.retime((trajectory, 0.))
            try:
                self.check_path(raised, back, goal)
            except SplineLimit as exc:
                if attempt == 2:
                    raise
                print(f'저장 HOME 후보 제외 · {exc} · 같은 퇴피점에서 재계획', flush=True)
                continue
            return goal, back

    def feedback_angles(self):
        q = values(self.joints, ARM_JOINTS)
        if (self.bounds and not self.running_goals() and fresh(self, self.joints, .25)
                and resting_arm(self, self.health.get('arm_status'))):
            return normalize_arm_feedback(q, stationary=True, bounds=[self.bounds[j] for j in ARM_JOINTS])
        return q

    def state(self):
        state = super().state()
        # An already running feedback bridge can still report raw endpoints.
        # Normalize only a copy of a confirmed stationary start, never a path.
        if self.bounds and not self.running_goals():
            q = self.feedback_angles()
            js = state.joint_state
            if any(js.position[js.name.index(j)] != a for j, a in zip(ARM_JOINTS, q)):
                js = state.joint_state = deepcopy(js)
                for name, angle in zip(ARM_JOINTS, q):
                    js.position[js.name.index(name)] = float(angle)
        return state

    def check_feedback_bounds(self):
        # Only called after the motor, arm error and limit flags were checked.
        # During motion the actual reading stays visible, even within the band.
        for name, angle in zip(ARM_JOINTS, self.feedback_angles()):
            lo, hi = self.bounds[name]
            if lo <= angle <= hi:
                continue
            if not (fresh(self, self.joints, .25) and fresh(self, self.health.get('arm_status'), .25)):
                raise RuntimeError(f'{name} 한계 부근 · 최신 관절각과 진단 수신 필요')
            excess = np.degrees(max(lo-angle, angle-hi))
            detail = f'{name} {np.degrees(angle):.4f}° · 한계에서 {excess:.4f}° 초과'
            if not inside_feedback_limit(angle, lo, hi):
                raise ValueError(f'실측 관절 범위 초과 · {detail} · 허용 {np.degrees(FEEDBACK_MARGIN):g}°')
            self.get_logger().info('실측 여유 적용 · '+detail, throttle_duration_sec=1.)

    def monitor(self):
        super().monitor()
        if self.guarding:
            status = self.health['arm_status'].status
            if len(status) != 1:
                raise RuntimeError('NERO 상태 확인 필요')
            fields = {v.key: v.value for v in status[0].values}
            issue = arm_flags_issue(fields)
            if (issue or fields.get('err_status') != '0' or fields.get('arm_status') != '0'
                    or fields.get('ctrl_mode') != '1' or fields.get('teach_status') != '0'
                    or not {'joint_angle_limit', 'communication_status_joint'} <= fields.keys()):
                raise RuntimeError(issue or 'NERO 오류 또는 제어 모드 변경')
            if self.bounds:
                self.check_feedback_bounds()
            if self.reviewing:
                self.ready_arm()

    def check_scene(self, guarded):
        scene = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_NAMES)
        ids = {o.id for o in scene.world.collision_objects}
        if scene.robot_state.attached_collision_objects or {PLACED, 'field_d435i_pick'} & ids:
            raise RuntimeError('부착 물체 또는 이전 이송 기록 확인 필요')
        if not self.fixtures.keys() <= ids or (CEILING in ids) != guarded:
            raise RuntimeError('작업대·상부 구조물 충돌 모델 확인 필요')

    def review(self, target):
        self.check_scene(True)
        start = self.valid_start()
        self.measured_opening(start)
        current = values(start.joint_state, ARM_JOINTS)
        self.check_bounds(ARM_JOINTS, current)
        print('현재 J1~7 (°)', np.round(np.degrees(current), 3).tolist())
        print('홈   J1~7 (°)', self.cfg['home_deg'])
        if np.array_equal(current, list(target.values())):
            print('현재 자세가 이미 홈입니다. 이동 명령 없음')
            return
        goal, trajectory = self.plan_arm_joints(start, target, 'HOME')
        line = trajectory.joint_trajectory
        for point in line.points:
            self.check_bounds(line.joint_names, point.positions)
        # MoveIt can report SUCCESS with just the stationary start sample.
        # Do not turn that result into either a nudge or a new tolerance.
        if len(line.points) == 1:
            pt = line.points[0]
            if (pt.time_from_start.sec or pt.time_from_start.nanosec
                    or not np.array_equal(pt.positions, values(start.joint_state, line.joint_names))):
                raise RuntimeError('HOME 이동 경로가 불완전합니다.')
            self.check_path(start, (trajectory, 0.), goal)
            print('MoveIt이 현재 자세에서 이동할 구간을 생성하지 않았습니다. 이동 명령 없음')
            return
        leg = self.retime((trajectory, 0.))
        count = self.check_path(start, leg, goal)
        self.preview.publish(DisplayTrajectory(trajectory_start=start, trajectory=[leg[0]]))
        print(f'HOME 경로 {leg[1]:.1f}초 · 충돌 검사 {count}개 상태 · G2 개도 유지')
        self.confirm('HOME', 'RViz 경로, 빈 그리퍼, 실제 상부 판과 작업 반경 확인 후 이동. Enter로 취소')
        if self.target() != target or not self.preview.get_subscription_count():
            raise RuntimeError('홈 또는 RViz 연결 변경')
        self.check_scene(True)
        actual = self.valid_start()
        self.measured_opening(actual)
        self.check_path(actual, leg, goal)
        self.monitor()
        self.reviewing = False
        self.move('HOME', goal, planned=leg)
        print('HOME · NERO 도착 신호 확인 · 실측각 (°)',
              np.round(np.degrees(values(self.state().joint_state, ARM_JOINTS)), 3).tolist())

    def run(self):
        self.connect()
        held = self.call(self.reservation, SetBool.Request(data=True))
        if not held.success:
            raise RuntimeError('G2 제어판 대기 상태 확인 필요 · '+held.message)
        installed = False
        try:
            self.reviewing = self.gripper_required = self.guarding = True
            self.monitor()
            target = self.target()
            self.check_scene(False)
            self.apply(world=[overhead_guard(self.fixtures)])
            installed = True
            self.review(target)
        finally:
            self.reviewing = self.gripper_required = self.guarding = False
            try:
                if installed:
                    self.apply(world=[remove(CEILING)])
            finally:
                if not self.call(self.reservation, SetBool.Request(data=False)).success:
                    raise RuntimeError('G2 패널 제어권 반환 확인 필요')


def main():
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit('HOME은 현장 터미널에서만 실행할 수 있습니다.')

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = Home(yaml.safe_load(CONFIG.read_text()))
        node.run()
    except (KeyboardInterrupt, Exception) as error:
        print(f'HOME 중단 · {str(error) or "사용자 취소"} · 실제 정지와 모터 상태를 확인하세요.', file=sys.stderr)
        return 1
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
