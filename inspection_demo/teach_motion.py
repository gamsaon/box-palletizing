"""RViz MotionPlanning interface for one held-cylinder survey.

Only the active position-recording prompt accepts Plan / Plan & Execute.
The RViz joint marker specifies TCP XY and yaw. Use the live start and
allow horizontal detours on the fixed survey plane, always tip down.
"""
from copy import deepcopy
import math
from time import monotonic

import numpy as np
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, DisplayTrajectory,
                             MoveItErrorCodes as Code, OrientationConstraint, PositionConstraint)
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.task import Future
from scipy.spatial.transform import Rotation
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header, String

from field_pick import NoPath, SPEED, pose
from field_runtime import ARM_JOINTS, BASE
from field_transfer import stationary_endpoint
from side_entry import slow_approach


# Reuse the straight segment's height and tilt limits. Endpoint checks are tighter.
HEIGHT = .003
TILT = .04


def yaw(pose):
    return math.atan2(pose[1, 0], pose[0, 0])


def downward(angle):
    return Rotation.from_euler('xyz', [math.pi, 0., angle]).as_matrix()


def turn(a, b):
    return math.atan2(math.sin(b-a), math.cos(b-a))


def check_survey_pose(start, goal, actual):
    """Check every interpolated FK sample, including before dispatch."""
    if not np.isfinite(actual).all():
        raise NoPath('위치 찾기 경로에 유효하지 않은 자세가 있습니다.')
    if abs(actual[2, 3]-goal[2, 3]) > HEIGHT:
        raise NoPath('위치 찾기 경로가 인양 높이를 벗어납니다.')
    if -actual[2, 2] < math.cos(TILT):
        raise NoPath('위치 찾기 경로에서 그리퍼가 기울어집니다.')
    middle = yaw(start)+turn(yaw(start), yaw(goal))/2
    if abs(turn(middle, yaw(actual))) > abs(turn(yaw(start), yaw(goal)))/2 + TILT:
        raise NoPath('위치 찾기 경로가 지정한 회전 범위를 벗어납니다.')


def survey_constraints(start, goal):
    """A horizontal search region around this move, not a line or a free 3-D plan."""
    header = Header(frame_id=BASE)
    middle = np.eye(4)
    middle[:2, 3] = (start[:2, 3]+goal[:2, 3])/2
    middle[2, 3] = goal[2, 3]
    span = np.abs(goal[:2, 3]-start[:2, 3])
    width = span + max(float(np.linalg.norm(span)), 2*HEIGHT)
    box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[*width.tolist(), 2*HEIGHT])
    position = PositionConstraint(header=header, link_name='tcp_link', weight=1.,
        constraint_region=BoundingVolume(primitives=[box], primitive_poses=[pose(middle)]))
    half = turn(yaw(start), yaw(goal))/2
    middle[:3, :3] = downward(yaw(start)+half)
    upright = OrientationConstraint(header=header, link_name='tcp_link', weight=1.,
        orientation=pose(middle).orientation, absolute_x_axis_tolerance=TILT,
        absolute_y_axis_tolerance=TILT, absolute_z_axis_tolerance=abs(half)+TILT)
    return Constraints(position_constraints=[position], orientation_constraints=[upright])


def survey_goals(start, goal):
    """Only a translation-only cylinder request may follow the base azimuth."""
    yield goal, ''
    # RViz supplies joint angles, not a mouse gesture. Compare the actual
    # FK heading change at the same 0.01 degree precision as the teach UI.
    if round(math.degrees(turn(yaw(start), yaw(goal))), 2) != 0:
        return
    before, after = (math.atan2(p[1, 3], p[0, 3]) for p in (start, goal))
    change = turn(before, after)
    if round(math.degrees(change), 2) == 0:
        return
    adjusted = goal.copy()
    adjusted[:3, :3] = downward(yaw(start)+change)
    yield adjusted, f' · 손목 자동 {math.degrees(change):+.2f}°'


def survey_routes(start, goal):
    yield '직행', {}
    yield 'OMPL 우회', dict(path_constraints=survey_constraints(start, goal))
    # Some IK branches cannot be connected by OMPL's joint interpolation
    # at constant height. Try either side in one timed, collision-checked path.
    dx, dy = goal[:2, 3]-start[:2, 3]
    middle = goal.copy()
    middle[:3, :3] = downward(yaw(start)+turn(yaw(start), yaw(goal))/2)
    for side in (1, -1):
        via = middle.copy()
        via[:2, 3] = (start[:2, 3]+goal[:2, 3])/2 + side*np.array([-dy, dx])/4
        yield '경유점 우회', dict(via=(via,))


def survey_leg(node, state, start, requested, goal):
    """Try complete plans from the same measured start. Never stitch partial results."""
    for target, rotation in survey_goals(start, goal):
        for route, options in survey_routes(start, target):
            node.monitor()
            try:
                if not options:
                    leg = node.checked_segment(state, target, start)
                else:
                    path = node.plan_pose(target, 'via' in options, state=state, publish=False, **options)
                    leg = slow_approach(path)
                    node.check_path(state, leg, target, start)
                endpoint = stationary_endpoint(state, leg)
                node.check_pose(node.fk_pose(endpoint), target if rotation else requested)
            except NoPath as exc:
                reason = str(exc)
                print(f'RViz {route}{rotation} 제외 · {reason}', flush=True)
                continue
            return target, leg, route+rotation
    raise NoPath('수평 경로 없음 · 목표 XY 또는 파란 고리 방향을 조정하세요. '+reason)


def target_angles(request):
    if request.group_name != 'arm' or len(request.goal_constraints) != 1:
        raise NoPath('RViz Planning Group을 arm으로 선택하세요.')
    target = request.goal_constraints[0]
    names = ('position_constraints', 'orientation_constraints', 'visibility_constraints')
    if (any(getattr(target, k) or getattr(request.path_constraints, k) for k in names)
            or request.path_constraints.joint_constraints or request.trajectory_constraints.constraints):
        raise NoPath('위치 찾기는 arm의 Goal State만 지원합니다.')
    angles = {c.joint_name: c.position for c in target.joint_constraints}
    if (len(target.joint_constraints) != len(ARM_JOINTS) or set(angles) != set(ARM_JOINTS)
            or not all(math.isfinite(value) for value in angles.values())):
        raise NoPath('RViz 7축 목표 형식 확인 필요')
    return angles


def survey_plan(node, request, state, start, plane):
    angles = target_angles(request)
    try:
        node.check_bounds(list(angles), list(angles.values()))
    except ValueError as error:
        raise NoPath(str(error)) from error
    end = deepcopy(state)
    js = end.joint_state
    for name, angle in angles.items():
        js.position[js.name.index(name)] = angle
    requested = node.fk_pose(end)
    goal = plane.copy()
    goal[:2, 3] = requested[:2, 3]
    goal[:3, :3] = downward(yaw(requested))
    try:
        node.check_pose(requested, goal)
    except NoPath as error:
        raise NoPath('높이와 팁 하향을 유지하세요. X·Y 이동과 수직축 회전만 가능합니다.') from error
    if np.allclose(goal[:2, 3], start[:2, 3], atol=1e-9, rtol=0):
        raise NoPath('X·Y 목표를 바꾸세요. 제자리 회전은 지원하지 않습니다.')
    velocity = request.max_velocity_scaling_factor
    acceleration = request.max_acceleration_scaling_factor
    if not (0 < velocity <= 1 and 0 < acceleration <= 1):
        raise NoPath('RViz 속도·가속도 배율 확인 필요')
    # Never trust a supplied start state, attachment, scene diff or path.
    goal, leg, route = survey_leg(node, state, start, requested, goal)
    scale = min(1., velocity/SPEED, math.sqrt(acceleration/SPEED))
    if scale < 1.:
        for point in leg[0].joint_trajectory.points:
            stamp = point.time_from_start
            ns = round((stamp.sec*10**9 + stamp.nanosec)/scale)
            stamp.sec, stamp.nanosec = divmod(ns, 10**9)
            point.velocities = [v*scale for v in point.velocities]
            point.accelerations = [a*scale**2 for a in point.accelerations]
        leg = leg[0], ns/1e9
        node.check_path(state, leg, goal, start)
    return goal, leg, route


class RvizMotion:
    def __init__(self, node, namespace):
        self.node, self.namespace = node, namespace
        self.process = None
        self.waiting = self.active = self.stopped = False
        self.handle = self.result = None
        self.group = ActionServer(node, MoveGroup, namespace+'/move_action', self._result,
                                  goal_callback=self._allowed, handle_accepted_callback=self._accepted,
                                  cancel_callback=lambda _: CancelResponse.ACCEPT)
        # The RViz client discovers both servers. Standalone Execute cannot
        # replay an earlier trajectory after a jog, grasp change or new plan.
        self.raw = ActionServer(node, ExecuteTrajectory, namespace+'/execute_trajectory',
                                lambda _: ExecuteTrajectory.Result(), goal_callback=lambda _: GoalResponse.REJECT)
        self.stop = node.create_subscription(String, namespace+'/trajectory_execution_event', self._stop, 1)

    def _allowed(self, goal):
        if (not self.waiting or self.handle is not None or self.process is None or self.process.poll() is not None
                or not self.node.carrying or not self.node.reviewing):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _accepted(self, handle):
        self.handle, self.result = handle, Future()
        self.stopped = False
        handle.execute()

    async def _result(self, handle):
        return await self.result

    def _stop(self, message):
        if message.data == 'stop' and self.handle:
            self.stopped = True

    def pending(self):
        return self.handle is not None or (self.process is not None and self.process.poll() is not None)

    def check(self):
        if self.active and (self.stopped or self.handle.is_cancel_requested or self.process.poll() is not None):
            raise RuntimeError('RViz 중지 요청 또는 창 종료 · 실제 정지와 파지를 확인하세요.')

    def finish(self, result):
        if self.handle.is_cancel_requested:
            self.handle.canceled()
        elif result.error_code.val == Code.SUCCESS:
            self.handle.succeed()
        else:
            self.handle.abort()
        self.active = False
        self.result.set_result(result)
        self.handle = None

    def perform(self, state, start, plane):
        self.active = True
        result = MoveGroup.Result()
        result.error_code.val = Code.FAILURE
        try:
            self.check()
            started = monotonic()
            try:
                goal, leg, route = survey_plan(self.node, self.handle.request.request, state, start, plane)
            except NoPath as exc:
                result.error_code.val = Code.PLANNING_FAILED
                return plane, 'RViz 이동 없음 · '+str(exc)[:140]
            self.check()
            result.planning_time = monotonic()-started
            result.trajectory_start = self.node.display_state(state)
            result.planned_trajectory = leg[0]
            self.node.preview.publish(DisplayTrajectory(trajectory_start=result.trajectory_start, trajectory=[leg[0]]))
            if self.handle.request.planning_options.plan_only:
                result.error_code.val = Code.SUCCESS
                return plane, f'RViz Plan 완료 · {route} · Plan & Execute는 재계획 후 바로 이동합니다.'
            self.check()
            arrived, raw = self.node._travel('RViz Plan & Execute', start, goal, leg, vertical=True)
            self.node._record('rviz_stop', arrived, raw)
            self.node.reset_heading(goal)
            result.error_code.val = Code.SUCCESS
            return goal, f'RViz {route} 후 정지 좌표 기록 완료 · 하부 촬영점 C / 받침 중심 T'
        finally:
            self.finish(result)

    def close(self):
        self.waiting = False
        if self.handle:
            result = MoveGroup.Result()
            result.error_code.val = Code.FAILURE
            self.finish(result)
        self.group.destroy()
        self.raw.destroy()
        self.node.destroy_subscription(self.stop)
