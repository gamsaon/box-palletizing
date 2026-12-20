"""Review a top-down approach with open fingers on opposite side faces."""
import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import permutations
from pathlib import Path
import time

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
from moveit_msgs.srv import GetPositionFK, GetStateValidity
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import Bool, Empty, Header
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint

from field_pick import NoPath, angle_error, matrix, remove
from field_runtime import (ARM_JOINTS, BASE, CONFIG, JAWS, MAX_STROKE, OPTICAL, dimension, fresh,
                           frame_pose, slot_tip_config, values)
from g2_effort import GripStop
from object_identity import MODELS, TOLERANCE_MM
from slot_pick import MAX_AGE_NS, SlotMission, endpoint, target_on_surface


# g2_pick_tip.stl: contact band Z=25..65, deepest recess at Y=0, Z=45.
CAD_RECESS_MM = 65. - 45.
# Farthest body vertex along the tool axis, from g2_base_link.STL.
G2_BODY_FACE_MM = 67.3
LABELS = ('overhead approach', 'vertical descent to side faces')
JOINTS = ARM_JOINTS + JAWS
SLOW_RATE = .15
SLOW_STRETCH = 2.5
LOCAL_SPEEDUP = 2.
LOCAL_RATE = SLOW_RATE * LOCAL_SPEEDUP  # rad/s
LOCAL_ACCEL = 5.  # rad/s², all seven axes in agx_arm_moveit/config/joint_limits.yaml


def slow_approach(segment):
    """Time-stretch the two reviewed motions, preserving the geometric path."""
    traj, _ = segment
    pts = traj.joint_trajectory.points
    times = np.array([p.time_from_start.sec + p.time_from_start.nanosec*1e-9 for p in pts])
    if len(pts) < 2 or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise NoPath('Invalid time sequence')
    q = np.array([p.positions for p in pts])
    rates = np.abs(np.diff(q, axis=0) / np.diff(times)[:, None])
    speeds = np.array([abs(v) for p in pts for v in p.velocities])
    if not np.isfinite(rates).all() or not np.isfinite(speeds).all():
        raise NoPath('Invalid joint rate')
    # Limit waypoint velocities and segment averages. Neither setting changes
    # the controller's error limits or the drive-side speed setting.
    peak = max(rates.max(), speeds.max(initial=0.))
    scale = max(SLOW_STRETCH, peak / SLOW_RATE)
    for p, t in zip(pts, times):
        ns = round(t * scale * 1e9)
        p.time_from_start = Duration(sec=ns//10**9, nanosec=ns%10**9)
        p.velocities = [v / scale for v in p.velocities]
        p.accelerations = [a / (scale * scale) for a in p.accelerations]
    print(f'Joint rate {peak:.3f} -> {peak/scale:.3f} rad/s; duration x{scale:.2f}', flush=True)
    return traj, ns / 1e9


def _spline_peaks(dt, q, v, a):
    """Bound the controller's cubic or quintic interpolation, including between knots."""
    dt = dt[:, None]
    mean = np.diff(q, axis=0) / dt
    # Bezier velocity controls sum to degree * mean. Work with differences
    # to avoid subtracting almost equal absolute positions on short segments.
    left, right = v[:-1], v[1:]
    if a is None:
        controls = np.stack((left, 3*mean-left-right, right))
    else:
        u, w = left + a[:-1]*dt/4, right - a[1:]*dt/4
        controls = np.stack((left, u, 5*mean-left-u-w-right, w, right))
    acceleration = (len(controls)-1)*np.diff(controls, axis=0)/dt

    def bound(points):
        # Split once at 1/2. Both halves stay in their own control hull,
        # giving a tighter upper bound than the original full segment.
        peak = 0.
        while len(points):
            peak = max(peak, np.abs(points[0]).max(), np.abs(points[-1]).max())
            points = (points[:-1] + points[1:]) / 2
        return peak

    return bound(controls), bound(acceleration)


def local_approach(segment):
    """Retime a local arm leg once, before its path checks and preview."""
    traj, _ = segment
    line, multi = traj.joint_trajectory, traj.multi_dof_joint_trajectory
    pts, n = line.points, len(ARM_JOINTS)
    if (len(line.joint_names) != n or set(line.joint_names) != set(ARM_JOINTS)
            or multi.joint_names or multi.points or len(pts) < 2):
        raise NoPath('단독 운전은 NERO 7축 경로만 지원합니다.')
    has_accel = bool(pts[0].accelerations)
    if any(len(p.positions) != n or len(p.velocities) != n or p.effort
           or len(p.accelerations) != (n if has_accel else 0) for p in pts):
        raise NoPath('단독 경로의 7축 위치·속도·가속도 형식 오류')
    ns = np.array([p.time_from_start.sec*10**9+p.time_from_start.nanosec for p in pts])
    if ns[0] != 0 or np.any(np.diff(ns) <= 0) or any(p.time_from_start.nanosec >= 10**9 for p in pts):
        raise NoPath('단독 경로 시작 시각 또는 시간 순서 오류')
    q = np.array([p.positions for p in pts])
    v = np.array([p.velocities for p in pts])
    a = np.array([p.accelerations for p in pts]) if has_accel else None
    if not (np.isfinite(q).all() and np.isfinite(v).all() and (a is None or np.isfinite(a).all())):
        raise NoPath('단독 경로에 유효하지 않은 관절 값이 있습니다.')
    dt = np.diff(ns)*1e-9
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            # Match the old speed profile first. One common time factor
            # preserves all axis positions and the shape of the spline.
            peak = max(np.abs(np.diff(q, axis=0)/dt[:, None]).max(), np.abs(v).max())
            previous = max(SLOW_STRETCH, peak/SLOW_RATE)
            rate, accel = _spline_peaks(dt, q, v, a)
            scale = max(previous/LOCAL_SPEEDUP, rate/LOCAL_RATE, np.sqrt(accel/LOCAL_ACCEL))
            for _ in range(3):
                # Rounding to ROS nanoseconds changes the actual intervals.
                # Check these final values, before modifying the trajectory.
                times = np.rint(ns*scale)
                if times[-1] >= 2**31*10**9:
                    raise NoPath('단독 경로 시간 범위 초과')
                times = times.astype(np.int64)
                if np.any(np.diff(times) <= 0):
                    raise NoPath('단독 경로의 시간 간격이 너무 짧습니다.')
                velocity, acceleration = v/scale, None if a is None else a/scale**2
                rate, accel = _spline_peaks(np.diff(times)*1e-9, q, velocity, acceleration)
                if rate <= LOCAL_RATE and accel <= LOCAL_ACCEL:
                    break
                scale *= max(rate/LOCAL_RATE, np.sqrt(accel/LOCAL_ACCEL)) * 1.000001
            else:
                raise NoPath('단독 경로의 관절 속도·가속도 한계 확인 필요')
        except FloatingPointError as exc:
            raise NoPath('단독 경로의 관절 보간 계산 오류') from exc
    for i, pt in enumerate(pts):
        sec, nsec = divmod(int(times[i]), 10**9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        pt.velocities = velocity[i].tolist()
        if acceleration is not None:
            pt.accelerations = acceleration[i].tolist()
    print(f'단독 팔 궤적 · 기존 대비 {previous/scale:.2f}배 · 보간 상한 '
          f'{rate:.3f} rad/s · {accel:.3f} rad/s²', flush=True)
    return traj, int(times[-1])/1e9


@dataclass
class Review:
    observation: object
    start: object
    gap: float
    targets: tuple
    paths: tuple
    display: DisplayTrajectory
    checks: int
    reason: str
    shape: str
    width: float
    recess: float
    camera_ready: bool = False


def model_for_target(item):
    """Map confirmed physical dimensions to the observed orientation, in mm."""
    t = item.target
    dims = MODELS[item.family][item.identity]
    if item.family == 'C':
        width, height = dims
        length = width
        label = f'Cylinder   D{width} x H{height}'
    elif item.family == 'B':
        # The camera's closing vector is the normal of the opposing broad faces.
        # Preserve the observed short/long axes for all three resting faces.
        choices = [p for p in permutations(dims) if p[0] <= p[1]]
        width, length, height = min(choices, key=lambda p: np.linalg.norm(
            np.subtract(p, [t.width, t.length, t.height])))
        label = f'Box   {width} x {length} x H{height}'
    elif item.family == 'H':
        flat, axis = dims
        diagonal = 2*flat/np.sqrt(3)
        if item.upright_hex:
            width, length, height = flat, diagonal, axis
            label = f'Hex prism   flats {flat} x H{axis}'
        else:
            width, length, height = diagonal, axis, flat
            label = f'Hex prism   L{axis} x H{flat}'
    else:
        raise ValueError('Unsupported shape')
    # Upright hexagon measurement uses the diagonal, not the across-flat width.
    if item.family != 'H' and max(abs(width-t.width), abs(length-t.length),
                                   abs(height-t.height)) > TOLERANCE_MM:
        raise ValueError('Unstable pose or dimensions. Measure again.')
    return label, float(width), float(length), float(height)


def display_path(start, opened, paths):
    """Only the preview includes finger joints. Arm controllers receive arm paths only."""
    msg = DisplayTrajectory(trajectory_start=deepcopy(start))
    msg.trajectory_start.is_diff = False
    combined = RobotTrajectory()
    line = combined.joint_trajectory
    line.joint_names = list(JOINTS)
    q0, q1 = (values(st.joint_state, JOINTS) for st in (start, opened))

    def add(q, ns):
        line.points.append(JointTrajectoryPoint(positions=q.tolist(),
                           time_from_start=Duration(sec=ns//10**9, nanosec=ns%10**9)))

    for i, q in enumerate(np.linspace(q0, q1, 13)):
        add(q, i*100_000_000)
    elapsed = 1_200_000_000
    for trajectory, _ in paths:
        arm = trajectory.joint_trajectory
        indices = [arm.joint_names.index(j) for j in ARM_JOINTS]
        for pt in arm.points:
            t = pt.time_from_start
            ns = t.sec*10**9 + t.nanosec
            if ns > 0:
                add(np.r_[np.asarray(pt.positions)[indices], q1[-2:]], elapsed+ns)
        elapsed += ns
    # Leave the final open position visible before RViz loops.
    for i in range(1, 31):
        add(np.array(line.points[-1].positions), elapsed+i*100_000_000)
    msg.trajectory = [combined]
    return msg


class SideEntry(SlotMission):
    retime = staticmethod(slow_approach)

    def __init__(self, cfg, key, preview_reason, *, hover_only=False):
        super().__init__(cfg, key)
        self.hover_only = hover_only
        self.preview_reason = preview_reason
        self.band = dimension(cfg, 'tip_contact_to_end_mm')*1000.
        self.fk = self.create_client(GetPositionFK, '/compute_fk')
        self.params = self.create_client(GetParameters, '/move_group/get_parameters')
        self.health = {}
        self.checking_g2 = False
        self.create_subscription(Bool, '/inspection/g2_check_active',
                                 lambda m: setattr(self, 'checking_g2', m.data), 1)
        self.opened_notice = self.create_publisher(Empty, '/inspection/side_grip/opened', 1)
        self.stop_requested = False
        self.approved = None
        for kind in ('motor_status', 'arm_status'):
            self.create_subscription(DiagnosticArray, '/feedback/'+kind,
                lambda msg, name=kind: self.health.update({name: msg}), qos_profile_sensor_data)

    def validate_support(self, snap):
        if not self.preview_reason:
            return super().validate_support(snap)
        # CAD preview only. Compare the measured slope over the open hand
        # footprint, centered on the selected part. Live plans use the full mat.
        t = snap.items[self.key].target
        c = snap.corners
        span = np.linalg.norm(np.roll(c, -1, axis=0)-c, axis=1)
        center = t.center - t.up*t.height/2
        scale = min(1., (max(t.width, t.length)+150.) / max(span.max(), 1.))
        super().validate_support(replace(snap, corners=center+(c-c.mean(0))*scale))

    def preview_only(self):
        if self.preview_reason:
            return self.preview_reason
        reply = self.call(self.params, GetParameters.Request(names=['allow_trajectory_execution']))
        if not reply.values[0].bool_value:
            return 'MoveIt is in planning-only mode'
        return ''

    def fixed_object(self, item):
        t = item.target
        label, width, length, height = model_for_target(item)
        # Project the top-center ray onto the known top plane. The calibrated
        # support normal, not a local depth slope, defines the finger direction.
        top_ray = t.center + t.up*t.height/2
        top = target_on_surface(replace(t, center=top_ray, height=2*height),
                                self.expected_camera, self.floor, self.span)
        fixed = replace(t, center=top.center-top.up*height/2, up=top.up,
                        height=height, width=width, length=length)
        return label, replace(item, target=fixed)

    def check_segment_pose(self, previous, goal, actual):
        """Require a straight approach at fixed orientation unless a task specifies another path."""
        delta = goal[:3, 3] - previous[:3, 3]
        rel = actual[:3, 3] - previous[:3, 3]
        progress = np.clip(rel @ delta / (delta @ delta), 0., 1.)
        if np.linalg.norm(rel-progress*delta) > .003 or angle_error(actual, goal) > .04:
            raise NoPath('TCP deviates from straight segment')

    def check_path(self, state, segment, goal, previous=None, *, above_z=None, jog_up=False):
        """Check open-jaw states between the time-parameterized arm waypoints."""
        low = goal
        if jog_up:
            # Only the empty-hand +Z jog starts below its requested hover level.
            if (not self.hover_only or previous is None or above_z is None
                    or not previous[2, 3] < goal[2, 3]
                    or not np.array_equal(previous[:2, 3], goal[:2, 3])):
                raise NoPath('상승 정렬 경로의 시작점 또는 보호 높이를 확인하세요.')
            low = previous
        line = segment[0].joint_trajectory
        if set(line.joint_names) != set(ARM_JOINTS):
            raise RuntimeError('Unexpected MoveIt controller group')
        test = deepcopy(state)
        js = test.joint_state
        ix = [js.name.index(j) for j in line.joint_names]
        last = values(js, line.joint_names)
        count = 0
        for index, pt in enumerate(line.points):
            q = np.array(pt.positions)
            change = np.max(np.abs(q-last))
            if not np.isfinite(q).all() or change > .4:
                raise NoPath('Discontinuous arm trajectory')
            steps = max(1, int(np.ceil(change/.035)))
            for mid in np.linspace(last, q, steps+1)[1:]:
                for k, value in zip(ix, mid):
                    js.position[k] = float(value)
                check = self.call(self.valid, GetStateValidity.Request(robot_state=test))
                if not check.valid:
                    bodies = [(c.contact_body_1, c.contact_body_2) for c in check.contacts[:4]]
                    raise NoPath(f'Collision on interpolated arm path · point {index} · {bodies}')
                count += 1
                if above_z is not None or self.hover_only or previous is not None or index == len(line.points)-1:
                    ans = self.call(self.fk, GetPositionFK.Request(header=Header(frame_id=BASE),
                                    fk_link_names=['tcp_link'], robot_state=test))
                    if ans.error_code.val != 1 or not ans.pose_stamped:
                        raise NoPath('TCP forward kinematics failed')
                    actual = matrix(ans.pose_stamped[0].pose)
                    if above_z is not None and actual[2, 3] <= above_z:
                        raise NoPath('준비 경로가 물체 높이 아래로 내려갑니다.')
                    if self.hover_only and self.floor[:3, 2] @ (actual[:3, 3]-low[:3, 3]) < -.002:
                        raise NoPath('TCP drops below the requested hover height')
                    if previous is not None:
                        self.check_segment_pose(previous, goal, actual)
            last = q
        if np.linalg.norm(actual[:3, 3]-goal[:3, 3]) > .002 or angle_error(actual, goal) > .04:
            raise NoPath('TCP endpoint mismatch')
        return count

    def route_side(self, opened, high, tip, item, gap):
        # Cylinders are rotationally invariant. Boxes can use either opposing
        # face pair. The collision object stays in its measured orientation.
        t = item.target
        if item.family == 'C':
            choices = [(a, t.width) for a in (0, 90, 45, -45)]
        elif item.family == 'B':
            choices = [(0, t.width), (90, t.length)]
        elif item.upright_hex:
            choices = [(a, t.width) for a in (0, 60, -60)]
        else:
            choices = [(0, t.width)]
        for yaw, width in choices:
            if gap*1000-width < 8.:
                continue
            for flip in (0, 180):
                theta = np.deg2rad(yaw+flip)
                c, s = np.cos(theta), np.sin(theta)
                rotate = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                targets = (high.copy(),) if self.hover_only else (high.copy(), tip.copy())
                for target in targets:
                    target[:3, :3] = target[:3, :3] @ rotate
                state, paths, checked = opened, [], 0
                try:
                    for i, target in enumerate(targets):
                        path = slow_approach(self.plan_pose(target, i != 0, state=state, publish=False))
                        checked += self.check_path(state, path, target, targets[i-1] if i else None)
                        state = endpoint(state, path[0])
                        paths.append(path)
                    return targets, tuple(paths), checked, width
                except NoPath as err:
                    print('Rejected closing angle', yaw+flip, err, flush=True)
        raise NoPath('No clear path to hover' if self.hover_only else 'No clear top-down path to the side faces')

    def measured_opening(self, state):
        # Hover keeps both modeled finger joints at their observed positions.
        # It must never request a new aperture to make a path feasible.
        fingers = values(state.joint_state, JAWS)
        if not fresh(self, self.gripper):
            raise RuntimeError('G2 개도 피드백 수신 지연.')
        stroke = float(values(self.gripper, ('g2_joint',))[0])
        if not 0 <= stroke <= MAX_STROKE or not np.all((0 <= fingers) & (fingers <= MAX_STROKE/2)):
            raise RuntimeError('G2 기계 개도 범위를 확인하세요.')
        return dimension(self.cfg, 'jaw_zero_gap_mm')+float(fingers.sum()), state

    def wait_feedback(self):
        deadline = time.monotonic() + 6.
        while not fresh(self, self.joints) or not fresh(self, self.gripper):
            if time.monotonic() >= deadline:
                raise RuntimeError('Waiting for measured NERO and G2 joints. Check drivers.')
            rclpy.spin_once(self, timeout_sec=.05)

    def make_plan(self):
        self.approved = None
        self.clear_width = None
        self.gripper_required = False
        self.stop_requested = False
        reason = self.preview_only()
        self.wait_feedback()
        snap = self.observe_slots(require_tf=not reason)
        models = {key: self.fixed_object(obj) for key, obj in snap.items.items()}
        shape, item = models[self.key]
        fixed = replace(snap, items={key: obj for key, (_, obj) in models.items()})
        height = item.target.height
        # Keep the configured clearance both under the tips (short objects)
        # and between the body and the top face (tall objects).
        minimum = dimension(self.cfg, 'tip_above_support_mm')*1000
        reach = dimension(self.cfg, 'tcp_z_mm')*1000 - G2_BODY_FACE_MM
        recess = max(height/2, self.band+minimum, height+self.band+minimum-reach)
        if recess >= height:
            raise ValueError('Recess cannot reach a side face with the required floor clearance')
        _, high, tip = self.install_scene(fixed, dimension(self.cfg, 'hover_above_top_mm')*1000,
                                          self.band, recess_mm=recess)
        start = self.valid_start()
        if self.hover_only:
            gap, opened = self.measured_opening(start)
        else:
            gap, opened = self.opening(item.target.width/1000, GripStop.OPEN_MM/1000)
        targets, paths, checks, width = self.route_side(opened, high, tip, item, gap)
        self.observe_slots(snap, require_tf=not reason)
        self.valid_start()
        display = display_path(start, opened, paths)
        result = Review(snap, start, gap, targets, paths, display, checks, reason, shape, width, recess)
        # The object panel starts alongside RViz. Hand its reviewed path to
        # the display only after the RViz planning scene has loaded.
        if self.key != 'object':
            self.preview.publish(display)
        for title, target, seg in zip(LABELS, targets, paths):
            print(title, 'TCP mm', np.round(target[:3, 3]*1000, 2),
                  len(seg[0].joint_trajectory.points), 'points', round(seg[1], 2), 's')
        print(shape, 'opposing width mm', round(width,2), 'center height mm', round(recess,2))
        print('Open gap mm', round(gap*1000, 2), 'recess mm', self.band,
              'valid states', checks, reason or 'waiting for operator', flush=True)
        if not reason:
            self.approved = result
        return result

    def live_observation(self, plan):
        if len(self.window) < self.window.maxlen:
            return self.reason
        snap = self.window[-1]
        if self.get_clock().now().nanoseconds - snap.stamp > MAX_AGE_NS:
            return 'RGB-D 수신 지연'
        if not plan.observation.consistent(snap):
            return '물체나 공급면 변화. 위치를 확인하고 다시 계획하세요.'
        return ''

    def check_hardware(self):
        if self.checking_g2:
            raise RuntimeError('G2 시작 점검이 끝날 때까지 팔 동작을 중지합니다.')
        for kind in ('motor_status', 'arm_status'):
            msg = self.health.get(kind)
            if (kind == 'arm_status' and fresh(self, msg)
                    and any('SINGULARITY_POINT' in s.message for s in msg.status)):
                raise RuntimeError('NERO 특이점 상태입니다.')
            if (not fresh(self, msg) or not msg.status or
                    any(s.level != DiagnosticStatus.OK for s in msg.status)):
                raise RuntimeError('Check NERO status and brakes before execution')
            if kind == 'motor_status' and {s.name for s in msg.status if s.message == 'enabled'} != set(ARM_JOINTS):
                raise RuntimeError('NERO motors are not ready')
        self.current_gap()

    def monitor(self):
        if self.stop_requested:
            raise RuntimeError('Stop requested by operator')
        super().monitor()
        if self.clear_width is not None:
            self.check_hardware()

    def review_leg(self, plan, index):
        self.observe_slots(plan.observation, require_tf=True)
        return plan.paths[index]

    def before_leg(self, plan, index):
        self.monitor()

    def execute_review(self, plan):
        # No CLI execution path. Only the reviewed plan may be used once.
        if plan is None or plan is not self.approved or plan.reason or self.preview_only():
            raise RuntimeError('Plan is not eligible for execution')
        self.approved = None
        self.verify_model()
        self.observe_slots(plan.observation, require_tf=True)
        actual = self.valid_start()
        if self.hover_only:
            if len(plan.paths) != 1 or len(plan.targets) != 1:
                raise RuntimeError('상공 이동은 한 구간만 허용됩니다.')
            gap, opened = self.measured_opening(actual)
        else:
            gap, opened = self.opening(plan.width/1000, GripStop.OPEN_MM/1000)
        if gap*1000-plan.width < 8.:
            raise RuntimeError('물체와 연장 팁의 접근 공간이 부족합니다.')
        state = opened
        for i, (goal, part) in enumerate(zip(plan.targets, plan.paths)):
            self.check_path(state, part, goal, plan.targets[i-1] if i else None)
            state = endpoint(state, part[0])
        self.observe_slots(plan.observation, require_tf=True)
        self.valid_start()
        self.check_hardware()
        self.monitor()
        if not self.hover_only:
            self.jaws(gap, clear_width=plan.width/1000)
        self.clear_width = plan.width/1000
        self.wait_gap()
        self.monitor()
        # Tell the manual panel to align its slider to feedback, without writing
        # another gripper command or claiming control of the motor.
        if not self.hover_only:
            self.opened_notice.publish(Empty())
        for i, goal in enumerate(plan.targets):
            part = self.review_leg(plan, i)
            # Recheck collisions with the measured fingers rather than inferring
            # their positions from a successful SDK write or a width tolerance.
            actual = self.valid_start()
            measured, _ = self.measured_opening(actual)
            if min(measured, self.current_gap())*1000-plan.width < 8.:
                raise RuntimeError('물체와 연장 팁의 접근 공간이 부족합니다.')
            self.check_path(actual, part, goal, plan.targets[i-1] if i else None)
            self.before_leg(plan, i)
            self.move(LABELS[i], goal, planned=part)
        # Hold open. Any subsequent change of jaw width belongs to the operator.


class StationAlignment(SideEntry):
    """Keep the empty gripper open over the alignment point, without touching the tray."""

    def __init__(self, cfg, reason):
        super().__init__(cfg, 'station', reason)
        self.reservation = self.create_client(SetBool, '/inspection/reserve_g2')
        self.driving = False
        self.reason = 'Station alignment / empty jaws only'

    def received(self, msg):
        # No supply detection may start a station movement. Reserve the
        # entire mat up to the tallest model for this independent alignment.
        pass

    def live_observation(self, plan):
        return '' if self.tf.can_transform(BASE, 'field_station_input', Time()) else 'Station TF missing'

    def monitor(self):
        super().monitor()
        if self.driving:
            self.check_hardware()

    def station_scene(self):
        from field_pick import PLACED, collision, offset, workspace_objects
        from moveit_msgs.msg import PlanningSceneComponents as Scene
        from shape_msgs.msg import SolidPrimitive
        self.verify_model()
        current = self.read(Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_NAMES)
        if current.robot_state.attached_collision_objects or PLACED in {o.id for o in current.world.collision_objects}:
            raise RuntimeError('비어 있는 받침과 그리퍼가 필요합니다.')
        active = self.transform('field_station_input')
        key = 'station_input_xyz_mm' if self.cfg.get('station_input_xyz_mm') is not None else 'station_alignment_xyz_mm'
        target = frame_pose(dict(self.cfg, station_input_xyz_mm=self.cfg[key]), 'station_input')
        if (np.linalg.norm(target[:3, 3]-active[:3, 3]) > .0005 or angle_error(target, active) > .002):
            raise RuntimeError('검사대 설정과 MoveIt TF 불일치')
        optical = self.transform(OPTICAL)
        if (np.linalg.norm(optical[:3, 3]-self.expected_camera[:3, 3]) > .0005 or
                angle_error(optical, self.expected_camera) > .002):
            raise RuntimeError('공급 카메라의 보정 TF를 확인하세요.')
        height = max(max(d) for models in MODELS.values() for d in models.values())/1000.
        guard = collision('alignment_supply_volume', SolidPrimitive.BOX, [*self.span, height],
                          offset(self.floor, [0, 0, height/2]))
        self.apply(world=[*workspace_objects(self.cfg), guard])
        return active

    def make_plan(self):
        self.approved = None
        self.stop_requested = False
        reason = self.preview_only()
        self.wait_feedback()
        if self.running_goals():
            raise RuntimeError('진행 중인 팔 궤적이 있습니다.')
        self.transform('tcp_link', recent=True)
        tray = self.station_scene()
        try:
            self.wait_feedback()
            state = self.valid_start()
            gap, _ = self.measured_opening(state)
            normal = tray[:3, 2]
            poses = []
            for key in ('hover_above_top_mm', 'tip_above_support_mm'):
                goal = tray.copy()
                goal[:3, 1:3] *= -1
                goal[:3, 3] += normal*dimension(self.cfg, key)
                poses.append(goal)
            for yaw in (0, 90, -90, 180, 45, -45, 135, -135):
                theta = np.deg2rad(yaw)
                c, s = np.cos(theta), np.sin(theta)
                targets = tuple(p.copy() for p in poses)
                for p in targets:
                    p[:3, :3] = p[:3, :3] @ np.array([[c,-s,0], [s,c,0], [0,0,1]])
                start, paths, count = state, [], 0
                try:
                    for i, goal in enumerate(targets):
                        part = slow_approach(self.plan_pose(goal, bool(i), state=start, publish=False))
                        count += self.check_path(start, part, goal, targets[0] if i else None)
                        paths.append(part)
                        start = endpoint(start, part[0])
                except NoPath as exc:
                    print('정렬 후보 제외', yaw, exc, flush=True)
                    continue
                display = display_path(state, state, paths)
                review = Review(tray, state, gap, targets, tuple(paths), display, count, reason,
                                'Station XYZ  '+'  '.join(f'{v:.1f}' for v in tray[:3,3]*1000), 0., 0.)
                if not reason:
                    self.approved = review
                self.preview.publish(display)
                print('Station align, TCP mm', [np.round(p[:3, 3]*1000, 3) for p in targets],
                      'yaw', yaw, 'checks', count, 'plan only', flush=True)
                return review
            raise NoPath('검사대 정렬 위치 접근 경로 없음')
        finally:
            self.apply(world=[remove('alignment_supply_volume')])

    def execute_review(self, plan):
        if plan is None or plan is not self.approved or plan.reason or self.preview_only():
            raise RuntimeError('정렬 경로를 새로 계획하세요.')
        self.approved = None
        self.check_hardware()
        status = self.health['arm_status'].status
        if (self.running_goals() or len(status) != 1 or
                {v.key: v.value for v in status[0].values}.get('motion_status') != '0'):
            raise RuntimeError('NERO 정지 상태를 확인하세요.')
        if not self.call(self.reservation, SetBool.Request(data=True)).success:
            raise RuntimeError('G2 상태를 확인하세요.')
        self.driving = True
        try:
            self.station_scene()
            try:
                state = self.valid_start()
                for i, (goal, part) in enumerate(zip(plan.targets, plan.paths)):
                    self.check_path(state, part, goal, plan.targets[0] if i else None)
                    state = endpoint(state, part[0])
                for i, (goal, part) in enumerate(zip(plan.targets, plan.paths)):
                    self.monitor()
                    self.check_path(self.valid_start(), part, goal, plan.targets[0] if i else None)
                    self.move(('검사대 상공', '비접촉 정렬')[i], goal, planned=part)
            finally:
                self.apply(world=[remove('alignment_supply_volume')])
        finally:
            self.driving = False
            if not self.call(self.reservation, SetBool.Request(data=False)).success:
                raise RuntimeError('G2 수동 패널 잠금 해제 미확인')


def show_panel(node):
    from PyQt5 import QtCore, QtWidgets
    from threading import Thread
    station = isinstance(node, StationAlignment)
    single = node.key == 'object'
    carrying = single and node.hold_above
    supervised = single and not carrying

    class Panel(QtWidgets.QWidget):
        finished = QtCore.pyqtSignal(object, str)
        check_lower = QtCore.pyqtSignal(object)

        def __init__(self):
            super().__init__()
            mode = 'Station alignment' if station else 'Hover only' if node.hover_only else 'Side grip'
            if single:
                mode = 'Carry above station' if carrying else 'Object approach'
            self.setWindowTitle('NERO | '+mode)
            self.setFixedWidth(400)
            self.setStyleSheet("""
                QWidget {background: #142434; color: #eef6fa; font: 14px 'DejaVu Sans'}
                QLabel#heading {font-size: 20px; font-weight: bold; color: #88ead4}
                QLabel#coords {font: 13px 'DejaVu Sans Mono'; background: #203447;
                               border-radius: 7px; padding: 10px}
                QLabel#note {color: #f9ca84}
                QPushButton {background: #355474; padding: 10px; border-radius: 6px}
                QPushButton:hover {background: #466c8d}
                QPushButton#run {background: #037765}
                QPushButton#stop {background: #a54442}
                QPushButton:disabled, QPushButton#run:disabled, QPushButton#stop:disabled {
                    background: #263545; color: #8493a2}
            """)
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(18, 18, 18, 18)
            layout.setSpacing(11)

            def label(text, key=''):
                w = QtWidgets.QLabel(text)
                w.setObjectName(key)
                w.setWordWrap(key != 'coords')
                w.setTextFormat(QtCore.Qt.PlainText)
                layout.addWidget(w)
                return w

            label('NERO   /   '+mode+('' if station or single else '    '+node.key), 'heading')
            self.shape = label('Reading object dimensions ...')
            self.mode_note = label('파지 후 검사대 상공 정지 · 자동 놓기 없음' if carrying else
                  '새로 인식 → 상공 → 시야가 가리면 현장 확인 → 수직 하강' if single else
                  'Empty gripper and stationary empty tray only. Keep clear.' if station else
                  (f"Keep G2 opening   >   Stop {node.cfg['hover_above_top_mm']:g} mm above top"
                   if node.hover_only else f'G2 open {GripStop.OPEN_MM:g} mm   >   Hover   >   Lower vertically'))
            self.coords = label('Reading D435 and MoveIt ...', 'coords')
            self.devices = label('Checking motor feedback and camera TF ...')
            self.observation = label('RGB-D ...')
            self.note = label('', 'note')
            self.status = label('')
            self.buttons = {}
            if single:
                self.next_step = label('실물 피드백 확인 중', 'note')
            groups = [('Plan', 'Replay'), ('Execute', 'Stop arm')]
            if supervised:
                groups[0] = ('Plan Ready', 'Plan', 'Replay')
            if single:
                groups.insert(1, ('Enable NERO',))
            for names in groups:
                row = QtWidgets.QHBoxLayout()
                for name in names:
                    b = QtWidgets.QPushButton(name)
                    b.setAutoDefault(False)
                    if single and name in ('Enable NERO', 'Execute'):
                        b.setFocusPolicy(QtCore.Qt.NoFocus)
                        b.pressed.connect(lambda op=name: print('Panel press', op, flush=True))
                    b.setObjectName({'Execute':'run', 'Stop arm':'stop'}.get(name, ''))
                    b.clicked.connect(lambda _, op=name: self.action(op))
                    self.buttons[name] = b
                    row.addWidget(b)
                layout.addLayout(row)
            if supervised:
                self.buttons['Plan Ready'].setToolTip('카메라 시야를 비우는 준비 자세만 계획합니다.')
                self.buttons['Plan'].setToolTip('물체를 새로 인식하고 접근과 하강을 계획합니다.')
                self.lower = QtWidgets.QPushButton('원기둥 위치 확인 후 하강')
                self.lower.setFocusPolicy(QtCore.Qt.NoFocus)
                self.lower.setEnabled(False)
                self.lower.clicked.connect(self.confirm_lower)
                layout.addWidget(self.lower)
                self.pending_lower = None
                self.check_lower.connect(self.prompt_lower)
                node.prompt_lower = self.check_lower.emit
            self.plan = None
            self.review_sent = False
            self.busy = False
            self.finished.connect(self.complete)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(100)
            self.action('Plan Ready' if supervised and node.start_ready else 'Plan')

        def prompt_lower(self, event):
            if not self.busy or node.stop_requested:
                return
            self.pending_lower = event
            self.note.setText('시야 가림 · 원기둥이 제자리에 있는지 작업 반경 밖에서 직접 확인하세요.')
            self.status.setText('상공 정지 · 위치가 다르거나 안 보이면 Stop arm을 누르세요.')
            self.lower.setEnabled(True)
            self.adjustSize()

        def confirm_lower(self):
            event, self.pending_lower = self.pending_lower, None
            self.lower.setEnabled(False)
            if event is not None and self.busy and not node.stop_requested:
                self.status.setText('현장 확인 접수 · 개도와 하강 경로 재검사 중')
                event.set()

        def refresh(self):
            # The planning/execution worker owns the ROS executor while busy.
            if self.busy or not rclpy.ok():
                return
            run = self.buttons['Execute']
            parked = bool(self.plan and self.plan.camera_ready)
            replan = 'Plan Ready' if parked else 'Plan'
            # Qt cancels a pending click when a pressed widget is disabled.
            # Calculate both interlocks before updating either button.
            power_ready = ready = False
            hint = '실물 경로와 감지 상태를 확인하세요.'
            try:
                for _ in range(40):
                    rclpy.spin_once(node, timeout_sec=0.)
                motors = node.health.get('motor_status')
                if not fresh(node, motors) or not motors.status:
                    arm = 'no data'
                elif all(s.message == 'disabled' for s in motors.status):
                    arm = 'OFF'
                else:
                    arm = 'check'
                    if {s.name for s in motors.status if s.message == 'enabled'} == set(ARM_JOINTS):
                        arm = 'ON'
                g2 = 'ON' if node.enabled else 'OFF'
                if not fresh(node, node.gripper) or time.monotonic()-node.enabled_time > .65:
                    g2 = 'no data'
                health = node.health.get('arm_status')
                if not fresh(node, health) or not health.status:
                    arm = 'no status'
                elif any('SINGULARITY_POINT' in s.message for s in health.status):
                    arm = 'SINGULARITY'
                elif single and node.power_available():
                    arm = 'OFF'
                elif any(s.level != DiagnosticStatus.OK for s in health.status):
                    arm = 'check'
                tf = node.tf.can_transform(BASE, OPTICAL, Time())
                self.devices.setText(f"NERO {arm}   |   G2 {g2}   |   Camera TF {'found' if tf else 'missing'}")
                issue = node.live_observation(self.plan) if self.plan else node.reason
                self.observation.setText(('TF   ' if station else 'RGB-D   ') + (issue or 'Ready'))
                ready = (self.plan is not None and self.plan is node.approved and not self.plan.reason
                         and not issue and tf and fresh(node, node.joints) and node.execute.server_is_ready())
                if single:
                    # A change of arm posture requires new camera samples and
                    # a new trajectory. A cleared fault cannot re-arm a plan.
                    if self.plan and (arm == 'SINGULARITY' or node.running_goals()):
                        node.approved = None
                        ready = False
                    if self.plan and self.plan is not node.approved:
                        hint = (f'특이점 0x03 · 현장에서 정상 자세로 복구한 뒤 {replan}를 누르세요.'
                                if arm == 'SINGULARITY' else f'현재 자세에서 {replan}을 다시 누르세요.')
                    if node.preview.get_subscription_count() == 0:
                        self.review_sent = False
                    if self.plan and not self.review_sent and not issue:
                        viewers = node.get_subscriptions_info_by_topic('/monitored_planning_scene')
                        if node.preview.get_subscription_count() and any(
                                v.node_name.startswith('rviz') for v in viewers):
                            node.preview.publish(self.plan.display)
                            self.review_sent = True
                            print('Review sent to RViz after scene connection', flush=True)
                    if ready and not self.review_sent:
                        ready = False
                        hint = 'RViz 연결 대기 중 · 경로 표시를 확인하세요.'
                    if ready:
                        node.panel_ready()
                        if node.power_available():
                            power_ready = True
                            hint = '작업 구역이 비어 있을 때만 Enable NERO를 누르세요.'
                            ready = False
                        elif arm != 'ON':
                            hint = 'NERO 상태를 확인하세요.'
                            ready = False
                        elif g2 != 'ON':
                            hint = 'G2 창에서 Enable G2 motor를 선택하세요.'
                            ready = False
                        else:
                            node.ready_arm()
                            hint = ('빈 그리퍼·이동 공간·경로를 확인한 뒤 Execute Ready를 누르세요.'
                                    if parked else 'RViz 경로와 작업 구역 확인 후 Execute를 누르세요.')
                    elif issue and arm != 'SINGULARITY':
                        hint = ('카메라 연결 확인 후 Plan Ready로 새 경로를 확인하세요.'
                                if parked else '물체 인식이 안정되면 Plan으로 새 경로를 확인하세요.')
                    elif not self.plan:
                        hint = 'Plan을 눌러 실물 경로를 계산하세요.'
                if ready:
                    node.check_hardware()
            except (RuntimeError, ValueError, KeyError) as exc:
                power_ready = ready = False
                hint = str(exc)
            if single:
                self.next_step.setText(hint)
                power = self.buttons['Enable NERO']
                if power.isEnabled() != power_ready:
                    power.setEnabled(power_ready)
            if run.isEnabled() != bool(ready):
                run.setEnabled(bool(ready))

        def action(self, op):
            print('Panel action', op, flush=True)
            if op == 'Stop arm':
                node.stop_requested = True
                if supervised:
                    self.pending_lower = None
                    self.lower.setEnabled(False)
                self.status.setText('Stop requested. Check the robot.')
                return
            if self.busy:
                return
            if op == 'Replay':
                if self.plan:
                    node.preview.publish(self.plan.display)
                    self.status.setText('RViz 경로 재표시 · 실물 동작 없음')
                return
            self.busy = True
            for key, b in self.buttons.items():
                b.setEnabled(key == 'Stop arm' and op == 'Execute')
            reviewed = self.plan
            self.plan = None
            preparing = op == 'Plan Ready' or (op != 'Plan' and reviewed and reviewed.camera_ready)
            planning = op in ('Plan', 'Plan Ready')
            if supervised:
                self.mode_note.setText('준비 자세만 이동 · 그리퍼 개도 유지 · 자동 접근 없음' if preparing
                                       else '새로 인식 → 상공 → 시야가 가리면 현장 확인 → 수직 하강')
            if planning:
                self.note.setText('Planning only. No motion commands.')
                self.coords.setText('Checking scene and arm path ...')
            if single:
                self.next_step.setText('')
            self.status.setText('Planning ...' if planning else
                                'NERO 기동 요청 중 · 기동 후 경로만 다시 계산합니다.' if op == 'Enable NERO' else
                                'camera_ready 준비 자세 이동 중' if preparing else
                                'Moving to station ...' if station else
                                'Moving to hover only ...' if node.hover_only else 'Opening G2, then moving arm ...')

            def run():
                try:
                    if op == 'Enable NERO':
                        node.enable_from_panel(reviewed)
                        print('NERO enable acknowledged. Replanning only.', flush=True)
                        plan = node.make_ready_plan() if preparing else node.make_plan()
                        self.finished.emit(plan, 'NERO 기동 요청 완료 · 새 경로를 확인하세요.')
                    elif op == 'Plan Ready':
                        self.finished.emit(node.make_ready_plan(), 'RViz는 미리보기 전용입니다. RViz의 Execute는 다른 경로를 실행할 수 있습니다.')
                    elif op == 'Plan':
                        self.finished.emit(node.make_plan(), 'Review the open approach in RViz.')
                    elif op == 'Execute':
                        node.execute_review(reviewed)
                        self.finished.emit(None, '준비 이동 완료 · D435 화면 확인 후 Plan으로 새로 인식하세요.' if preparing else
                                           '파지 상태 유지 · 하중 아래에 접근하지 마세요.' if carrying else
                                           '실물 접근 완료 · 팔 정지 후 G2 창에서 제어하세요.' if single else
                                           'Station approach complete. Keep clear.' if station else
                                           'Hover complete. No G2 command or descent.' if node.hover_only else
                                           'Descent complete. Holding open for manual grip.')
                except Exception as err:
                    print('Stopped:', err, flush=True)
                    self.finished.emit(None, '중단 · '+str(err))
            Thread(target=run, daemon=True).start()

        def complete(self, plan, status):
            self.busy = False
            if supervised:
                self.pending_lower = None
                self.lower.setEnabled(False)
            self.plan = plan
            self.review_sent = False
            self.status.setText(status)
            parked = bool(plan and plan.camera_ready)
            self.buttons['Execute'].setText('Execute Ready' if parked else 'Execute')
            if supervised:
                self.buttons['Plan Ready'].setEnabled(True)
            if parked:
                self.shape.setText('camera_ready   /   카메라 준비 자세')
                q = '  '.join(f'{v:g}' for v in node.cfg['camera_ready_deg'])
                xyz = '  '.join(f'{x*1000:.1f}' for x in plan.targets[0][:3, 3])
                self.coords.setText(f'J1 ... J7    deg\n{q}\n\nTCP  X Y Z   mm\n{xyz}\n'
                                    f'\nTip gap      {plan.gap*1000:.2f} mm\nArm time     {plan.paths[0][1]:.1f} s')
                self.note.setText(plan.reason or '빈 그리퍼 전용 · 준비 이동은 이 창의 Execute Ready로만 실행하세요.')
            elif plan:
                self.note.setText(('PREVIEW ONLY   /   '+plan.reason) if plan.reason else
                                  'Execute는 파지·들기·이송까지 실행합니다. 반경 안에 들어가지 마세요.' if carrying else
                                  'Execute는 열린 채 양옆에서 정지합니다. 가림 시 별도 하강 확인이 필요합니다.' if single else
                                  'Execute moves the arm over the tray. No gripper command.' if station else
                                  'Execute moves to hover only. No G2 command or descent.' if node.hover_only else
                                  'Execute opens G2 and runs this arm path. No automatic grip or lift.')
                self.shape.setText(plan.shape+' mm')
                lines = ['TCP / base      X       Y       Z   mm']
                for name, target in zip(('Hover', 'Lower'), plan.targets):
                    lines.append(f'{name:8}' + ''.join(f'{x*1000:8.1f}' for x in target[:3,3]))
                if station:
                    lines.append(f"Tray clearance  {node.cfg['tip_above_support_mm']:g} mm")
                else:
                    lines.extend(['', f'Side width      {plan.width:.1f} mm'])
                if not node.hover_only and not station:
                    lines.extend([f'Recess center   {plan.recess:.1f} mm above mat',
                                  f'Tip clearance   {plan.recess-node.band:.1f} mm'])
                lines.extend([f'Open tooth gap  {plan.gap*1000:.2f} mm',
                              f'Arm time        {sum(s[1] for s in plan.paths):.1f} s'])
                self.coords.setText('\n'.join(lines))
            else:
                self.shape.setText('No active target')
                self.coords.setText('No active trajectory')
                self.note.setText('No executable plan loaded.')
            self.buttons['Stop arm'].setEnabled(False)
            self.buttons['Plan'].setEnabled(True)
            self.buttons['Replay'].setEnabled(bool(plan))
            self.buttons['Execute'].setEnabled(False)
            self.refresh()
            QtCore.QTimer.singleShot(0, self.adjustSize)

        def closeEvent(self, event):
            if self.busy:
                node.stop_requested = True
                event.ignore()
            else:
                event.accept()

    app = QtWidgets.QApplication([])
    window = Panel()
    window.move(560 if single else 12, 110)
    window.show()
    app.exec_()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('slot', choices=['A', 'B', 'station'])
    p.add_argument('--calibration', type=Path, help='Preview only, never execute a candidate TF')
    p.add_argument('--panel', action='store_true', help='Review or replay in RViz. Execution by manual click only.')
    p.add_argument('--hover-only', action='store_true', help='Stop above the object at measured G2 opening. No gripper command.')
    args = p.parse_args()
    if args.slot == 'station' and (args.hover_only or args.calibration):
        p.error('station uses the configured TF and one non-contact approach')
    cfg = yaml.safe_load(CONFIG.read_text())
    reasons = []
    if args.calibration:
        cfg['calibration_file'] = str(args.calibration.resolve())
        reasons.append('candidate TF')
    if any(cfg.get(k) is None for k in ('tcp_z_mm', 'jaw_zero_gap_mm', 'tip_contact_to_end_mm')):
        cfg = slot_tip_config(cfg)
        if cfg.get('tip_contact_to_end_mm') is None:
            cfg['tip_contact_to_end_mm'] = CAD_RECESS_MM
        reasons.append('CAD tips')
    if cfg.get('supply_xyz_mm') is None:
        reasons.append('CAD mat')
    if not args.panel:
        reasons.append('plan only')
    rclpy.init(args=[])
    node = (StationAlignment(cfg, ', '.join(reasons)) if args.slot == 'station' else
            SideEntry(cfg, args.slot, ', '.join(reasons), hover_only=args.hover_only))
    try:
        if args.panel:
            show_panel(node)
        else:
            node.make_plan()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, TimeoutError, KeyboardInterrupt) as exc:
        raise SystemExit(str(exc) or 'Stopped')
