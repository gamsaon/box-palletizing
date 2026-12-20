"""G2 trial decisions and the separate calibrated transfer checks."""

import math
from statistics import median

GRIP_TRIAL = '/airbot/gripper/grip_trial'
GRIP_STATE = '/airbot/gripper/grip_trial_state'


class GripStop:
    """Passive trial scoring in mm and signed SDK effort. Only the driver actuates."""
    OPEN_MM = 71.0
    FIXED_INSET_MM = 5.0  # Total reduction of the tip gap, not per finger.
    HEX_INSET_MM = 15.0  # Across opposing ridges, both upright and lying.
    CAMERA_GAPS = (f'육각기둥 외폭 − {HEX_INSET_MM:g} mm · '
                   f'원기둥·상자 외폭 − {FIXED_INSET_MM:g} mm')
    MIN_EXCLUSIVE_MM = 3.0
    MANUAL_MIN_MM = MIN_EXCLUSIVE_MM + 0.1  # One tick on the manual panel.
    PRECLOSE_LIMIT = 17.0  # Preserve the existing guard against starting under load.
    THRESHOLD = 18.0  # A single fresh signed reading strictly above this value.
    HOLD_TARGET = 18.0
    HOLD_MIN = 15.0  # Minimum retained load after initial contact.
    LOW_SECONDS = 3  # Display only. LoadHold times fresh CAN samples.
    TRIM_MIN, HOLD_MAX = HOLD_TARGET - 1.0, HOLD_TARGET + 1.0
    EMPTY_STROKE_LIMIT = 20.0  # Independent empty-hand startup check.
    TRIM_MM = .5

    @classmethod
    def contact(cls, effort):
        return effort is not None and math.isfinite(effort) and effort > cls.THRESHOLD

    @classmethod
    def valid_hold_report(cls, state, effort):
        """A driver can hold below the target band once its closing trim is exhausted."""
        if effort is None or not math.isfinite(effort):
            return False
        if state == 'hold_pending':
            return 0 < effort < cls.HOLD_MIN
        if effort < cls.HOLD_MIN:
            return False
        if state == 'holding':
            return effort <= cls.HOLD_MAX
        return state == 'adjusting' and (effort < cls.TRIM_MIN or effort > cls.HOLD_MAX)

    @classmethod
    def valid_target(cls, stroke_m):
        """Check new G2 goals only. Feedback and startup holds use physical travel."""
        return (stroke_m is not None
                and cls.MIN_EXCLUSIVE_MM / 1000 < stroke_m <= cls.OPEN_MM / 1000)

    @classmethod
    def stroke_for_gap(cls, gap_m, zero_m):
        """Convert a requested tip gap to a G2 command in meters."""
        maximum = cls.OPEN_MM / 1000
        # Check the original gap too. Subtracting the tip offset can move an
        # endpoint by one float step. Preserve an exact full-open request.
        upper = zero_m + maximum
        stroke = maximum if gap_m == upper else gap_m - zero_m
        if not (zero_m + cls.MIN_EXCLUSIVE_MM / 1000 < gap_m <= upper and cls.valid_target(stroke)):
            raise ValueError(f'G2 목표 개도는 {cls.MIN_EXCLUSIVE_MM:g} mm 초과 {cls.OPEN_MM:g} mm 이하여야 합니다.')
        return stroke

    @classmethod
    def inset_mm(cls, family):
        if family == 'H':
            return cls.HEX_INSET_MM
        if family in ('B', 'C'):
            return cls.FIXED_INSET_MM
        raise ValueError('카메라 파지 대상의 도형을 확인하세요.')

    @classmethod
    def fixed_stroke(cls, width_mm, cfg, *, family):
        """The camera pick commands a position, never a force or measured contact width."""
        inset = cls.inset_mm(family)
        if family == 'H' and cfg.get('camera_hex_close_inset_mm') != inset:
            raise ValueError(f'육각기둥 camera_hex_close_inset_mm 총 {inset:g} mm를 확인하세요.')
        zero = cfg.get('jaw_zero_gap_mm')
        if (cfg.get('camera_close_inset_mm') != cls.FIXED_INSET_MM
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           and math.isfinite(v) and v > 0 for v in (width_mm, zero))
                or width_mm >= zero + cls.OPEN_MM):
            raise ValueError(f'G2 파지 외폭, 팁 기준 간격과 camera_close_inset_mm 총 {cls.FIXED_INSET_MM:g} mm를 확인하세요.')
        return cls.stroke_for_gap((width_mm - inset) / 1000, zero / 1000)

    @classmethod
    def fixed_report(cls, msg):
        """Validate the driver's setpoint echo. A measured gap can be wider."""
        return (len(msg.position) == 1 and cls.valid_target(msg.position[0])
                and msg.position[0] < cls.OPEN_MM / 1000
                and len(msg.effort) == 1 and math.isfinite(msg.effort[0]))

    def __init__(self):
        self.hit = self.peak = None
        self.last_ns = 0
        self.invalid = False

    def observe(self, t, gap_mm, effort, *, closing, valid=True):
        if self.invalid or t <= self.last_ns:
            return
        self.last_ns = t
        if not valid or not math.isfinite(gap_mm) or not math.isfinite(effort):
            self.invalid = True
            return
        if not closing:
            return
        self.peak = effort if self.peak is None else max(self.peak, effort)
        if self.hit is None and self.contact(effort):
            self.hit = dict(t=t, gap_mm=gap_mm, effort=effort)

    def result(self, complete, faults):
        if self.invalid or faults or (complete and self.peak is None):
            decision = 'invalid'
        elif self.hit:
            decision = 'grip'
        else:
            decision = 'miss' if complete else 'pending'
        return dict(threshold=self.THRESHOLD, hit=self.hit, peak=self.peak, decision=decision)


def reference(cfg, event):
    """Use only labelled measurements. Do not extrapolate past the observed ranges."""
    if event not in ('grip', 'release'):
        raise ValueError('G2 부하 판정은 grip 또는 release에만 사용합니다.')
    config = cfg.get('g2_effort')
    if not isinstance(config, dict) or type(config.get('samples_per_event')) is not int or config['samples_per_event'] <= 0:
        raise ValueError('field_setup.yaml의 g2_effort.samples_per_event와 실측 기준을 먼저 입력하세요.')
    group = config.get(event)
    if not isinstance(group, dict) or set(group) - {'held', 'empty'}:
        raise ValueError(f'G2 {event} 부하 기준의 항목을 확인하세요.')
    ranges = {}
    for label in ('empty', 'held'):
        samples = group.get(label)
        # Do not deliberately jam a gripper to collect a failed-release reference.
        if samples is None and event == 'release' and label == 'held':
            continue
        if not isinstance(samples, list) or not samples or not all(
                type(x) in (float, int) and math.isfinite(x) for x in samples):
            raise ValueError(f'G2 {event}.{label}의 실측 부하 중앙값 목록이 필요합니다.')
        ranges[label] = (min(samples), max(samples))
    if len(ranges) == 2:
        a, b = ranges.values()
        if max(a[0], b[0]) <= min(a[1], b[1]):
            raise ValueError(f'G2 {event} 실측 부하 구간이 겹쳐 파지 여부를 구별할 수 없습니다.')
    return config['samples_per_event'], ranges


class EffortWindow:
    """A bounded sample window after the last setpoint was actually sent."""

    def __init__(self, count):
        if type(count) is not int or count <= 0:
            raise ValueError('측정 개수는 양의 정수여야 합니다.')
        self.count = count
        self.sent_ns = self.last_ns = None
        self.samples = []

    def feed(self, sent_ns, stamp_ns, effort):
        if self.sent_ns is None:
            self.sent_ns = self.last_ns = sent_ns
        elif self.sent_ns != sent_ns:
            raise RuntimeError('부하 표본 수집 중 다른 G2 명령이 전송됐습니다.')
        if stamp_ns <= self.last_ns or len(self.samples) == self.count:
            return None
        if len(effort) != 1 or not math.isfinite(effort[0]):
            raise RuntimeError('G2 부하 판정 불가 · 새 피드백의 effort가 없거나 잘못됐습니다.')
        self.last_ns = stamp_ns
        self.samples.append(effort[0])
        if len(self.samples) == self.count:
            return median(self.samples)
        return None


def check_effort(event, score, ranges):
    state = next((label for label, (lo, hi) in ranges.items() if lo <= score <= hi), None)
    action, expected = {'grip': ('잡기', 'held'), 'release': ('놓기', 'empty')}[event]
    result = {'held': '잡힘', 'empty': '빈손', None: '판정 불가'}[state]
    print(f'G2 {action} · 부하 중앙값 {score:+.6g} · {result}', flush=True)
    if state != expected:
        raise RuntimeError(f'G2 {action} 조건 미충족 · {result}. 현장 확인 전 다음 동작을 중지합니다.')


def record():
    """Read the next completed ramp and fresh feedback, without publishing commands."""
    import argparse
    import json
    import time
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool
    from field_runtime import G2, G2_SENT, fresh

    parser = argparse.ArgumentParser(description='다음 G2 최종 명령 전송 뒤의 부하 표본만 읽습니다. 제어 명령은 보내지 않습니다.')
    parser.add_argument('--count', required=True, type=int, help='동작 한 번에 읽을 서로 다른 피드백 수')
    window = EffortWindow(parser.parse_args().count)
    rclpy.init(args=[])
    node = Node('g2_effort_reader')
    latest = {}
    try:
        node.create_subscription(JointState, G2_SENT, lambda m: latest.update(sent=m), 1)
        node.create_subscription(JointState, G2, lambda m: latest.update(state=m), qos_profile_sensor_data)
        node.create_subscription(Bool, '/airbot/gripper/enabled',
                                 lambda m: latest.update(active=m.data, received=time.monotonic()), 1)
        since = node.get_clock().now().nanoseconds
        print('읽기 전용 · 다음 G2 최종 명령 대기 중. 종료는 Ctrl+C', flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.03)
            if 'sent' not in latest:
                continue
            sent = latest['sent']
            sent_ns = Time.from_msg(sent.header.stamp).nanoseconds
            if sent_ns <= since:
                continue
            msg = latest.get('state')
            if (not latest.get('active') or time.monotonic()-latest['received'] > .25
                    or not fresh(node, msg, .1) or msg.name != ['g2_joint']
                    or sent.name != msg.name or len(sent.position) != 1):
                raise RuntimeError('G2 전송 시점에 유효한 실시간 피드백을 확인하지 못했습니다.')
            score = window.feed(sent_ns, Time.from_msg(msg.header.stamp).nanoseconds, msg.effort)
            if score is not None:
                print(json.dumps(dict(sent_ns=sent_ns, command_m=sent.position[0], samples=window.samples,
                                      median=score), allow_nan=False), flush=True)
                return
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    record()
