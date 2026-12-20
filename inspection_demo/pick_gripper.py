"""One reserved G2 opening and closing request. The panel owns motor power."""

import math
import time

import rclpy
from rclpy.time import Time
from sensor_msgs.msg import JointState

from field_runtime import G2, G2_SENT, dimension
from g2_effort import GRIP_STATE, GRIP_TRIAL, GripStop


def _stamp(msg):
    return Time.from_msg(msg.header.stamp).nanoseconds


def _load(msg):
    if len(msg.effort) != 1 or not math.isfinite(msg.effort[0]):
        raise RuntimeError('G2 부하 피드백 확인 필요')
    return msg.effort[0]


class PickGripper:
    """Mixin for a single Home mission under /inspection/reserve_g2.

    Keep the reservation through lift. Leave the panel running for its heartbeat.
    Returned gaps are measured tip distances (m), not commanded motor strokes.
    Contact, active load control and physical retention are distinct.
    """

    def init_gripper(self):
        self._trial_pub = self.create_publisher(JointState, GRIP_TRIAL, 1)
        self.create_subscription(JointState, GRIP_STATE, self._trial_result, 10)
        self._open_started = self._open_confirmed = False
        self._open_sent = self._trial_request = self._hold_after = 0
        self._reply = None
        self._hold_state = None
        self._hold_time = None
        self._hold_error = None
        self._fixed_target = self._hold_effort = None
        self._support_trial = None
        self._foreign_trial = False

    def _gripper_ready(self):
        if not (self.guarding and self.gripper_required and self.reviewing):
            raise RuntimeError('G2 조작은 제어판 예약과 정지 감시 중에만 가능합니다.')
        self.monitor()
        self.ready_arm()
        if (not self._trial_pub.get_subscription_count() or not self.command.get_subscription_count()
                or any(self.count_publishers(topic) != 1 for topic in (G2, G2_SENT, GRIP_STATE))):
            raise RuntimeError('통합 G2 드라이버 또는 파지 시험 연결 확인 필요')

    def _trial_result(self, msg):
        # The driver echoes the request stamp, including on a cancelled trial.
        stamp = _stamp(msg)
        if self._trial_request and stamp == self._trial_request:
            if len(msg.name) != 1 or msg.name[0] not in (
                    'closing', 'grip', 'fixed', 'miss', 'cancelled', 'fault', 'rejected',
                    'holding', 'adjusting', 'hold_pending', 'hold_fault'):
                raise RuntimeError('G2 파지 응답 형식 오류')
            event = msg.name[0]
            if event == 'fixed':
                # Compare the echoed command to our request, never to the
                # physical stroke. A rigid part can stop both tips early.
                if (self._fixed_target is None or not GripStop.fixed_report(msg)
                        or msg.position[0] != self._fixed_target
                        or (self._reply is not None and list(self._reply.name) != ['fixed'])):
                    self._hold_error = 'G2 고정 개도 명령 응답 불일치'
                    return
                if self._reply is None:
                    self._reply = msg
                self._hold_state, self._hold_time = 'fixed', time.monotonic()
                self._hold_effort = msg.effort[0]
                return
            if self._fixed_target is not None and event in ('grip', 'holding', 'adjusting', 'hold_pending'):
                self._hold_error = 'G2 고정 개도 요청에 부하 제어 응답 수신'
                return
            if event in ('holding', 'adjusting', 'hold_pending'):
                if self._reply is None or list(self._reply.name) != ['grip']:
                    self._hold_error = '접촉 신호 순서 오류'
                    return
                effort = _load(msg)
                if (len(msg.position) != 1 or not GripStop.valid_target(msg.position[0])
                        or len(self._reply.position) != 1
                        or abs(msg.position[0]-self._reply.position[0]) > GripStop.TRIM_MM/1000+1e-12
                        or not GripStop.valid_hold_report(event, effort)):
                    self._hold_error = '부하 유지 응답 범위 이탈'
                    return
                self._hold_state, self._hold_time = event, time.monotonic()
                return
            if self._reply is None and event != 'closing':
                self._reply = msg
                if (event == 'grip' and len(msg.position) == 1
                        and GripStop.valid_target(msg.position[0]) and msg.position[0] < GripStop.OPEN_MM/1000
                        and len(msg.effort) == 1 and GripStop.contact(msg.effort[0])):
                    print(f'G2 파지 확정 · 최초 부하 {msg.effort[0]:+.3f} · 유지 상태 별도 확인', flush=True)
            elif self._reply is not None and event not in ('closing', 'grip'):
                self._hold_error = event
        # A rejected second request has its own stamp. The driver still
        # controls our original close/hold, so we must retain cancellation.
        elif self._open_sent and stamp > self._open_sent and list(msg.name) != ['rejected']:
            self._foreign_trial = True

    def _unchanged(self):
        gap = self.current_gap()
        if (self._foreign_trial or not self._open_sent or self.sent is None
                or _stamp(self.sent) != self._open_sent or list(self.sent.name) != ['g2_joint']
                or list(self.sent.position) != [GripStop.OPEN_MM / 1000]
                or _stamp(self.gripper) <= self._open_sent):
            raise RuntimeError('G2 명령 또는 피드백 변경 · 현장 확인 필요')
        _load(self.gripper)
        return gap

    def _already_open(self, initial, target, gap):
        # The stand-alone G2, manual pick and external-station modes keep
        # their original opening test. LocalTransfer has a separate rule.
        return initial == target

    def open71(self):
        if self._open_started:
            raise RuntimeError('같은 수거 작업에서는 G2를 다시 열 수 없습니다.')
        self._gripper_ready()
        initial = self.gripper.position[0]
        target = GripStop.OPEN_MM / 1000
        self._open_started = True
        deadline = time.monotonic() + abs(target - initial) / .005 + 2.  # StartupPanel.step_to
        # FieldMission.jaws checks the exact command_sent and a newer CAN sample.
        # The 71 mm is the G2 command. Account for the mounted tip offset once.
        self.jaws(dimension(self.cfg, 'jaw_zero_gap_mm') + target)
        self._open_sent = _stamp(self.sent)
        while rclpy.ok():
            self._gripper_ready()
            gap = self._unchanged()
            # Latch once, as on the startup panel. The caller monitors actual
            # clearance against the selected object during arm motion.
            if ((self.gripper.position[0] - initial) * (target - initial) > 0
                    or self._already_open(initial, target, gap)):
                self._open_confirmed = True
                return gap
            if time.monotonic() >= deadline:
                break
            rclpy.spin_once(self, timeout_sec=.025)
        raise RuntimeError('G2 71 mm 목표 방향으로 실제 개도 변화가 확인되지 않았습니다.')

    def check_open(self):
        if not self._open_confirmed or self._trial_request:
            raise RuntimeError('G2의 새 71 mm 개방 확인이 필요합니다.')
        return self._unchanged()

    def _cancel_close(self):
        # Both position and effort must be empty to cancel. Never open or disable.
        stop = JointState(name=['g2_joint'])
        stop.header.stamp = self.get_clock().now().to_msg()
        self._trial_pub.publish(stop)
        deadline = time.monotonic() + 2.  # Same cancellation wait as StartupPanel.
        # A local range/order error may be the reason for cancelling. Only a
        # driver terminal event, never that local error, ends the reply wait.
        while rclpy.ok() and time.monotonic() < deadline:
            if self._hold_error in ('cancelled', 'fault', 'hold_fault'):
                break
            if self._reply is not None and self._reply.name[0] not in ('grip', 'fixed'):
                break
            rclpy.spin_once(self, timeout_sec=.025)
        if self._hold_error != 'cancelled' and (
                self._reply is None or list(self._reply.name) != ['cancelled']):
            raise RuntimeError('G2 닫기 취소 미확인 · 실제 개도와 물체 지지 상태를 확인하세요.')

    def stop_adjustment(self):
        """End this grasp's monitoring without opening or changing motor power."""
        self._support_trial = None
        if (self._reply is not None and self._reply.name[0] in ('grip', 'fixed')
                and not self._foreign_trial and self._hold_error not in ('cancelled', 'fault', 'hold_fault')):
            self._hold_after = 0
            self._cancel_close()

    def grip_and_hold(self, *, fixed_target=None):
        self._gripper_ready()
        self._open_gap = self.check_open()
        if _load(self.gripper) >= GripStop.PRECLOSE_LIMIT:
            raise RuntimeError('닫기 전부터 G2 부하가 기준 이상입니다.')
        if fixed_target is not None:
            if not GripStop.valid_target(fixed_target) or fixed_target >= GripStop.OPEN_MM/1000:
                raise ValueError('G2 고정 개도 명령 범위를 확인하세요.')
            self._fixed_target = fixed_target
            request = JointState(name=['g2_joint'], position=[fixed_target])
        else:
            request = JointState(name=['g2_joint'], effort=[GripStop.THRESHOLD])
        request.header.stamp = self.get_clock().now().to_msg()
        self._trial_request = _stamp(request)
        if self._trial_request <= self._open_sent:
            raise RuntimeError('G2 파지 요청 시각 확인 필요')
        self._trial_pub.publish(request)
        # Same driver ramp and timeout as StartupPanel.close_for_grip.
        deadline = time.monotonic() + GripStop.OPEN_MM / 1000 / .005 + 2.
        after = None
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=.025)
                self._gripper_ready()
                gap = self._unchanged()
                if self._hold_error:
                    raise RuntimeError('G2 파지 응답 중단 · '+self._hold_error)
                reply = self._reply
                if reply is None:
                    continue
                if fixed_target is not None:
                    if list(reply.name) != ['fixed']:
                        raise RuntimeError('G2 고정 파지 명령 미확인 · '+reply.name[0])
                    if after is None:
                        after = self.get_clock().now().nanoseconds
                    if _stamp(self.gripper) > after and time.monotonic()-self._hold_time <= .1:
                        self._hold_after = after
                        print(f'G2 파지 명령 완료 · 고정 개도 {fixed_target*1000:.2f} mm · '
                              f'실측 팁 간격 {gap*1000:.2f} mm · 인양 전 지지 확인', flush=True)
                        return gap
                    continue
                if after is None:
                    if (list(reply.name) != ['grip'] or len(reply.position) != 1
                            or not GripStop.valid_target(reply.position[0])
                            or reply.position[0] >= GripStop.OPEN_MM / 1000
                            or not GripStop.contact(_load(reply))):
                        if list(reply.name) == ['miss']:
                            raise RuntimeError(f'G2 부하 +{GripStop.THRESHOLD:g} 초과 없음 · miss · 인양 없음')
                        raise RuntimeError(f'G2 파지 신호 미확인 · {list(reply.name)}')
                    after = self.get_clock().now().nanoseconds
                if (_stamp(self.gripper) > after and self._hold_state == 'holding'
                        and GripStop.HOLD_MIN <= _load(self.gripper) <= GripStop.HOLD_MAX):
                    self._hold_after = after
                    gap = self.check_hold(in_band=True)
                    print(f'G2 최초 접촉 {reply.effort[0]:+.2f} · +{GripStop.HOLD_TARGET:g} 유지 제어 · 현재 {_load(self.gripper):+.2f}'
                          f' · 실측 팁 간격 {gap*1000:.2f} mm · 물체 유지 여부는 현장 확인', flush=True)
                    return gap
            raise RuntimeError('G2 닫기 응답 또는 새 측정값 확인 불가')
        except BaseException:
            self._hold_after = 0
            if self._reply is None and not self._foreign_trial:
                self._cancel_close()
            else:
                self.stop_adjustment()
            raise

    def confirm_support(self):
        """Bind the just-approved, stationary lift prompt to this position request."""
        if (self._fixed_target is None or not self.reviewing or self.awaiting_arrival
                or not self._trial_request or self._support_trial is not None):
            raise RuntimeError('이번 고정 파지의 인양 전 지지 확인이 필요합니다.')
        gap = self.check_hold(waiting_for_lift=True)
        if gap >= self._open_gap:
            raise RuntimeError('G2 닫힘 동작 미확인 · 인양 보류')
        self._support_trial = self._trial_request
        print(f'G2 고정 파지 · 현장 지지 확인 승인 · 실측 팁 {gap*1000:.2f} mm · '
              f'표시용 부하 {_load(self.gripper):+.2f}', flush=True)

    def check_hold(self, *, in_band=False, waiting_for_lift=False):
        """Check the correlated controller report as well as live measurement."""
        gap = self._unchanged()
        if self._fixed_target is not None:
            if (self._hold_error or not self._hold_after or _stamp(self.gripper) <= self._hold_after
                    or self._hold_state != 'fixed' or self._hold_time is None
                    or time.monotonic()-self._hold_time > .1):
                raise RuntimeError('G2 고정 개도 응답 중단 · '+str(self._hold_error or '통신 확인 필요'))
            # Fixed positioning has no calibrated load-to-retention mapping.
            # Only this trial's operator confirmation permits the arm to lift.
            if waiting_for_lift and not in_band and self.reviewing and not self.awaiting_arrival:
                return gap
            if self._support_trial != self._trial_request:
                raise RuntimeError('이번 고정 파지의 현장 지지 확인 대기')
            if gap >= self._open_gap:
                raise RuntimeError('G2 닫힘 동작 미확인 · 인양 보류')
            return gap
        if (self._hold_error or not self._hold_after or _stamp(self.gripper) <= self._hold_after
                or gap >= self._open_gap or self._hold_time is None
                or time.monotonic()-self._hold_time > .1 or _load(self.gripper) <= 0):
            raise RuntimeError('G2 부하 유지 확인 실패 · '+str(self._hold_error or '실측·제어 응답 확인 필요'))
        # The raw measurement and the trial report use separate ROS topics.
        # Tolerate either arriving first only at rest, before lift approval.
        if self._hold_state == 'hold_pending' or _load(self.gripper) < GripStop.HOLD_MIN:
            if waiting_for_lift and not in_band and self.reviewing and not self.awaiting_arrival:
                return gap
            raise RuntimeError('G2 부하 저하 · 이동 보류 · 파지 상태 확인 필요')
        if in_band and (self._hold_state != 'holding'
                        or not GripStop.HOLD_MIN <= _load(self.gripper) <= GripStop.HOLD_MAX):
            raise RuntimeError('G2 부하 보정 중 · 인양 보류')
        return gap
