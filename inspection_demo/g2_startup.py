"""Operator-started G2 stroke check and measured NERO tool pose display."""
import importlib.util
import math
from pathlib import Path
import sys
import time

from ament_index_python.packages import get_package_prefix
from action_msgs.msg import GoalStatusArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from PyQt5.QtCore import QSignalBlocker, QTimer
from PyQt5.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, UInt8
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from g2_effort import GripStop, GRIP_TRIAL, GRIP_STATE

# Use the installed panel's single enable owner, heartbeat, and disable path.
pkg = 'airbot_gripper_control'
panel_path = Path(get_package_prefix(pkg))/'lib'/pkg/'gripper_panel.py'
spec = importlib.util.spec_from_file_location('airbot_g2_panel', panel_path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
JOINTS = tuple(f'joint{i}' for i in range(1, 8))
ACTIVE = '/inspection/g2_check_active'
DIAGNOSTICS = '/inspection/g2_feedback'


class HoldWindow:
    """Report measurements only. No timing, speed or width pass criteria."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.start = self.last = self.count = self.max_gap = 0
        self.low = self.high = None

    def observe(self, stamp, width):
        if stamp <= self.last:
            return
        if not self.count:
            self.start = stamp
            self.low = self.high = width
        else:
            self.max_gap = max(self.max_gap, stamp-self.last)
            self.low, self.high = min(self.low, width), max(self.high, width)
        self.last = stamp
        self.count += 1

    @property
    def spread_mm(self):
        return (self.high-self.low)*1000 if self.count else 0.


def scalar(values):
    return values[0] if len(values) == 1 and math.isfinite(values[0]) else None


class LimitedPanel(base.Panel):
    """Use the same manual controls with or without the NERO startup panel."""
    def __init__(self):
        super().__init__()
        with QSignalBlocker(self.width), QSignalBlocker(self.slider):
            self.width.setRange(GripStop.MANUAL_MIN_MM, GripStop.OPEN_MM)
            self.slider.setRange(round(10*GripStop.MANUAL_MIN_MM), round(10*GripStop.OPEN_MM))

    def change_width(self, millimeters):
        if GripStop.MANUAL_MIN_MM <= millimeters <= GripStop.OPEN_MM:
            super().change_width(millimeters)


class GripButton(QPushButton):
    """Do not treat a double click as a second, different operation."""
    def mouseDoubleClickEvent(self, event):
        event.accept()


class StartupPanel(LimitedPanel):
    def __init__(self, *, diagnostics=False):
        super().__init__()
        self.setWindowTitle('NERO | G2 피드백 파지')
        self.show_diagnostics = diagnostics
        self.phase = ''
        self.power = None
        self.arm_fields = {}
        self.finished = False
        self.raw_at = self.active_at = self.health_at = self.joint_at = 0.
        self.health_ns = self.joint_ns = 0
        self.active = False
        self.received_ns = 0
        self.arm = None
        self.at_rest = False
        self.arm_issue = 'Waiting for NERO'
        self.motor_status = None
        self.g2_motor = None
        self.g2_motor_at = self.driver_at = 0.
        self.driver_fault = ''
        self.recovery = None
        self.recovery_failed = False
        self.off_client = self.node.create_client(Trigger, '/airbot/gripper/confirm_off')
        self.node.create_subscription(UInt8, '/airbot/gripper/motor_status', self.g2_status, 1)
        self.cycle_active = False
        # A failed, reserved grasp may be released once, at the same stop.
        # This is never permission to move the arm or to claim a grasp.
        self.failed_pick_ns = 0
        self.node.create_service(SetBool, '/inspection/reserve_g2', self.reserve_cycle)
        self.running = False
        self.sent_ns = 0
        self.velocity = self.effort = None
        self.hold = HoldWindow()
        self.last_gap_ms = None
        self.stale_logged = False
        self.diagnostics = self.node.create_publisher(DiagnosticArray, DIAGNOSTICS, 1)
        self.tf = Buffer(node=self.node)
        self.listener = TransformListener(self.tf, self.node)
        self.node.create_subscription(JointState, '/feedback/joint_states', self.arm_state, 1)
        self.node.create_subscription(DiagnosticArray, '/feedback/arm_status', self.health, 1)
        self.node.create_subscription(DiagnosticArray, '/feedback/motor_status',
                                      lambda m: setattr(self, 'motor_status', m), qos_profile_sensor_data)
        self.node.create_subscription(GoalStatusArray,
            '/arm_controller/follow_joint_trajectory/_action/status', self.arm_goal,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.node.create_subscription(JointState, '/airbot/gripper/command_sent', self.on_sent, 1)
        self.busy = self.node.create_publisher(Bool, ACTIVE, 1)
        self.pose = QLabel('Waiting for base_link to tcp_link')
        self.details = QLabel('Waiting for feedback')
        self.telemetry = QLabel('Waiting for G2 measurements')
        self.hold_info = QLabel('Hold check idle')
        self.mode = QComboBox()
        self.mode.addItems(['Quick   /   close 5 mm, return to start',
                            f'Full   /   {GripStop.MANUAL_MIN_MM:g} mm → {GripStop.OPEN_MM:g} mm'])
        self.recover = QPushButton('빈손 G2 복구  ·  모터 OFF 확인만')
        self.recover.setEnabled(False)
        self.recover.clicked.connect(self.request_off)
        self.start = QPushButton('빈손 점검  ·  5 mm 닫고 시작 폭으로 열기')
        self.mode.currentIndexChanged.connect(lambda i: self.start.setText(
            '빈손 점검  ·  전체 범위 닫기 및 열기' if i else '빈손 점검  ·  5 mm 닫고 시작 폭으로 열기'))
        self.start.setEnabled(False)
        self.start.clicked.connect(self.begin)
        self.notice = QLabel('물체와 주변 간섭을 확인하세요. 팁 사이에 손을 넣지 마세요.')
        self.announced = 0.
        self.notice.setWordWrap(True)
        for i, widget in enumerate((self.pose, self.details, self.telemetry, self.hold_info,
                                    self.recover, self.mode, self.start, self.notice)):
            self.layout().insertWidget(i, widget)
        self.setMinimumWidth(440)
        self.joint_warning = QLabel()
        self.joint_warning.setStyleSheet('color: #ba440c; font-weight: bold')
        self.joint_warning.setWordWrap(True)
        self.joint_warning.hide()
        self.layout().insertWidget(0, self.joint_warning)
        self.trial_pub = self.node.create_publisher(JointState, GRIP_TRIAL, 1)
        self.node.create_subscription(JointState, GRIP_STATE, self.trial_result, 10)
        self.open_confirmed = False
        self.trial_ns = 0
        # A fixed command is not a verified load hold. Both driver readouts
        # expire on stale feedback and neither takes ownership of the panel.
        self.hold_seen_at = None
        self.hold_target = self.hold_output = None
        self.load_holding = False
        self.fixed_command = False
        self.reservation_ns = None
        self.external_closing = False
        self.enable_after_ns = 0
        self.grip_action = self.pressed_action = ''
        self.grip = GripButton('상태 확인 중')
        self.grip.setEnabled(False)
        self.grip.setMinimumHeight(58)
        self.grip.setStyleSheet('QPushButton { font-size: 19px; font-weight: bold; }'
                                'QPushButton:enabled { background: #11685d; color: white; border-radius: 6px; }'
                                'QPushButton:pressed { background: #084c46; }')
        self.grip.pressed.connect(self.remember_action)
        self.grip.clicked.connect(self.run_grip_action)
        self.layout().insertWidget(1, self.grip)
        self.grip_info = QLabel(f'수동 개도 {GripStop.MIN_EXCLUSIVE_MM:g} mm 초과 ~ {GripStop.OPEN_MM:g} mm · 접촉 +{GripStop.THRESHOLD:g} 초과 · 유지 목표 +{GripStop.HOLD_TARGET:g}')
        self.grip_info.setWordWrap(True)
        self.layout().insertWidget(2, self.grip_info)
        if not diagnostics:
            # Keep the base panel's live status, heartbeat and dedicated Disable G2.
            target_label = self.layout().itemAt(self.layout().indexOf(self.width)-1).widget()
            for widget in (self.pose, self.hold_info, self.mode, self.start, self.motor,
                           self.width, self.slider, target_label, self.feedback, self.connection):
                widget.hide()
            self.recover.hide()
            self.result.setWordWrap(True)
            self.status.setWordWrap(True)
            self.details.setStyleSheet('font-size: 15px; font-weight: bold')
            self.telemetry.setStyleSheet('font-size: 15px')
            self.resize(470, self.sizeHint().height())

    def next_grip_action(self, now):
        if self.closing:
            return '', '종료 중'
        if self.phase == 'trial_close':
            return 'cancel', '닫기 취소'
        if self.phase == 'trial_cancel':
            return '', '취소 확인 중'
        if self.phase == 'trial_open':
            return '', '개방 중'
        if self.phase or self.power_busy() or self.pending is not None or self.disable_pending:
            return '', '제어 응답 대기'
        if self.issue(now, manual=True):
            return '', '상태 확인 필요'
        if not self.active:
            if (self.owns_enable or self.g2_motor != 0 or not self.client.service_is_ready()
                    or self.arm_fields.get('ctrl_mode') != '1' or self.arm_fields.get('teach_status') != '0'):
                return '', '기동 대기'
            if not self.trial_connected():
                return '', '파지 제어 연결 대기'
            return 'enable', 'G2 켜기 · 현재 개도 유지'
        if not self.trial_ready(now):
            return '', '파지 제어 연결 대기'
        if self.open_confirmed:
            return 'close', f'그립 · 부하 +{GripStop.HOLD_TARGET:g} 유지'
        return 'open', f'열기 · {GripStop.OPEN_MM:g} mm'

    def remember_action(self):
        self.pressed_action = self.grip_action

    def run_grip_action(self):
        # A changing button label must never change the action under the hand.
        action, self.pressed_action = self.pressed_action, ''
        if not action or action != self.grip_action or action != self.next_grip_action(time.monotonic())[0]:
            return
        self.grip_action = ''
        self.grip.setEnabled(False)
        if action == 'enable':
            # Never queue motion after an enable, including after loss of power.
            self.open_confirmed = False
            self.grip_info.setText('G2 기동 요청 · 현재 폭 유지 · 개폐는 별도 입력')
            self.enable(True)
        elif action == 'open':
            self.open_for_grip()
        elif action == 'close':
            self.close_for_grip()
        elif action == 'cancel':
            self.cancel_grip()

    def trial_connected(self):
        return (self.trial_pub.get_subscription_count() >= 1
                and self.node.count_publishers(GRIP_STATE) == 1)

    def trial_ready(self, now):
        return (not self.phase and not self.closing and self.pending is None
                and self.active and self.owns_enable and not self.power_busy()
                and self.received_ns > self.enable_after_ns
                and not self.issue(now,manual=True) and self.trial_connected())

    def open_for_grip(self):
        now=time.monotonic()
        if not self.trial_ready(now):
            return
        self.failed_pick_ns = 0
        self.hold_seen_at = None
        self.load_holding = self.fixed_command = False
        self.open_confirmed=False
        self.busy.publish(Bool(data=True))
        self.step_to('trial_open',GripStop.OPEN_MM/1000,now)
        self.grip_info.setText('최대 개방 중 · 개방 확인 후 팔을 이동하세요.')

    def close_for_grip(self):
        now=time.monotonic()
        if not self.open_confirmed or not self.trial_ready(now):
            return
        self.open_confirmed=False
        if self.effort is None or self.effort>=GripStop.PRECLOSE_LIMIT:
            self.grip_info.setText('시작 전 부하 확인 필요 · 닫기 보류')
            return
        msg=JointState(name=['g2_joint'],effort=[GripStop.THRESHOLD])
        msg.header.stamp=self.node.get_clock().now().to_msg()
        self.trial_ns=Time.from_msg(msg.header.stamp).nanoseconds
        self.phase='trial_close'
        self.notice.setText(f'SDK 최초 접촉 +{GripStop.THRESHOLD:g} 초과 1회 · 유지 목표 +{GripStop.HOLD_TARGET:g} ({GripStop.TRIM_MIN:g}~{GripStop.HOLD_MAX:g}) · '
                            f'유지 중 +{GripStop.HOLD_MIN:g} 미만 {GripStop.LOW_SECONDS}초 지속 시 실패 · '
                            f'접촉 목표에서 최대 ±{GripStop.TRIM_MM:g} mm 보정')
        self.deadline=now+GripStop.OPEN_MM/1000/.005+2.
        self.busy.publish(Bool(data=True))
        self.trial_pub.publish(msg)
        self.grip_info.setText('닫기 요청 중 · 드라이버 응답 대기')

    def cancel_grip(self, reason='사용자 취소'):
        if self.phase!='trial_close':
            return
        msg=JointState(name=['g2_joint'])
        msg.header.stamp=self.node.get_clock().now().to_msg()
        self.phase='trial_cancel'
        self.deadline=time.monotonic()+2.
        self.trial_pub.publish(msg)
        self.grip_info.setText(str(reason or '사용자 취소')+' · 취소 응답 대기')

    def end_trial(self, text):
        self.phase=''
        self.busy.publish(Bool(data=False))
        self.grip_info.setText(text)

    def end_hold_display(self, reason):
        if self.hold_seen_at is not None:
            self.hold_seen_at = None
            self.grip_info.setText(reason+(' · 실물 지지 확인' if self.fixed_command else ' · 부하 유지 미확인'))
            self.load_holding = self.fixed_command = False
            self.notice.setText('실제 정지와 물체 지지 상태를 현장에서 확인하세요.')

    def hold_result(self, state, width, effort):
        # Replies carry the original request stamp, not a fresh CAN time.
        # A fault ends this readout until a new trial receives its own grip.
        if self.fixed_command:
            # Compare only the driver's echoed command. Contact can leave
            # the measured opening wider than this setpoint.
            if state == 'cancelled':
                self.end_hold_display('고정 개도 명령 종료')
            elif state in ('fault', 'hold_fault'):
                self.end_hold_display('G2 오류 · 고정 개도 명령 중단')
            elif state != 'fixed' or width != self.hold_target or effort is None:
                self.end_hold_display('고정 개도 응답 확인 필요')
            else:
                self.hold_seen_at = time.monotonic()
                self.grip_info.setText(f'파지 명령 완료 · 고정 개도 {width*1000:.2f} mm · 실물 지지 확인')
        elif state == 'hold_fault':
            self.end_hold_display('파지 확정 이력 · 유지 제어 중단 · 자동 재개 없음')
        elif state in ('fault', 'cancelled'):
            self.end_hold_display('G2 오류' if state == 'fault' else '부하 보정 취소')
        elif (state not in ('holding', 'adjusting', 'hold_pending') or not GripStop.valid_target(width)
              or abs(width-self.hold_target) > GripStop.TRIM_MM/1000+1e-12
              or not GripStop.valid_hold_report(state, effort)):
            self.end_hold_display('부하 유지 응답 확인 필요')
        else:
            self.hold_seen_at = time.monotonic()
            self.load_holding = state == 'holding'
            self.hold_output = width
            label = '부하 유지 중' if state == 'holding' else '부하 보정 중'
            if state == 'hold_pending':
                label = f'인양 보류 · 저부하 {GripStop.LOW_SECONDS}초 지속 시 실패'
            self.grip_info.setText(f'파지 확정 · {label} · {effort:+.2f} / 목표 +{GripStop.HOLD_TARGET:g} · 개도 목표 {width*1000:.2f} mm')

    def trial_result(self,msg):
        state=msg.name[0] if len(msg.name)==1 else ''
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        # A reserved camera pick has its own publisher. Observe one fresh
        # driver acknowledgement, without acquiring the manual button or
        # publishing a second request. Keep its ID after releasing the arm.
        if (self.cycle_active and self.reservation_ns is not None and self.active
                and state == 'closing' and stamp > max(self.reservation_ns, self.trial_ns)
                and 0 <= self.age(msg.header.stamp) <= .5 and self.trial_connected()):
            self.reservation_ns = self.hold_seen_at = None
            self.fixed_command = self.load_holding = False
            self.external_closing = True
            self.trial_ns = stamp
        if not self.trial_ns or stamp != self.trial_ns:
            return
        width=scalar(msg.position)
        effort=scalar(msg.effort)
        if self.hold_seen_at is not None:
            if (state == 'hold_fault' and not self.fixed_command and self.cycle_active and self.active and self.owns_enable
                    and self.at_rest and not self.running and not self.arm_issue):
                self.failed_pick_ns = stamp
            self.hold_result(state, width, effort)
            return
        external = self.external_closing
        if not external and self.phase not in ('trial_close', 'trial_cancel'):
            return
        # Contact may already be in the queue when Cancel is clicked. Keep
        # the panel busy until the driver confirms the stop or times out.
        if not external and self.phase == 'trial_cancel' and state in ('grip', 'holding', 'hold_pending'):
            return
        if external and state == 'closing':
            self.grip_info.setText('외부 집기 · 닫기 명령 전송 중')
            return
        if state in ('closing', 'adjusting'):
            if external or self.phase=='trial_close':
                label = '닫기 중' if state == 'closing' else '부하 보정 중'
                target = (f'+{GripStop.THRESHOLD:g} 초과 1회' if state == 'closing'
                          else f'목표 +{GripStop.HOLD_TARGET:g}')
                self.grip_info.setText(f'{label} · {target} · 파지 확인 대기')
            return
        if not external and state not in ('grip','miss','cancelled','fault','hold_fault','rejected'):
            self.cancel_grip('응답 형식 오류')
            return
        self.external_closing = False
        now = time.monotonic()
        ready = (self.active and self.live_feedback(now) and not self.motor_issue(now)
                 if external else self.phase == 'trial_close' and not self.issue(now, manual=True))
        if (external and state == 'fixed' and ready and not self.closing
                and GripStop.valid_target(width) and width < GripStop.OPEN_MM/1000 and effort is not None):
            self.fixed_command = True
            self.hold_target = self.hold_output = width
            self.hold_result(state, width, effort)
            self.notice.setText('인양 전에 양쪽 팁이 물체를 지지하는지 현장에서 확인하세요.')
            return
        if (state=='grip' and ready and not self.closing
                and GripStop.valid_target(width)
                and GripStop.contact(effort)):
            self.hold_seen_at = now
            self.load_holding = False
            self.hold_target = self.hold_output = width
            text=f'파지 확정 · 파지 신호 {effort:+.3f} · 부하 유지 응답 대기'
        elif state=='miss':
            text=f'+{GripStop.THRESHOLD:g} 초과 없음 · 추가 닫기 중단 · 파지 미확인'
        elif state=='hold_fault':
            text='G2 유지 제어 중단 · 파지 신호 미확인 · 자동 재개 없음'
        elif state=='cancelled':
            text='닫기 취소 · 파지 미확인'
        else:
            text='파지 미확인 · 장비 상태 점검 필요 ('+state+')'
        if not external and GripStop.valid_target(width):
            self.target=width
            self.display_width(width*1000)
        self.notice.setText('양쪽 접촉과 미끄러짐을 확인하세요. 물체를 내려놓은 다음 열기를 누르세요.'
                            if self.hold_seen_at is not None else '현장에서 실제 정지와 물체 지지 상태를 확인하세요.')
        if external:
            self.grip_info.setText(text)
        else:
            self.end_trial(text)

    def trial_step(self,now,issue):
        if self.phase=='trial_open':
            if issue or now>=self.deadline or self.closing:
                self.grip_info.setText('최대 개방 중단 · 상태 확인 필요')
                self.abort(issue or 'Opening timeout or panel closed')
            elif self.sent_ns and self.received_ns>self.sent_ns and (self.travel_seen or self.initial==self.target):
                # Keep the request stamp as a replay barrier. An earlier grip
                # report cannot restore pressure after a confirmed opening.
                self.hold_target = self.hold_output = self.hold_seen_at = None
                self.load_holding = self.external_closing = False
                self.failed_pick_ns = 0
                self.open_confirmed=True
                self.notice.setText('파지 상태 초기화 · 최대 개방 목표 전송 완료 · 실제 개방 확인 필요')
                self.end_trial('실제 개방 확인 후 물체 중심으로 이동하고, 팔이 멈추면 그립을 누르세요.')
        elif self.phase=='trial_close':
            if self.node.count_publishers(GRIP_STATE)!=1:
                issue='파지 제어 연결 이상'
            if issue or now>=self.deadline:
                self.cancel_grip(issue or '응답 시간 초과')
        elif self.phase=='trial_cancel' and now>=self.deadline:
            self.abort('G2 cancellation unconfirmed')
            self.grip_info.setText('취소 응답 미확인 · 장비 점검 필요')

    def g2_status(self, msg):
        self.g2_motor, self.g2_motor_at = msg.data, time.monotonic()
        if msg.data != 1:
            self.failed_pick_ns = 0

    def on_status(self, msg):
        super().on_status(msg)
        self.driver_at = time.monotonic()
        self.driver_fault = msg.data.partition('|')[2].strip()
        if self.driver_fault:
            self.failed_pick_ns = 0

    def width_warning(self, now):
        prefix = 'width outside 0-72 mm: '
        if now-self.driver_at > .25 or not self.driver_fault.startswith(prefix):
            return ''
        value = self.driver_fault[len(prefix):].partition('|')[0].strip()
        state = {0:'OFF', 1:'ON'}.get(self.g2_motor, '미확인') if now-self.g2_motor_at <= .25 else '미확인'
        return f'G2 모터 {state} · 실측 {value} · 0~72 mm 범위 이탈'

    def motor_issue(self, now):
        if self.recovery is not None:
            return 'G2 OFF 확인 중'
        if (now-self.g2_motor_at > .25 or now-self.driver_at > .25
                or self.g2_motor not in (0, 1)):
            return 'G2 모터 응답 미확인'
        if self.active != bool(self.g2_motor):
            return 'G2 제어 OFF · 모터 ON' if self.g2_motor else 'G2 제어 ON · 모터 OFF'
        if self.recovery_failed or self.driver_fault:
            return 'G2 오류 · 모터 상태 점검 필요'
        return ''

    def can_recover(self, now):
        if (self.phase or self.power_busy() or self.cycle_active or self.closing or self.running
                or self.pending is not None or self.active or self.owns_enable or self.recovery is not None
                or not self.off_client.service_is_ready() or not self.live_feedback(now)
                or now-self.g2_motor_at > .25 or now-self.driver_at > .25 or self.g2_motor not in (0, 1)
                or not (self.g2_motor or self.driver_fault or self.recovery_failed)
                or self.arm is None or now-self.joint_at > .25 or now-self.health_at > .3
                or not self.at_rest or self.arm_fields.get('err_status') != '0'
                or self.arm_fields.get('arm_status') not in ('0', '6')
                or (self.power and self.power.busy_goals)):
            return False
        motors = self.motor_status
        return (motors is not None and -.04 <= self.age(motors.header.stamp) <= .25
                and len(motors.status) == len(JOINTS) and {s.name for s in motors.status} == set(JOINTS)
                and all(s.level == DiagnosticStatus.OK for s in motors.status)
                and {s.message for s in motors.status} in ({'enabled'}, {'disabled'}))

    def request_off(self):
        if not self.can_recover(time.monotonic()):
            return
        self.recover.setEnabled(False)
        self.notice.setText('G2 OFF 응답 확인 중 · 자동 기동과 개폐 없음')
        self.recovery = self.off_client.call_async(Trigger.Request())
        self.recovery.add_done_callback(self.off_result)

    def off_result(self, future):
        self.recovery = None
        try:
            result = future.result()
            self.recovery_failed = not result.success
            self.request_result(result.message, failed=self.recovery_failed)
        except Exception as exc:
            self.recovery_failed = True
            self.request_result(str(exc), failed=True)
        if self.recovery_failed:
            self.notice.setText('G2 OFF 확인 실패 · 장비 점검 필요')
            return
        # Require fresh post-service telemetry and a separate operator click.
        self.g2_motor_at = self.driver_at = 0.
        self.finished = False
        self.mode.setCurrentIndex(0)
        self.notice.setText('G2 OFF 확인 · 원인 점검 후 G2 켜기를 누르세요. 개폐는 자동으로 시작되지 않습니다.')

    def reserve_cycle(self, request, response):
        # A reservation never enables or moves the hardware. The original
        # panel continues its heartbeat and the Disable button stays available.
        if request.data:
            issue = self.issue(time.monotonic(), manual=True)
            if (issue or self.phase or self.power_busy() or self.pending is not None or self.closing
                    or not self.active or not self.owns_enable):
                response.message = issue or 'G2 must be enabled, stationary and idle'
                return response
            self.failed_pick_ns = 0
        self.cycle_active = request.data
        self.reservation_ns = self.node.get_clock().now().nanoseconds if request.data else None
        if not request.data and self.external_closing:
            self.external_closing = False
            self.grip_info.setText('외부 파지 종료 · 파지 미확인 · 실제 정지와 물체 지지를 확인하세요.')
        self.open_confirmed=False
        if not request.data and self.live_feedback(time.monotonic()):
            self.display_width(self.measured*1000)
        response.success = True
        return response

    def power_busy(self):
        return self.power is not None and self.power.peer is not None and not self.power.panel_callback

    def enable(self, wanted):
        if not wanted:
            self.end_hold_display('G2 비활성 요청')
        if wanted and self.motor_issue(time.monotonic()):
            self.request_result('G2 모터 상태 확인 필요', failed=True)
            self.motor.blockSignals(True)
            self.motor.setChecked(False)
            self.motor.blockSignals(False)
            return
        if not wanted and self.power_busy():
            checking = self.power.stage == 'stroke'
            self.power.finish('BLOCK G2 비활성 요청으로 기동 중단')
            if checking:
                return  # The empty-stroke abort already requested disable.
        self.open_confirmed = False
        if wanted:
            self.enable_after_ns = self.node.get_clock().now().nanoseconds
        super().enable(wanted)

    def change_width(self, millimeters):
        if self.phase in ('trial_close','trial_cancel'):
            return
        if not self.cycle_active and not self.power_busy() and not self.motor_issue(time.monotonic()):
            if self.hold_seen_at is not None:
                if not (self.hold_output*1000 < millimeters <= GripStop.OPEN_MM):
                    self.display_width(self.hold_output*1000)
                    self.notice.setText('파지 명령 유지 중에는 추가로 닫을 수 없습니다. 양쪽 지지를 확인하세요.')
                    return
                # Keep the readout until the driver accepts a replacement.
                self.notice.setText('개방 요청 · 드라이버 응답 확인 중')
            self.open_confirmed=False
            super().change_width(millimeters)

    def arm_goal(self, msg):
        self.running = any(s.status in (1, 2, 3) for s in msg.status_list)
        if self.running:
            self.failed_pick_ns = 0
            self.hold.clear()

    def age(self, stamp):
        return (self.node.get_clock().now().nanoseconds - Time.from_msg(stamp).nanoseconds)*1e-9

    def health(self, msg):
        if not -.04 <= self.age(msg.header.stamp) <= .25 or len(msg.status) != 1:
            self.failed_pick_ns = 0
            self.at_rest = False
            self.arm_issue = 'NERO status unavailable'
            return
        s = msg.status[0]
        self.health_at = time.monotonic()
        self.health_ns = Time.from_msg(msg.header.stamp).nanoseconds
        # AGX MotionStatus.REACH_TARGET_POS_SUCCESSFULLY is reported as 0.
        data = {v.key: v.value for v in s.values}
        self.arm_fields = data
        self.at_rest = data.get('motion_status') == '0'
        normal = (s.level == DiagnosticStatus.OK and data.get('arm_status') == '0'
                  and data.get('err_status') == '0')
        self.arm_issue = '' if normal else (s.message or 'Check NERO')
        if not self.at_rest or not normal:
            self.failed_pick_ns = 0
        if data.get('arm_status') == '6' and data.get('err_status') == '0':
            self.arm_issue = 'NERO brakes on | Enable NERO first'

    def arm_state(self, msg):
        if not -.04 <= self.age(msg.header.stamp) <= .25:
            return
        positions = dict(zip(msg.name, msg.position))
        q = tuple(positions.get(j, math.nan) for j in JOINTS)
        if not all(map(math.isfinite, q)):
            self.arm = None
            return
        self.arm, self.joint_at = q, time.monotonic()
        self.joint_ns = Time.from_msg(msg.header.stamp).nanoseconds

    def on_sent(self, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp > self.trial_ns:
            self.failed_pick_ns = 0
            self.end_hold_display('새 개도 명령 수신')
        if self.open_confirmed and stamp>self.sent_ns:
            self.open_confirmed=False
        if (self.phase in ('close', 'open', 'trial_open') and stamp > self.command_ns
                and list(msg.name) == ['g2_joint'] and list(msg.position) == [self.target]):
            self.sent_ns = stamp
        elif (self.power_busy() and self.power.stage == 'stroke'
              and stamp > self.command_ns):
            self.stroke_error = '다른 G2 개도 명령 감지'

    def on_enabled(self, msg):
        if msg.data != self.active:
            self.failed_pick_ns = 0
            self.hold_seen_at = None
            self.fixed_command = self.load_holding = False
            self.reservation_ns = None
            self.external_closing = False
            self.open_confirmed=False
            self.pressed_action = ''
            if not msg.data:
                text = 'G2 비활성 · 이전 파지 결과로 이동하지 마세요.'
                if self.phase.startswith('trial_'):
                    self.trial_ns = self.sent_ns = 0
                    self.end_trial(text)
                else:
                    self.grip_info.setText(text)
                self.notice.setText('원인과 물체 지지 상태를 확인하세요. 이전 동작은 재개되지 않습니다.')
            elif not self.phase:
                self.grip_info.setText('G2 활성 · 실제 개도와 주변 간섭을 확인하세요.')
                self.notice.setText('물체를 내려놓은 뒤 열기를 누르세요. 팁 사이에 손을 넣지 마세요.')
            self.hold.clear()
            self.last_gap_ms = None
            if not msg.data and self.running:
                self.node.get_logger().warning('G2 enable lost during NERO trajectory')
        self.active = msg.data
        self.active_at = time.monotonic()
        super().on_enabled(msg)

    def on_state(self, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if (stamp <= self.received_ns or not -.04 <= self.age(msg.header.stamp) < (.1 if self.active else .35)
                or list(msg.name) != ['g2_joint'] or len(msg.position) != 1
                or not 0 <= msg.position[0] <= .072):
            return
        super().on_state(msg)
        if self.received_ns:
            self.last_gap_ms = (stamp-self.received_ns)*1e-6
        self.received_ns = stamp
        self.raw_at = time.monotonic()
        self.velocity, self.effort = scalar(msg.velocity), scalar(msg.effort)
        if self.power_busy() and self.power.stage == 'stroke' and (
                self.effort is None or self.effort >= GripStop.EMPTY_STROKE_LIMIT):
            self.stroke_error = 'G2 빈손 부하 확인 필요'
        if self.can_observe_hold(self.raw_at):
            self.hold.observe(stamp, self.measured)
        else:
            self.hold.clear()
        if self.phase in ('close', 'open', 'trial_open') and self.target is not None:
            if self.measured != self.last_position:
                self.last_change, self.last_position = self.raw_at, self.measured
            if (self.target-self.initial)*(self.measured-self.initial) > 0:
                self.travel_seen = True

    def can_observe_hold(self, now):
        return (self.active and self.owns_enable and self.pending is None and not self.phase
                and not self.closing and not self.issue(now, manual=True))

    def update_feedback(self, now, publish):
        # The integrated driver stamps JointState with host CAN receipt time.
        # These gaps are between *delivered* samples, not a raw CAN loss count.
        age = (self.node.get_clock().now().nanoseconds-self.received_ns)*1e-6
        live = self.live_feedback(now)
        stale = self.active and not live
        if stale and not self.stale_logged:
            self.node.get_logger().warning(
                f'G2 feedback stale   /   age {age:.1f} ms   /   NERO trajectory {self.running}')
        self.stale_logged = stale
        h = self.hold
        if not live or not self.can_observe_hold(now):
            h.clear()
        if live:
            speed = '--' if self.velocity is None else f'{self.velocity*1000:+.2f}'
            load = '--' if self.effort is None else f'{self.effort:+.3f}'
            self.telemetry.setText(f'부하 {load}   |   속도 {speed} mm/s   |   수신 후 {age:.0f} ms')
        elif self.width_warning(now):
            self.telemetry.setText(self.width_warning(now))
            self.status.setText('개도 범위 이탈 · 구동 중단 · 영점과 기구 점검 필요')
        else:
            self.telemetry.setText('G2 feedback missing or stale')
        if not live:
            self.feedback.setText('Measured opening: -- mm')
        if h.count:
            state = f'Observed {(h.last-h.start)*1e-9:.1f} s'
            self.hold_info.setText(f'{state}   |   Spread {h.spread_mm:.2f} mm   |   Max gap {h.max_gap*1e-6:.0f} ms')
        else:
            self.hold_info.setText('Hold check idle   |   Requires enabled G2 and stationary NERO')
        if not publish:
            return
        report = DiagnosticArray()
        report.header.stamp = self.node.get_clock().now().to_msg()
        fields = {'sample_ns': self.received_ns, 'age_ms': round(age, 2) if self.received_ns else None,
                  'nero_trajectory': self.running,
                  'enabled': self.active if now-self.active_at <= .25 else None,
                  'hold_samples': h.count,
                  'hold_max_gap_ms': round(h.max_gap*1e-6, 2) if h.count > 1 else None,
                  'hold_spread_mm': round(h.spread_mm, 3) if h.count else None}
        if live:
            fields.update(width_mm=round(self.measured*1000, 3), sample_gap_ms=self.last_gap_ms,
                          speed_mm_s=None if self.velocity is None else self.velocity*1000,
                          sdk_effort=self.effort)
        report.status = [DiagnosticStatus(
            name='NERO/G2 feedback', hardware_id='g2_joint',
            level=DiagnosticStatus.OK if live else DiagnosticStatus.STALE,
            message=self.hold_info.text() if live else self.telemetry.text(),
            values=[KeyValue(key=k, value=str(v)) for k, v in fields.items() if v is not None])]
        self.diagnostics.publish(report)

    def issue(self, now, *, manual=False):
        if self.cycle_active:
            return 'One cycle in progress'
        if self.running:
            return 'Arm trajectory active'
        if self.power and self.power.busy_goals:
            return 'MoveIt in progress'
        if self.power and self.power.range_warning():
            return 'NERO joint outside limits'
        if now-self.health_at > .3 or now-self.joint_at > .25:
            return 'Waiting for fresh NERO data'
        if self.arm_issue:
            return self.arm_issue
        motors = self.motor_status
        if motors is None or not -.04 <= self.age(motors.header.stamp) <= .25:
            return 'Waiting for NERO motor feedback'
        enabled = {s.name for s in motors.status if s.level == DiagnosticStatus.OK and s.message == 'enabled'}
        if len(motors.status) != len(JOINTS) or enabled != set(JOINTS):
            return f'NERO motors {len(enabled)}/7 | G2 locked'
        if self.arm is None or not self.at_rest:
            return 'NERO must be stationary'
        if not self.live_feedback(now, enabling=self.phase == 'enable'):
            return 'Waiting for fresh G2 data'
        if self.phase != 'enable' and self.motor_issue(now):
            return self.motor_issue(now)
        if self.phase and self.phase != 'enable' and (
                not self.active or not self.owns_enable or now-self.raw_at > .12):
            return 'G2 lost enable or feedback'
        if not self.phase and self.active and not self.owns_enable:
            return 'G2 controlled elsewhere'
        if not manual and not self.phase and self.check_targets() is None:
            return f'Quick 점검 시작 폭은 {GripStop.MANUAL_MIN_MM+5:g}~{GripStop.OPEN_MM:g} mm입니다.'
        return ''

    def check_targets(self):
        if self.mode.currentIndex() != 0:
            return GripStop.MANUAL_MIN_MM/1000, GripStop.OPEN_MM/1000
        # Quick must return to the starting width. Check the displayed
        # resolution before subtracting 5 mm to avoid a rounded 3.0 mm goal.
        if not GripStop.valid_target(self.measured):
            return None
        ticks = round(self.measured*10000)
        if ticks-50 < round(GripStop.MANUAL_MIN_MM*10):
            return None
        return (ticks-50)/10000, ticks/10000

    def live_feedback(self, now, *, enabling=False):
        age = (self.node.get_clock().now().nanoseconds-self.received_ns)*1e-9
        return (not self.width_warning(now) and self.received_ns > 0 and self.fresh() and now-self.active_at <= .25
                and -.04 <= age <= (.1 if self.active and not enabling else .35))

    def begin(self):
        now = time.monotonic()
        if (self.phase or self.power_busy() or self.finished or self.pending or self.closing or
                self.issue(now) or not self.client.service_is_ready()):
            return
        self.begin_ns = self.node.get_clock().now().nanoseconds
        self.low, self.high = self.check_targets()
        self.phase, self.deadline = 'enable', now+2.
        self.busy.publish(Bool(data=True))
        self.start.setEnabled(False)
        self.mode.setEnabled(False)
        self.width.setEnabled(False)
        self.slider.setEnabled(False)
        self.notice.setText('Checking enable at measured opening...')
        if not self.owns_enable:
            self.enable(True)

    def step_to(self, phase, value, now, *, startup=False):
        self.phase, self.sent_ns = phase, 0
        self.initial = self.measured
        self.travel_seen = False
        self.command_ns = self.node.get_clock().now().nanoseconds
        self.deadline = now + abs(value-self.measured)/.005 + 2.
        self.last_change, self.last_position = now, self.measured
        self.notice.setText('개방 중 · 손과 주변 물체를 확인하세요.' if phase == 'trial_open'
                            else f'Check   /   {phase} to {value*1000:.1f} mm')
        if startup:
            # Only the panel owning this active socket check may send the two
            # predefined goals. Manual width controls remain locked throughout.
            expected = {'close': GripStop.MANUAL_MIN_MM, 'open': GripStop.OPEN_MM}
            if (not self.power_busy() or self.power.stage != 'stroke' or
                    phase not in expected or value != expected[phase]/1000 or
                    not self.active or not self.owns_enable or self.pending or self.closing
                    or self.issue(now, manual=True) or self.hold_seen_at is not None):
                raise ValueError('G2 개폐 점검 권한 또는 상태 변경')
            super().change_width(expected[phase])
            if self.target != value:
                raise ValueError('G2 개도 명령 불일치')
        else:
            self.change_width(value*1000)

    def connection_check(self, now):
        """Full empty-jaw stroke, only after explicit connection approval."""
        if (not self.active or not self.owns_enable or self.phase or self.disable_pending
                or self.pending or self.issue(now, manual=True) or self.external_closing
                or self.hold_seen_at is not None or self.received_ns <= self.enable_after_ns
                or self.effort is None or self.effort >= GripStop.EMPTY_STROKE_LIMIT
                or self.measured <= GripStop.MANUAL_MIN_MM/1000):
            raise ValueError('G2 빈손·시작 개도·부하 또는 기동 상태 확인 필요')

    def start_connection_stroke(self, now):
        self.connection_check(now)
        self.open_confirmed = False
        self.stroke_error = ''
        self.busy.publish(Bool(data=True))
        self.step_to('close', GripStop.MANUAL_MIN_MM/1000, now, startup=True)

    def connection_step(self, now):
        issue = self.issue(now, manual=True)
        if (self.stroke_error or issue or self.phase not in ('close','open')
                or self.hold_seen_at is not None or self.external_closing):
            raise ValueError(self.stroke_error or issue or 'G2 개폐 상태 변경')
        if now >= self.deadline or now-self.last_change > .6:
            raise ValueError(f'G2 {self.phase} 목표 도달 미확인 · 실측 {self.measured*1000:.3f} mm')
        # command_sent is the final SDK setpoint, not an arrival report.
        if not (self.sent_ns and self.received_ns > self.sent_ns and self.travel_seen):
            return
        if self.phase == 'close' and self.measured <= GripStop.MANUAL_MIN_MM/1000:
            self.closed_mm = self.measured*1000
            self.step_to('open', GripStop.OPEN_MM/1000, now, startup=True)
        elif self.phase == 'open' and self.measured >= GripStop.OPEN_MM/1000:
            self.phase = ''
            self.busy.publish(Bool(data=False))
            text = f'G2 닫힘 {self.closed_mm:.2f} mm · 열림 {self.measured*1000:.2f} mm'
            self.notice.setText(text)
            self.grip_info.setText('빈손 점검 완료 · '+text)
            return text

    def abort(self, reason):
        self.phase = ''
        self.busy.publish(Bool(data=False))
        self.notice.setText('Stopped   /   '+reason)
        self.request_result('G2 check stopped: '+reason, failed=True)
        self.enable(False)

    def advance(self, now, issue):
        if issue or now >= self.deadline or self.closing:
            self.abort(issue or 'Timeout or panel closed')
        elif self.phase == 'enable':
            if self.pending is None and not self.owns_enable:
                self.abort('Enable failed or cancelled')
            elif (self.owns_enable and self.active and not self.motor_issue(now)
                  and self.received_ns > self.begin_ns
                  and self.live_feedback(now)):
                self.step_to('close', self.low, now)
        elif (self.sent_ns and self.received_ns > self.sent_ns
              and (self.travel_seen or self.target == self.initial)):
            if self.phase == 'close':
                self.step_to('open', self.high, now)
            else:
                self.finished, self.phase = True, ''
                self.busy.publish(Bool(data=False))
                self.notice.setText('Commands sent. Check the measured opening.')
                self.request_result('G2 close/open commands sent. Verify physical travel.')
        elif now-self.last_change > .6:
            self.abort('No measured travel')

    def update_pose(self):
        try:
            tf = self.tf.lookup_transform('base_link', 'tcp_link', Time())
            if not -.04 <= self.age(tf.header.stamp) <= .5:
                self.pose.setText('TCP pose stale')
                return
            p, q = tf.transform.translation, tf.transform.rotation
            self.pose.setText(f'TCP xyz mm   {1000*p.x:.1f}   {1000*p.y:.1f}   {1000*p.z:.1f}\n'
                              f'Quaternion   {q.x:.3f}   {q.y:.3f}   {q.z:.3f}   {q.w:.3f}')
        except TransformException:
            self.pose.setText('TCP pose unavailable')

    def poll(self):
        # Joint feedback, diagnostics and TF run in addition to the normal G2 streams.
        for _ in range(12):
            if rclpy.ok() and not self.closing:
                rclpy.spin_once(self.node, timeout_sec=0.)
        super().poll()
        if not rclpy.ok() or self.closing:
            return
        now = time.monotonic()
        if self.power is not None:
            self.power.poll(now)
            warning = self.power.range_warning() if now-self.joint_at <= .25 else ''
            self.joint_warning.setText(warning)
            self.joint_warning.setVisible(bool(warning))
        issue = self.issue(now)
        if self.hold_seen_at is not None:
            if not self.live_feedback(now) or self.motor_issue(now) or not self.trial_connected():
                self.end_hold_display('G2 상태 또는 통신 이상')
            elif now-self.hold_seen_at > .25:
                self.end_hold_display('고정 개도 응답 지연' if self.fixed_command else '부하 유지 응답 지연')
        recoverable = self.can_recover(now)
        self.recover.setEnabled(recoverable)
        if not self.show_diagnostics:
            self.recover.setVisible(recoverable or self.recovery is not None)
        # Manual activation and width edits must not bypass the arm interlock.
        # Always leave disable available to an operator who enabled the motor.
        if self.issue(now, manual=True) or self.power_busy():
            if not self.owns_enable:
                self.motor.setEnabled(False)
            self.width.setEnabled(False)
            self.slider.setEnabled(False)
        self.update_pose()
        info = f'G2 {self.measured*1000:.2f} mm' if self.live_feedback(now) else 'G2 stale'
        display_issue = issue if self.show_diagnostics else self.issue(now, manual=True)
        self.details.setText(info+'  |  '+(display_issue or 'NERO 정지'))
        announce = now-self.announced > .1
        self.update_feedback(now, announce)
        if announce:
            self.busy.publish(Bool(data=bool(self.phase)))
            self.announced = now
        if self.phase:
            self.width.setEnabled(False)
            self.slider.setEnabled(False)
            if self.power_busy() and self.power.stage == 'stroke':
                pass  # PowerOn.poll owns this approved cycle, including disconnects.
            elif self.phase.startswith('trial_'):
                self.trial_step(now,issue)
            else:
                self.advance(now, issue)
        action, label = self.next_grip_action(now)
        if self.grip_action != action:
            self.pressed_action = ''
        self.grip_action = action
        self.grip.setText(label)
        self.grip.setEnabled(bool(self.grip_action))
        self.mode.setEnabled(not self.phase and not self.finished)
        self.start.setEnabled(not self.finished and not self.phase and not self.power_busy() and not issue
                              and self.pending is None and self.client.service_is_ready())


class Monitor(QWidget):
    """Read-only display for a running driver. No service calls or motor publishers."""
    def __init__(self, interface):
        import can
        super().__init__()
        self.node = Node('g2_measurement_view')
        self.bus = can.Bus(interface='socketcan', channel=interface, ignore_config=True,
                           can_filters=[{'can_id': 0x707, 'can_mask': 0x7ff, 'extended': False}])
        self.tf = Buffer(node=self.node)
        self.listener = TransformListener(self.tf, self.node)
        self.last_rx = self.last_stamp = self.last_arm = 0.
        self.rx_status = None
        self.count = 0
        self.width_mm = 0.
        self.node.create_subscription(JointState, '/airbot/gripper/joint_states', self.width_data, 1)
        self.node.create_subscription(DiagnosticArray, '/feedback/arm_status', self.arm_data, 1)
        self.setWindowTitle('NERO | G2 feedback')
        self.setStyleSheet('QWidget {background:#142434;color:#edf4fb;font:14px "DejaVu Sans";}'
                           'QLabel {padding:4px;}')
        self.setFixedWidth(424)
        layout = QVBoxLayout(self)
        title = QLabel('G2    /    Live feedback     •     Read only')
        title.setStyleSheet('font-weight:bold;color:#88ead4;font-size:16px;')
        self.pose, self.stroke, self.quality, self.arm = (QLabel() for _ in range(4))
        self.arm.setWordWrap(True)
        for w in [title, self.stroke, self.quality, self.pose, self.arm]:
            layout.addWidget(w)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.observe)
        self.timer.start(50)

    age = StartupPanel.age
    update_pose = StartupPanel.update_pose

    def width_data(self, msg):
        if list(msg.name)==['g2_joint'] and len(msg.position)==1 and 0 <= msg.position[0] <= .072:
            self.last_stamp = Time.from_msg(msg.header.stamp).nanoseconds*1e-9
            self.width_mm = msg.position[0]*1000

    def arm_data(self, msg):
        if msg.status and -.04 <= self.age(msg.header.stamp) <= .3:
            self.last_arm = time.monotonic()
            self.arm.setText(msg.status[0].message)
            self.arm.setStyleSheet('color:#88ead4' if 'arm_status=NORMAL(0x0), err_status=0' ==
                                   msg.status[0].message else 'color:#ffb56e')

    def observe(self):
        if not rclpy.ok():
            self.close()
            return
        for _ in range(24):
            rclpy.spin_once(self.node, timeout_sec=0.)
        for _ in range(64):
            m = self.bus.recv(0.)
            if m is None:
                break
            d = m.data
            if (m.is_remote_frame or m.is_error_frame or len(d)!=8 or d[0]&15!=7
                    or (d[:2]==bytes([7,0]) and d[2] in (0x33,0x55,0xaa))):
                continue
            self.last_rx, self.rx_status = m.timestamp, d[0] >> 4
            self.count += 1
        age = time.time()-self.last_rx
        limit = .1 if self.rx_status==1 else .35
        latest = (self.rx_status in (0,1) and 0 <= age <= limit and
                  0 <= time.time()-self.last_stamp <= limit)
        if latest:
            self.stroke.setText(f'G2   {self.width_mm:.2f} mm     |     Each jaw   {self.width_mm/2:.2f} mm')
            self.quality.setText(f"G2 motor {'ON' if self.rx_status else 'OFF'}   |   CAN {age*1000:.0f} ms   |   {self.count} replies")
        else:
            self.stroke.setText('G2 measurement unavailable')
            self.quality.setText('Waiting for fresh CAN and ROS feedback')
        if time.monotonic()-self.last_arm > .4:
            self.arm.setText('Arm status unavailable')
        self.update_pose()

    def closeEvent(self, event):
        self.timer.stop()
        self.bus.shutdown()
        event.accept()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--monitor', metavar='CAN', help='display only, no motor control')
    modes.add_argument('--standalone', action='store_true', help='G2 manual panel without NERO')
    modes.add_argument('--diagnostics', action='store_true', help='show manual width and empty-jaw checks')
    modes.add_argument('--headless', action='store_true', help='own enable and heartbeat for the single console')
    options = parser.parse_args()
    rclpy.init(args=[])
    app = QApplication([sys.argv[0]])
    if options.monitor:
        panel = Monitor(options.monitor)
    elif options.standalone:
        panel = LimitedPanel()
    else:
        from power_on import PowerOn
        panel = StartupPanel(diagnostics=options.diagnostics)
        panel.power = PowerOn(panel)
    if options.headless:
        app.setQuitOnLastWindowClosed(False)
    else:
        panel.show()
    try:
        app.exec_()
    finally:
        if isinstance(panel, StartupPanel):
            panel.power.close()
        panel.node.destroy_node()
        rclpy.try_shutdown()
