"""One manual G2 stroke at a time. NERO is monitored from received CAN frames only."""

import json
import os
from pathlib import Path
import sys
import time

import can
from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLabel, QPushButton
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import JointState
import yaml

from field_runtime import CONFIG, G2, G2_SENT, HERE, MAX_STROKE, dimension
from g2_effort import EffortWindow, GripStop
from g2_startup import base, scalar
from object_identity import MODELS

DIAMETER, HEIGHT = MODELS['C']['C2']
# Pilot raw samples only. Does not set any production threshold or classify a grasp.
SAMPLES = 5
ARM_IDS = {0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A9, *range(0x261, 0x268)}
RESULTS = Path('/trial-results/g2_trials.jsonl')


def gaps(cfg):
    zero = dimension(cfg, 'jaw_zero_gap_mm')
    width = DIAMETER / 1000
    targets = {'close': GripStop.stroke_for_gap(width - dimension(cfg, 'close_inset_mm'), zero),
               'open': GripStop.stroke_for_gap(width + dimension(cfg, 'open_margin_mm'), zero)}
    if not targets['close'] < width-zero < targets['open']:
        raise ValueError('실제 팁과 원기둥 치수, 개도 설정을 확인하세요.')
    return zero, targets


class ArmMonitor:
    """Same status, motor and joint freshness checks as the field panel, no arm driver."""
    def __init__(self, bus):
        self.bus = bus
        self.latest = {}

    def issue(self):
        # CAN reception time, not GUI processing time, guards against stale queues.
        try:
            for _ in range(256):
                frame = self.bus.recv(timeout=0)
                if frame is None:
                    break
                if (frame.arbitration_id in ARM_IDS and frame.is_rx and not frame.is_fd
                        and not frame.is_extended_id and not frame.is_error_frame
                        and not frame.is_remote_frame and frame.dlc == len(frame.data) == 8):
                    self.latest[frame.arbitration_id] = frame
            else:
                return 'NERO 수신 지연'
        except (OSError, can.CanError):
            return 'NERO 수신 중단'
        now = time.time()
        if any(i not in self.latest or not 0 <= now-self.latest[i].timestamp <= .25 for i in ARM_IDS):
            return 'NERO 최신 7축 피드백 대기'
        s = self.latest[0x2A1].data
        if s[0] != 1 or s[1] or s[3] or s[4] or s[6] or s[7]:
            return f'NERO 상태 0x{s[1]:02X} · 제어 모드, 정지 및 오류 확인'
        if any(self.latest[i].data[5] != 0x40 for i in range(0x261, 0x268)):
            return 'NERO 7축 모터 상태 확인'
        return ''


class TrialPanel(base.Panel):
    """Keep the installed panel's enable/disable ownership and watchdog heartbeat."""
    def __init__(self, monitor, output=RESULTS):
        super().__init__()
        self.monitor, self.output = monitor, output
        self.zero, self.targets = gaps(yaml.safe_load(CONFIG.read_text()))
        self.active = False
        self.enabled_at = self.stamp = 0
        self.effort = self.stroke = self.record = None
        self.counts = dict(empty=0, contact=0, release=0)
        self.node.create_subscription(JointState, G2_SENT, self.on_sent, 1)
        self.setWindowTitle('G2 | 원기둥 부하 측정')
        self.setStyleSheet('QWidget {font: 15px "Noto Sans CJK KR";} QPushButton {padding:8px;}')
        self.setMinimumWidth(550)
        # Do not offer direct speed/width edits, automatic cycling or full closing.
        for widget in (self.width, self.slider, self.feedback, self.connection, self.status):
            widget.hide()
        for widget in self.findChildren(QLabel):
            if widget.text() == 'Target opening':
                widget.hide()
        self.motor.setText('G2 모터 켜기  ·  현재 폭 유지')
        self.stop = self.findChild(QPushButton)
        self.stop.setText('G2 모터 끄기  ·  잡는 힘 해제')
        self.stop.setStyleSheet('font-weight:bold;color:#922424;')
        self.header = QLabel(f'원기둥  Ø{DIAMETER} × {HEIGHT} mm    /    NERO 수신 전용')
        self.header.setStyleSheet('font-size:19px;font-weight:bold;')
        self.arm = QLabel()
        self.reading = QLabel('G2 피드백 대기')
        self.clear = QCheckBox('물체가 바닥에 지지되고 손과 주변 간섭이 없음을 확인했어')
        for i, widget in enumerate((self.header, self.arm, self.reading, self.clear)):
            self.layout().insertWidget(i, widget)
        self.note = QLabel('자동 반복과 팔 이동 없음. 모터를 켜기 전에 팁이 자유로운지 확인하세요.')
        self.note.setWordWrap(True)
        self.layout().addWidget(self.note)
        self.actions = {}
        row = QHBoxLayout()
        for key, name in [('close', '닫기'), ('open', '열기')]:
            gap = (self.targets[key]+self.zero)*1000
            button = QPushButton(f'{name} 1회   ·   팁 목표 {gap:g} mm')
            button.setEnabled(False)
            button.clicked.connect(lambda _, k=key: self.move_once(k))
            row.addWidget(button)
            self.actions[key] = button
        self.layout().addLayout(row)
        self.status_line = QLabel('새 측정 대기')
        self.status_line.setWordWrap(True)
        self.layout().addWidget(self.status_line)
        self.layout().addWidget(QLabel('실제로 본 결과만 선택하세요. 아래 버튼은 기록만 합니다.'))
        row = QHBoxLayout()
        self.labels = {}
        for key, name in [('contact','양쪽 접촉'), ('empty','빈손 닫기'), ('release','정상 놓기'), ('skip','제외')]:
            button = QPushButton(name)
            button.setEnabled(False)
            button.clicked.connect(lambda _, k=key: self.mark(k))
            row.addWidget(button)
            self.labels[key] = button
        self.layout().addLayout(row)
        self.total = QLabel('저장된 분류 없음')
        self.layout().addWidget(self.total)
        for button in self.findChildren(QPushButton):
            button.setFocusPolicy(Qt.NoFocus)
            button.setAutoDefault(False)
        self.motor.setFocusPolicy(Qt.NoFocus)
        self.clear.setFocusPolicy(Qt.NoFocus)

    def change_width(self, millimeters):
        # The only position command path is an explicit click in move_once.
        pass

    def on_enabled(self, msg):
        self.active, self.enabled_at = msg.data, time.monotonic()
        super().on_enabled(msg)

    def issue(self):
        blocked = self.monitor.issue()
        if blocked:
            return blocked
        if not self.clear.isChecked():
            return '현장 상태를 확인하세요.'
        if self.pending is not None or self.closing or not self.client.service_is_ready():
            return 'G2 응답 대기'
        if (self.node.count_publishers(G2) != 1 or self.node.count_publishers(G2_SENT) != 1
                or self.pub.get_subscription_count() != 1
                or self.node.count_publishers('/airbot/gripper/command') != 1):
            return 'G2 제어 연결 확인 · 중복 실행 금지'
        if self.active and not self.owns_enable:
            return '다른 제어기가 G2 사용 중'
        age = (self.node.get_clock().now().nanoseconds - self.stamp)*1e-9
        if (not self.fresh() or self.effort is None or time.monotonic()-self.enabled_at > .25
                or not 0 <= age <= (.1 if self.active else .35)):
            return 'G2 최신 측정 대기'
        return ''

    def enable(self, wanted):
        if wanted and (self.issue() or self.active or self.owns_enable):
            with QSignalBlocker(self.motor):
                self.motor.setChecked(False)
            return
        if not wanted:
            self.cancel_sample('G2 모터 끄기 요청')
        super().enable(wanted)

    def move_once(self, key):
        if self.stroke or self.issue() or not (self.active and self.owns_enable):
            return
        target = self.targets[key]
        if key == 'close' and self.measured+self.zero <= DIAMETER/1000:
            return
        if key == 'open' and self.measured >= target:
            return
        msg = JointState(name=['g2_joint'], position=[target])
        now = self.node.get_clock().now()
        msg.header.stamp = now.to_msg()
        self.record = None
        self.stroke = dict(action=key, requested_ns=now.nanoseconds, command_m=target,
                           initial_m=self.measured, zero_m=self.zero, diameter_mm=DIAMETER,
                           height_mm=HEIGHT, readings=[])
        self.window = EffortWindow(SAMPLES)
        self.target = target
        self.pub.publish(msg)
        for button in self.actions.values():
            button.setEnabled(False)
        self.status_line.setText('최종 명령 전송과 새 부하 측정 대기')
        print('G2 OPERATOR', key, target, flush=True)

    def cancel_sample(self, reason):
        if self.stroke:
            self.stroke = None
            self.status_line.setText('측정 무효 · '+reason)

    def on_sent(self, msg):
        if not self.stroke:
            return
        sent = Time.from_msg(msg.header.stamp).nanoseconds
        if sent <= self.stroke['requested_ns']:
            return
        if ('sent_ns' in self.stroke or list(msg.name) != ['g2_joint']
                or list(msg.position) != [self.stroke['command_m']]):
            self.cancel_sample('다른 G2 명령 감지')
            return
        self.stroke['sent_ns'] = sent

    def save(self, data):
        line = json.dumps(data, ensure_ascii=False, allow_nan=False)
        try:
            with self.output.open('a', encoding='utf-8') as out:
                out.write(line+'\n')
        except OSError as e:
            self.status_line.setText(f'저장 실패 · {e}')
            return False
        print('G2 TRIAL', line, flush=True)
        return True

    def on_state(self, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        width, load = scalar(msg.position), scalar(msg.effort)
        if stamp <= self.stamp:
            return
        if (list(msg.name) != ['g2_joint'] or width is None or not 0 <= width <= MAX_STROKE
                or load is None):
            self.effort = None
            self.cancel_sample('잘못된 G2 피드백')
            return
        self.stamp, self.effort = stamp, load
        super().on_state(msg)
        if not self.stroke or 'sent_ns' not in self.stroke or stamp <= self.stroke['sent_ns']:
            return
        if self.issue() or not (self.active and self.owns_enable):
            self.cancel_sample('팔 또는 그리퍼 상태 확인 필요')
            return
        self.stroke['readings'].append(dict(stamp_ns=stamp, stroke_m=width, effort=load))
        median = self.window.feed(self.stroke['sent_ns'], stamp, msg.effort)
        if median is None:
            return
        data, self.stroke = dict(self.stroke, median=median), None
        if self.save(data):
            self.record = data
            self.status_line.setText(f'부하 중앙값 {median:+.5f}   ·   {SAMPLES}개 저장   ·   실물 결과 선택')

    def mark(self, label):
        if not self.record or not self.valid_label(label):
            return
        if not self.save(dict(sent_ns=self.record['sent_ns'], label=label)):
            return
        self.record = None
        if label in self.counts:
            self.counts[label] += 1
        self.total.setText('이번 시험    양쪽 접촉 {contact}    빈손 닫기 {empty}    정상 놓기 {release}'.format(**self.counts))
        self.status_line.setText('결과 기록 완료 · '+self.labels[label].text())

    def valid_label(self, label):
        if not self.record:
            return False
        return label == 'skip' or (label in ('contact', 'empty') if self.record['action']=='close' else label=='release')

    def poll(self):
        super().poll()
        if self.closing or not rclpy.ok():
            return
        issue = self.issue()
        ready = not issue and self.active and self.owns_enable
        if self.stroke and (not ready or time.time_ns()-self.stroke['requested_ns'] > 18_000_000_000):
            self.cancel_sample(issue or '피드백 또는 전송 확인 불가')
            if self.owns_enable:
                self.enable(False)
        self.arm.setText(self.monitor.issue() or 'NERO 정상 · 정지 · 7축 수신 중')
        self.motor.setEnabled(self.pending is None and (self.owns_enable or not issue))
        self.clear.setEnabled(not self.owns_enable and not self.active and self.pending is None)
        self.note.setText(issue or ('동작마다 한 번만 누르세요. 기록 전 다음 동작을 하면 이전 측정은 미분류로 남습니다.'
                                    if ready else '팁이 물체에 걸리지 않은 상태에서 G2 모터를 켜세요.'))
        if self.effort is not None and self.fresh():
            self.reading.setText(f'G2 {"ON" if self.active else "OFF"}   ·   팁 간격 {(self.measured+self.zero)*1000:.2f} mm'
                                 f'   ·   부하 {self.effort:+.4f}')
        else:
            self.reading.setText('G2 피드백 대기')
        idle = ready and not self.stroke
        self.actions['close'].setEnabled(bool(idle and self.measured+self.zero > DIAMETER/1000 and
                                              self.target != self.targets['close']))
        self.actions['open'].setEnabled(bool(idle and self.measured < self.targets['open'] and
                                             self.target != self.targets['open']))
        for k, button in self.labels.items():
            button.setEnabled(self.valid_label(k))


def arm_bus(channel):
    filters = [dict(can_id=i, can_mask=0x7ff, extended=False) for i in ARM_IDS]
    return can.Bus(interface='socketcan', channel=channel, ignore_config=True, can_filters=filters)


def panel_main(channel):
    rclpy.init(args=[])
    app = QApplication([sys.argv[0]])
    with arm_bus(channel) as bus:
        panel = TrialPanel(ArmMonitor(bus))
        panel.show()
        try:
            return app.exec_()
        finally:
            panel.node.destroy_node()
            rclpy.try_shutdown()


def launch_trial(arm, jaw):
    from field_runtime import check_existing, require_can_interface, launch_all, ExecuteProcess
    from g2_can_bridge import verify_g2
    if arm == jaw:
        raise ValueError('G2 전용 CAN 필요')
    for dev, serial in ((arm,'SET_NERO_CAN_USB_SERIAL'), (jaw,'SET_G2_CAN_USB_SERIAL')):
        require_can_interface(dev)
        if (Path('/sys/class/net') / dev / 'device/../serial').read_text().strip() != serial:
            raise RuntimeError('CAN 역할 변경 · 재확인 필요')
    binary = HERE/'build'/'gripper_node'
    if not os.access(binary, os.X_OK) or not os.access(RESULTS.parent, os.W_OK):
        raise RuntimeError('G2 드라이버 또는 기록 위치 확인 필요')
    gaps(yaml.safe_load(CONFIG.read_text()))
    check_existing({'/airbot_g2_control', '/airbot_g2_panel', '/agx_arm_ctrl_single_node',
                    '/controller_manager', '/move_group', '/control_gate'})
    with arm_bus(arm) as bus:
        monitor = ArmMonitor(bus)
        time.sleep(.1)
        issue = monitor.issue()
        if issue:
            raise RuntimeError(issue)
    with can.Bus(interface='socketcan', channel=jaw, ignore_config=True) as bus:
        verify_g2(bus, 7, 0x707)
    commands = [ExecuteProcess(cmd=[str(binary), '--ros-args', '-p', f'can_interface:={jaw}'], cwd='/tmp', output='screen'),
                ExecuteProcess(cmd=[sys.executable, '-u', __file__, '--panel', arm], output='screen')]
    return launch_all(commands, commands)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('run_field.sh g2-trial')
    if sys.argv[1] == '--panel':
        sys.exit(panel_main(sys.argv[2]))
    sys.exit(launch_trial(*sys.argv[1:]))
