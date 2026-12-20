"""Operator-reviewed D435i / NERO alignment and staged vertical pickup."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import tempfile
from threading import Thread
import time

import cv2
import torch
import yaml
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

import grasp_preview as gp
from grasp_window import STYLE, MINT, FAINT, RED, GOLD, label, button, overlay
from hover_camera import PrintedFloor, Watch, capture, check_camera, lock_sheet
from hover_target import PROFILE, hover_transform, propose
from hover_tf import CameraTF
from pick_geometry import geometry
from g2_effort import GRIP_STATE, GripStop
from field_batch_config import require_teach
from teach_keys import TeachKeys


# Each prompt consumes exactly one reply. Only arm moves emit "started".
STEPS = {'home': ('home', 'started'), 'hover': ('execute', 'started', 'save'),
         'open': ('open',),
         'pick': ('open', 'execute', 'started', 'down', 'started', 'grip', 'lift', 'started')}
OPEN_SIGNATURE = 'G2 71'


class Confirm(W.QCheckBox):
    """Keep the tick visible with dark desktop themes and a bright indicator."""
    def hitButton(self, point):
        return self.rect().contains(point)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            opt = W.QStyleOptionButton()
            self.initStyleOption(opt)
            rect = self.style().subElementRect(W.QStyle.SE_CheckBoxIndicator, opt, self)
            pen = G.QPainter(self)
            pen.setRenderHint(G.QPainter.Antialiasing)
            pen.setPen(G.QPen(G.QColor('#092f35'), 3, C.Qt.SolidLine, C.Qt.RoundCap, C.Qt.RoundJoin))
            pen.translate(rect.center())
            pen.drawPolyline(G.QPolygon([C.QPoint(-6, 0), C.QPoint(-1, 5), C.QPoint(7, -5)]))
            pen.end()


def probe():
    """Read the existing panel. No launch, enable, HOME or gripper action."""
    try:
        s = subprocess.run([gp.FIELD/'start_nero.sh', '--status'], text=True, timeout=10,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = s.stdout.strip().splitlines()
        return (s.returncode == 0 and any(x.startswith('OK NERO 7/7 · G2 ON ·') for x in lines),
                lines[-1] if lines else '기동 응답 없음')
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


class Window(W.QWidget):
    home_completed = C.pyqtSignal()

    def __init__(self, stream, tf, net, cfg):
        super().__init__()
        self.stream, self.tf, self.net, self.cfg = stream, tf, net, cfg
        self.floor = PrintedFloor(yaml.safe_load(PROFILE.read_text()))
        self.zone = self.request = self.process = self.task = None
        self.g2_status = self.g2_width = self.g2_driver = None
        self.g2_trial = None
        self.grip_sent_ns = self.fixed_trial_ns = 0
        self.grip_hit = None  # First hit in this trial, independent of live hold permission.
        self.g2_load = None
        self.open_ack_ns = 0
        self.mode, self.step, self.pick_goal = 'hover', 0, None
        self.pick_signature = self.bottom_z = None
        self.keys = None
        self.teaching = False
        self.teach_tokens = set()
        self.teach_next = None
        self.cancel_warning = ''
        self.allowed = False
        self.home_signature = 'HOME '+json.dumps(cfg['home_deg'], separators=(',', ':'))
        self.tmp = self.watch = self.target = None
        self.phase = 'idle'
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.checkup = self.pool.submit(probe) if not getattr(self, 'console_mode', False) else None
        self.setWindowTitle('NERO  |  D435i · MoveIt 상공 정렬 및 집기')
        self.setStyleSheet(STYLE+"""
            QPushButton:checked {color:#77f4d6;background:#153e40;border:2px solid #62dfc5}
            QPushButton#go:enabled {background:#faab66;color:#1c2328;font-weight:bold}
            QPushButton:disabled {background:#172537;color:#79899e;border-color:#243447}
            QCheckBox {spacing:8px}
            QCheckBox::indicator {width:19px;height:19px;border-radius:4px;border:2px solid #75c1fc;background:#f8fcff}
            QCheckBox::indicator:checked {background:#77f4d6;border-color:#12baa4}
            QCheckBox::indicator:disabled {background:#253c54;border-color:#829ab1}
            QCheckBox#approve {padding:6px 10px;border:2px solid #536981;border-radius:7px;color:#b3c5da}
            QCheckBox#approve:enabled {border-color:#ffcc56;background:#413522;color:#fff3bf;font-weight:bold}
            QCheckBox#approve:checked {border-color:#77f4d6;background:#153e40;color:#cefff2}
            QCheckBox#approve::indicator {width:24px;height:24px}
            QCheckBox#approve::indicator:unchecked:enabled {border-color:#ffcc56;background:white}
        """)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(8)
        heading = W.QHBoxLayout()
        heading.addWidget(label('NERO   /   집기', 21, MINT, True))
        self.live = label('연결 확인 중', 14, GOLD, True)
        heading.addStretch()
        self.gripper = label('G2 수신 대기', 13, GOLD)
        heading.addWidget(self.gripper)
        heading.addSpacing(12)
        heading.addWidget(self.live)
        layout.addLayout(heading)
        options = W.QHBoxLayout()
        dx, dy, dz = cfg['d435i_offset_mm']
        self.summary = label(f'D435i  ·  X {dx:+g}  Y {dy:+g}  Z {dz:+g} mm  ·  상공 100 mm  ·  G2 71 mm', 14, FAINT)
        self.teach = button('④ 위치 찾기', self.begin_teach)
        self.teach.setStyleSheet('QPushButton {padding:2px 12px} '
                                'QPushButton:enabled {background:#8bd4ff;color:#102539}')
        self.teach.setToolTip('④ 세운 지름 72 × 높이 110 mm 원기둥 · 경로 검토 후 인양해 촬영점과 받침 중심 기록')
        options.addWidget(self.summary)
        options.addStretch()
        options.addWidget(self.teach)
        layout.addLayout(options)
        row = W.QHBoxLayout()
        self.cards, self.views = {}, {}
        self.group = W.QButtonGroup(self)
        for z, name in ((2, '②  위쪽'), (4, '④  아래쪽')):
            col = W.QVBoxLayout()
            view = self.views[z] = label('새 영상 대기')
            view.setAlignment(C.Qt.AlignCenter)
            view.setFixedSize(298, 194)
            view.setStyleSheet('background:#0a1119;border-radius:6px')
            card = self.cards[z] = button(name, lambda checked, zone=z: self.select(zone))
            card.setCheckable(True)
            self.group.addButton(card)
            col.addWidget(view, 0, C.Qt.AlignCenter)
            col.addWidget(card)
            row.addLayout(col)
        layout.addLayout(row)
        bar = W.QHBoxLayout()
        self.axis = Confirm('상공 정렬 시 파지 방향 포함')
        self.axis.setToolTip('상공 정렬 전용 선택입니다. 집기에서는 상자와 육각기둥의 파지 방향을 항상 맞춥니다.')
        self.plan = button('상공 경로 보기', self.begin)
        self.pick = button('집기 경로 보기', self.begin_pick)
        self.pick.setStyleSheet('QPushButton:enabled {background:#ffd184;color:#332413}')
        self.open_g2 = button('G2 71 mm 열기', self.begin_open)
        self.open_g2.setToolTip('팔 이동 없이 빈 그리퍼를 여는 절차입니다. 다음 화면에서 따로 확인하세요.')
        self.plan.setStyleSheet('QPushButton:enabled {background:#73e2c6;color:#092f35}')
        bar.addWidget(self.axis)
        bar.addStretch()
        self.home = button('홈 경로 보기', self.begin_home)
        self.home.setStyleSheet('QPushButton:enabled {color:#a7dcff;border-color:#63aae6}')
        bar.addWidget(self.home)
        bar.addWidget(self.open_g2)
        bar.addWidget(self.plan)
        bar.addWidget(self.pick)
        layout.addLayout(bar)
        frame = W.QFrame()
        frame.setObjectName('panel')
        detail = W.QVBoxLayout(frame)
        self.item = label('홈 경로를 보거나 ② 또는 ④를 선택하세요', 16, MINT, True)
        self.xyz = label('base_link   /   X  —      Y  —      Z  —    mm', 17, bold=True)
        self.note = label('상공 정렬은 물체 위에서 멈춥니다. 집기는 경로 검토 후 아래 노란 확인란으로 각 단계를 승인합니다.', 14, FAINT)
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(42)
        for v in (self.item, self.xyz, self.note):
            detail.addWidget(v)
        layout.addWidget(frame)
        self.health = label('제어창 상태 조회 중', 13, GOLD)
        self.health.setWordWrap(True)
        layout.addWidget(self.health)
        self.approve = Confirm('경로 또는 G2 준비가 끝나면 이곳에서 각 동작을 확인하세요.')
        self.approve.setObjectName('approve')
        self.approve.setCursor(C.Qt.PointingHandCursor)
        layout.addWidget(self.approve)
        controls = W.QHBoxLayout()
        self.go = button('확인 후 실행', self.execute)
        self.go.setObjectName('go')
        self.save = button('3    보정점 저장', self.save_point)
        self.cancel = button('계획 취소', self.discard)
        for obj in (self.go, self.save, self.cancel):
            controls.addWidget(obj)
        layout.addLayout(controls)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(120)
        self.log.setFixedHeight(78)
        layout.addWidget(self.log)
        self.log.appendPlainText(f'카메라 집기 · {GripStop.CAMERA_GAPS}. '
                                 '물체에 닿아 덜 닫혀도 인양 전 지지를 직접 확인하세요.')
        self.approve.toggled.connect(self.buttons)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(120)
        self.buttons()

    @property
    def homing(self):
        return self.mode == 'home'

    def buttons(self):
        idle = self.phase == 'idle'
        for b in [self.axis, *self.cards.values()]:
            b.setEnabled(idle)
        self.plan.setEnabled(idle and self.zone is not None and self.checkup is None)
        self.pick.setEnabled(self.plan.isEnabled())
        self.teach.setEnabled(self.zone == 4 and self.pick.isEnabled())
        self.home.setEnabled(idle and self.checkup is None)
        self.open_g2.setEnabled(self.home.isEnabled())
        ready = self.phase == 'review' and not self.lift_blocked()
        if self.phase == 'review' and not ready:
            self.approve.setChecked(False)
        self.approve.setEnabled(ready)
        self.go.setEnabled(ready and self.approve.isChecked())
        self.save.setVisible(self.mode == 'hover')
        self.save.setEnabled(self.phase == 'manual')
        self.cancel.setEnabled(self.phase in ('review', 'manual', 'plan', 'capture', 'sent', 'moving'))
        self.cancel.setText('저장 생략' if self.phase == 'manual' else
                            '이동 취소 요청' if self.phase in ('sent', 'moving') else '계획 취소')

    def status(self, text, color=FAINT):
        self.note.setText(text)
        self.note.setStyleSheet('color:'+color)
        self.buttons()

    def select(self, z):
        if self.phase == 'idle':
            self.zone = z
            self.item.setText(gp.ZONE[z]+'   새 관측 대기')
            self.xyz.setText('base_link   /   X  —      Y  —      Z  —    mm')
            if z == 4:
                self.status('하부 촬영점과 받침 중심을 기록하려면 위쪽 ‘④ 위치 찾기’를 누르세요. 세운 원기둥 지름 72 × 높이 110 mm 전용입니다.')
                return
            self.status('‘상공 경로 보기’는 정렬 전용입니다. 물체를 들려면 ‘집기 경로 보기’를 누르세요. 버튼을 누르면 다시 측정합니다.')

    def measure(self, z, axis, pick=False):
        self.tf.check()
        health = probe()
        video = capture(self.stream)
        row = self.net.estimate(video, zones=(z,))[z]
        track, obs = lock_sheet(video, row, self.floor, self.net.transform, source='live')
        center = obs['code'].startswith('C') if pick else not axis
        p = propose(obs, self.cfg, center_only=center, pick=pick)
        return health, row, video[-1][1], track, p

    def begin(self):
        self.begin_camera('hover')

    def begin_pick(self):
        self.begin_camera('pick')

    def begin_teach(self):
        self.buttons()
        if self.zone == 4 and self.teach.isEnabled():
            self.begin_camera('pick', teaching=True)

    def begin_camera(self, mode, *, teaching=False):
        if self.phase != 'idle' or not (self.pick if mode == 'pick' else self.plan).isEnabled():
            return
        if teaching:
            if mode != 'pick' or self.zone != 4:
                return
            try:
                require_teach(self.cfg)
            except ValueError as exc:
                lines = str(exc).splitlines()
                for line in lines:
                    self.log.appendPlainText(line)
                reason = lines[1].removeprefix('- ') if len(lines) > 1 else lines[0]
                self.status(f'위치 찾기 보류 · {reason}', GOLD)
                return
        self.teaching = teaching
        self.mode = mode
        self.approve.setChecked(False)
        self.select(self.zone)
        self.phase = 'capture'
        self.status(('④ 위치 찾기 · ' if teaching else '')+'제어 상태 확인 및 새 영상 15쌍 측정 중…', MINT)
        self.task = self.pool.submit(self.measure, self.zone, self.axis.isChecked(), mode == 'pick')

    def begin_open(self):
        if self.phase != 'idle' or not self.open_g2.isEnabled():
            return
        self.mode = 'open'
        self.phase = 'capture'
        self.item.setText('G2만 열기    /    팔 자세 유지')
        self.xyz.setText('목표 개도 71 mm    ·    팁 사이 거리 %.2f mm' % (71 + self.cfg['jaw_zero_gap_mm']))
        self.status('개방 전 기동 상태 확인 중…', MINT)
        self.task = self.pool.submit(probe)

    def launch_open(self, health):
        self.set_health(health)
        self.allowed = health[0]
        if not self.allowed:
            self.reset('개방 보류 · NERO 7축과 G2 기동 상태를 확인하세요.', GOLD)
            return
        self.phase = 'plan'
        self.status('현재 자세에서 G2 개방 준비 중…', MINT)
        self.log.appendPlainText('────   '+OPEN_SIGNATURE+'   ────')
        self.start_process(['open-gui'])

    def begin_home(self):
        if self.phase != 'idle' or not self.home.isEnabled():
            return
        self.mode = 'home'
        self.approve.setChecked(False)
        self.phase = 'capture'
        self.item.setText('NERO 홈    /    현재 그리퍼 개도 유지')
        self.xyz.setText('J1~7 (°)     '+'   '.join(f'{a:g}' for a in self.cfg['home_deg']))
        self.status('홈 기동 상태 확인 중…  칸 선택과 물체 인식은 사용하지 않습니다.', MINT)
        self.task = self.pool.submit(probe)

    def launch_home(self, health):
        self.set_health(health)
        self.allowed = health[0]
        if not self.allowed:
            self.reset('홈 이동 보류 · NERO 7축과 G2의 정상 기동을 먼저 확인하세요.', GOLD)
            return
        self.phase = 'plan'
        self.status('MoveIt 홈 경로와 상부 판 간섭 검사 중…', MINT)
        self.log.appendPlainText('────   '+self.home_signature+'   ────')
        self.start_process(['home-gui'])

    def set_health(self, health):
        ready, line = health
        if 'BLOCK 관절 범위 초과 · 7축 90.000°' in line:
            line = '제어창에서 7축 +90° 기동 차단 · 경로를 볼 때 상태 재확인'
        self.health.setText(('기동 점검 통과   ·   ' if ready else '경로 표시 전용   ·   ')+line)
        self.health.setStyleSheet('color:'+(MINT if ready else GOLD))

    def launch(self, health, row, image, track, target):
        self.set_health(health)
        self.tf.check()
        self.target = target
        z = target.zone
        if z != self.zone or target.observation['source'] != 'live':
            raise RuntimeError('선택과 실시간 관측이 다릅니다.')
        if self.mode == 'pick':
            if not health[0]:
                raise RuntimeError('집기 보류 · NERO 7축과 G2 기동 상태를 확인하세요.')
            self.pick_goal = geometry(target, self.cfg)
            GripStop.fixed_stroke(self.pick_goal.width_mm, self.cfg, family=self.pick_goal.family)
        source = (gp.FIELD/'field_setup.yaml').read_bytes()
        if yaml.safe_load(source) != self.cfg:
            raise RuntimeError('실측 설정이 바뀌었습니다. 창을 다시 여세요.')
        if self.teaching:
            if (z != 4 or not target.center_only or target.observation['code'] != 'C3'
                    or target.observation['posture'] != 'upright'):
                raise RuntimeError('④ 세운 지름 72 × 높이 110 mm 원기둥만 위치 찾기 가능')
        self.paint_sheet(z, image, row)
        mode = '중심만' if target.center_only else '파지축 포함'
        self.item.setText('   '.join([gp.ZONE[z], gp.COLOR[row['color']], row['name']+' mm',
                                        gp.POSTURE[row['posture']], mode]))
        self.xyz.setText('base_link   /   X  %+.1f     Y  %+.1f     Z  %+.1f   mm' % tuple(target.xyz_mm))
        self.tmp = tempfile.TemporaryDirectory(prefix='nero_hover_live_', dir='/tmp')
        path = Path(self.tmp.name)
        (path/'camera.json').write_text(json.dumps(target.observation, allow_nan=False))
        self.watch = Watch(self.stream, track, self.floor, path).__enter__()
        self.phase = 'plan'
        self.allowed = health[0]
        self.status('MoveIt 경로와 충돌 검사 중…  선택한 칸에는 촬영한 목표가 표시됩니다.', MINT)
        self.log.appendPlainText('────   '+target.signature+'   ────')
        action = 'pick' if self.mode == 'pick' else ('gui' if self.allowed else 'view')
        if self.teaching:
            action = 'teach'
            meta = dict(ticket=secrets.token_hex(16), zone=z, stamp_ns=target.observation['stamp_ns'],
                        config_sha256=sha256(source).hexdigest())
            (path/'field.json').write_text(json.dumps(meta))
            if getattr(self, 'console_mode', False):
                (path/'teach_rviz').write_text(meta['ticket'])
            self.teach_next = 'ready'
            self.log.appendPlainText('위치 기록 번호  '+meta['ticket'])
        args = ['camera-hover', str(path), action]
        if target.center_only:
            args.append('--center-only')
        self.start_process(args)

    def start_process(self, args):
        proc = self.process = C.QProcess(self)
        proc.readyReadStandardError.connect(self.read_errors)
        proc.readyReadStandardOutput.connect(self.read)
        proc.finished.connect(self.finished)
        proc.errorOccurred.connect(self.process_error)
        proc.start(str(gp.FIELD/'run_field.sh'), args)

    def paint_sheet(self, z, image, row=None):
        self.views[z].setPixmap(overlay(image, z, row).scaled(
            self.views[z].size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation))

    def feedback(self, message):
        # Display only. Motion interlocks remain in the NERO controller.
        self.g2_status = time.monotonic(), message.data
        if not message.data and self.g2_trial:
            self.g2_trial = self.g2_trial[0], 'fault', None, time.monotonic()

    def driver_feedback(self, message):
        self.g2_driver = time.monotonic(), message.data
        if '|' in message.data and self.g2_trial:
            self.g2_trial = self.g2_trial[0], 'fault', None, time.monotonic()

    def lift_blocked(self):
        # An unrelated manual load trial can never unlock a camera lift.
        # The worker checks the same fixed command again before sending motion.
        if not self.request or self.request.get('event') != 'lift':
            return False
        trial = self.g2_trial
        return (not trial or trial[1] != 'fixed' or trial[0] != self.fixed_trial_ns
                or not 0 < self.grip_sent_ns < trial[0] or trial[0] <= self.open_ack_ns
                or not 0 <= time.monotonic()-trial[3] <= .1
                or not self.g2_width or self.g2_width[0] <= trial[0]
                or not 0 <= time.time_ns()-self.g2_width[0] <= 100_000_000
                or self.g2_load is None or not math.isfinite(self.g2_load))

    def refresh_lift(self):
        # Width and driver reports can arrive in either order.
        if self.phase == 'review' and self.request and self.request.get('event') == 'lift':
            if self.approve.isEnabled() == self.lift_blocked():
                self.buttons()

    def grip_feedback(self, msg):
        """Display only. Trial stamps identify the request, not the measurement."""
        stamp = msg.header.stamp
        ns = stamp.sec*10**9 + stamp.nanosec
        state = msg.name[0] if len(msg.name) == 1 else 'fault'
        load = msg.effort[0] if len(msg.effort) == 1 else None
        prev = self.g2_trial
        if ns <= self.open_ack_ns or (prev and ns < prev[0]):
            return
        same = prev and ns == prev[0]
        # Only a fresh driver acknowledgement may start a new readout.
        # An old grip or holding report can never re-arm it on its own.
        if not same and (state != 'closing' or not 0 <= time.time_ns()-ns <= 500_000_000):
            return
        if same and prev[1] in ('fault', 'hold_fault', 'miss', 'rejected', 'cancelled'):
            return
        if not same:
            self.grip_hit = None
        elif self.grip_hit and state in ('grip', 'closing'):
            return  # Do not overwrite the first hit or rewind this trial.
        contact = same and prev[1] in ('grip', 'adjusting', 'holding', 'hold_pending')
        if state == 'adjusting' and not contact:
            state = 'closing'
        if state == 'fixed':
            if not (same and prev[1] in ('closing', 'fixed') and GripStop.fixed_report(msg)):
                state = 'fault'
            elif (self.grip_sent_ns and ns > self.grip_sent_ns and self.pick_goal is not None
                  and msg.position[0] != GripStop.fixed_stroke(
                      self.pick_goal.width_mm, self.cfg, family=self.pick_goal.family)):
                state = 'fault'
            elif prev[1] == 'closing':
                if not self.fixed_trial_ns and 0 < self.grip_sent_ns < ns:
                    self.fixed_trial_ns = ns
                self.log.appendPlainText(f'고정 파지 명령 완료 · G2 개도 목표 {msg.position[0]*1000:.2f} mm · '
                                         '실물 지지 확인 후 인양')
        elif state in ('grip', 'adjusting', 'holding', 'hold_pending'):
            if (len(msg.position) != 1 or not GripStop.valid_target(msg.position[0])
                    or load is None or not math.isfinite(load) or load <= 0
                    or (state == 'grip' and (not GripStop.contact(load)
                                             or msg.position[0] >= GripStop.OPEN_MM/1000))
                    or (state != 'grip' and not (contact and GripStop.valid_hold_report(state, load)))):
                state = 'fault'
        elif state not in ('closing', 'fault', 'hold_fault', 'miss', 'rejected', 'cancelled'):
            state = 'fault'
        if state == 'grip':
            self.grip_hit = ns, load
            self.log.appendPlainText(f'G2 파지 확정 · 최초 {load:+.3f} · 요청 {ns}')
        elif state == 'hold_fault':
            reading = f'{load:+.3f}' if load is not None and math.isfinite(load) else '확인 불가'
            self.log.appendPlainText(f'G2 유지 제어 중단 · 당시 부하 {reading} · 요청 {ns}')
        self.g2_trial = ns, state, load, time.monotonic()
        self.refresh_lift()

    def command_feedback(self, msg):
        stamp = msg.header.stamp
        ns = stamp.sec*10**9 + stamp.nanosec
        if ns <= self.open_ack_ns or (self.g2_trial and ns <= self.g2_trial[0]):
            return
        if list(msg.name) == ['g2_joint'] and list(msg.position) == [GripStop.OPEN_MM/1000]:
            self.open_ack_ns = ns
        elif self.g2_trial:
            self.g2_trial = self.g2_trial[0], 'cancelled', None, time.monotonic()
        self.refresh_lift()

    def width_feedback(self, message):
        """Display the actual G2 stroke and the derived gap, both in mm."""
        try:
            stroke = 1000 * message.position[message.name.index('g2_joint')]
            stamp = message.header.stamp
            ns = stamp.sec * 10**9 + stamp.nanosec
            self.g2_width = (ns, stroke) if 0 <= stroke <= 72 else None
            effort = getattr(message, 'effort', ())
            self.g2_load = effort[0] if len(effort) == 1 else None
        except (ValueError, IndexError, AttributeError, TypeError):
            self.g2_width = self.g2_load = None
        self.refresh_lift()

    def tick(self):
        if self.g2_status and time.monotonic()-self.g2_status[0] < 1:
            value = self.g2_status[1]
            text = 'G2 ON' if value else 'G2 제어 OFF'
            driver = self.g2_driver
            raw = driver[1] if driver and time.monotonic()-driver[0] < 1 else ''
            self.gripper.setToolTip(raw)
            if 'G2 control OFF / motor ON' in raw:
                text, value = 'G2 제어 OFF · 모터 ON', False
            elif 'G2 control ON / motor OFF' in raw:
                text, value = 'G2 제어 ON · 모터 OFF', False
            if '|' in raw:
                text += ' · 오류'
                value = False
            width = self.g2_width
            # Display reset only. A target acknowledgement by itself is not
            # physical release and must never clear a MoveIt attachment.
            if (value and self.g2_trial and width and self.g2_trial[0] < self.open_ack_ns < width[0]
                    and 0 <= time.time_ns()-width[0] <= 100_000_000
                    and abs(width[1]-GripStop.OPEN_MM) <= GripStop.TRIM_MM
                    and self.g2_load is not None and abs(self.g2_load) < GripStop.HOLD_MIN):
                self.g2_trial = None
                self.grip_hit = None
            if width and 0 <= time.time_ns()-width[0] < gp.STALE_NS:
                text += '   개도 %.1f  ·  팁 간격 %.1f mm' % (width[1], width[1]+self.cfg['jaw_zero_gap_mm'])
            trial = self.g2_trial
            if self.grip_hit and trial and self.grip_hit[0] == trial[0]:
                text += '  ·  파지 확정 이력'
            if value and trial and trial[1] == 'hold_fault':
                text += '  ·  유지 중단'
                value = False
            elif value and trial and time.monotonic()-trial[3] <= .1:
                _, state, load, _ = trial
                if state == 'fixed':
                    text += '  ·  고정 파지 명령 완료'
                    if self.lift_blocked():
                        text += '  ·  인양 보류'
                        self.gripper.setToolTip('이번 파지의 고정 명령과 최신 장비 응답을 확인하세요.')
                        value = False
                elif state == 'holding' and raw and width and 0 <= time.time_ns()-width[0] <= 100_000_000:
                    text += f'  ·  부하 {load:+.1f} 유지'
                elif state == 'adjusting':
                    text += f'  ·  부하 {load:+.1f} 보정'
                    value = False
                elif state == 'hold_pending':
                    text += f'  ·  부하 {load:+.1f} · 인양 보류 ({GripStop.LOW_SECONDS}초)'
                    value = False
                elif state not in ('closing', 'grip'):
                    text += '  ·  부하 유지 미확인'
                    value = False
            self.gripper.setText(text)
            self.gripper.setStyleSheet('color:'+(MINT if value else GOLD))
        else:
            self.gripper.setText('G2 수신 대기')
            self.gripper.setStyleSheet('color:'+GOLD)
        self.refresh_lift()
        if self.checkup is not None and self.checkup.done():
            self.set_health(self.checkup.result())
            self.checkup = None
            self.buttons()
        if self.task is not None and self.task.done():
            task, self.task = self.task, None
            if self.phase == 'discard':
                self.reset('취소했습니다. 이동 명령 없음')
            else:
                try:
                    if self.homing:
                        self.launch_home(task.result())
                    elif self.mode == 'open':
                        self.launch_open(task.result())
                    else:
                        self.launch(*task.result())
                except Exception as exc:
                    self.reset('측정 보류 · '+str(exc), GOLD)
        f = self.stream.latest[-1] if self.stream.latest else None
        try:
            self.tf.check()
            if not f or not 0 <= time.time_ns()-f[0] < gp.STALE_NS:
                raise RuntimeError(self.stream.error)
            self.live.setText('●   TF 연결   /   영상 수신')
            self.live.setStyleSheet('color:'+MINT)
            for z in gp.ZONES:
                if not self.target or z != self.zone or (self.mode == 'pick' and not self.watch):
                    self.paint_sheet(z, f[1])
            if self.watch and self.watch.stop_reason:
                raise RuntimeError(self.watch.stop_reason)
        except RuntimeError as exc:
            self.live.setText('확인 필요  ·  '+str(exc)[:26])
            self.live.setStyleSheet('color:'+GOLD)
            if self.watch and self.phase in ('plan', 'review', 'sent'):
                self.discard(reason=str(exc))

    def read_errors(self):
        if self.process:
            self.log.appendPlainText(bytes(self.process.readAllStandardError()).decode(errors='replace').strip())

    def read(self):
        proc = self.process
        while proc and proc.canReadLine():
            line = bytes(proc.readLine()).decode(errors='replace').strip()
            if line.startswith('NERO_PREVIEW ') and getattr(self,'console_mode',False):
                self.ui.log(line)
                continue
            if line.startswith('NERO_GUI '):
                try:
                    self.event_message(json.loads(line[9:]))
                except (ValueError, KeyError, TypeError, RuntimeError, AttributeError) as exc:
                    self.log.appendPlainText('GUI 응답 거부 · '+str(exc))
                    self.discard(reason='단계 또는 목표가 일치하지 않아 중단합니다.')
                    if self.phase != 'discard':
                        proc.closeWriteChannel()
                continue
            if line:
                self.log.appendPlainText(line)

    def choose_height(self, signature):
        # The planner may offer the configured fallback only before opening.
        for key in ('pick_bottom_z_mm', 'pick_fallback_z_mm'):
            bottom = self.cfg[key]
            if signature == self.target.signature + f' Z{bottom:g}':
                g = geometry(self.target, dict(self.cfg, pick_bottom_z_mm=bottom))
                self.pick_signature, self.bottom_z, self.pick_goal = signature, bottom, g
                height = ('대체' if key == 'pick_fallback_z_mm' else '기본') + f' 밑면 Z{bottom:g} mm'
                self.item.setText(self.item.text()+'    /    '+height)
                self.xyz.setText('X %+.1f    Y %+.1f   /   팁 Z   상공 %.1f  →  하강 %.1f  →  상승 %.1f mm'
                                 % (*self.target.xyz_mm, g.tcp_z_mm, g.lift_z_mm))
                self.log.appendPlainText('파지 폭 %.1f mm  ·  개방 시 팁 간격 %.2f mm  ·  %s' %
                                         (g.width_mm, 71+self.cfg['jaw_zero_gap_mm'], height))
                return
        raise ValueError('집기 목표 또는 상승 높이 불일치')

    def signature(self, event):
        if self.homing:
            return self.home_signature
        if self.mode == 'open':
            return OPEN_SIGNATURE
        if self.mode == 'pick':
            return self.pick_signature
        return '' if event == 'save' else self.target.signature

    def review(self, req):
        event = req['event']
        if self.mode == 'pick':
            bottom = f'밑면 Z{self.bottom_z:g} mm'
            prompts = {
                'open': ('1 / 5    G2 71 mm 열기', '그리퍼가 비어 있고, 팁이 벌어질 공간을 확인했습니다.',
                         '팔은 멈춘 상태로 G2를 먼저 엽니다. 물체 주변과 양쪽 팁을 확인하세요.'),
                'execute': ('2 / 5    상공 이동', 'G2가 열린 상태와 RViz 상공 경로, 작업 공간을 확인했습니다.',
                            '팁을 물체 윗면 100 mm 위로 이동합니다. 선택한 물체가 그대로인지 확인하세요.'),
                'down': ('3 / 5    수직 하강', '물체가 그대로이고 팁의 중심과 방향이 맞으며 아래 경로가 비었습니다.',
                         f'팁 끝을 Z{self.pick_goal.tcp_z_mm:.1f} mm까지 내립니다. 어긋났으면 취소하세요.'),
                'grip': ('4 / 5    G2 고정 파지', '물체가 팁 사이에 있고 닫힘 경로에 손과 장애물이 없습니다.',
                         f'외폭 {self.pick_goal.width_mm:.2f} → 팁 목표 '
                         f'{self.pick_goal.width_mm-GripStop.inset_mm(self.pick_goal.family):.2f} mm. '
                         '물체에 닿아 덜 닫혀도 추가로 조이지 않습니다.'),
                'lift': ('5 / 5    수직 상승', '양쪽 팁이 물체를 안정적으로 잡은 것을 현장에서 직접 확인했습니다.',
                         f'부하 표시 전용 · {bottom}까지 이동합니다. 양쪽 지지와 RViz 경로를 확인하세요.')}
            action, check, note = prompts[event]
            if self.teaching and event == 'open':
                check = '④ 원기둥 규격, 빈 G2, 검사대 정지와 충돌 모델이 실물을 덮는지 확인했습니다.'
                note = '위치 찾기 · 검사대와 지지대의 실제 범위가 모델 밖으로 나오면 취소하세요.'
            if self.teaching and event == 'down':
                check = '원기둥 중심·높이와 팁 정렬을 대조했고 아래 경로가 비었습니다.'
            if self.teaching and event == 'lift':
                check = '양쪽 팁이 원기둥을 지지하고 미끄러짐이 없는 것을 확인했습니다.'
                note = f'부하 표시 전용 · {bottom}까지 올린 후 위치 찾기용 RViz를 엽니다.'
            check = bottom+'  ·  '+check
            if self.bottom_z == self.cfg['pick_fallback_z_mm']:
                note = '대체 높이 선택  ·  '+note
        elif self.mode == 'open':
            action = 'G2 71 mm 열기 실행'
            check = '빈 그리퍼와 양쪽 팁이 벌어질 공간을 확인했습니다.'
            note = '팔 이동 없이 G2만 엽니다. 물체가 잡혀 있으면 취소하세요.'
        else:
            action = '홈으로 이동' if self.homing else '2    상공 1회 이동'
            check = '목표 자세, 빈 그리퍼, 상부 판과 작업 공간, RViz 경로를 확인했습니다.'
            note = 'RViz 경로를 검토한 뒤 노란 확인란을 선택하고 ‘'+action+'’을 누르세요.'
        self.request = req
        self.approve.setChecked(False)
        self.approve.setText(check)
        self.go.setText(action)
        self.phase = 'review'
        self.status(note, GOLD)

    def offer_teach(self, req):
        token = req.get('token')
        if (not self.teaching or self.mode != 'pick' or self.phase != 'moving'
                or self.step != len(STEPS['pick']) or self.request is not None
                or req['signature'] != self.pick_signature or not isinstance(token, str)
                or not re.fullmatch('[0-9a-f]{32}', token) or token in self.teach_tokens
                or self.teach_next not in ('ready', 'preview')
                or req['stage'] not in (('preview', 'ready') if self.teach_next == 'preview' else ('ready',))):
            raise ValueError('키보드 단계 또는 승인 정보 불일치')
        self.teach_tokens.add(token)
        self.request = req
        if self.keys is None:
            embedded = getattr(self, 'console_mode', False)
            self.keys = TeachKeys(self, self.send_key, self.discard, embedded=True) if embedded else TeachKeys(self, self.send_key, self.discard)
            if embedded:
                self.attach_keys(self.keys)
            self.keys.show()
            self.keys.setFocus()
        self.keys.offer(req)
        self.status('파지 중 위치 기록 · 실제 정지와 파지 상태를 확인하세요.', GOLD)

    def send_key(self, cmd):
        req = self.request
        if (not self.allowed or not self.teaching or self.phase != 'moving' or not self.process
                or not req or req.get('event') != 'teach' or req['signature'] != self.pick_signature):
            self.discard(reason='키보드 승인 만료')
            return
        self.request = None
        self.teach_next = ('finish' if cmd == 'finish' else
                           'preview' if cmd.startswith(('x', 'y')) else 'ready')
        reply = dict(token=req['token'], signature=req['signature'], command=cmd)
        msg = (json.dumps(reply)+'\n').encode()
        if self.process.write(msg) != len(msg):
            self.discard(reason='키보드 연결 종료')

    def event_message(self, req):
        if self.phase == 'discard':
            return
        event = req['event']
        if not self.allowed:
            raise RuntimeError('표시 전용 세션')
        if event == 'teach':
            return self.offer_teach(req)
        if event == 'teach_motion':
            if (not self.teaching or not self.keys or self.phase != 'moving' or not self.request
                    or self.request.get('stage') != 'ready' or req.get('token') != self.request.get('token')
                    or req.get('signature') != self.pick_signature):
                raise ValueError('RViz 위치 찾기 요청 불일치')
            self.request = None
            self.teach_next = 'ready'
            self.keys.rviz_busy()
            self.status('RViz 요청 처리 중 · 정지 후 좌표가 갱신됩니다.', GOLD)
            return
        if self.homing and req == {'event': 'no_path_needed'} and self.phase == 'plan':
            self.phase = 'stationary'
            self.status('이동할 홈 경로가 없습니다. 위치를 그대로 유지합니다.', MINT)
            return
        steps = STEPS[self.mode]
        if self.step >= len(steps) or steps[self.step] != event:
            raise ValueError('현재 단계와 일치하지 않는 요청')
        if event == 'started':
            if set(req) != {'event'} or self.phase != 'sent':
                raise ValueError('승인 전 이동 응답')
            self.step += 1
            self.phase = 'moving'
            self.stop_watch()
            self.status('이동 중 · 정지 및 도착 확인을 기다리세요. 이 창은 비상 정지 장치가 아닙니다.', GOLD)
            return
        phase = 'plan' if self.step == 0 else ('moving' if steps[self.step-1] == 'started' else 'sent')
        if (set(req) != {'event', 'token', 'signature'} or not isinstance(req['token'], str)
                or len(req['token']) != 32 or self.phase != phase or not isinstance(req['signature'], str)):
            raise ValueError('확인 요청 형식 오류')
        if self.mode == 'pick' and event == 'open':
            self.choose_height(req['signature'])
        if req['signature'] != self.signature(event):
            raise ValueError('이번 경로와 일치하지 않는 요청')
        if event == 'save':
            self.request = req
            self.phase = 'manual'
            self.status('도착 완료 · RViz에서 같은 높이로 중심을 맞추세요. 정지 후 저장하거나, 물체가 움직였다면 생략하세요.', MINT)
        else:
            if self.watch:
                self.tf.check()
            self.review(req)

    def answer(self, mode):
        req, self.request = self.request, None
        self.step += 1
        self.phase = mode
        self.approve.setChecked(False)
        self.buttons()
        self.process.write((json.dumps(req)+'\n').encode())

    def execute(self):
        if self.phase != 'review' or not self.go.isEnabled() or not self.request:
            return
        self._send_reviewed()

    def _send_reviewed(self):
        if self.phase != 'review' or not self.request or self.lift_blocked():
            return
        event = self.request['event']
        if event == 'lift' and not (self.approve.isChecked() and self.go.isEnabled()):
            return
        if (not self.allowed or event != STEPS[self.mode][self.step]
                or self.request.get('signature') != self.signature(event)):
            self.discard(reason='목표 또는 단계 변경')
            return
        if self.mode in ('pick', 'hover') and event in ('open', 'execute'):
            try:
                self.tf.check()
                if not self.watch or self.watch.stop_reason or not self.watch.thread.is_alive():
                    raise RuntimeError((self.watch and self.watch.stop_reason) or '카메라 감시 중단')
            except RuntimeError as exc:
                self.discard(reason=str(exc))
                return
        self.log.appendPlainText('승인  ·  '+self.go.text()+'  ·  '+self.request['signature'])
        if event == 'grip':
            self.grip_sent_ns, self.fixed_trial_ns = time.time_ns(), 0
        self.answer('sent')
        if event == 'open':
            self.status('G2 개방 확인 중 · 취소해도 이미 보낸 71 mm 개방은 계속될 수 있습니다.', GOLD)
        elif event == 'grip':
            self.status('G2 닫힘 확인 중 · 이미 보낸 파지 명령은 계속될 수 있습니다. 물체에 손대지 마세요.', GOLD)
        else:
            self.status('승인한 동작과 현재 기기 상태를 다시 검사하는 중…', GOLD)

    def save_point(self):
        if self.phase == 'manual' and self.request:
            self.answer('saving')
            self.status('정지한 실측 관절값 확인 중…')

    def stop_watch(self):
        if self.watch:
            self.watch.__exit__(None, None, None)
            self.watch = None

    def discard(self, checked=False, *, reason=''):
        if self.phase not in ('capture', 'plan', 'review', 'manual', 'sent', 'moving'):
            return
        if self.phase in ('sent', 'moving'):
            reason = '이동 취소 요청 · 실제 정지를 현장에서 확인하세요.'
        if self.phase == 'sent' and STEPS[self.mode][self.step-1] in ('open', 'grip'):
            action = '71 mm 개방' if STEPS[self.mode][self.step-1] == 'open' else '파지 명령'
            self.cancel_warning = f'이미 보낸 {action}은 계속될 수 있습니다. 현장에서 실제 정지 상태를 확인하세요.'
            reason = self.cancel_warning
        self.phase = 'discard'
        self.request = None
        self.allowed = False
        self.approve.setChecked(False)
        if self.process:
            self.process.closeWriteChannel()
        self.stop_watch()
        self.status(reason or '현재 작업 종료 중…', GOLD)
        if reason:
            self.log.appendPlainText(reason)

    def process_error(self, error):
        if error == C.QProcess.FailedToStart:
            self.reset('MoveIt 실행기 시작 실패 · '+self.process.errorString(), RED)

    def finished(self, code, exit_status):
        self.read()
        holding = self.mode == 'pick' and self.step >= 6
        warning = ' G2가 물체를 잡고 있을 수 있습니다. 실물을 확인하세요.' if holding else ''
        if self.phase == 'discard':
            self.reset((self.cancel_warning or '취소 또는 생략 · 현장에서 정지 상태를 확인하세요.')+warning, GOLD)
        elif code or exit_status != C.QProcess.NormalExit:
            self.reset('작업 중단 · 아래 기록과 현장 장비 상태를 확인하세요.'+warning, RED)
        elif self.teaching:
            if self.teach_next == 'finish' and self.phase == 'moving' and not self.request:
                self.reset('선택한 위치 기록 완료 · G2 파지 중. 자동 해제 및 복귀 없음. 현장에서 확인하세요.', GOLD)
            else:
                self.reset('위치 기록 완료를 확인하지 못했습니다.'+warning, RED)
        elif self.mode == 'pick' and self.phase == 'moving' and self.step == len(STEPS['pick']):
            self.reset(f'수직 상승 완료 신호 수신 · 물체 밑면 목표 Z{self.bottom_z:g} mm. '
                       '여기서 멈춥니다. 물체 지지를 직접 확인하세요.', GOLD)
        elif self.mode == 'open' and self.phase == 'sent' and self.step == len(STEPS['open']):
            self.reset('G2 71 mm 목표 전송과 새 개도 수신을 확인했습니다. 실제 개방을 확인하세요.', MINT)
        elif self.homing and self.phase == 'moving':
            self.reset('NERO 홈 도착 신호 확인 · G2 개도 유지. 다음은 ② 또는 ④를 선택하세요.', MINT)
            self.home_completed.emit()
        elif self.homing and self.phase == 'stationary':
            self.reset('MoveIt이 홈까지 이동할 구간을 만들지 않았습니다. 명령 없음.', GOLD)
            self.home_completed.emit()
        elif self.phase == 'saving':
            self.reset('보정점 저장 완료 · 아래 좌표 차이를 확인하세요. 원본 TF는 유지됩니다.', MINT)
        elif self.phase == 'plan' and not self.allowed:
            desc, xyz = self.item.text(), self.xyz.text()
            self.reset('RViz 표시 완료 · 실물 이동 없음. 제어창 정상화 후 새로 계획하세요.', MINT)
            self.item.setText('지난 계획   ·   '+desc)
            self.xyz.setText(xyz)
        else:
            self.reset('정상 종료 신호를 확인하지 못했습니다. 아래 기록을 확인하세요.'+warning, GOLD)

    def reset(self, text, color=FAINT):
        if self.keys is not None:
            self.keys.shutdown()
            self.keys = None
        self.teaching = False
        self.teach_next = None
        self.teach_tokens.clear()
        self.stop_watch()
        if self.process:
            self.process.deleteLater()
        if self.tmp:
            self.tmp.cleanup()
        self.process = self.tmp = self.request = self.target = None
        self.grip_sent_ns = self.fixed_trial_ns = 0
        self.mode, self.step, self.pick_goal = 'hover', 0, None
        self.pick_signature = self.bottom_z = None
        self.cancel_warning = ''
        self.allowed = False
        self.phase = 'idle'
        self.approve.setChecked(False)
        self.approve.setText('경로 또는 G2 준비가 끝나면 이곳에서 각 동작을 확인하세요.')
        self.go.setText('확인 후 실행')
        self.item.setText('홈 경로를 보거나 ② 또는 ④를 선택하세요')
        self.status(text, color)
        if self.zone:
            self.item.setText(gp.ZONE[self.zone]+'   다음 계획에서 다시 측정합니다.')
        self.xyz.setText('base_link   /   X  —      Y  —      Z  —    mm')

    def closeEvent(self, event):
        if self.phase != 'idle':
            event.ignore()
            self.discard()
            return
        self.timer.stop()
        self.pool.shutdown(wait=True, cancel_futures=True)
        event.accept()


def run_gui():
    from capture import Stream, rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, String

    if not os.environ.get('DISPLAY') or os.environ.get('ROS_DOMAIN_ID') != '32':
        raise RuntimeError('현장 화면과 ROS 도메인 32를 확인하세요.')
    app = W.QApplication(['moveit_window.py'])
    runtime = C.QStandardPaths.writableLocation(C.QStandardPaths.RuntimeLocation)
    lock = C.QLockFile(os.path.join(runtime, 'nero_hover_gui.lock'))
    lock.setStaleLockTime(0)
    if not lock.tryLock():
        raise RuntimeError('상공 정렬 창이 이미 열려 있습니다.')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg = yaml.safe_load((gp.FIELD/'field_setup.yaml').read_text())
    net = gp.Estimator('cpu')
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('nero_alignment_tf', enable_rosout=False, start_parameter_services=False)
    spin = stream = None
    try:
        check_camera(node)
        tf = CameraTF(node, hover_transform(cfg))
        tf.connect()
        print('D435i 보정량 mm', cfg['d435i_offset_mm'], '· TF 연결', '발행' if tf.published else '기존 연결 사용', flush=True)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin = Thread(target=executor.spin, daemon=True)
        spin.start()
        stream = Stream()
        stream.latest = deque(maxlen=gp.BURST+1)
        win = Window(stream, tf, net, cfg)
        node.create_subscription(Bool, '/airbot/gripper/enabled', win.feedback, qos_profile_sensor_data)
        node.create_subscription(JointState, '/airbot/gripper/joint_states', win.width_feedback, qos_profile_sensor_data)
        node.create_subscription(JointState, GRIP_STATE, win.grip_feedback, 10)
        node.create_subscription(JointState, '/airbot/gripper/command_sent', win.command_feedback, 1)
        node.create_subscription(String, '/airbot/gripper/status', win.driver_feedback, qos_profile_sensor_data)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: C.QTimer.singleShot(0, win.close))
        win.resize(756, 744)
        area = min((s.availableGeometry() for s in app.screens()), key=lambda a: a.left())
        win.move(area.center()-win.rect().center())
        win.show()
        return app.exec_()
    finally:
        if spin:
            executor.shutdown()
            spin.join(2)
        rclpy.try_shutdown()
        if stream:
            stream.thread.join(2)
            stream.node.destroy_node()
        node.destroy_node()
        lock.unlock()
