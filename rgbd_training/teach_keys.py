"""One explicit keystroke per operator prompt. Never dispatch a trajectory here."""
import math

from PyQt5 import QtCore as C, QtWidgets as W


STEPS = {C.Qt.Key_1: 1, C.Qt.Key_2: 5, C.Qt.Key_3: 10}
AXES = {C.Qt.Key_Left: 'x-', C.Qt.Key_Right: 'x+', C.Qt.Key_Up: 'y+', C.Qt.Key_Down: 'y-'}
SAVE = {C.Qt.Key_C: 'camera', C.Qt.Key_T: 'station'}
REVIEW = {C.Qt.Key_Return: 'confirm', C.Qt.Key_Enter: 'confirm', C.Qt.Key_Backspace: 'skip'}


def coordinates(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 3
            or not all(type(x) in (float, int) and math.isfinite(x) for x in values)):
        raise ValueError('좌표 확인 필요')
    return [f'{x:+.2f}' for x in values]


class TeachKeys(W.QDialog):
    """The caller owns the controller prompt, its token and the cancellation pipe."""

    def __init__(self, parent, send, cancel, *, embedded=False):
        super().__init__(parent)
        self._send, self._cancel = send, cancel
        self._closed = self._stopping = False
        self.can_confirm = lambda: True
        self.controls, self.sizes = {}, {}
        self._down = set()
        self.step = 5
        self.complete = False
        self.setWindowTitle('NERO  |  하부 카메라와 검사대 위치 기록')
        if embedded:
            self.setWindowFlags(C.Qt.Widget)
        else:
            self.setWindowModality(C.Qt.WindowModal)
        self.setFocusPolicy(C.Qt.StrongFocus)
        self.setMinimumWidth(536)
        self.setStyleSheet("""
            QDialog {background:#0c1523}
            QLabel {color:#eef7ff; font-size:14px; background:transparent}
            QLabel#muted {color:#b7c9db; font-size:13px}
            QLabel#position {color:#93d4ff; font-size:16px; font-weight:bold}
            QLabel#warning {color:#ffd184; font-weight:bold}
            QLabel:disabled, QLabel#position:disabled {color:#96adc3}
            QPushButton {background:#173450; color:#dfefff; border:1px solid #44718d;
                         border-radius:6px; padding:5px; font-size:13px; font-weight:bold}
            QPushButton:checked {background:#54dcca; color:#10212b}
            QPushButton#confirm:enabled {background:#fcc54f; color:#182a3b}
            QPushButton#stop {background:#462331; color:#ffced4; border-color:#fc8d98}
            QPushButton:disabled {color:#ad8794}
        """)

        def label(text='', role=''):
            obj = W.QLabel(text)
            obj.setTextFormat(C.Qt.PlainText)
            obj.setObjectName(role)
            return obj

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(*((8, 5, 8, 5) if embedded else (18, 15, 18, 15)))
        layout.setSpacing(4 if embedded else 9)
        self.title = label('인양 후 정지 확인 중')
        layout.addWidget(self.title)
        self.notice = label('', 'muted')
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        grid = W.QGridLayout()
        if embedded:
            grid.setVerticalSpacing(2)
        for j, text in enumerate(('base_link   ·   mm', 'X', 'Y', 'Z')):
            grid.addWidget(label(text, 'muted'), 0, j, C.Qt.AlignLeft if not j else C.Qt.AlignRight)
        self.rows = []
        for i, name in enumerate(('현재 팁 끝', '물체 밑면 중심 추정', '목표 팁 끝'), 1):
            grid.addWidget(label(name), i, 0)
            row = [label('—', 'position') for _ in range(3)]
            for j, number in enumerate(row, 1):
                grid.addWidget(number, i, j, C.Qt.AlignRight)
            self.rows.append(row)
        layout.addLayout(grid)
        self.distance = label('', 'position')
        self.arrows = label('← X−     → X+     ↑ Y+     ↓ Y−     한 번에 한 경로 계획   ·   인양 높이 Z 고정')
        self.review = label('RViz에서 경로 확인 후  Enter  이동     /     Backspace  경로 버리기')
        for widget in ((self.review,) if embedded else (self.distance, self.arrows, self.review)):
            layout.addWidget(widget)
        self.saved = label('', 'position')
        layout.addWidget(self.saved)
        if embedded:
            self._controls(layout)
        if not embedded:
            layout.addWidget(label('검사대 받침 상면 Z와 방향은 별도로 측정하세요.', 'muted'))
        else:
            self.review.setText('Z 고정 · 1/2/3 키로 간격 선택 · 경로 확인 후 Enter 이동 / Backspace 버리기')
            self.saved.setStyleSheet('font-size:14px; font-weight:bold; color:#93d4ff')
        layout.addWidget(label('F   한 곳 이상 저장 후 종료   ·   파지 유지   ·   자동 개방 및 복귀 없음', 'warning'))
        self.focus_hint = label('키 입력 대기   ·   이 창을 선택하세요.', 'muted')
        layout.addWidget(self.focus_hint)
        self.stop = W.QPushButton('Esc   취소 요청   ·   비상 정지 아님')
        self.stop.setObjectName('stop')
        self.stop.setAutoDefault(False)
        self.stop.setDefault(False)
        self.stop.setFocusPolicy(C.Qt.NoFocus)
        self.stop.clicked.connect(self.reject)
        layout.addWidget(self.stop)
        self._distance()
        self._stage(None)

    def _controls(self, layout):
        def control(row, title):
            btn = W.QPushButton(title)
            btn.setAutoDefault(False)
            btn.setFocusPolicy(C.Qt.NoFocus)
            row.addWidget(btn)
            return btn

        steps = W.QHBoxLayout()
        layout.addLayout(steps)
        self.size_group = W.QButtonGroup(self)
        for mm in STEPS.values():
            btn = self.sizes[mm] = control(steps, f'{mm} mm')
            btn.setCheckable(True)
            btn.setChecked(mm == self.step)
            self.size_group.addButton(btn)
            btn.clicked.connect(lambda _, n=mm: self._step(n))
        actions = W.QHBoxLayout()
        layout.addLayout(actions)
        for key, title in [('x-', '← X−'), ('x+', 'X+ →'), ('y-', '↓ Y−'), ('y+', 'Y+ ↑'),
                           ('camera', 'C  하부 저장'), ('station', 'T  받침 저장'),
                           ('finish', 'F  기록 종료'), ('confirm', '이동 승인'), ('skip', '경로 버리기')]:
            btn = self.controls[key] = control(steps if key in AXES.values() else actions, title)
            btn.setObjectName(key)
            btn.clicked.connect(lambda _, cmd=key: self._command(cmd))

    def _step(self, mm):
        if self.stage == 'ready' and mm in STEPS.values():
            self.step = mm
            if self.sizes:
                self.sizes[mm].setChecked(True)
            self._distance()
            self.setFocus()

    def _stage(self, stage):
        self.stage = stage
        self.distance.setEnabled(stage == 'ready')
        self.arrows.setEnabled(stage == 'ready')
        self.review.setEnabled(stage == 'preview')
        for btn in self.sizes.values():
            btn.setEnabled(stage == 'ready')
        for key, btn in self.controls.items():
            active = stage == ('preview' if key in REVIEW.values() else 'ready')
            btn.setEnabled(active and (key != 'finish' or self.complete))
        self.refresh_confirm()

    def refresh_confirm(self):
        if self.stage == 'preview' and 'confirm' in self.controls:
            ready = self.can_confirm()
            self.controls['confirm'].setEnabled(ready)
            self._status('3D 경로 확인 · Enter 이동' if ready else '3D 경로와 장비 확인 중', '#ffd184')

    def rviz_busy(self):
        self._stage(None)
        self._status('RViz 요청 처리 중 · 위치 기록 대기', '#ffd184')
        self.notice.setText('정지와 파지 상태를 확인한 뒤 새 좌표를 표시합니다.')

    def _distance(self):
        self.distance.setText(f'간격 {self.step} mm       1 키  1 mm     2 키  5 mm     3 키  10 mm')

    def _status(self, title, color):
        self.title.setStyleSheet(f'font-size:18px;font-weight:bold;color:{color}')
        self.title.setText(title)

    def offer(self, req):
        if self._closed or self._stopping:
            return
        stage = req['stage']
        if (self.stage is not None or stage not in ('ready', 'preview')
                or (req['goal_mm'] is None) != (stage == 'ready')
                or type(req['camera']) is not bool or type(req['station']) is not bool
                or not isinstance(req['notice'], str)):
            raise ValueError('위치 기록 요청 형식 또는 순서 오류')
        rows = [coordinates(req['tcp_mm']), coordinates(req['bottom_mm']),
                coordinates(req['goal_mm']) if stage == 'preview' else ['—'] * 3]
        for labels, values in zip(self.rows, rows):
            for obj, value in zip(labels, values):
                obj.setText(value)
        self.complete = req['camera'] or req['station']
        self.saved.setText('C  하부 카메라 자세  %s     T  검사대 중심 XY  %s' % tuple(
            '저장됨' if req[key] else '미저장' for key in ('camera', 'station')))
        self.notice.setText(req['notice'])
        if stage == 'ready':
            self._status('정지 확인 · RViz 또는 방향키로 조정' if self.controls else
                         '정지 확인   ·   방향키로 계획하거나 C / T로 저장', '#60e4c3')
        else:
            self._status('경로 검토   ·   Enter 이동   /   Backspace 취소', '#ffd184')
        self._stage(stage)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.focus_hint.setText('키 입력 활성   ·   영문 자판으로 입력하세요. 키를 길게 눌러도 반복되지 않습니다.')

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.focus_hint.setText('키 입력 대기   ·   이 창을 선택하세요.')
        self._down.clear()

    def keyReleaseEvent(self, event):
        event.accept()
        if not event.isAutoRepeat():
            self._down.discard(event.key())

    def keyPressEvent(self, event):
        # Do not let QDialog interpret a Return as activation of a default button.
        event.accept()
        if (self._closed or self._stopping or event.isAutoRepeat()
                or not self.isActiveWindow() or not self.hasFocus()):
            return
        key = event.key()
        held = bool(self._down)
        self._down.add(key)
        if key == C.Qt.Key_Escape:
            self.reject()
            return
        if held or event.modifiers() != C.Qt.NoModifier or not self.stage:
            return
        if self.stage == 'preview':
            command = REVIEW.get(key)
        elif key in STEPS:
            self._step(STEPS[key])
            return
        elif key in AXES:
            command = AXES[key]
        elif key == C.Qt.Key_F and self.complete:
            command = 'finish'
        else:
            command = SAVE.get(key)
        if command:
            self._command(command)

    def _command(self, command):
        if self._closed or self._stopping or not self.isVisible() or not self.isActiveWindow():
            return
        if self.stage == 'ready':
            if command in AXES.values():
                command += str(self.step)
            elif command not in SAVE.values() and not (command == 'finish' and self.complete):
                return
        elif self.stage != 'preview' or command not in REVIEW.values():
            return
        if command == 'confirm' and not self.can_confirm():
            self.refresh_confirm()
            return
        self.setFocus()
        self._stage(None)
        self._status('요청 전달 중   ·   다음 확인을 기다리세요.', '#a9bfd3')
        self._send(command)

    def reject(self):
        if not self._closed and not self._stopping:
            self._stopping = True
            self._stage(None)
            self.stop.setEnabled(False)
            self._status('취소 요청   ·   실제 정지와 파지 상태를 확인하세요.', '#ff8d98')
            self._cancel()

    def closeEvent(self, event):
        if self._closed:
            event.accept()
        else:
            event.ignore()
            self.reject()

    def shutdown(self):
        self._closed = True
        self.stage = None
        self.close()
        self.deleteLater()
