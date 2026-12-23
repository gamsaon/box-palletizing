"""Display-only, in-memory G2 effort history. No ROS or motor interface."""
from collections import deque
import math
from pathlib import Path
import sys
import time

from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

FIELD_DIR = str(Path(__file__).resolve().parents[1] / 'inspection_demo')
if FIELD_DIR not in sys.path:
    sys.path.append(FIELD_DIR)
from g2_effort import GripStop


BG, FIELD, GRID, TEXT, SUBTLE = '#101d2c', '#0b1725', '#263b50', '#edf6ff', '#a9bfd3'
MINT, SKY, AMBER, RED = '#5ee0b6', '#83c7ff', '#ffd184', '#ff817b'
SPAN = 20.0
# Drawing only. A missing signal breaks the trace, never causes a motor action.
DISPLAY_GAP = .25
STATUS = {
    'closing': ('닫는 중', SKY),
    'fixed': ('고정 파지 명령 완료', SKY),
    'grip': ('접촉 신호', SKY),
    'adjusting': ('부하 조절 중', AMBER),
    'hold_pending': (f'인양 보류 · {GripStop.LOW_SECONDS}초', AMBER),
    'holding': ('부하 유지 신호', MINT),
    'miss': ('파지 미확인', RED),
    'hold_fault': ('부하 유지 중단', RED),
    'fault': ('G2 오류', RED),
    'rejected': ('명령 거절', RED),
    'cancelled': ('파지 취소', AMBER),
    '': ('파지 신호 없음', SUBTLE),
}


def finite(value):
    try:
        return not isinstance(value, (bool, str, bytes)) and math.isfinite(value)
    except (ValueError, TypeError, OverflowError):
        return False


class LoadChart(W.QWidget):
    """Use one monotonic receipt stamp per joint report. Hold is a driver report."""

    _received = C.pyqtSignal(object, object, object, object, object)

    def __init__(self, parent=None, *, zero_gap_mm):
        super().__init__(parent)
        if not finite(zero_gap_mm) or zero_gap_mm < 0:
            raise ValueError('팁 간격 기준값을 확인하세요.')
        self.zero_gap_mm = float(zero_gap_mm)
        self.rows = deque(maxlen=2400)
        self.latest = None
        self.invalid = False
        self._received.connect(self._store)
        self.setMinimumSize(500, 160)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.setToolTip('최근 20초의 G2 부하와 개도 입력값입니다. '
                        f'카메라 집기 팁 간격 · {GripStop.CAMERA_GAPS}. '
                        f'수동 파지는 부하가 한 번이라도 {GripStop.THRESHOLD:+g}을 초과하면 파지를 확정합니다. '
                        f'목표 범위는 {GripStop.TRIM_MIN:+g}~{GripStop.HOLD_MAX:+g}이고 '
                        f'0 초과 {GripStop.HOLD_MIN:+g} 미만이 {GripStop.LOW_SECONDS}초 지속되면 유지 제어를 중단합니다. '
                        '팁 간격은 개도에 기준 간격을 더한 값입니다. 파지 상태는 현장에서 확인하세요.')
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(100)  # Also age out the display when telemetry disappears.

    def sample(self, stroke_mm, effort, hold, enabled, now=None):
        """Safe to call from another thread. The UI must never synthesize a hold."""
        self._received.emit(stroke_mm, effort, hold, enabled, time.monotonic() if now is None else now)

    def _store(self, stroke, effort, hold, enabled, stamp):
        if finite(stamp) and self.rows and stamp <= self.rows[-1][0]:
            return
        if not (finite(stamp) and finite(stroke) and 0 <= stroke <= 72 and finite(effort)):
            self.latest = None
            self.invalid = True
            return
        t = float(stamp)
        motor = enabled if type(enabled) is bool else None
        self.rows.append((t, float(effort), motor, self.invalid))
        self.latest = (t, float(stroke), float(effort), hold, motor)
        self.invalid = False
        while self.rows and t-self.rows[0][0] > SPAN:
            self.rows.popleft()

    def readout(self, now):
        if self.invalid:
            return '측정값 오류', RED, None
        if self.latest is None:
            return 'G2 수신 대기', SUBTLE, None
        t, stroke, effort, hold, enabled = self.latest
        if not 0 <= now-t <= DISPLAY_GAP:
            return '수신 지연', RED, None
        if enabled is False:
            status, color = 'G2 OFF', AMBER
        elif enabled is None:
            status, color = '제어 상태 미확인', AMBER
        else:
            status, color = STATUS.get(hold if isinstance(hold, str) else None, ('신호 확인 필요', AMBER))
        return status, color, (effort, stroke, stroke+self.zero_gap_mm)

    def paintEvent(self, event):
        now = time.monotonic()
        status, color, values = self.readout(now)
        rows = [row for row in self.rows if 0 <= now-row[0] <= SPAN]
        w, h = self.width(), self.height()
        compact = w < 590 or h < 185
        divider = w - (115 if compact else 151)
        left, right, top, bottom = 41, divider-14, 47, h-26
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setBrush(G.QColor(BG))
        p.setPen(C.Qt.NoPen)
        p.drawRoundedRect(C.QRectF(0, 0, w, h), 9, 9)

        def label(x, y, width, text, ink=SUBTLE, px=12, bold=False, align=C.Qt.AlignLeft):
            font = G.QFont('Noto Sans CJK KR')
            font.setPixelSize(px)
            font.setBold(bold)
            p.setFont(font)
            p.setPen(G.QColor(ink))
            text = p.fontMetrics().elidedText(text, C.Qt.ElideRight, int(width))
            p.drawText(C.QRectF(x, y-17, width, 34), align | C.Qt.AlignVCenter, text)

        label(14, 21, 64, 'G2 부하', TEXT, 15, True)
        current = '—' if not values else f'{values[0]:+.2f}'
        if len(current) > 7:
            current = f'{values[0]:+.1e}'
        label(80, 20, 88, current, MINT if values else SUBTLE, 20 if len(current) <= 7 else 14, True)
        fixed = self.latest is not None and self.latest[3] == 'fixed'
        caption = ('고정 개도 · 부하 표시 전용' if fixed else
                   f'수동 >{GripStop.THRESHOLD:+g} · 목표 {GripStop.HOLD_TARGET:+g} · 하한 {GripStop.HOLD_MIN:+g}')
        label(171, 21, divider-172, caption, AMBER, 12 if compact else 13)
        label(divider, 21, w-divider-13, status, color, 13, True, C.Qt.AlignRight)
        p.setPen(G.QColor(GRID))
        p.drawLine(divider, top, divider, h-12)
        for i, title in enumerate(('G2 개도', '팁 간격 추정')):
            yy = top + i*((h-top-10)/2)
            label(divider+14, yy+6, w-divider-22, title, SUBTLE, 12)
            val = '—' if not values else f'{values[i+1]:.2f} mm'
            label(divider+14, yy+(28 if compact else 34), w-divider-22,
                  val, SKY if values else SUBTLE, 15 if compact else 19, True)

        # Include zero and the complete reference band, even while the G2 is idle.
        extent = max([22.] + [abs(r[1]) for r in rows])
        lo = min([0.] + [r[1] for r in rows])
        hi = max([22.] + [r[1] for r in rows])
        step = 10. if extent <= 28 else 10.**(math.floor(math.log10(extent))-1)*5
        if hi/step - lo/step > 4.5:
            step = max(step, extent/2)
        low, high = math.floor(lo/step), math.ceil(hi/step)

        def x(t):
            return right - (right-left)*(now-t)/SPAN

        def y(v):
            return bottom-5 - (bottom-top-10)*(v/step-low)/(high-low)

        p.fillRect(C.QRectF(left, top, right-left, bottom-top), G.QColor(FIELD))
        for i in range(low, high+1):
            fy = y(i*step)
            p.setPen(G.QColor(GRID))
            p.drawLine(C.QPointF(left, fy), C.QPointF(right, fy))
            label(0, fy, left-7, f'{i*step:g}', px=11, align=C.Qt.AlignRight)
        for elapsed in (20, 15, 10, 5, 0):
            fx = x(now-elapsed)
            p.setPen(G.QColor(GRID))
            p.drawLine(C.QPointF(fx, top), C.QPointF(fx, bottom))
            label(fx-22, bottom+12, 44, f'−{elapsed}초' if elapsed else '지금', px=11,
                  align=C.Qt.AlignCenter)
        if not fixed:
            band_top = y(GripStop.HOLD_MAX)
            p.fillRect(C.QRectF(left, band_top, right-left, y(GripStop.TRIM_MIN)-band_top),
                       G.QColor(255, 209, 132, 42))
            p.setPen(G.QPen(G.QColor(RED), 1, C.Qt.DashLine))
            p.drawLine(C.QPointF(left, y(GripStop.HOLD_MIN)), C.QPointF(right, y(GripStop.HOLD_MIN)))
            if GripStop.THRESHOLD != GripStop.HOLD_TARGET:
                p.setPen(G.QPen(G.QColor(SKY), 1, C.Qt.DotLine))
                p.drawLine(C.QPointF(left, y(GripStop.THRESHOLD)), C.QPointF(right, y(GripStop.THRESHOLD)))
            p.setPen(G.QPen(G.QColor(AMBER), 1, C.Qt.DashLine))
            p.drawLine(C.QPointF(left, y(GripStop.HOLD_TARGET)), C.QPointF(right, y(GripStop.HOLD_TARGET)))
        last = None
        for t, effort, enabled, broken in rows:
            pt = C.QPointF(x(t), y(effort))
            ink = G.QColor(MINT if enabled else SUBTLE)
            if last and not broken and t-last[0] <= DISPLAY_GAP and last[1] == enabled:
                p.setPen(G.QPen(ink, 2))
                p.drawLine(last[2], pt)
            else:
                p.setPen(C.Qt.NoPen)
                p.setBrush(ink)
                p.drawEllipse(pt, 1.5, 1.5)
            last = t, enabled, pt
        if last and values:
            p.setPen(C.Qt.NoPen)
            p.setBrush(ink)
            p.drawEllipse(last[2], 3.5, 3.5)
        p.end()


def _stamp(msg):
    stamp = msg.header.stamp
    return stamp.sec*10**9 + stamp.nanosec if 0 <= stamp.nanosec < 10**9 else 0


class _Reports:
    """Passive status matching. A trial stamp is a request ID, not a measurement timestamp."""

    def __init__(self, chart, limits):
        self.chart, self.limits = chart, limits
        self.power = self.trial = None
        self.last_ns = 0

    def enabled(self, msg):
        self.power = time.monotonic(), msg.data
        if not msg.data and self.trial:
            self.trial = self.trial[0], 'fault', self.power[0]

    def grip(self, msg):
        ns = _stamp(msg)
        state = msg.name[0] if len(msg.name) == 1 else 'fault'
        prev = self.trial
        if ns <= 0 or (prev and ns < prev[0]):
            return
        same = prev and ns == prev[0]
        if not same and (state != 'closing' or not 0 <= time.time_ns()-ns <= 500_000_000):
            return
        if same and prev[1] in ('miss', 'hold_fault', 'fault', 'cancelled', 'rejected'):
            return
        contact = same and prev[1] in ('grip', 'holding', 'adjusting', 'hold_pending')
        if state == 'adjusting' and not contact:
            state = 'closing'
        if state == 'fixed':
            if not (same and prev[1] in ('closing', 'fixed') and self.limits.fixed_report(msg)):
                state = 'fault'
        elif state in ('holding', 'grip', 'adjusting', 'hold_pending'):
            v = msg.effort[0] if len(msg.effort) == 1 else None
            g = self.limits
            if (len(msg.position) != 1 or not g.valid_target(msg.position[0]) or not finite(v) or v <= 0
                    or (state == 'grip' and not g.contact(v))
                    or (state != 'grip' and not (contact and g.valid_hold_report(state, v)))):
                state = 'fault'
        elif not state or state not in STATUS:
            state = 'fault'
        self.trial = ns, state, time.monotonic()

    def joints(self, msg):
        ns = _stamp(msg)
        now = time.monotonic()
        age = time.time_ns() - ns
        if ns <= self.last_ns or not 0 <= age <= 100_000_000:
            return
        self.last_ns = ns
        if list(msg.name) != ['g2_joint'] or len(msg.position) != 1 or len(msg.effort) != 1:
            self.chart.sample(None, None, '', None, now=now)
            return
        power = self.power[1] if self.power and 0 <= now-self.power[0] < 1. else None
        state = self.trial[1] if self.trial and 0 <= now-self.trial[2] <= .1 else ''
        self.chart.sample(1000 * msg.position[0], msg.effort[0], state, power, now=now)
