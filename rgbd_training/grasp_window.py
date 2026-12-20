"""Camera-only, non-actuating two-sheet grasp preview. Demo imports no ROS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import cv2
import numpy as np
import torch
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

import grasp_preview as gp

os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = C.QLibraryInfo.location(C.QLibraryInfo.PluginsPath)
os.environ.pop('QT_QPA_FONTDIR', None)

MINT, SKY, GOLD, RED, FAINT = '#60e4c3', '#83c7ff', '#ffd184', '#ff746b', '#a9bfd3'
STYLE = """
QWidget {background:#0c1523;color:#eef7ff;font-family:"Noto Sans CJK KR","Noto Sans KR";font-size:14px}
QFrame#panel {background:#142335;border:1px solid #2a435c;border-radius:13px}
QLabel {background:transparent;border:none}
QPushButton {padding:7px 13px;background:#20364c;border:1px solid #395774;border-radius:7px;font-weight:600}
QPushButton:hover {background:#304b68}
QPushButton:disabled {color:#8496a8}
QPushButton#main {background:#73e2c6;color:#092f35;border:1px solid #80e5c9}
QPushButton#main:hover {background:#90f2df}
QPlainTextEdit {background:#101c2c;color:#d8ecff;border:1px solid #243953}
"""


def label(text='', size=14, color='#f2f8fd', bold=False):
    a = W.QLabel(text)
    a.setStyleSheet(f'font-size:{size}px;color:{color};font-weight:{700 if bold else 400}')
    return a


def button(text, callback):
    obj = W.QPushButton(text)
    obj.setCursor(C.Qt.PointingHandCursor)
    obj.clicked.connect(callback)
    return obj


def overlay(bgr, zone, row):
    """Display the real crop with the 3-D centre and projected closing line."""
    left, top, right, bottom = gp.SHEETS[zone]
    view = bgr[top:bottom, left:right]
    img = cv2.resize(view, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    def px(points):
        return np.rint((np.array(points)-[left, top])*3+1).astype('i')

    def path(points, color, width=3):
        pts = px(points)
        cv2.polylines(img, [pts], True, (38, 25, 8), width+3, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, color, width, cv2.LINE_AA)

    path(gp.QUADS[gp.ZONES.index(zone)], (181, 209, 106), 2)
    if row and 'center_px' in row:
        path(row['outline_px'], (255, 169, 66))
        center = px(row['center_px'])
        if 'sides_px' in row:
            ridges = 'ridge_lines_px' in row
            if ridges:
                for line in row['ridge_lines_px']:
                    path(line, (67, 202, 255), 4)
            a, b = px(row['sides_px'])
            axis = (b-a) / np.linalg.norm(b-a)
            for sign, pos in [(-1, a), (1, b)]:
                start = np.rint(pos+sign*axis*42).astype('i')
                end = pos if ridges else np.rint(pos-sign*axis*11).astype('i')
                for thick, color in ((11, (25, 39, 2)), (6, (102, 254, 138))):
                    cv2.arrowedLine(img, tuple(start), tuple(end), color, thick, cv2.LINE_AA,
                                    tipLength=.33)
                if ridges:
                    cv2.circle(img, tuple(pos), 8, (38, 25, 8), -1, cv2.LINE_AA)
                    cv2.circle(img, tuple(pos), 5, (67, 202, 255), -1, cv2.LINE_AA)
        for color, width in [((4, 8, 13), 9), ((65, 64, 255), 5)]:
            cv2.drawMarker(img, tuple(center), color, cv2.MARKER_CROSS, 35, width, cv2.LINE_AA)
        cv2.circle(img, tuple(center), 3, (238, 245, 255), -1, cv2.LINE_AA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return G.QPixmap.fromImage(G.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                        G.QImage.Format_RGB888))


class Card(W.QFrame):
    def __init__(self, zone, reset, demo, collected, toggle):
        super().__init__()
        self.zone = zone
        self.setObjectName('panel')
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)
        row = W.QHBoxLayout()
        row.addWidget(label(gp.ZONE[zone] + ('  위쪽' if zone == 2 else '  아래쪽'), 19, SKY, True))
        self.state = label('', 14, MINT, True)
        row.addStretch()
        row.addWidget(self.state)
        self.live_view = False
        self.frozen = None
        if not demo:
            self.switch = button('현재 영상', toggle)
            self.pickup = button('가져감 완료', collected)
            self.switch.setEnabled(False)
            self.pickup.setEnabled(False)
            self.pickup.setToolTip('이 칸에서 물건을 가져간 뒤 누르세요. 로봇 명령은 보내지 않습니다.')
            self.pickup.setAccessibleName(gp.ZONE[zone] + ' 가져감 완료')
            for widget in (self.switch, self.pickup, button('초기화', reset)):
                row.addWidget(widget)
        layout.addLayout(row)
        self.canvas = label('첫 동기화 영상 대기 중', 14, FAINT)
        self.canvas.setAlignment(C.Qt.AlignCenter)
        self.canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(160)
        self.canvas.setStyleSheet('background:#0e1928;color:#a9bfd3;border-radius:6px')
        layout.addWidget(self.canvas, 1)
        self.name = label('', 18, '#ffffff', True)
        self.meta = label('', 14, FAINT)
        layout.addWidget(self.name)
        layout.addWidget(self.meta)
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        for j, key in enumerate(('NERO 추정 · mm', 'X', 'Y', 'Z')):
            title = label(key, 13, FAINT, True)
            if j:
                title.setAlignment(C.Qt.AlignRight)
            grid.addWidget(title, 0, j)
            grid.setColumnStretch(j, 4 if not j else 3)
        self.values = {}
        for i, (key, title) in enumerate([('base_center_mm', '물체 중심'), ('hover_mm', '파지 접근점'),
                                          ('tcp_mm', '팁 끝 중앙')], 1):
            grid.addWidget(label(title, 14, SKY if i == 1 else FAINT), i, 0)
            self.values[key] = []
            for j in range(1, 4):
                number = label('—', 17, SKY if i == 1 else '#f2f8fd', True)
                number.setAlignment(C.Qt.AlignRight)
                grid.addWidget(number, i, j)
                self.values[key].append(number)
        layout.addLayout(grid)
        self.direction = label('', 15, MINT, True)
        self.note = label('', 14, GOLD)
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(44)
        layout.addWidget(self.direction)
        layout.addWidget(self.note)
        self.render(None, '대기', None)

    def render(self, item, state, identity):
        review = bool(item and item['status'] == 'review')
        if hasattr(self, 'pickup'):
            self.pickup.setEnabled(bool(item))
            self.switch.setEnabled(bool(item))
            if not item:
                self.live_view = False
                self.frozen = None
            self.switch.setText('확정 사진' if self.live_view else '현재 영상')
        headline = '재확인' if review else state
        self.state.setText((identity+' · ' if identity else '') + headline)
        self.state.setStyleSheet(f'font-size:14px;font-weight:700;color:{GOLD if review else MINT}')
        for key, values in self.values.items():
            for j, lab in enumerate(values):
                lab.setText(f'{item[key][j]:.1f}' if item and key in item else '—')
        if not item or 'center_px' not in item:
            self.name.setText('물체 판정 대기')
            self.meta.setText('한 칸에 한 개씩 무늬 안쪽에 놓으세요.')
            self.direction.setText('닫힘 방향   —       파지 폭   —')
            self.note.setText('15쌍의 컬러·깊이를 확인하고 ID를 고정합니다.')
            return
        self.name.setText(f"{gp.COLOR[item['color']]} {item['name']} mm  ·  {gp.POSTURE[item['posture']]}")
        self.meta.setText(f"규격 {item['votes']}/{item['frames']}표    ·    후보 높이 {item['nominal_height_mm']} mm"
                          f"    ·    모델 추정 {item['model_height_mm']:.1f} mm")
        if 'closing_deg' in item:
            span = '모서리 간격' if 'ridge_height_mm' in item else '폭'
            self.direction.setText(f"닫힘 {item['closing_deg']:.1f}°    ·    {span} {item['span_mm']:.1f} mm"
                                   f"    ·    {item['mode']}")
        else:
            self.direction.setText('서로 다른 방향이 검출되어 팁 좌표를 보류했습니다.')
        if 'ridge_height_mm' in item:
            heights = (f"모서리 높이 {item['ridge_height_mm']:.1f} mm    ·    "
                       f"팁 홈 높이 {item['groove_height_mm']:.1f} mm")
            self.note.setText(' · '.join(item['notes']) + '\n' + heights if item['notes'] else heights)
        elif item['notes']:
            choices = sorted(set(item['height_choices_mm'] + [item['contour_height_mm'], item['edge_height_mm']]))
            self.note.setText(' · '.join(item['notes']) + ('    높이 후보 ' + ' / '.join(map(str, choices)) +
                              ' mm' if len(choices) > 1 else ''))
        else:
            self.note.setText(f"무늬판에서 팁 끝까지 {item['tip_height_mm']:.1f} mm    ·    "
                              f"바닥 Z 추정 {item['floor_mm'][2]:+.1f} mm")

    def draw(self, image, row, snapshot=None):
        if row and snapshot is not None and not self.live_view:
            if self.frozen is None:
                self.frozen = overlay(snapshot, self.zone, row)
            pix = self.frozen
        elif image is not None:
            pix = overlay(image, self.zone, None if self.live_view else row)
        else:
            self.canvas.setText('실시간 영상 대기 중')
            return
        self.canvas.setPixmap(pix.scaled(self.canvas.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation))


class Window(W.QWidget):
    def __init__(self, estimator, stream=None, replay=None):
        super().__init__()
        self.setWindowTitle('NERO   |   D435i 파지 좌표 미리보기   ·   구동 없음')
        self.estimator, self.stream, self.replay = estimator, stream, replay
        self.demo = stream is None
        self.source_index = 0
        self.current = None
        self.counter = self.last = 0
        self.arrival = time.monotonic_ns()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = {}
        self.tracks = {z: (gp.LiveSheet(z) if self.demo else gp.DisplaySheet(z)) for z in gp.ZONES}
        self.setStyleSheet(STYLE)
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(21, 15, 21, 14)
        outer.setSpacing(10)
        head = W.QHBoxLayout()
        head.addWidget(label('NERO    파지 좌표', 24, '#ffffff', True))
        head.addWidget(label('   녹화 재생' if self.demo else '   실시간 D435i', 15, SKY, True))
        head.addStretch()
        self.info = label('카메라 연결 중', 14, FAINT)
        head.addWidget(self.info)
        if self.demo:
            self.prev = button('이전', lambda: self.jump(-1))
            self.next = button('다음', lambda: self.jump(1))
            head.addWidget(self.prev)
            head.addWidget(self.next)
        else:
            reset = button('전체 초기화', lambda: self.reset(gp.ZONES))
            reset.setObjectName('main')
            head.addWidget(reset)
        outer.addLayout(head)
        hint = label('좌표 검증 전  ·  로봇 구동 없음' + ('' if self.demo else
                     '     |     확정 사진과 수치는 수거할 때까지 고정됩니다. 물건을 가져간 칸에서 ‘가져감 완료’를 누르세요.'), 14, GOLD, True)
        hint.setStyleSheet('background:#352e24;color:#ffd184;border-radius:7px;padding:9px 13px;font-weight:600')
        outer.addWidget(hint)
        body = W.QHBoxLayout()
        body.setSpacing(14)
        self.cards = {}
        for zone in gp.ZONES:
            card = Card(zone, lambda _, z=zone: self.reset([z]), self.demo,
                        lambda _, z=zone: self.collect(z), lambda _, z=zone: self.toggle_view(z))
            self.cards[zone] = card
            body.addWidget(card, 1)
        outer.addLayout(body, 1)
        foot = W.QHBoxLayout()
        for text, color in [('＋ 물체 중심', RED), ('→ ← G2 닫힘 방향', MINT), ('□ 도형 윤곽', SKY),
                            ('● 모서리', GOLD)]:
            foot.addWidget(label(text + '   ', 14, color, True))
        foot.addStretch()
        foot.addWidget(label('base_link 기준   ·   각도는 X축에서 반시계 방향', 13, FAINT))
        self.detail = button('좌표 상세', self.details)
        foot.addWidget(self.detail)
        outer.addLayout(foot)
        self.popup = W.QDialog(self)
        self.popup.setWindowTitle('미리보기 좌표 상세  ·  이동 명령 없음')
        self.popup.resize(690, 595)
        content = W.QVBoxLayout(self.popup)
        content.addWidget(label('JSON   ·   위치 mm   /   회전 xyzw   /   입력 영상 시각 ns', 15, GOLD, True))
        self.raw = W.QPlainTextEdit()
        self.raw.setReadOnly(True)
        content.addWidget(self.raw)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        if self.demo:
            self.jump(0)

    def details(self):
        self.refresh_details()
        self.popup.show()

    def refresh_details(self):
        data = [s.item for s in self.tracks.values() if s.item]
        stamps = tuple((r['zone'], r['stamp_ns'], r.get('preview_id')) for r in data)
        if getattr(self, '_details_stamps', None) != stamps:
            self._details_stamps = stamps
            self.raw.setPlainText(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))

    def show_state(self, z):
        slot = self.tracks[z]
        card = self.cards[z]
        card.render(slot.item, slot.state, slot.identity)
        card.draw(self.current, slot.item, getattr(slot, 'image', None))
        if slot.item and not self.demo:
            when = time.strftime('%H:%M:%S', time.localtime(slot.item['stamp_ns']/1e9))
            view = '현재 영상 · 확정 시각' if card.live_view else '확정 사진'
            if slot.item['status'] == 'review':
                view = '현재 영상 · 재확인' if card.live_view else '판정 사진 · 재확인'
            card.meta.setText(f"{view} {when}    ·    {slot.item['votes']}/{slot.item['frames']}표"
                              f"    ·    높이 {slot.item['nominal_height_mm']} mm")
        if self.popup.isVisible():
            self.refresh_details()

    def toggle_view(self, z):
        card = self.cards[z]
        if self.tracks[z].item:
            card.live_view = not card.live_view
            self.show_state(z)

    def collect(self, z):
        slot = self.tracks[z]
        if slot.item is not None:
            self.collection_complete(z, slot.identity, slot.item['stamp_ns'])

    def collection_complete(self, zone, identity, stamp_ns):
        # Only a button supplies this acknowledgement today. A future robot
        # callback must match the original dispatch and enter on the UI thread.
        if self.demo or zone not in self.tracks:
            return False
        if not self.tracks[zone].collected(zone, identity, stamp_ns):
            return False
        print('가져감 완료', zone, identity, stamp_ns, flush=True)
        self.show_state(zone)
        return True

    def reset(self, zones):
        for z in zones:
            self.tracks[z].reset()
            self.show_state(z)

    def jump(self, delta):
        if self.pending:
            return
        self.source_index = (self.source_index + delta) % len(self.replay)
        path = self.replay[self.source_index]
        self.reset(gp.ZONES)
        self.info.setText(f'녹화 {self.source_index+1} / {len(self.replay)}    ·    {path.name}')
        video = gp.read_video(path)
        self.current = video[len(video)//2][1]
        self.prev.setEnabled(False)
        self.next.setEnabled(False)
        for z, s in self.tracks.items():
            s.state = '판정 중'
            s.busy = True
            self.show_state(z)
        self.pending[self.worker.submit(self.estimator.estimate, video)] = {
            z: t.generation for z, t in self.tracks.items()}

    def finish(self):
        for job, tokens in list(self.pending.items()):
            if not job.done():
                continue
            del self.pending[job]
            if self.demo:
                self.prev.setEnabled(True)
                self.next.setEnabled(True)
            results = job.result()
            for z, token in tokens.items():
                t = self.tracks[z]
                if token != t.generation:
                    continue
                item = results[z]
                if item['status'] == 'empty':
                    t.invalidate('빈칸')
                elif t.accept(token, item, f'P{self.counter+1:03d}'):
                    self.counter += 1
                    print('Preview', z, t.identity, item['key'], item['status'], item['notes'], flush=True)
                self.show_state(z)

    def expire(self, reason):
        self.current = None
        for z, s in self.tracks.items():
            s.invalidate(reason)
            self.show_state(z)
            if s.item is None or self.cards[z].live_view:
                self.cards[z].canvas.setText(reason)
        self.info.setText(reason)

    def live(self):
        tick = time.monotonic_ns()
        exposure = self.stream.latest[-1] if self.stream.latest else None
        if exposure is None or exposure[0] <= self.last:
            if tick - self.arrival >= gp.STALE_NS:
                self.expire(self.stream.error)
            return
        ts, bgr, _ = exposure
        if time.time_ns() - ts >= gp.STALE_NS:
            self.expire('지난 영상 · 새 영상 대기')
            return
        self.last, self.arrival = ts, tick
        if self.current is None:
            print('First synchronised color/depth pair', ts, flush=True)
        self.current = bgr
        self.info.setText('동기화 영상  ' + time.strftime('%H:%M:%S', time.localtime(ts/1e9)))
        for z, track in self.tracks.items():
            if track.item is not None:
                if self.cards[z].live_view:
                    self.cards[z].draw(bgr, None)
                continue
            ready = track.observe(exposure)
            if ready:
                token, video = ready
                self.pending[self.worker.submit(self.estimator.estimate, video, (z,))] = {z: token}
            self.show_state(z)

    def tick(self):
        try:
            if not self.demo:
                self.live()
            self.finish()
        except Exception as exc:
            self.timer.stop()
            self.expire('영상 오류 · 확정값은 유지됩니다')
            traceback.print_exc()
            W.QMessageBox.warning(self, '미리보기 중지', str(exc) + '\n창을 닫고 다시 시작하세요.')

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for z, t in self.tracks.items():
            self.cards[z].draw(self.current, t.item, getattr(t, 'image', None))

    def closeEvent(self, event):
        self.timer.stop()
        self.popup.close()
        super().closeEvent(event)


def main():
    p = argparse.ArgumentParser(description='②·④ 파지 좌표 미리보기 전용. 제어 기능 없음.')
    p.add_argument('mode', choices=['demo', 'live'])
    p.add_argument('--grasp', required=True, action='store_true')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--minimized', action='store_true', help='다른 제어창을 가리지 않도록 최소화로 시작')
    p.add_argument('--recording', type=Path, help='demo에서 저장된 RGB-D NPZ 한 건 사용')
    p.add_argument('--singles', action='store_true', help='demo에서 최근 한 물체 104건을 차례로 검토')
    args = p.parse_args()
    if (args.recording or args.singles) and args.mode != 'demo':
        p.error('저장 영상은 demo에서만 열 수 있습니다.')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    app = W.QApplication(['grasp_window.py'])
    lock = None
    stream = win = ros = None
    try:
        if args.mode == 'live':
            lock = C.QLockFile(os.path.join(C.QStandardPaths.writableLocation(C.QStandardPaths.RuntimeLocation),
                                           'nero_grasp_preview.lock'))
            lock.setStaleLockTime(0)
            if not lock.tryLock():
                print('실시간 파지 좌표 창이 이미 열려 있습니다.')
                return 1
        model = gp.Estimator(args.device)
        if args.mode == 'live':
            from capture import Stream, rclpy
            rclpy.init(args=['--ros-args', '-r', '__node:=d435i_grasp_preview'])
            ros = rclpy
            stream = Stream()
            win = Window(model, stream=stream)
        else:
            from grasp_review import pairs, singles
            files = ([args.recording] if args.recording else
                     singles(gp.SINGLES)[1:] if args.singles else pairs())
            win = Window(model, replay=files)
        area = app.primaryScreen().availableGeometry()
        win.resize(min(1130, area.width()-38), min(828, area.height()-72))
        win.move(area.center()-win.rect().center())
        if args.minimized:
            win.showMinimized()
        else:
            win.show()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: app.quit())
        print('Grasp preview only', args.mode, args.device, flush=True)
        return app.exec_()
    finally:
        if win:
            win.worker.shutdown(wait=True, cancel_futures=True)
        if ros:
            ros.try_shutdown()
        if stream:
            stream.thread.join(2)
            stream.node.destroy_node()
        if lock and lock.isLocked():
            lock.unlock()


if __name__ == '__main__':
    sys.exit(main())
