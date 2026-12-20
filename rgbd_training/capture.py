"""D435i single-object guided capture. Read-only ROS, no robot interfaces."""
import sys
import time
import threading
import signal
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener, TransformException
from scipy.spatial.transform import Rotation

from recording import (JOBS, RAW, ZONES, K, T, QUADS, N, CROP, COLORS, KINDS, POSE,
                       session, store, inspect, save_burst)

TOPIC = '/nero_supply/d435i/'
FRAME = 'd435i_color_optical_frame'


class Stream:
    def __init__(self):
        self.node = rclpy.create_node('pattern_rgbd_recorder')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node)
        self.bridge = CvBridge()
        self.buffer = {}
        self.latest = deque(maxlen=1)
        self.error = '카메라 연결 중'
        self.info = False
        self.geometry = False
        self.last = time.time_ns()
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(CameraInfo, TOPIC+'color/camera_info', self.check, 10)
        for key, suffix in [('b', 'color/image_raw'), ('z', 'aligned_depth_to_color/image_raw')]:
            self.node.create_subscription(Image, TOPIC+suffix, lambda m, k=key: self.frame(m, k), qos)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()

    def spin(self):
        try:
            rclpy.spin(self.node)
        except (rclpy.executors.ExternalShutdownException, KeyboardInterrupt):
            pass

    def check(self, msg):
        self.info = (msg.header.frame_id == FRAME and (msg.width, msg.height) == (640, 480)
                     and not any(msg.d) and np.allclose(np.reshape(msg.k, (3, 3)), K))
        if not self.info:
            self.error = '카메라 내부 설정 확인 필요'

    def frame(self, m, key):
        ts = m.header.stamp.sec*10**9 + m.header.stamp.nanosec
        if ts <= self.last or m.header.frame_id != FRAME or not self.info:
            return
        if not self.geometry:
            try:
                tf = self.tf.lookup_transform(FRAME, 'd435i_depth_optical_frame', rclpy.time.Time()).transform
            except TransformException:
                self.error = '깊이 정렬 정보 대기 중'
                return
            r, t = tf.rotation, tf.translation
            self.geometry = (np.allclose(T[:3, :3], Rotation.from_quat([r.x,r.y,r.z,r.w]).as_matrix())
                             and np.allclose(T[:3, 3], [t.x,t.y,t.z]))
            if not self.geometry:
                self.error = '카메라 정렬 기준이 달라요'
                return
        pair = self.buffer.setdefault(ts, {})
        pair[key] = m
        if len(self.buffer) > 16:
            del self.buffer[min(self.buffer)]
        if len(pair) < 2 or pair['z'].encoding != '16UC1':
            return
        rgb = self.bridge.imgmsg_to_cv2(pair['b'], 'bgr8')
        z = self.bridge.imgmsg_to_cv2(pair['z'], 'passthrough')
        if rgb.shape == (480, 640, 3) and z.shape == (480,640):
            self.latest.append((ts, rgb.copy(), z.copy()))
            self.error = '동기화 영상 대기 중'
            self.last = ts
        for tick in list(self.buffer):
            if tick <= ts:
                del self.buffer[tick]


def short(j):
    return COLORS[j['color']] + ' ' + KINDS[j['family']]


class Window(W.QWidget):
    def __init__(self, stream):
        super().__init__()
        self.setWindowTitle('D435i | RGB-D Capture')
        self.setStyleSheet("""
          QWidget {background:#121d2a; color:#eaf2fc; font:17px 'Noto Sans CJK KR'}
          QPushButton, QComboBox {border:1px solid #405265; border-radius:7px; background:#23354a; padding:9px 13px}
          QPushButton:hover {background:#304e6e} QPushButton:disabled {color:#788696}
          QProgressBar {background:#263b50; border-radius:5px; border:0; max-height:10px}
          QProgressBar::chunk {background:#57dfbd; border-radius:5px}
          QComboBox QAbstractItemView {selection-background-color:#166759}
        """)
        self.stream = stream
        self.s = session()
        self.saved = self.s['saved']
        self.skipped = set(self.s['skipped'])
        self.paused = False
        self.executor = ThreadPoolExecutor(1)
        self.future = None
        self.i = 0
        self.last = 0
        self.reset()
        self.group = {}
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(26, 23, 26, 23)
        layout.setSpacing(26)
        l = W.QVBoxLayout()
        r = W.QVBoxLayout()
        layout.addLayout(l)
        layout.addLayout(r)
        def label(col, text='', size=17, color='#eaf2fc', bold=False):
            w = W.QLabel(text)
            w.setStyleSheet(f'color:{color};font-size:{size}px;font-weight:{700 if bold else 400};')
            col.addWidget(w)
            return w
        self.live = label(l, 'D435i     /     RGB + 깊이     ·     무늬 원본 보존', 18, '#84e8cf', True)
        self.image = label(l)
        self.image.setFixedSize(540, 696)
        self.stats = label(r, '', 17, '#8ed8ff', True)
        self.stats.setFixedWidth(510)
        self.last_done = label(r, '저장한 자료는 자동으로 이어집니다', 16, '#b4c7d7')
        r.addSpacing(10)
        self.object = label(r, '', 31, '#ffffff', True)
        self.dim = label(r, '', 20, '#cbddeb')
        self.zone = label(r, '', 39, '#64e8bf', True)
        self.how = label(r, '', 19)
        self.how.setFixedHeight(69)
        self.feedback = label(r, '', 20, '#ffda85', True)
        self.progress = W.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, N)
        r.addWidget(self.progress)
        self.next = label(r, '', 16, '#b4c7d7')
        r.addStretch()
        label(r, '물체 선택     ·     없는 규격은 건너뛰세요', 16, '#b4c7d7')
        self.select = W.QComboBox()
        self.select.setFixedWidth(510)
        for k, j in enumerate(JOBS):
            if j['group'] not in self.group:
                self.group[j['group']] = self.select.count()
                self.select.addItem(short(j)+'   '+j['guide'], k)
        self.select.activated.connect(self.select_group)
        r.addWidget(self.select)
        self.buttons = []
        def row(*items):
            h = W.QHBoxLayout()
            r.addLayout(h)
            for text, func in items:
                b = W.QPushButton(text)
                b.clicked.connect(func)
                h.addWidget(b)
                self.buttons.append(b)
        row(('일시 정지  [Space]', self.pause), ('다시 찍기  [R]', self.redo))
        row(('이 자세 건너뛰기  [S]', self.skip), ('이 물체 건너뛰기  [N]', self.skip_group))
        self.finish = label(r, '손을 빼면 자동 촬영  ·  저장 후 이동  ·  Q 종료', 16, '#a8c1d9')
        self.setMinimumWidth(1128)
        self.move(180, 230)
        self.goto(self.pending())
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(24)

    def reset(self):
        self.frames = []
        self.ref = None
        self.since = 0
        self.prev = None

    def pending(self):
        return next((i for i,j in enumerate(JOBS) if j['name'] not in self.saved
                     and j['name'] not in self.skipped), len(JOBS))

    def commit(self):
        self.s['skipped'] = sorted(self.skipped)
        store(self.s)

    def goto(self, idx):
        self.i = idx
        self.reset()
        self.progress.setValue(0)
        self.stats.setText(f"저장  {len(self.saved)} 배치   /   {len(self.saved)*N:,}쌍        건너뜀  {len(self.skipped)}")
        if idx == len(JOBS):
            self.object.setText('촬영 목록 완료')
            self.dim.setText('아래 목록에서 추가 촬영할 수 있어요')
            for label in (self.zone, self.how, self.next):
                label.clear()
            self.feedback.setText('저장 완료')
            return
        j = JOBS[idx]
        self.select.setCurrentIndex(self.group[j['group']])
        self.object.setText(short(j))
        self.dim.setText(j['guide'])
        n = j['zone']
        self.zone.setText(f"{n}번에 {POSE[j['pose']]} 놓기")
        if not j['pose']:
            msg = {'H':'육각형 면이 위로 보이게', 'B':'표시된 높이 방향을 세워서', 'C':'원형 면이 위로 보이게'}[j['family']]
        elif j['family'] == 'H':
            msg = '직사각형 면이 바닥에 닿게'
        else:
            msg = '직전과 다른 옆면을 바닥에' if j['pose']=='_other' else '긴 변이 바닥과 나란하게'
        msg += ' · 약 45° 돌려서' if n == 4 else ''
        self.how.setText(f'{msg}\n{6-n}번은 비우고 손을 빼 주세요')
        self.feedback.setText('배치 대기')
        k = idx+1
        if k < len(JOBS):
            p = JOBS[k]
            self.next.setText(f"다음    {short(p)}   /   {p['zone']}번   {POSE[p['pose']]}")
        else:
            self.next.setText('마지막 안내')
        print('GUIDE', j['name'], flush=True)

    def forward(self):
        idx = next((k for k in range(self.i+1, len(JOBS))
                    if JOBS[k]['name'] not in self.saved and JOBS[k]['name'] not in self.skipped), self.pending())
        self.goto(idx)

    def select_group(self, idx):
        start = self.select.itemData(idx)
        indices = [i for i,j in enumerate(JOBS) if j['group']==JOBS[start]['group']]
        for k in indices:
            self.skipped.discard(JOBS[k]['name'])
        self.commit()
        self.goto(next((k for k in indices if JOBS[k]['name'] not in self.saved), start))

    def skip(self, whole=False):
        if self.future or self.i == len(JOBS):
            return
        j = JOBS[self.i]
        for item in JOBS:
            if (item==j or (whole and item['group']==j['group'])) and item['name'] not in self.saved:
                self.skipped.add(item['name'])
        self.commit()
        self.forward()

    def skip_group(self):
        self.skip(True)

    def redo(self):
        if self.future or not self.saved:
            return
        name = list(self.saved)[-1]
        self.goto(next(k for k,j in enumerate(JOBS) if j['name'] == name))

    def pause(self):
        if self.future:
            return
        self.paused = not self.paused
        self.reset()
        self.buttons[0].setText('계속 촬영  [Space]' if self.paused else '일시 정지  [Space]')

    def keyPressEvent(self, e):
        if e.isAutoRepeat():
            return
        actions = {C.Qt.Key_Space:self.pause, C.Qt.Key_R:self.redo, C.Qt.Key_S:self.skip,
                   C.Qt.Key_N:self.skip_group, C.Qt.Key_Q:self.close}
        if e.key() in actions:
            actions[e.key()]()
        else:
            super().keyPressEvent(e)
    def saving(self, value):
        self.select.setDisabled(value)
        for b in self.buttons:
            b.setDisabled(value)

    def finish_save(self):
        job = JOBS[self.i]
        try:
            f = self.future.result()
            self.saved.pop(job['name'], None)
            self.saved[job['name']] = f
            self.skipped.discard(job['name'])
            self.commit()
            print('SAVED', f, len(self.saved), flush=True)
            self.last_done.setText(f"저장 완료    {short(job)}  ·  {job['zone']}번  ·  {POSE[job['pose']]}  {N}쌍")
            W.QApplication.beep()
            self.forward()
        except Exception as exc:
            print('ERROR', repr(exc), flush=True)
            self.reset()
            self.paused = True
            self.buttons[0].setText('계속 촬영  [Space]')
            self.last_done.setText('저장 오류 · 남은 용량과 저장 위치를 확인하세요')
        finally:
            self.future = None
            self.saving(False)

    def tick(self):
        if self.future is not None and self.future.done():
            self.finish_save()
        if not self.stream.latest:
            if time.monotonic()-self.last > 1.2 and self.future is None:
                self.reset()
                self.feedback.setText(self.stream.error)
            return
        ts, bgr, depth = self.stream.latest.popleft()
        self.last = time.monotonic()
        tile = cv2.resize(bgr[CROP], (540,696), interpolation=cv2.INTER_LINEAR)
        target = JOBS[self.i]['zone'] if self.i < len(JOBS) else None
        for zone, q in zip(ZONES, QUADS):
            pts = 2*(q-np.array([266,110], np.int32))
            col = (186, 234, 71) if zone==target else (171,148,127)
            cv2.polylines(tile, [pts], True, col, 4 if zone==target else 1, cv2.LINE_AA)
            cx, cy = 39, int(pts[0,1]+34)
            cv2.circle(tile, (cx, cy), 26, (36, 25, 16), -1, cv2.LINE_AA)
            cv2.putText(tile, str(zone), (cx-12,cy+12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3, cv2.LINE_AA)
        qi = G.QImage(tile.data, 540,696,tile.strides[0],G.QImage.Format_BGR888)
        self.image.setPixmap(G.QPixmap.fromImage(qi))
        if self.future or target is None:
            return
        if self.paused:
            self.feedback.setText('일시 정지 · 계속하려면 Space')
            self.progress.setValue(0)
            return
        j = JOBS[self.i]
        ob, msg = inspect(bgr, depth, j)
        now = ts / 1e9
        if ob is None or time.time()-now > .8:
            self.reset()
            self.progress.setValue(0)
            self.feedback.setText(msg or '최신 영상 대기')
            return
        if (self.ref is None or now-self.prev > .45
                or np.linalg.norm(ob['center']-self.ref['center']) > 2.8
                or abs(ob['area']/self.ref['area']-1) > .14
                or cv2.matchShapes(ob['hull'],self.ref['hull'],cv2.CONTOURS_MATCH_I1,0) > .12):
            self.reset()
            self.since = now
            self.ref = ob
            self.progress.setValue(0)
        self.prev = now
        if now-self.since < .85:
            self.feedback.setText('자세 확인 중 · 잠시 그대로 두세요')
            return
        self.frames.append((ts, bgr, depth, ob['hull']))
        self.feedback.setText(f'자동 촬영 중    {len(self.frames)} / {N}    ·    그대로 두세요')
        self.progress.setValue(len(self.frames))
        if len(self.frames) == N:
            self.saving(True)
            self.feedback.setText('저장 및 원본 대조 중 · 잠시만 기다리세요')
            self.future = self.executor.submit(save_burst, j, self.frames)

    def closeEvent(self, event):
        if self.future:
            self.finish_save()
        self.timer.stop()
        self.executor.shutdown()
        super().closeEvent(event)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    RAW.mkdir(exist_ok=True)
    app = W.QApplication(sys.argv)
    app.setStyle('Fusion')
    rclpy.init(args=[])
    stream = Stream()
    win = Window(stream)
    signal.signal(signal.SIGINT, lambda *_: win.close())
    signal.signal(signal.SIGTERM, lambda *_: win.close())
    win.show()
    try:
        app.exec_()
    finally:
        rclpy.try_shutdown()
        stream.thread.join(2)
        stream.node.destroy_node()
