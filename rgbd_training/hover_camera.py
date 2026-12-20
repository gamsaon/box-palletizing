"""One fresh camera observation and a short-lived local alignment session."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time

import numpy as np
import yaml

import grasp_preview as gp
from hover_target import PROFILE, propose
from supply_grid import PrintedFloor


def observation(item, transform, *, source):
    """Export vision measurements only. No old base pose, tip pose or motion flag."""
    if (item['status'] not in ('candidate', 'review') or 'closing_axis_base' not in item
            or item.get('axis_ambiguous') or item.get('frames') != gp.BURST
            or item.get('preview_only') is not True or item.get('motion_allowed') is not False):
        raise ValueError('물체 중심·규격·각도를 다시 확인하세요.')
    # A groove offset matters at contact, but not 100 mm above the object.
    if item['status'] == 'review' and not (item.get('code') == 'H1' and item['posture'] == 'side'
            and item['notes'] == ['팁 홈이 모서리보다 4.5 mm 높음']):
        raise ValueError('재확인 · '+' · '.join(item['notes']))
    with np.load(gp.REF, allow_pickle=False) as ref:
        reference = int(ref['ts'][0])
    return dict(zone=item['zone'], code=item['code'], color=item['color'], posture=item['posture'],
                height_mm=item['nominal_height_mm'], optical_mm=item['camera_center_mm'],
                axis_optical=(transform.rotation.T @ item['closing_axis_base']).tolist(),
                stamp_ns=int(item['stamp_ns']), frame=item['camera_frame'], serial=item['serial'],
                reference_ns=reference, source=source)


def check_camera(node):
    from rcl_interfaces.srv import GetParameters
    import rclpy
    client = node.create_client(GetParameters, '/nero_supply/d435i/get_parameters')
    try:
        if not client.wait_for_service(timeout_sec=5):
            raise RuntimeError('D435i 카메라 정보가 없습니다.')
        f = client.call_async(GetParameters.Request(names=['serial_no']))
        rclpy.spin_until_future_complete(node, f, timeout_sec=4)
        if not f.done() or f.result().values[0].string_value.lstrip('_') != gp.SERIAL:
            raise RuntimeError('등록한 D435i 일련번호가 아닙니다.')
        end = time.monotonic()+5
        while True:
            for topic in ('color/image_raw', 'aligned_depth_to_color/image_raw', 'color/camera_info'):
                pubs = node.get_publishers_info_by_topic('/nero_supply/d435i/'+topic)
                if [(p.node_name, p.node_namespace) for p in pubs] != [('d435i', '/nero_supply')]:
                    break
            else:
                return
            if time.monotonic() >= end:
                raise RuntimeError('D435i 단일 영상 발행자 확인 필요 · '+topic)
            rclpy.spin_once(node, timeout_sec=.05)
    finally:
        node.destroy_client(client)


def capture(stream):
    # Never count exposures from before the operator chose a sheet.
    after = time.time_ns()
    frames = []
    end = time.monotonic()+10
    while len(frames) < gp.BURST and time.monotonic() < end:
        frame = stream.latest[-1] if stream.latest else None
        if frame is not None and frame[0] > (frames[-1][0] if frames else after):
            if frames and frame[0] - frames[-1][0] > gp.PAIR_GAP_NS:
                frames.clear()
            if 0 <= time.time_ns() - frame[0] < gp.STALE_NS:
                frames.append(frame)
        time.sleep(.005)
    if len(frames) != gp.BURST:
        raise RuntimeError(stream.error+' · 새 컬러·깊이 15쌍 수집 실패')
    return frames


def lock_sheet(video, row, floor, transform, *, source):
    z = row['zone']
    idx = gp.ZONES.index(z)
    if not floor.present(floor.background(video[-1][1], gp.K), idx):
        raise ValueError('기준 무늬판을 다시 확인하세요.')
    if row['status'] == 'empty':
        raise ValueError('빈칸')
    track = gp.LiveSheet(z)
    ready = None
    for frame in video:
        ready = track.observe(frame)
    if ready is None or not track.accept(ready[0], row, 'align-'+str(z)):
        raise ValueError('정지한 물체 한 개와 깊이 영상을 확인하세요.')
    return track, observation(row, transform, source=source)


class Watch:
    """Invalidate permanently on movement, occlusion, lost frames or lost paper."""
    def __init__(self, stream, track, floor, folder):
        self.stream, self.track, self.floor, self.folder = stream, track, floor, folder
        self.start = track.last
        self.stop_reason = ''
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.index = gp.ZONES.index(track.zone)

    def write(self, reason):
        self.stop_reason = reason
        path = self.folder/'watch.tmp'
        path.write_text(json.dumps(dict(zone=self.track.zone, start=self.start,
                                        last=self.track.last, reason=reason), ensure_ascii=False))
        os.replace(path, self.folder/'watch.json')

    def update(self, frame):
        ts, image, _ = frame
        if not 0 <= time.time_ns() - ts < gp.STALE_NS:
            return '영상 시간 확인 필요'
        if ts < self.track.last or ts - self.track.last > gp.PAIR_GAP_NS:
            return '영상 불연속'
        self.track.observe(frame)
        if not self.track.item:
            return self.track.state
        if not self.floor.present(self.floor.background(image, gp.K), self.index):
            return '무늬판 이동 또는 가림'
        return ''

    def catch_up(self):
        # Include every synchronized pair buffered during inference. A hand
        # briefly covering the parcel must invalidate even if it has left.
        frames = self.stream.latest.copy()
        if not frames or frames[0][0] > self.track.last or frames[-1][0] < self.track.last:
            return '영상 기록 누락'
        for frame in frames:
            if frame[0] > self.track.last:
                reason = self.update(frame)
                if reason:
                    return reason
        if not 0 <= time.time_ns()-self.track.last < gp.STALE_NS:
            return '영상 시간 확인 필요'
        return ''

    def run(self):
        try:
            while not self.stop.wait(.01):
                last = self.track.last
                reason = self.catch_up()
                if not reason and last == self.track.last:
                    continue
                self.write(reason)
                if reason:
                    return
        except Exception as e:
            self.write('카메라 감시 중단 · '+str(e))

    def __enter__(self):
        reason = self.catch_up()
        if reason:
            raise RuntimeError(reason)
        self.write('')
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def read_zone():
    import termios
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    key = input('위쪽 ②는 2, 아래쪽 ④는 4 입력 · Enter 취소 > ').strip()
    if key not in ('2', '4'):
        raise ValueError('선택 취소 · 움직이지 않습니다.')
    return int(key)


def run(args):
    from capture import Stream, rclpy
    from rclpy.signals import SignalHandlerOptions
    if not args.check and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError('물체 선택은 현장 터미널에서만 할 수 있습니다.')
    cfg = yaml.safe_load((gp.FIELD/'field_setup.yaml').read_text())
    floor = PrintedFloor(yaml.safe_load(PROFILE.read_text()))
    print('D435i 상공 보정 ·', '카메라 확인만' if args.check else
          'RViz 검토 및 직접 확인 후 1회 이동' if args.execute else 'RViz 경로 확인만')
    print('물체 윗면 추정치 +100 mm · G2 개도 유지 · 자동 하강·집기·복귀 없음')
    if args.center_only:
        print('중심 위치만 대조 · 파지축 대신 위치에 맞춘 별도 수직 자세를 사용합니다.')
    if args.execute:
        s = subprocess.run([gp.FIELD/'start_nero.sh', '--status'], text=True, stdout=subprocess.PIPE)
        print(s.stdout, end='')
        if s.returncode or 'OK NERO 7/7 · G2 ON ·' not in s.stdout:
            raise RuntimeError('팔·그리퍼 정상 기동 확인 필요 · 자동 기동하지 않습니다.')
    selected = None if args.check else read_zone()
    net = gp.Estimator('cpu')
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    stream = None
    try:
        node = rclpy.create_node('d435i_hover_probe', enable_rosout=False, start_parameter_services=False)
        try:
            check_camera(node)
        finally:
            node.destroy_node()
        stream = Stream()
        stream.latest = deque(maxlen=gp.BURST+1)
        video = capture(stream)
        rows = net.estimate(video)
        locks = {}
        for z, item in rows.items():
            try:
                track, obs = lock_sheet(video, item, floor, net.transform, source='live')
                p = propose(obs, cfg, center_only=args.center_only)
                print(gp.ZONE[z], gp.COLOR[item['color']], item['name'], 'mm', gp.POSTURE[item['posture']],
                      '· 상공 XYZ 추정 mm', p.xyz_mm.tolist())
                locks[z] = track, obs
            except ValueError as exc:
                print(gp.ZONE[z], str(exc))
        if args.check:
            return 0
        if selected not in locks:
            raise RuntimeError('선택한 칸에 확정 가능한 물체가 없습니다. 다른 칸으로 전환하지 않습니다.')
        track, obs = locks[selected]
        with tempfile.TemporaryDirectory(prefix='nero_hover_live_', dir='/tmp') as tmp:
            path = Path(tmp)
            (path/'camera.json').write_text(json.dumps(obs, allow_nan=False))
            with Watch(stream, track, floor, path):
                action = 'execute' if args.execute else 'plan'
                options = ['--center-only'] if args.center_only else []
                return subprocess.call([gp.FIELD/'run_field.sh', 'camera-hover', str(path), action, *options])
    finally:
        rclpy.try_shutdown()
        if stream:
            stream.thread.join(2)
            stream.node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description='②·④ 중 한 물체의 상공만 확인합니다.')
    parser.add_argument('mode', choices=['live'])
    parser.add_argument('--hover', required=True, action='store_true')
    parser.add_argument('--center-only', action='store_true', help='파지 방향을 맞추지 않고 중심만 대조')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--execute', action='store_true', help='현장에서 승인한 경로만 1회 이동')
    modes.add_argument('--check', action='store_true', help='현재 두 칸의 카메라 판정만 확인')
    modes.add_argument('--gui', action='store_true', help='MoveIt 경로·현장 승인·수동 보정점 창')
    args = parser.parse_args()
    try:
        if args.gui:
            from moveit_window import run_gui
            return run_gui()
        return run(args)
    except (ValueError, RuntimeError, KeyboardInterrupt, EOFError, OSError) as e:
        print('상공 보정 중단 ·', str(e) or '사용자 취소', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
