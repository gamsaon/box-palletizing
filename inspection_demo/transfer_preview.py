"""Offline only. A successful grasp and lift are inputs to this rehearsal.

No ROS, camera, driver or motion calls. The display points are not trajectories.
"""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import select
import sys
from time import monotonic

import numpy as np
import yaml

from g2_effort import GripStop
from hover_target import CATALOG, Proposal, vec
from pick_geometry import geometry

HERE = Path(__file__).resolve().parent


def settings(bottom_z):
    preview = yaml.safe_load((HERE / 'transfer_preview.yaml').read_text())
    # This demonstration always uses the published example, even on a configured workstation.
    field = yaml.safe_load((HERE / 'field_setup.example.yaml').read_text())
    if preview['preview_only'] is not True or preview['frame'] != 'base_link':
        raise ValueError('NERO base_link 기준 모의 설정만 사용할 수 있습니다.')
    if bottom_z not in (field['pick_bottom_z_mm'], field['pick_fallback_z_mm']):
        raise ValueError('설정된 물체 밑면 인양 높이를 선택하세요.')
    # Always use the design center. Never promote a measured pose into this demo.
    field.update(pick_bottom_z_mm=bottom_z, station_input_xyz_mm=None)
    wait = preview['label_wait_seconds']
    remaining_seconds(0, wait, 0)
    return field, vec(preview['label_object_xy_mm'], 2), wait


def postures():
    for code, dims in CATALOG.items():
        heights = dims[-1:] if code.startswith('C') else sorted(set(dims))
        for h in heights:
            yield code, h


def grasp(cfg, code, height):
    """The mock object is on a level reference plane and has zero yaw."""
    posture = 'upright' if height == CATALOG[code][-1] else 'side'
    obs = dict(zone=4, code=code, height_mm=height, posture=posture)
    p = Proposal(obs, np.array([0., 0., height/2]),
                 np.array([0., 0., height + cfg['hover_above_top_mm']]),
                 0., height, np.empty((0, 3)), False, {})
    return geometry(p, cfg)


def tall_objects(cfg):
    # The existing geometry requires 4 mm of free space per finger.
    available = cfg['jaw_zero_gap_mm'] + GripStop.OPEN_MM - 8
    for code, height in postures():
        if height >= 90:
            g = grasp(cfg, code, height)
            tip = g.tcp_z_mm - g.floor_z_mm
            yield code, g.width_mm, tip + cfg['tip_contact_to_end_mm'], height - available


@dataclass(frozen=True)
class PreviewPoints:
    label_tcp_mm: tuple
    station_high_tcp_mm: tuple
    release_tcp_mm: tuple


def preview_points(g, cfg, label_xy):
    """Illustration only. Upright object, parallel tray, fixed grasp and yaw."""
    x, y, z = vec(cfg['station_alignment_xyz_mm'])
    tip = g.tcp_z_mm - g.floor_z_mm
    return PreviewPoints((*vec(label_xy, 2), g.lift_z_mm),
                         (x, y, g.lift_z_mm),
                         (x, y, z + cfg['release_gap_mm'] + tip))


def remaining_seconds(stopped_at, wait_seconds, now):
    """Use the same monotonic clock for the confirmed stop and each update."""
    if (not all(type(v) in (int, float) and math.isfinite(v)
                for v in (stopped_at, wait_seconds, now))
            or wait_seconds <= 0 or now < stopped_at):
        raise ValueError('정지 시각과 양수인 대기 시간을 확인하세요.')
    return max(0., wait_seconds - (now - stopped_at))


class TransferPreview:
    """Single-use mock stop and placement. Produces no PC or device events."""

    def __init__(self, code='C3', bottom_z=235):
        cfg, xy, self.wait_seconds = settings(bottom_z)
        g = grasp(cfg, code, CATALOG[code][-1])
        self.points = preview_points(g, cfg, xy)
        self.state = 'approaching'
        self.stopped_at = None

    def stop(self, *, grip_lost=False):
        if self.state in ('approaching', 'waiting', 'ready_to_place'):
            self.state = 'grip_lost' if grip_lost else 'stopped'

    def confirm_stop(self, now):
        if self.state != 'approaching':
            raise RuntimeError('한 번만 정지할 수 있습니다.')
        remaining_seconds(now, self.wait_seconds, now)
        self.stopped_at = now
        self.state = 'waiting'

    def advance(self, now, *, holding=True, cancelled=False):
        if self.state != 'waiting':
            raise RuntimeError('하부 카메라 위에서 대기 중인 경우에만 진행할 수 있습니다.')
        if cancelled or holding is not True:
            self.stop(grip_lost=holding is not True)
            return None
        try:
            left = remaining_seconds(self.stopped_at, self.wait_seconds, now)
        except ValueError:
            self.stop()
            raise
        if left == 0:
            self.state = 'ready_to_place'
        return left

    def confirm_placed(self):
        if self.state != 'ready_to_place':
            raise RuntimeError('대기를 완료한 경우에만 모의 안착을 확인할 수 있습니다.')
        self.state = 'placed'


def wait_at_label(sim):
    """In this offline demo the arm is assumed to have reached a full stop."""
    sim.confirm_stop(monotonic())
    inputs = [sys.stdin]
    try:
        left = sim.wait_seconds
        while sim.state == 'waiting':
            ready, _, _ = select.select(inputs, [], [], left)
            key = sys.stdin.readline() if ready else None
            if key == '':
                inputs = []  # Allow an unattended, offline CLI run.
            command = (key or '').strip().lower()
            left = sim.advance(monotonic(), holding=command != 'l', cancelled=command == 'q')
    except KeyboardInterrupt:
        sim.stop()


def show(name, xyz):
    print(name, '· 팁 끝 XYZ', ' '.join(f'{v:.1f}' for v in xyz))


def description(code):
    shape = {'B': '직육면체 ', 'C': '원기둥 Ø', 'H': '육각기둥 대변 '}[code[0]]
    return shape + '×'.join(map(str, CATALOG[code]))


def main():
    parser = argparse.ArgumentParser(description='NERO 하부 촬영·안착 모의 확인. 실제 장비와 연결하지 않습니다.')
    parser.add_argument('--model', choices=sorted(CATALOG), default='C3', help='세운 물체 코드')
    parser.add_argument('--bottom-z', choices=(235, 165), type=int, default=235, help='인양 후 물체 밑면 Z (mm)')
    args = parser.parse_args()
    cfg, _, _ = settings(args.bottom_z)
    print('오프라인 모의 · 실제 이동, 촬영, 충돌·도달 검증 없음 · NERO base_link · mm')
    print('세운 높이 90 이상 · 긴 옆면에 팁을 대고 짧은 폭으로 파지')
    for code, width, groove, excess in tall_objects(cfg):
        print(f'{description(code)} ({code}) · 파지 폭 {width:.2f} · 홈 높이 {groove:.1f}'
              f' · 긴 축 양끝은 허용 폭보다 {excess:.2f} 큼')
    sim = TransferPreview(args.model, args.bottom_z)
    print(f'P001 · {description(args.model)} 세움 · 파지·인양 성공 가정 · 물체 밑면 Z {args.bottom_z}')
    show('하부 카메라 위 도착·정지 가정', sim.points.label_tcp_mm)
    print(f'{sim.wait_seconds:g}초 후 자동 모의 안착 · 중단 q / 파지 상실 l 입력 후 Enter', flush=True)
    wait_at_label(sim)
    if sim.state != 'ready_to_place':
        print('파지 상실' if sim.state == 'grip_lost' else '모의 중단', '· 안착과 자동 재개 없음')
        return
    print('대기 시간 경과 · 촬영 및 판독 여부는 미확인')
    show('투입 받침 중심 상공', sim.points.station_high_tcp_mm)
    show('손 열기 직전', sim.points.release_tcp_mm)
    sim.confirm_placed()
    print('모의 안착 완료 · 실제 로봇·검사 PC에 보낸 명령이나 완료 신호 없음')


if __name__ == '__main__':
    main()
