"""Geometry for one supervised D435i alignment waypoint. No ROS or motion.

Only camera observations cross the host/container boundary. Never import a
grasp TCP, trajectory, saved goal or permission flag from the preview window.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from object_identity import MODELS

HERE = Path(__file__).resolve().parent
ZONES = (2, 4)
PROFILE = HERE / 'supply_d435i.yaml'
SERIAL = 'SET_D435I_SERIAL'
FRAME = 'd435i_color_optical_frame'
CATALOG = {k: v for group in MODELS.values() for k, v in group.items()}
# The two physical specimens used in the D435i recordings.
CATALOG.update(H1=(51, 70), H2=(61, 50))
MAX_HEIGHT = max(max(dims) for dims in CATALOG.values())
FIELDS = {'zone', 'code', 'color', 'posture', 'height_mm', 'optical_mm', 'axis_optical',
          'stamp_ns', 'serial', 'frame', 'reference_ns', 'source'}
PICK_PROFILES = {
    f'{code}_{posture}_{h}': (code, posture, h)
    for code, dims in CATALOG.items()
    for posture, heights in [('upright', dims[-1:]), ('side', () if code.startswith('C') else dims[:-1])]
    for h in heights
}
NO_TRIM = (0., 0., 0., 0.)


def vec(value, count=3):
    a = np.asarray(value)
    if a.shape != (count,) or a.dtype.kind not in 'ifu' or not np.isfinite(a).all():
        raise ValueError('좌표에 유한한 숫자가 필요합니다.')
    return a.astype(float)


def pick_trim(cfg, profile):
    """base_link XY estimate, TCP contact height and closing yaw, in mm and degrees."""
    table = cfg.get('pick_offsets_mm_deg', {})
    if not isinstance(table, dict) or set(table) - PICK_PROFILES.keys() or profile not in PICK_PROFILES:
        raise ValueError('등록된 규격·자세·높이별 파지 보정값을 확인하세요.')
    values = table.get(profile, NO_TRIM)
    if (not isinstance(values, (list, tuple)) or len(values) != 4
            or any(type(v) not in (int, float) or not np.isfinite(float(v)) for v in values)):
        raise ValueError('파지 보정은 X, Y, Z(mm), 닫힘축 각도(°) 네 숫자입니다.')
    # The two fingers are interchangeable, so one half turn describes every axis.
    if not -90 <= values[3] <= 90:
        raise ValueError('닫힘축 보정은 같은 축의 짧은 회전으로 입력하세요 (−90°~+90°).')
    return tuple(map(float, values))


def hover_transform(cfg):
    """Reuse the direct NERO calibration for alignment, retaining D435i intrinsics."""
    path = Path(cfg['calibration_file'])
    if not path.is_absolute() or not path.is_file():
        raise ValueError('기존 NERO–D435 보정 파일을 확인하세요.')
    data = json.loads(path.read_text())
    if (data['schema_version'], data['base_frame'], data['optical_frame']) != (
            1, 'base_link', 'd435_color_optical_frame'):
        raise ValueError('원본 D435 광학 프레임과 NERO 기준을 확인하세요.')
    tf = data['base_to_optical']
    vec(tf['translation'])
    if not np.isclose(np.linalg.norm(vec(tf['quaternion_xyzw'], 4)), 1.):
        raise ValueError('원본 카메라 회전을 확인하세요.')
    # Apply this translation in base_link exactly once, for D435i only.
    shift = vec(cfg['d435i_offset_mm'])
    return dict(tf, translation=(vec(tf['translation']) + shift / 1000).tolist())


@dataclass(frozen=True)
class Proposal:
    observation: dict
    center_mm: np.ndarray
    xyz_mm: np.ndarray
    yaw: float
    top_mm: float
    sheets_mm: np.ndarray
    center_only: bool
    base_to_optical: dict
    pick_trim: tuple = NO_TRIM

    @property
    def heading(self):
        # When requested explicitly, only the vertical centre matters. Use
        # the radial direction with the G2's fixed 45 degree mount offset.
        angle = np.arctan2(self.xyz_mm[1], self.xyz_mm[0]) + np.pi/4 if self.center_only else self.yaw
        return angle + np.deg2rad(self.pick_trim[3])

    @property
    def zone(self):
        return self.observation['zone']

    @property
    def signature(self):
        # Operator reads back a single absolute waypoint, including the sign.
        word = 'CENTER' if self.center_only else 'HOVER'
        sig = word + ' ' + str(self.zone) + ' ' + ' '.join(f'{p:.1f}' for p in self.xyz_mm)
        # Bind the host approval to the same adjustments in the planner, even
        # when only the contact height or yaw changed and the hover XYZ did not.
        if any(self.pick_trim):
            sig += ' PICK ' + json.dumps(self.pick_trim, separators=(',', ':'), allow_nan=False)
        return sig

    def pose(self, flip=False):
        yaw = self.heading + (np.pi if flip else 0.)
        x = np.array([np.cos(yaw), np.sin(yaw), 0.])
        z = np.array([0., 0., -1.])
        goal = np.eye(4)
        goal[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        goal[:3, 3] = self.xyz_mm / 1000
        return goal


def propose(obs, cfg, *, center_only=False, pick=False):
    """Produce a display proposal for a manually confirmed calibration move.

    XY is the centre estimate in base_link. Use the higher of the two floor
    estimates for this one hover. Neither the global TF nor the pick model
    is calibrated by this function.
    """
    if type(pick) is not bool or type(center_only) is not bool or not isinstance(obs, dict) or set(obs) != FIELDS:
        raise ValueError('카메라 관측 형식 오류 · 파지점과 저장된 동작은 받지 않습니다.')
    zone, code, h = obs['zone'], obs['code'], obs['height_mm']
    if (type(zone) is not int or zone not in ZONES or code not in CATALOG
            or obs['color'] not in ('black', 'white') or type(h) is not int
            or obs['serial'] != SERIAL or obs['frame'] != FRAME
            or type(obs['stamp_ns']) is not int or obs['stamp_ns'] <= 0
            or obs['source'] not in ('live', 'isolated')):
        raise ValueError('D435i의 ②·④ 단일 관측을 확인하세요.')
    dims = CATALOG[code]
    side = obs['posture'] == 'side'
    if (obs['posture'] not in ('upright', 'side') or (side and code.startswith('C'))
            or h not in (dims[:-1] if side else dims[-1:])):
        raise ValueError('규격·자세와 물체 높이가 일치하지 않습니다.')
    p = yaml.safe_load(PROFILE.read_text())
    reference = p['printed_floor']
    if (p['preview_only'] is not True or p['base_frame'] != 'base_link'
            or p['optical_frame'] != FRAME or p['camera_serial'] != SERIAL
            or obs['reference_ns'] != reference['reference_stamp_ns']
            or p['reference_name'] != 'supply_paper_'+SERIAL+'.npz'):
        raise ValueError('미리보기 기준 파일과 카메라가 일치하지 않습니다.')
    with np.load(HERE/p['reference_name'], allow_pickle=False) as ref:
        k = ref['k']
        if (int(ref['ts'][0]) != obs['reference_ns'] or str(ref['serial']) != SERIAL
                or not np.array_equal(ref['corners_px'], [p['paper_zones_px'][z] for z in ZONES])):
            raise ValueError('인쇄물 기준이 변경되었습니다.')
    point, axis = vec(obs['optical_mm']), vec(obs['axis_optical'])
    normal = vec(reference['normal'])
    if (point[2] <= 0 or not np.isclose(point @ normal + reference['distance_mm'], h/2)
            or not np.isclose(np.linalg.norm(axis), 1.) or not np.isclose(axis @ normal, 0.)):
        raise ValueError('물체 중심 또는 닫힘 방향이 인쇄물 기준과 다릅니다.')
    pix = (k @ point)[:2] / point[2]
    quad = np.asarray(p['paper_zones_px'][zone])
    e, d = np.roll(quad, -1, 0) - quad, pix - quad
    if not np.all(e[:, 0]*d[:, 1] - e[:, 1]*d[:, 0] > 0):
        raise ValueError('물체 중심이 선택한 무늬판 안에 없습니다.')
    transform = hover_transform(cfg)
    r = Rotation.from_quat(vec(transform['quaternion_xyzw'], 4)).as_matrix()
    center = r @ point + vec(transform['translation'])*1000
    trim = pick_trim(cfg, f'{code}_{obs["posture"]}_{h}') if pick else NO_TRIM
    if any(trim[:2]):
        # Correct the fitted part, not the camera, support plane or other sheet.
        center[:2] += trim[:2]
        adjusted = r.T @ (center - vec(transform['translation'])*1000)
        if adjusted[2] <= 0:
            raise ValueError('파지 보정 후 중심이 카메라 범위를 벗어납니다.')
        d = (k @ adjusted)[:2] / adjusted[2] - quad
        if not np.all(e[:, 0]*d[:, 1] - e[:, 1]*d[:, 0] > 0):
            raise ValueError('파지 보정 후 중심이 선택한 무늬판 밖입니다.')
    closing = r @ axis
    floor = vec(cfg['supply_xyz_mm'])
    roll, pitch, angle = vec(cfg['supply_rpy_deg'])
    if roll != 0 or pitch != 0 or (r @ normal)[2] <= 0:
        raise ValueError('수평 공급판과 위쪽 법선을 확인하세요.')
    local = Rotation.from_euler('z', angle, degrees=True).inv().apply(center - floor)
    if np.any(abs(local[:2]) >= vec(cfg['supply_size_mm'], 2)/2):
        raise ValueError('선택한 중심이 NERO 공급판 범위를 벗어났습니다.')
    top = max(floor[2] + h, center[2] + h/2)
    clearance = cfg['hover_above_top_mm']
    if clearance != 100:
        raise ValueError('이번 보정은 기존 윗면 상공 100 mm 설정 전용입니다.')
    xyz = np.array([*center[:2], top + clearance]).round(1)
    # Cover both printed regions even where the borrowed extrinsic projects
    # them beyond the older supply board model. This expands obstacles only.
    pixels = np.vstack([p['paper_zones_px'][z] for z in ZONES])
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(k).T
    plane_depth = -reference['distance_mm'] / (rays @ normal)
    sheets = (rays * plane_depth[:, None]) @ r.T + vec(transform['translation'])*1000
    if not np.isfinite(sheets).all() or (plane_depth <= 0).any():
        raise ValueError('두 무늬판의 보호 영역을 확인하세요.')
    return Proposal(obs, center, xyz, float(np.arctan2(closing[1], closing[0])),
                    float(top), sheets, center_only, transform, trim)


def record(proposal, planned, arrived, aligned):
    """One operator correspondence, not an automatic hand-eye solution."""
    def pose(t):
        return dict(xyz_mm=(1000*t[:3, 3]).tolist(),
                    quaternion_xyzw=Rotation.from_matrix(t[:3, :3]).as_quat().tolist())
    return dict(observation=proposal.observation, base='base_link', tip='tcp_link',
                base_to_optical=proposal.base_to_optical, calibration_source='D435 + D435i base_link offset',
                center_only=proposal.center_only, detected_axis_deg=float(np.degrees(proposal.yaw)%180),
                camera_estimate_mm=proposal.center_mm.tolist(), top_estimate_mm=proposal.top_mm,
                plan=pose(planned), arrival=pose(arrived), manual=pose(aligned),
                manual_minus_plan_mm=(1000*(aligned[:3, 3]-planned[:3, 3])).tolist(),
                manual_minus_arrival_mm=(1000*(aligned[:3, 3]-arrived[:3, 3])).tolist(),
                tf_applied=False, verified=False)
