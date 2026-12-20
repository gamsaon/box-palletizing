"""Vertical NERO pick geometry for a validated D435i hover proposal, without ROS."""
from dataclasses import dataclass
import math

import numpy as np

from g2_effort import GripStop
from grid_grasp import G2_BODY_FACE_MM
from hover_target import CATALOG, ZONES, Proposal, vec

SIDE_HEX_EXTRA_MM = 7.0  # Requested downward travel from the nominal ridge alignment.
# Supply-side exception only, keyed by (across flats, axial length) in mm.
SIDE_HEX_CLEARANCE_MM = {(61, 50): 3.5, (69, 90): 7.5}


def side_hex_extra_depth(across, length, nominal, *, groove, clearance, reach):
    """Share the two approved lying-hex descents with the camera preview."""
    tip_min = SIDE_HEX_CLEARANCE_MM.get((across, length))
    if tip_min is None:
        return 0.0
    tip_h = nominal - SIDE_HEX_EXTRA_MM - groove
    if nominal != across / 2 or clearance > 10 or tip_h < tip_min:
        raise ValueError(f'누운 육각기둥 추가 진입 시 공급판과 팁 사이 최소 {tip_min:g} mm를 확인하세요.')
    if tip_h + reach < across + clearance:
        raise ValueError('누운 육각기둥 추가 진입 시 G2 본체와 물체 사이의 높이 여유가 부족합니다.')
    return SIDE_HEX_EXTRA_MM


@dataclass(frozen=True)
class PickGeometry:
    family: str
    width_mm: float
    length_mm: float
    height_mm: float
    tcp_z_mm: float
    center_z_mm: float
    floor_z_mm: float
    lift_z_mm: float
    xy_mm: tuple
    heading: float
    side_hex: bool = False
    extra_depth_mm: float = 0.0

    def center_pose(self):
        """Initial solid in base_link, metres. X closes the jaws, Z points up."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        pose = np.eye(4)
        pose[:2, :2] = [[c, -s], [s, c]]
        pose[:3, 3] = np.array([*self.xy_mm, self.center_z_mm]) / 1000
        return pose

    def collision(self):
        """SolidPrimitive name and dimensions in metres. Boxes enclose hexes."""
        if self.family == 'C':
            return 'CYLINDER', [self.height_mm / 1000, self.width_mm / 2000]
        return 'BOX', [self.width_mm / 1000, self.length_mm / 1000, self.height_mm / 1000]

    def goal(self, hover_pose, *, lift=False):
        """Move vertically from the chosen hover pose, retaining its wrist flip."""
        pose = np.array(hover_pose, dtype=float, copy=True)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('상공 기준 자세를 확인하세요.')
        pose[2, 3] = (self.lift_z_mm if lift else self.tcp_z_mm) / 1000
        return pose


def geometry(proposal: Proposal, cfg) -> PickGeometry:
    """Use the closing axis fitted by grasp_preview and the corrected hover XY."""
    obs = proposal.observation
    code, h = obs['code'], obs['height_mm']
    side = obs['posture'] == 'side'
    if proposal.zone not in ZONES or code not in CATALOG:
        raise ValueError('②·④에서 확인한 규격이 필요합니다.')
    family, dims = code[0], CATALOG[code]
    if (obs['posture'] not in ('upright', 'side') or (side and family == 'C')
            or h not in (dims[:-1] if side else dims[-1:])):
        raise ValueError('규격·자세와 물체 높이가 일치하지 않습니다.')
    if proposal.center_only and family != 'C':
        raise ValueError('상자와 육각기둥은 파지 방향을 포함한 상공 자세가 필요합니다.')
    if family == 'B':
        # Match the short X edge in annotate.prototypes, including equal edges.
        edges = list(dims)
        edges.remove(h)
        width, length = edges
    elif family == 'H':
        # The fitted axis already points at the opposing ridges in both poses.
        width = 2 * dims[0] / math.sqrt(3)
        length = dims[1] if side else dims[0]
    else:
        width = length = dims[0]

    zero = cfg['jaw_zero_gap_mm']
    groove = cfg['tip_contact_to_end_mm']
    clearance = cfg['tip_above_support_mm']
    reach = cfg['tcp_z_mm'] - G2_BODY_FACE_MM
    bottom = cfg.get('pick_bottom_z_mm')
    station = cfg.get('station_input_xyz_mm')
    if station is None:
        station = cfg['station_alignment_xyz_mm']
    xyz = vec(proposal.xyz_mm)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and v > 0 for v in (zero, groove, clearance, reach, bottom)):
        raise ValueError('팁 치수와 상승 후 물체 밑면 높이 설정을 확인하세요.')
    if not math.isfinite(proposal.top_mm) or not math.isfinite(proposal.heading):
        raise ValueError('물체 윗면과 닫힘 방향을 확인하세요.')
    # Same per-finger 4 mm clearance as slot_pick.opening. The full-open
    # stroke is not the distance between the faces of the extended tips.
    if not (zero + GripStop.MIN_EXCLUSIVE_MM < width <= zero + GripStop.OPEN_MM - 8):
        raise ValueError('G2 개도 71 mm에서 파지 폭과 팁 양쪽 여유를 확인하세요.')

    # Start at the preview's contact height. The TCP is at the ends, not
    # at the grooves. Keep both ends off the mat and the body above the top.
    minimum = max(groove + clearance, h + groove + clearance - reach)
    groove_h = max(h / 2, minimum) + proposal.pick_trim[2]
    if not math.isfinite(groove_h) or groove_h < minimum:
        raise ValueError('파지 Z 보정 후 팁과 바닥 또는 본체와 물체의 높이 여유가 부족합니다.')
    if groove_h >= h:
        raise ValueError('팁 끝과 G2 본체의 높이 여유를 함께 확보할 수 없습니다.')
    side_hex = family == 'H' and side
    extra = 0.0
    if side_hex:
        # The nominal ridge must already be reachable. Never use the offset
        # to accept a blocked setup or to compensate for an invalid Z trim.
        if groove_h != h / 2:
            raise ValueError(f'누운 육각기둥의 모서리보다 팁 홈이 {groove_h-h/2:.1f} mm 높습니다.')
        extra = side_hex_extra_depth(h, length, groove_h, groove=groove, clearance=clearance, reach=reach)
        groove_h -= extra
    floor = proposal.top_mm - h
    tip_h = groove_h - groove
    if not bottom > max(floor, vec(station)[2]):
        raise ValueError('상승 후 물체 밑면이 공급판과 검사대보다 높아야 합니다.')
    return PickGeometry(family, width, length, h, floor + tip_h, floor + h / 2,
                        floor, bottom + tip_h, tuple(xyz[:2]), proposal.heading,
                        side_hex=side_hex, extra_depth_mm=extra)
