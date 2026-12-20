"""D435i two-sheet grasp estimates. No ROS, hardware or motion interface.

All coordinates are in millimetres. The borrowed D435i extrinsic is for
visualisation only. A result can never grant permission to move a robot.
"""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

import compare_core as core
import field_verify as verify
import pose_targets as pose
from annotate import D, K, M, U, V, normal, size
from box_geometry import _contour
from prepare import SHEETS, region
from recording import BASE, MASKS, QUADS, REF, SERIAL, T, ZONES

FIELD = BASE.parent / 'inspection_demo'
sys.path.append(str(FIELD))
from grid_grasp import G2_BODY_FACE_MM
from g2_effort import GripStop
from grid_policy import STALE_NS
from hover_target import hover_transform
from pick_geometry import side_hex_extra_depth

BURST = 15
PAIR_GAP_NS = 450_000_000  # existing recording continuity check
SINGLES = core.RUN / 'field_validation/single_20261217_223521_125731'
PAIRS = core.OUTPUT / 'auto_20261217_181537_945495/retake_23/selection.json'
CAMERA = 'd435i_color_optical_frame'
ROBOT = 'base_link'
TCP = 'tcp_link'
FLAGS = dict(preview_only=True, motion_allowed=False, calibration_verified=False)
ZONE = {2: '②', 4: '④'}
COLOR = {'black': '검정', 'white': '흰색'}
POSTURE = {'side': '누움', 'upright': '세움'}


def label(key):
    a, b, *height = size[key]
    if key.startswith('box'):
        return f'상자 {a}×{b}×{height[0]}'
    if key.startswith('cyl'):
        return f'원기둥 Ø{a}×{b}'
    return f'육각기둥 대변 {a}×길이 {b}'


def read_video(path):
    """No trial name, placement, truth key or metadata reaches the detector."""
    with np.load(path, allow_pickle=False) as data:
        if (str(data['serial']) != SERIAL or not np.allclose(data['k'], K)
                or not np.allclose(data['color_from_depth'], T)):
            raise ValueError('저장 영상과 D435i 내부 설정이 다릅니다.')
        ts, bgr, depth = (data[k] for k in ('ts', 'bgr', 'depth'))
    if (bgr.shape != (BURST, 480, 640, 3) or bgr.dtype != np.uint8
            or depth.shape != (BURST, 480, 640) or depth.dtype != np.uint16):
        raise ValueError('640×480 컬러와 정렬 깊이 15쌍이 필요합니다.')
    check_time(ts)
    return list(zip(ts.tolist(), bgr, depth, strict=True))


def check_time(ts):
    ts = np.asarray(ts)
    if (ts.shape != (BURST,) or ts.dtype.kind not in 'iu' or ts[0] <= 0
            or any(not 0 < int(b)-int(a) <= PAIR_GAP_NS for a, b in zip(ts, ts[1:]))):
        raise ValueError('새로운 시간순 RGB와 깊이 15쌍이 필요합니다.')


def pixels(points):
    q = np.asarray(points) @ K.T
    if not np.isfinite(q).all() or np.any(q[..., 2] <= 0):
        raise ValueError('카메라 좌표 범위를 벗어났습니다.')
    return q[..., :2] / q[..., 2:]


def basis(angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return c * U + s * V, c * V - s * U


def folded(degrees, period):
    return (np.asarray(degrees) + period / 2) % period - period / 2


def circular_median(angles, period):
    """Local median at the medoid. Handles e.g. 179 and 1 degrees."""
    a = np.asarray(angles, float)
    delta = folded(a[:, None] - a[None, :], period)
    i = np.argmin(np.abs(delta).sum(axis=1))
    return float((a[i] - np.median(delta[i])) % period)


@dataclass(frozen=True)
class PreviewFrame:
    rotation: np.ndarray
    translation: np.ndarray
    tcp: float
    groove: float
    floor_clearance: float
    approach: float
    zero_gap: float
    prior_floor_z: float

    @classmethod
    def load(cls):
        view = yaml.safe_load((FIELD / 'supply_d435i.yaml').read_text())
        cfg = yaml.safe_load((FIELD / 'field_setup.yaml').read_text())
        plane = view['printed_floor']
        # Retain the D435i intrinsics, printed plane and RGB-D pairing.
        # Use the same direct NERO extrinsic as the alignment window.
        with np.load(REF, allow_pickle=False) as ref:
            valid = (str(view['camera_serial']) == SERIAL and view['reference_name'] == REF.name
                     and view['preview_only'] is True and view['base_frame'] == ROBOT
                     and view['optical_frame'] == CAMERA and np.allclose(plane['normal'], normal)
                     and int(ref['ts'][0]) == plane['reference_stamp_ns']
                     and np.isclose(plane['distance_mm'], D)
                     and np.array_equal(QUADS, [view['paper_zones_px'][z] for z in ZONES]))
        if not valid:
            raise ValueError('D435i 무늬판 기준과 미리보기 전용 설정을 확인하세요.')
        transform = hover_transform(cfg)
        t = np.array(transform['translation'], float) * 1000
        quat = np.array(transform['quaternion_xyzw'], float)
        lengths = [float(cfg[k]) for k in ('tcp_z_mm', 'tip_contact_to_end_mm',
                   'tip_above_support_mm', 'hover_above_top_mm', 'jaw_zero_gap_mm')]
        if (t.shape != (3,) or quat.shape != (4,) or not np.isfinite(t).all()
                or not np.isclose(np.linalg.norm(quat), 1.) or not np.isfinite(lengths).all()
                or min(lengths) <= 0 or lengths[0] <= G2_BODY_FACE_MM):
            raise ValueError('미리보기 좌표 또는 도구 치수가 올바르지 않습니다.')
        return cls(Rotation.from_quat(quat).as_matrix(), t, *lengths, float(cfg['supply_xyz_mm'][2]))

    def point(self, camera):
        return np.asarray(camera) @ self.rotation.T + self.translation

    def sheet_center(self, zone):
        uv = QUADS[ZONES.index(zone)].mean(axis=0, keepdims=True)
        return self.point(pose._xyz(uv, 0)[0])


def profile(key, posture, h):
    """Return prototype with origin at footprint, local X across the short edge."""
    family = core.base.FAMILIES[key]
    if family == 'C' and posture != 'upright':
        raise ValueError('누운 원기둥은 등록된 공급 자세가 아닙니다.')
    item = dict(group='preview_' + key, family=family, pose='' if posture == 'upright' else '_side')
    for vertices, _ in core.geometry.prototypes(item):
        if np.isclose(vertices[:, 2].max(), h):
            return vertices
    raise ValueError('규격과 놓인 면이 맞지 않습니다.')


def targets(frame, key, posture, h, center, yaw):
    """One top-down geometric candidate, independent of reachability and loads."""
    center = np.asarray(center, float)
    if not (center.shape == (3,) and np.isfinite(center).all() and
            np.isclose(center @ normal + D, h/2) and posture in POSTURE):
        raise ValueError('무늬판 위 입체 중심을 확인하세요.')
    pts = profile(key, posture, h)
    kind = core.base.FAMILIES[key]
    if kind != 'C' and (yaw is None or not np.isfinite(yaw)):
        raise ValueError('물체 방향이 필요합니다.')
    local = 0. if kind == 'C' else float(yaw)
    foot = center - h/2 * normal
    vertices = pts @ np.stack((*basis(local), normal)) + foot
    outline = cv2.convexHull(pixels(vertices).astype('f'))[:, 0]
    # Prioritise the transverse image direction where the grip is symmetric.
    # A cylinder has no measured yaw. Hex model yaw follows a vertex, not a flat.
    if kind == 'C':
        closing, width, mode = 0., size[key][0], '지름 방향 예시'
    elif kind == 'H':
        # G2 has grooved tips. The fitted angle is a vertex radius for a
        # standing prism and the transverse ridge axis for a lying prism.
        # The across-flats catalogue measure is independent of grip width.
        closing = float(folded(local, 60)) if posture == 'upright' else local
        width = 2 * size[key][0] / np.sqrt(3)
        mode = '세로 모서리 쌍' if posture == 'upright' else '길이축 양옆 모서리'
    else:
        closing = float(folded(local, 360 / pose.symmetry(key, posture == 'side')))
        width, mode = np.ptp(pts[:, 0]), '마주 보는 옆면'
    axis = basis(closing)[0]
    up = frame.rotation @ normal
    x = frame.rotation @ axis
    if np.arctan2(x[1], x[0]) < 0:
        x, axis = -x, -axis
    z = -up
    rot = np.column_stack((x, np.cross(z, x), z))
    # TCP is at the very ends of the two fingers. The groove is above it.
    # The body must also clear the top when holding taller objects.
    reach = frame.tcp - G2_BODY_FACE_MM
    groove_h = max(h/2, frame.groove + frame.floor_clearance,
                   h + frame.groove + frame.floor_clearance - reach)
    if groove_h >= h:
        raise ValueError('그리퍼 본체와 팁 높이를 함께 확보할 수 없습니다.')
    extra = 0.0
    section = width
    if kind == 'H' and posture == 'side':
        extra = side_hex_extra_depth(h, size[key][1], groove_h, groove=frame.groove,
                                     clearance=frame.floor_clearance, reach=reach)
        groove_h -= extra
        section -= 2 * abs(groove_h - h/2) / np.sqrt(3)
    tip_h = groove_h - frame.groove
    edge = center + np.outer([-width/2, width/2], axis)
    details = {}
    if kind == 'H':
        # Select both generator edges on the fitted mesh itself. The recessed
        # groove can meet an upright edge at different heights. A lying edge
        # stays at half the across-flats height even with a shifted groove.
        distance = (vertices - center) @ axis
        lines = [vertices[np.isclose(distance, v, rtol=0, atol=1e-7)]
                 for v in (-width/2, width/2)]
        if any(len(line) != 2 for line in lines):
            raise ValueError('마주 보는 모서리 두 개를 찾지 못했습니다.')
        lines = np.stack(lines)
        ridge_h = groove_h if posture == 'upright' else h/2
        edge = lines.mean(axis=1) + normal * (ridge_h - h/2)
        details = dict(grasp_feature='opposite_ridges', ridge_lines_px=pixels(lines).tolist(),
                       ridge_lines_base_mm=frame.point(lines).tolist(), ridge_height_mm=float(ridge_h),
                       groove_above_ridge_mm=float(groove_h-ridge_h), extra_depth_mm=extra,
                       across_flats_mm=size[key][0])
    surface = frame.point(foot)
    hover = surface + up * (h + frame.approach)
    contact = surface + up * groove_h
    tip = surface + up * tip_h
    quat = Rotation.from_matrix(rot).as_quat()
    return dict(**details, camera_center_mm=center.tolist(), center_px=pixels(center).tolist(),
                outline_px=outline.tolist(), sides_px=pixels(edge).tolist(),
                base_center_mm=frame.point(center).tolist(), floor_mm=surface.tolist(),
                closing_axis_base=x.tolist(), up_base=up.tolist(),
                sides_base_mm=frame.point(edge).tolist(),
                closing_deg=float(np.degrees(np.arctan2(x[1], x[0])) % 180),
                shape_mat_deg=None if kind == 'C' else local,
                mode=mode, span_mm=float(width), groove_section_mm=float(section),
                nominal_height_mm=int(h), tip_height_mm=float(tip_h), groove_height_mm=float(groove_h),
                groove_mm=contact.tolist(), hover_mm=hover.tolist(), tcp_mm=tip.tolist(),
                orientation_xyzw=quat.tolist(),
                geometric_max_gap_mm=frame.zero_gap + GripStop.OPEN_MM,
                span_in_model=bool(frame.zero_gap < width < frame.zero_gap + GripStop.OPEN_MM))


def fit_frame(crop, zone, key):
    """Fit all support faces of the selected model to a single exposure.

    Perspective projects the entire solid for dark parts and the illuminated
    cap for bright boxes and cylinders. The translation comes from the support
    lines of the silhouette, not the centre of its image bounding box.
    """
    view, _ = core.boxes.lighting(crop, zone)
    g = cv2.cvtColor(view[:, :, :3], cv2.COLOR_RGB2GRAY)
    segment = _contour(g, zone)
    if segment is None:
        return {}
    hull, bright = segment
    if bright and key.startswith('hex'):
        try:
            hull = core.geometry.detect(np.ascontiguousarray(view[:, :, 2::-1]),
                                        dict(zone=zone, color='white'))
        except ValueError:
            return {}
    proposals = [hull]
    if not bright:
        # A light sticker can split the dark rim in two. A finer opening
        # and a local majority mask recover that rim without removing the
        # label or editing RGB. Compare hypotheses by projection residual.
        mask = region(MASKS[zone], zone)
        ink = ((g < 93) | (g > 214)).astype('u1') & mask
        fine = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), 'u1'))
        majority = (cv2.blur(ink.astype('f'), (5, 5)) > .55).astype('u1') & mask
        for blob in (fine, majority):
            parts = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if parts:
                proposals.append(cv2.convexHull(max(parts, key=cv2.contourArea))[:, 0])
    best = {}
    for part in proposals:
        if part.shape[0] < 3:
            continue
        for ph, fit in fit_hull(part, view, zone, key, bright).items():
            if ph not in best or fit['residual'] < best[ph]['residual']:
                best[ph] = fit
    return best


def fit_hull(hull, view, zone, key, bright):
    offset = np.array(SHEETS[zone][:2])
    uv = (hull.min(0) + hull.max(0)) / 2 + offset
    directions = core.geometry.directions
    target = ((hull + offset - uv) @ directions).max(0) + .45
    ray = M @ np.r_[uv, 1.]
    inner = cv2.fillConvexPoly(np.zeros(view.shape[:2], 'u1'), np.rint(hull).astype('i'), 1)
    inner = cv2.erode(inner, np.ones((11, 11), 'u1')) > 0
    valid = view[:, :, 3][inner & (view[:, :, 3] > 0)]
    depth_h = float(np.median(valid) * (120./255.)) if len(valid) >= 20 else None
    fits = {}
    for posture, h, angles, xyz, cap in core.geometry.templates(key):
        if bright and not key.startswith('hex'):
            xyz = xyz[:, cap]
        depth = (h/2 - D) / (ray @ normal)
        proj = (xyz[:, :, :2] - uv * xyz[:, :, 2:3]) / (depth + xyz[:, :, 2:3])
        diff = target - (proj @ directions).max(axis=1)
        shift = (diff @ directions.T) * (2. / directions.shape[1])
        err = diff - shift @ directions
        error = np.mean(np.abs(err), axis=1)
        i = int(error.argmin())
        uv2 = uv + shift[i]
        # A uniform over/under-segmentation biases size, not proportions.
        # Keep this independent score for deciding which face is down.
        shape_cost = np.mean(np.abs(err[i] - np.median(err[i])))
        # Refine within the coarse 2° grid.
        phi = float(angles[i])
        if len(error) > 1:
            left, low, right = error[i-1], error[i], error[(i+1) % len(error)]
            denom = left + right - 2 * low
            if denom > 0:
                phi += (left - right) / denom
        # For boxes compare the two edge lengths on the actual face plane,
        # correcting parallax with the projected model (sides included for
        # dark material). Rounded corners affect diagonal support lines.
        edge_cost = shape_cost
        if key.startswith('box'):
            axes = np.stack(basis(phi)).T
            def lengths(uvs):
                xy = pose._xyz(uvs, h) @ axes
                return np.sort(np.ptp(xy, axis=0))
            observed = lengths(hull + offset)
            expected = lengths(proj[i] + uv2)
            edge_cost = abs(np.diff(observed - expected)[0])
        fits[posture, h] = dict(uv=uv2, yaw=phi, residual=float(error[i]),
                                depth=depth_h, shape=float(shape_cost), edge=float(edge_cost), bright=bright)
    return fits


def fit_batch(crops, zone, key, posture, predicted_h):
    """Set vertical edge from the final posture and model height. Cross-check
    with a separate silhouette vote. Retain disagreements for inspection.
    """
    checks = [fit_frame(c, zone, key) for c in crops]
    checks = [c for c in checks if c]
    if not checks:
        return None
    heights = [h for p, h in checks[0] if p == posture]
    if not heights:
        return None
    choices = {ph: float(np.median([f[ph]['residual'] for f in checks])) for ph in checks[0]}
    proportions = {ph: float(np.median([f[ph]['shape'] for f in checks])) for ph in choices}
    edge_costs = {ph: float(np.median([f[ph]['edge'] for f in checks])) for ph in choices}
    selected = min(heights, key=lambda h: (abs(h - predicted_h), choices[posture, h]))
    selected_fit = [f[posture, selected] for f in checks]
    depth = [f['depth'] for f in selected_fit if f['depth'] is not None]
    uv = np.array([f['uv'] for f in selected_fit])
    centers = pose._xyz(uv, selected / 2)
    center = pose._xyz(np.median(uv, axis=0, keepdims=True), selected / 2)[0]
    symmetry = pose.symmetry(key, posture == 'side')
    yaw, spread = None, None
    if symmetry:
        angles = [f['yaw'] for f in selected_fit]
        yaw = circular_median(angles, 360 / symmetry)
        spread = float(np.max(np.abs(folded(np.asarray(angles) - yaw, 360 / symmetry))))
    # Opposing directions in symmetry space are incompatible with a single
    # orientation estimate, e.g. a 90° flip on a non-square box.
    split = bool(symmetry and spread >= 90 / symmetry)
    return dict(center=center, h=selected, yaw=yaw, split=split,
                edge=min(edge_costs, key=edge_costs.get),
                alternatives=[int(v) for v in heights], n=len(checks),
                depth_mm=float(np.median(depth)) if depth else None,
                silhouette=min(proportions, key=proportions.get), residual_px=choices[posture, selected],
                drift_mm=float(np.linalg.norm(centers-center, axis=1).max()),
                drift_deg=spread)


class Estimator:
    def __init__(self, device='cpu'):
        self.transform = PreviewFrame.load()
        self.net = verify.load_model(device)

    def observations(self, crops, zones):
        """Reproduce the frozen checked classifier and retain its continuous outputs."""
        x = SimpleNamespace(**verify.replay.appearance(crops, zones))
        v = self.net.infer(x.pixels, x.xy, x.ok, x.white, x.uv, x.features)
        keys, sides = verify.follow.predict(x, v)
        records = verify.follow.objects({'checked': keys['checked']}, sides, x.ok, x.white)
        q = (v['routed'].mean(0) + v['joint'].mean(0)) * .5
        return records, x.xy, q[:, 18:]

    def estimate(self, video, zones=ZONES):
        """Independent per-slot outputs from one burst, without labels or guide steps."""
        check_time([row[0] for row in video])
        if tuple(zones) not in ((2,), (4,), ZONES):
            raise ValueError('② 또는 ④를 선택하세요.')
        crops = []
        for _, b, d in video:
            views = core.crops(b, d)
            crops.extend(views[ZONES.index(z)] for z in zones)
        records, xy, raw = self.observations(crops, list(zones)*BURST)
        results = {}
        for j, zone in enumerate(zones):
            group = slice(j, None, len(zones))
            results[zone] = self.resolve(zone, crops[group], records[group], xy[group], raw[group],
                                         int(video[0][0]), int(video[-1][0]))
        return results

    def resolve(self, zone, crops, rows, xy, raw, start, stop):
        # Same strict vote and conditional posture vote as the validation.
        # aggregate expects interleaved slots. Duplicate the *column*, never
        # samples inside a column, when one slot is ready before the other.
        winner = core.aggregate([r for r in rows for _ in range(2)])[0]['checked']
        key, color, posture = (winner[k] for k in ('direct', 'color', 'pose'))
        item = dict(**FLAGS, frame_id=ROBOT, camera_frame=CAMERA, tool_frame=TCP, serial=SERIAL,
                    zone=int(zone), start_ns=start, stamp_ns=stop, frames=len(rows),
                    key=key, color=color, posture=posture, votes=int(winner['direct_votes']),
                    status='empty' if key == '-' else 'unresolved', notes=[])
        if key == '-':
            return item
        if key not in size or color not in COLOR or posture not in POSTURE:
            item['notes'].append('규격·색·자세 판정 대기')
            return item
        item.update(code=core.base.CODES[key], name=label(key), dims_mm=list(size[key]))
        eligible = np.array([(r['checked']['direct'], r['checked']['color'], r['checked']['pose'])
                            == (key, color, posture) for r in rows])
        item['agree'] = int(eligible.sum())
        if item['agree'] <= len(rows)//2:
            item['notes'].append('동일 규격·색·자세가 과반에 미달')
            return item
        # Recompute under the selected shape and symmetry. Do not attach a
        # different classifier's center or angle to the final checked key.
        n = item['agree']
        dec = pose.decode(raw[eligible], xy[eligible], np.full(n, zone),
                          np.full(n, key), np.full(n, posture == 'side'))
        h = float(np.median(dec['height_mm']))
        if not np.isfinite(h) or h <= 0:
            item['notes'].append('높이 미확인')
            return item
        fit = fit_batch([c for c, ok in zip(crops, eligible) if ok], zone, key, posture, h)
        if not fit:
            item['notes'].append('지지면 또는 윤곽 미확인')
            return item
        item.update(model_height_mm=h, height_choices_mm=fit['alternatives'],
                    contour_frames=fit['n'], residual_px=fit['residual_px'],
                    contour_height_mm=fit['silhouette'][1], contour_posture=fit['silhouette'][0],
                    edge_height_mm=fit['edge'][1], edge_posture=fit['edge'][0],
                    axis_ambiguous=fit['split'],
                    depth_median_mm=fit['depth_mm'], center_spread_mm=fit['drift_mm'],
                    yaw_spread_deg=fit['drift_deg'])
        if fit['n'] <= len(rows)//2:
            item['notes'].append('같은 윤곽을 충분히 찾지 못함')
            return item
        if fit['split']:
            item['notes'].append('파지 방향 미확정')
        if any(fit[k][0] != posture for k in ('silhouette', 'edge')):
            item['notes'].append('윤곽과 자세 불일치')
        elif any(fit[k][1] != fit['h'] for k in ('silhouette', 'edge')):
            item['notes'].append('바닥에 닿는 면 재확인')
        if len(rows) > 1 and item['agree'] == len(rows)//2 + 1:
            item['notes'].append('한 표 차이')
        if fit['depth_mm'] is None:
            item['notes'].append('내부 깊이 부족')
        elif color == 'black' and len(fit['alternatives']) > 1:
            # Advisory only. Keep the original identity and height. Bright
            # plastic can underestimate depth so never use this test there.
            by_depth = min(fit['alternatives'], key=lambda h: abs(h-fit['depth_mm']))
            item['depth_face_mm'] = by_depth
            if by_depth != fit['h'] and not item['notes']:
                item['notes'].append('깊이와 놓인 면 불일치')
        centre_nn = pose._xyz(np.median(dec['center_px'], axis=0, keepdims=True), fit['h']/2)[0]
        item['model_contour_delta_mm'] = float(np.linalg.norm(centre_nn - fit['center']))
        try:
            pts = targets(self.transform, key, posture, fit['h'], fit['center'], fit['yaw'])
        except ValueError as exc:
            item['notes'].append(str(exc))
            return item
        poly = QUADS[ZONES.index(zone)]
        if any(cv2.pointPolygonTest(poly, tuple(p), False) < 0 for p in pts['outline_px']):
            item['notes'].append('물체 윤곽이 영역 경계를 넘음')
            return item
        if fit['split']:
            # Do not choose between incompatible axes. Display the estimated
            # centre alone and omit TCP/approach/orientation from the packet.
            for field in ('center_px', 'camera_center_mm', 'base_center_mm', 'floor_mm',
                          'nominal_height_mm', 'outline_px'):
                item[field] = pts[field]
            item['status'] = 'review'
            return item
        if pts.get('groove_above_ridge_mm', 0) > 0:
            item['notes'].append(f"팁 홈이 모서리보다 {pts['groove_above_ridge_mm']:.1f} mm 높음")
        if not pts['span_in_model']:
            item['notes'].append('모델 팁 범위 확인')
        item.update(pts)
        item['status'] = 'review' if item['notes'] else 'candidate'
        return item



# Shared continuity and image-change checks. A live observation is disposable,
# even when the display remembers an earlier accepted observation.
class LiveSheet:
    """Collect one independent stationary exposure burst and lock its identity.

    A reset or a scene change invalidates work in flight. New video can remove
    the overlay, but cannot silently move an ID onto a different object.
    """
    def __init__(self, zone):
        from sequence_sensor import Sensor
        self.sensor = Sensor
        self.zone = zone
        self.generation = 0
        self.last = 0
        self.mask = region(MASKS[zone], zone)
        self.edge = self.mask - cv2.erode(self.mask, np.ones((5, 5), 'u1'))
        self.reset()

    def reset(self):
        self.generation += 1
        self.anchor = None
        self.video = []
        self.observed = []
        self.item = None
        self.identity = None
        self.busy = False
        self.state = '대기'

    def invalidate(self, reason):
        self.generation += 1
        self.busy = False
        self.anchor = None
        self.video.clear()
        self.observed.clear()
        self.item = None
        self.state = reason

    def observe(self, exposure):
        from recording import EMPTY, FACTOR
        ts, bgr, depth = exposure
        if ts <= self.last:
            return None
        if self.last and ts - self.last >= STALE_NS:
            self.invalidate('영상 끊김')
        elif self.last and ts - self.last > PAIR_GAP_NS and self.video:
            self.invalidate('영상 간격 확인 중')
        self.last = ts
        if self.identity and not self.item:
            return None
        z = self.zone
        gray = cv2.cvtColor(region(bgr, z), cv2.COLOR_BGR2GRAY)
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.anchor is not None:
            diff = (cv2.absdiff(smooth, self.anchor) > 20) & self.mask
            if np.count_nonzero(diff) > 100:
                self.invalidate('물체 이동 또는 가림')
                return None
        d, floor = region(depth, z), region(EMPTY, z)
        valid = (d > 0) & np.isfinite(floor) & (floor > 0)
        height = (floor.astype('f') - d) * region(FACTOR, z)
        raised = valid & (height > 14)
        foreground = (raised | (gray < 93) | (gray > 214)).astype('u1')
        state = self.sensor._sheet(foreground, raised, valid, self.mask, self.edge)
        if np.count_nonzero(valid & (height > 135) & self.mask) > 80:
            state = 'moving'
        if np.count_nonzero(valid & self.mask) < .80 * cv2.countNonZero(self.mask):
            self.invalidate('유효 깊이 부족')
            return None
        if state in ('empty', 'moving'):
            self.invalidate('빈칸' if state == 'empty' else '물체 이동 또는 가림')
            return None
        # Weak white depth can interrupt an otherwise stationary sequence.
        # Count all distinct frames. Require a strict occupancy majority too.
        self.observed = (self.observed + [state == 'ready'])[-BURST:]
        if self.identity or self.busy:
            if len(self.observed) == BURST and sum(self.observed) <= BURST//2:
                self.invalidate('윤곽·깊이 확인 중')
            return None
        if self.anchor is None:
            self.anchor = smooth
        self.video = (self.video + [exposure])[-BURST:]
        self.state = f'영상 수집  {len(self.video)} / {BURST}'
        if sum(self.observed) <= BURST//2:
            if len(self.observed) == BURST:
                self.state = '윤곽·깊이 확인 중'
            return None
        if len(self.video) == BURST:
            self.busy = True
            self.state = '도형과 높이 판정 중'
            frames, self.video = self.video, []
            return self.generation, frames
        return None

    def accept(self, token, item, identity):
        if not self.busy or token != self.generation:
            return False
        self.busy = False
        if item['zone'] != self.zone or item['status'] not in ('candidate', 'review'):
            self.invalidate(' · '.join(item['notes']) or '판정 대기')
            return False
        self.identity = identity
        self.item = dict(item, preview_id=identity)
        self.state = 'ID 고정'
        return True


class DisplaySheet(LiveSheet):
    """Remember a displayed result until this exact parcel is collected.

    This is intentionally separate from the live scene checks for arm motion.
    A stored result never supplies a new camera observation.
    """
    def reset(self):
        super().reset()
        self.image = None

    def invalidate(self, reason):
        if self.item is None:
            self.image = None
            super().invalidate(reason)

    def observe(self, exposure):
        if self.item is not None:
            # No more inference or updates for a confirmed parcel. The UI can
            # still show the raw live camera separately from the saved image.
            return None
        ready = super().observe(exposure)
        if ready:
            self.image = ready[1][-1][1].copy()
            self.image.setflags(write=False)
        return ready

    def accept(self, token, item, identity):
        if self.image is None or not super().accept(token, deepcopy(item), identity):
            return False
        self.state = '확정'
        return True

    def collected(self, zone, identity, stamp_ns):
        # Do not let a delayed, duplicate or mismatched acknowledgement
        # release a different parcel in the same sheet.
        if (self.item is None or zone != self.zone or identity != self.identity
                or stamp_ns != self.item['stamp_ns']):
            return False
        self.reset()
        return True
