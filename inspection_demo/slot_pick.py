"""Plan a measured A/B pickup with the removable 65 mm G2 tips."""
import argparse
import json
import math
import signal
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rclpy
import yaml
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningSceneComponents
from moveit_msgs.srv import GetStateValidity
from rcl_interfaces.srv import GetParameters
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header, String

from g2_effort import GripStop, reference
from field_pick import (FieldMission, NoPath, SUPPORT, angle_error, collision, offset, pose, remove,
                        supply_surface, workspace_objects)
from field_runtime import (BASE, CONFIG, FINGERS, JAWS, OPTICAL, dimension,
                           frame_pose, slot_tip_config, values)
from object_identity import identify_object
from shape_hover import PrismTarget, VISION_TOPIC, prism_mesh

SLOTS = ('A', 'B')
# Tooth crest at mount Z=57.63..58.16 mm in the STL; distal end Z=65 mm.
CAD_CONTACT_TO_END_MM = 7.
MAX_AGE_NS = 800_000_000


def vec(raw):
    v = np.asarray(raw, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError('비전 3차원 좌표가 잘못됐습니다.')
    return v


def positive(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('물체 치수가 유효하지 않습니다.')
    return value


@dataclass
class Item:
    family: str
    identity: str
    target: PrismTarget
    upright_hex: bool = False

    @classmethod
    def parse(cls, obj):
        family = obj['class']
        identity = obj['identity']
        if (identify_object(obj)['id'] != identity.get('id') or not obj.get('metric_valid') or not obj.get('height_valid') or
                identity.get('status') != 'matched' or not identity.get('id')):
            raise ValueError('깊이 치수로 물체 모델을 확인할 수 없습니다.')
        upright_hex = family == 'H' and obj.get('pose_kind') in (None, 'upright_hexagonal_prism')
        if family == 'H' and not upright_hex:
            target = PrismTarget.from_object(obj)
        elif family in ('B', 'C') or upright_hex:
            center, up, axis = (vec(obj[key]) for key in
                                ('grasp_center_camera_mm', 'support_normal_camera', 'grasp_closing_axis_camera'))
            h, w = positive(obj['height_mm']), positive(obj['grasp_width_mm'])
            length = positive(obj[{'B': 'length_mm', 'C': 'diameter_mm', 'H': 'span_mm'}[family]])
            expected_width = positive(obj['width_mm']) if family == 'B' else length
            if upright_hex:
                expected_width *= math.sqrt(3)/2
            if abs(w-expected_width) > .25:
                raise ValueError('물체 너비와 닫힘축의 실측 폭이 다릅니다.')
            if (abs(positive(obj['grasp_height_mm'])-h/2) > .2 or center[2] <= 0 or
                    max(abs(np.linalg.norm(v)-1) for v in (up, axis)) > .01 or abs(up @ axis) > .02):
                raise ValueError('실측 물림 중심 또는 축을 확인하세요.')
            target = PrismTarget(center, up/np.linalg.norm(up), axis/np.linalg.norm(axis), h, w, length)
        else:
            raise ValueError('지원되지 않는 자세/형상입니다.')
        ground = vec(obj['ground_center_camera_mm'])
        if np.linalg.norm(target.center-target.up*target.height/2-ground) > 3:
            raise ValueError('받침면과 절반 높이 물림 중심이 일치하지 않습니다.')
        return cls(family, identity['id'], target, upright_hex)

    def solid(self, name, location, frame=BASE):
        t = self.target
        if self.family == 'C':
            return collision(name, SolidPrimitive.CYLINDER, [t.height/1000, t.width/2000], location, frame)
        if self.family == 'B':
            return collision(name, SolidPrimitive.BOX, np.array([t.width, t.length, t.height])/1000, location, frame)
        if self.upright_hex:
            # The mesh generator extrudes along Y and separates opposite flats on Z.
            # Map those axes to the vertical tool axis and the jaw axis respectively.
            t = replace(t, width=t.length, length=t.height, height=t.width)
            location = location.copy()
            location[:3, :3] = location[:3, [1, 2, 0]]
        item = CollisionObject(header=Header(frame_id=frame), id=name,
                               meshes=[prism_mesh(t)], mesh_poses=[pose(location)])
        item.pose.orientation.w = 1.
        return item


@dataclass
class Snapshot:
    stamp: int
    items: dict
    corners: np.ndarray

    @classmethod
    def parse(cls, report, now, chosen):
        stamp, depth = int(report['stamp_ns']), int(report['depth_stamp_ns'])
        if (report['frame_id'] != OPTICAL or abs(stamp-depth) > 50_000_000 or
                any(not -50_000_000 <= now-s <= MAX_AGE_NS for s in (stamp, depth))):
            raise ValueError('최신 동기화 RGB-D 대기')
        if chosen == 'object':
            if report.get('target_mode') != 'single_object':
                raise ValueError('물체 전용 인식 화면을 시작하세요.')
            if len(report['objects']) != 1:
                raise ValueError('카메라에 물체 한 개만 보여야 합니다.')
            obj = report['objects'][0]
            item = Item.parse(obj)
            points = np.asarray(obj.get('local_depth_camera_mm'), dtype=float)
            if points.shape != (4, 3) or not np.isfinite(points).all() or min(points[:, 2]) <= 0:
                raise ValueError('물체 주위 네 곳의 깊이 확인 대기')
            # Same local support check as for an occupied slot, with measured
            # points surrounding this object instead of an absolute slot center.
            foot = vec(obj['ground_center_camera_mm'])
            if np.max(np.abs((points-foot) @ item.target.up)) > 8.:
                raise ValueError('물체 밑면과 주변 깊이가 맞지 않습니다.')
            return cls(stamp, {chosen: item}, points)
        corners = np.asarray(report['work_area_corners_camera_mm'], dtype=float)
        if corners.shape != (4, 3) or not np.isfinite(corners).all() or min(corners[:, 2]) <= 0:
            raise ValueError('공급면 모서리를 확인할 수 없습니다.')
        items, seen = {}, set()
        objects = report['objects']
        for key in SLOTS:
            slot = report['slots'][key]
            if slot['status'] == 'empty' and key != chosen:
                continue
            if slot['status'] != 'ready':
                if slot['status'] == 'unverified':
                    near = [o for o in objects if o.get('nearest_slot') == key]
                    if len(near) == 1:
                        distance = near[0].get('nearest_slot_distance_mm')
                        limit = slot.get('radius_mm')
                        if distance is not None and limit is not None and distance > limit:
                            raise ValueError(f'{key} 중심 거리 {distance:.2f} mm / 허용 {limit:g} mm')
                raise ValueError(f"{key} 영역 {slot['status']} · 물체와 바닥을 확인하세요.")
            i = slot['object_index']
            if type(i) is not int or not 0 <= i < len(objects) or objects[i]['slot'] != key or i in seen:
                raise ValueError('영역과 검출 물체가 일치하지 않습니다.')
            seen.add(i)
            items[key] = Item.parse(objects[i])
        if len(seen) != len(objects):
            raise ValueError('A/B 밖 또는 중복 검출 물체를 치운 후 다시 측정하세요.')
        return cls(stamp, items, corners)

    def consistent(self, other):
        if (self.items.keys() != other.items.keys() or
                np.max(np.linalg.norm(self.corners-other.corners, axis=1)) > 4.):
            return False
        for key, item in self.items.items():
            old = other.items[key]
            a, b = item.target, old.target
            if (item.identity != old.identity or item.family != old.family or
                    np.linalg.norm(a.center-b.center) > 3. or a.up @ b.up < math.cos(math.radians(4)) or
                    abs(a.close @ b.close) < math.cos(math.radians(4)) or
                    max(abs(a.height-b.height), abs(a.width-b.width), abs(a.length-b.length)) > 3.):
                return False
        return True


def check_support(snap, camera, up):
    points = snap.corners @ camera[:3, :3].T/1000 + camera[:3, 3]
    axis = points[1]-points[0]
    axis -= up * (up @ axis)
    if np.linalg.norm(axis) < .05:
        raise ValueError('공급면 폭 측정 오류')
    axis /= np.linalg.norm(axis)
    basis = np.column_stack((axis, np.cross(up, axis), up))
    xyz = points @ basis
    span = np.ptp(xyz, axis=0)
    if min(span[:2]) < .10:
        raise ValueError('공급면의 보이는 폭이 100 mm 미만입니다.')
    if span[2] > .010:
        raise ValueError(f'공급면 방향 차이 환산 {span[2]*1000:.2f} mm / 허용 10 mm')


def target_on_surface(target, camera, surface, span):
    """Keep the observed center ray and local height on the known support plane."""
    normal = camera[:3, :3].T @ surface[:3, 2]
    if normal @ target.up < math.cos(math.radians(12)):
        raise ValueError('관측한 바닥과 설정한 공급판 방향이 맞지 않습니다.')
    ray = target.center / 1000.
    denom = normal @ ray
    if denom >= -1e-6:
        raise ValueError('물체 중심의 시선이 공급판과 만나지 않습니다.')
    plane_distance = surface[:3, 2] @ (surface[:3, 3] - camera[:3, 3])
    center = ray * ((plane_distance + target.height / 2000.) / denom)
    local = surface[:3, :3].T @ (camera[:3, :3] @ center + camera[:3, 3] - surface[:3, 3])
    if center[2] <= 0 or np.any(np.abs(local[:2]) > span/2):
        raise ValueError('환산한 중심이 공급판 범위를 벗어났습니다. 카메라와 판 위치를 확인하세요.')
    return replace(target, center=center*1000., up=normal)


def endpoint(state, trajectory):
    state = deepcopy(state)
    path = trajectory.joint_trajectory
    result = dict(zip(path.joint_names, path.points[-1].positions))
    state.joint_state.position = [result.get(n, p) for n, p in
                                  zip(state.joint_state.name, state.joint_state.position)]
    return state


class SlotMission(FieldMission):
    def __init__(self, cfg, key):
        super().__init__(cfg, observed_support=True)
        self.key = key
        self.floor = supply_surface(cfg)
        self.span = np.asarray(cfg['supply_size_mm'], dtype=float)/1000.
        self.clear_width = None
        self.window = deque(maxlen=3)
        self.last_stamp = 0
        self.reason = '두 영역의 최신 RGB-D 대기'
        self.create_subscription(String, VISION_TOPIC, self.received, 1)

    def validate_support(self, snap):
        up = self.expected_camera[:3, :3] @ snap.items[self.key].target.up
        check_support(snap, self.expected_camera, up)

    def received(self, msg):
        try:
            snap = Snapshot.parse(json.loads(msg.data), self.get_clock().now().nanoseconds, self.key)
            # Reject noisy plane estimates before counting a frame as stable.
            self.validate_support(snap)
        except (KeyError, IndexError, ValueError, TypeError) as err:
            self.reason = str(err)
            self.window.clear()
            return
        if snap.stamp <= self.last_stamp:
            return
        self.last_stamp = snap.stamp
        if self.window and (not self.window[0].consistent(snap) or snap.stamp-self.window[0].stamp > 2_000_000_000):
            self.window.clear()
        self.window.append(snap)
        self.reason = '연속 3회의 안정된 인식 대기'

    def observe_slots(self, expected=None, *, require_tf):
        self.window.clear()
        deadline = time.monotonic()+10.
        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.05)
            if len(self.window) == self.window.maxlen:
                snap = self.window[-1]
                if expected and not expected.consistent(snap):
                    raise ValueError('물체나 공급면 위치가 바뀌었습니다. 처음부터 새로 측정하세요.')
                if require_tf:
                    actual = self.transform(OPTICAL, Time(nanoseconds=snap.stamp))
                    if (np.linalg.norm(actual[:3, 3]-self.expected_camera[:3, 3]) > .0005 or
                            angle_error(actual, self.expected_camera) > .002):
                        raise ValueError('실시간 D435 TF와 지정 보정 파일이 다릅니다.')
                if self.get_clock().now().nanoseconds-snap.stamp > MAX_AGE_NS:
                    continue
                return snap
        raise RuntimeError(self.reason)

    def install_scene(self, snap, reach, band, *, recess_mm=None):
        self.verify_model()
        old = self.read(PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
                        PlanningSceneComponents.WORLD_OBJECT_NAMES)
        if old.robot_state.attached_collision_objects:
            raise RuntimeError('기존 부착 물체와 실제 그리퍼 상태를 먼저 확인하세요.')
        existing = {obj.id for obj in old.world.collision_objects}
        camera = self.expected_camera
        targets = {key: target_on_surface(obj.target, camera, self.floor, self.span)
                   for key, obj in snap.items.items()}
        item = snap.items[self.key]
        half = item.target.height/2
        center_height = half if recess_mm is None else recess_mm
        if (not 0 <= band < center_height < item.target.height or
                center_height-band < self.cfg['tip_above_support_mm']):
            raise ValueError('중심까지 내리면 팁 끝의 설정 바닥 여유를 확보할 수 없습니다.')
        contact, hover, _ = targets[self.key].poses(camera[:3, :3], camera[:3, 3], reach, None)
        # Tool +Z points down. Keep the collision object centered at half height.
        tip = offset(contact, [0., 0., (half-center_height+band)/1000.])
        floor_height = self.floor[:3, 2] @ (tip[:3, 3] - self.floor[:3, 3]) * 1000
        if abs(floor_height - (center_height-band)) > .01:
            raise ValueError('계획한 팁 높이가 공급판 기준 목표 높이와 다릅니다.')
        world = workspace_objects(self.cfg)
        if self.key == 'object':
            # The mat can slide. Cover the entire table up to the higher of
            # the installed mat thickness and the observed clearance surface.
            table = next(o for o in world if o.id == 'field_worktable')
            support = next(o for o in world if o.id == SUPPORT)
            center = table.primitive_poses[0].position
            sx, sy, th = table.primitives[0].dimensions
            bottom = center.z + th/2
            top = self.floor[2, 3]
            if not top > bottom:
                raise ValueError('물체 하단과 작업대 높이를 확인하세요.')
            support.primitives[0].dimensions = [sx, sy, top-bottom]
            support.primitive_poses[0] = pose(offset(self.floor, [0., 0., (bottom-top)/2]))
        for key in (*SLOTS, 'object'):
            name = 'slot_object_'+key
            if key in snap.items:
                neighbor = snap.items[key]
                center, _, _ = targets[key].poses(camera[:3, :3], camera[:3, 3], reach, None)
                world.append(neighbor.solid(name, center))
            elif name in existing:
                world.append(remove(name))
        self.apply(world)
        self.support_contact(False, 'slot_object_'+self.key, SUPPORT)
        return contact, hover, tip

    def opening(self, width, margin):
        zero = dimension(self.cfg, 'jaw_zero_gap_mm')
        gap = min(width+margin, zero+GripStop.OPEN_MM/1000)
        stroke = GripStop.stroke_for_gap(gap, zero)
        if gap-width < .008:
            raise ValueError('목표 물체 너비에 팁당 4 mm 이상 여유를 확보할 수 없습니다.')
        actual = self.valid_start()
        measured = values(actual.joint_state, JAWS)
        state = deepcopy(actual)
        steps = max(1, math.ceil(np.max(np.abs(measured-stroke/2))/.001))
        for pos in np.linspace(measured, [stroke/2]*2, steps+1)[1:]:
            angles = list(state.joint_state.position)
            for name, value in zip(JAWS, pos):
                angles[state.joint_state.name.index(name)] = float(value)
            state.joint_state.position = angles
            valid = self.call(self.valid, GetStateValidity.Request(robot_state=state))
            if not valid.valid:
                raise RuntimeError('현재 자세에서 목표 개도로 바꾸면 충돌합니다.')
        return gap, state

    def monitor(self):
        super().monitor()
        if self.clear_width is not None and self.current_gap() <= self.clear_width:
            raise RuntimeError('물체가 열린 팁 사이를 통과할 공간이 없습니다.')

    def wait_gap(self):
        # Require both physical feedback and the planning scene to clear the object.
        zero = dimension(self.cfg, 'jaw_zero_gap_mm')
        deadline = time.monotonic()+2
        after = Time.from_msg(self.gripper.header.stamp).nanoseconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            self.monitor()
            joint_state = self.state().joint_state
            if (Time.from_msg(joint_state.header.stamp).nanoseconds >= after
                    and float(values(joint_state, JAWS).sum())+zero > self.clear_width):
                return
        raise RuntimeError('MoveIt에서 팁 사이 공간을 확인하지 못했습니다.')

    def route(self, state, hover, tip):
        # Symmetrical jaws allow a 180° wrist flip without changing the grasp axis.
        for flip in (False, True):
            a, b = hover.copy(), tip.copy()
            if flip:
                a[:3, :2] *= -1
                b[:3, :2] *= -1
            try:
                approach = self.plan_pose(a, False, state=state)
                descent = self.plan_pose(b, True, state=endpoint(state, approach[0]))
                return a, b, approach, descent
            except NoPath as error:
                print(f'파지축 {180 if flip else 0}° 후보 · {error}', flush=True)
        raise NoPath('두 방향 모두 접근과 하강을 완료할 경로가 없습니다.')

    def run(self, execute, grip, band):
        if execute and grip:
            reference(self.cfg, 'grip')
        # The plane now determines the absolute grasp height. CAD is for preview.
        if execute:
            frame_pose(self.cfg, 'supply')
        elif self.cfg.get('supply_xyz_mm') is None:
            print('미리보기 · 공급판 실측값이 없어 CAD 상면을 기준으로 계산합니다.', flush=True)
        snap = self.observe_slots(require_tf=execute)
        item = snap.items[self.key]
        t = item.target
        contact, hover, tip = self.install_scene(snap, self.cfg['hover_above_top_mm'], band)
        open_gap, state = self.opening(t.width/1000, dimension(self.cfg, 'open_margin_mm'))
        close_gap = t.width/1000-dimension(self.cfg, 'close_inset_mm')
        if grip:
            GripStop.stroke_for_gap(close_gap, dimension(self.cfg, 'jaw_zero_gap_mm'))
        print(f'{self.key} {item.identity} · 물림 높이 {t.height/2:.1f} mm · 팁 끝 바닥 높이 '
              f'{t.height/2-band:.1f} mm · 개방 {open_gap*1000:.1f} mm', flush=True)
        hover, tip, approach, descent = self.route(state, hover, tip)
        for label, frame, segment in [('접근', hover, approach), ('중심 사이 진입', tip, descent)]:
            print(f'{label} · {BASE} TCP mm {np.round(frame[:3, 3]*1000, 1)} · '
                  f'{len(segment[0].joint_trajectory.points)}개 계획점', flush=True)
        if not execute:
            return
        params = self.create_client(GetParameters, '/move_group/get_parameters')
        if not self.call(params, GetParameters.Request(names=['allow_trajectory_execution'])).values[0].bool_value:
            raise RuntimeError('현재 MoveIt은 계획 전용입니다. 실측 설정으로 다시 시작하세요.')
        self.confirm('OPEN', '팁 장착·공급면 주위·현재 팔 자세를 확인한 뒤 목표 개도로 맞춤')
        self.observe_slots(snap, require_tf=True)
        self.opening(t.width/1000, dimension(self.cfg, 'open_margin_mm'))
        self.jaws(open_gap, clear_width=t.width/1000)
        self.clear_width = t.width/1000
        self.wait_gap()
        self.confirm('APPROACH', '팔을 목표 상공으로 이동')
        self.observe_slots(snap, require_tf=True)
        self.wait_gap()
        hover, tip, approach, _ = self.route(self.valid_start(), hover, tip)
        self.observe_slots(snap, require_tf=True)
        self.move('상공 접근', hover, planned=approach)
        self.confirm('DESCEND', '카메라에서 두 영역을 확인하고 열린 팁을 절반 높이 양옆으로 하강')
        self.observe_slots(snap, require_tf=True)
        self.wait_gap()
        descent = self.plan_pose(tip, True)
        self.observe_slots(snap, require_tf=True)
        self.move('물림 중심까지 직선 하강', tip, planned=descent)
        if not grip:
            return
        self.confirm('GRIP', '양쪽 팁이 물체 양옆에 있고 물체가 정지한 것을 확인한 뒤 닫기')
        self.monitor()
        self.clear_width = None
        self.jaws(close_gap, contact=t.width/1000)
        self.confirm('LIFT', '실제 양면 접촉과 주변 여유를 확인한 뒤 25 mm 시험 들기')
        actual = self.transform('tcp_link', recent=True)
        name = 'slot_object_'+self.key
        held = item.solid(name, np.linalg.inv(actual) @ contact, 'tcp_link')
        self.support_contact(True, name, SUPPORT)
        try:
            self.apply(attached=[AttachedCollisionObject(link_name='tcp_link', object=held,
                                                        touch_links=FINGERS+['tcp_link'])])
            self.move('시험 들기 25 mm', offset(actual, [0, 0, -.025]), straight=True)
        finally:
            self.support_contact(False, name, SUPPORT)
        print('25 mm 목표 도착 · 물체가 함께 들렸는지는 실물에서 확인하세요.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog='run_field.sh slot-pick')
    parser.add_argument('slot', choices=SLOTS)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--execute', action='store_true', help='실물 단계별 확인 후 개방·접근·하강')
    parser.add_argument('--grip-test', action='store_true', help='하강 후 실물 접촉 확인·시험 들기 25 mm')
    args = parser.parse_args()
    if args.grip_test and not args.execute:
        parser.error('--grip-test는 --execute와 함께 사용합니다.')
    cfg = yaml.safe_load(CONFIG.read_text())
    if args.calibration:
        cfg['calibration_file'] = str(args.calibration.resolve())
    if args.execute:
        for key in ('tcp_z_mm', 'jaw_zero_gap_mm', 'tip_contact_to_end_mm'):
            dimension(cfg, key)
    else:
        cfg = slot_tip_config(cfg)
        if cfg.get('tip_contact_to_end_mm') is None:
            cfg['tip_contact_to_end_mm'] = CAD_CONTACT_TO_END_MM
        print('계획 전용 · 지정 보정 파일과 팁 모델 사용, 실물 실행 전 설치 치수와 TF를 대조합니다.')
    band = dimension(cfg, 'tip_contact_to_end_mm')*1000
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = SlotMission(cfg, args.slot)
        node.run(args.execute, args.grip_test, band)
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except (KeyError, ValueError, RuntimeError, TimeoutError, KeyboardInterrupt) as exc:
        raise SystemExit(str(exc) or '사용자 중지')
