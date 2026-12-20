"""Validate physical two-cylinder setup on the host or in the ROS container.

Offline by default. Only --tcp subscribes to an already running ROS graph.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import time

import yaml

from g2_effort import reference
from object_identity import MODELS


@dataclass(frozen=True)
class FieldBatchSetup:
    label_tcp_xyz_mm: tuple
    label_tcp_rpy_deg: tuple
    bottom_mm: int
    code: str


def number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def triple(value, key, errors):
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(map(number, value)):
        return tuple(map(float, value))
    errors.append(f'{key} · 실측 숫자 세 개 필요')
    return None


def recessed_camera(data):
    """Only an explicit recessed installation uses the turntable collision volume."""
    return data.get('camera_mount') == 'recessed'


def check_obstacles(cfg, data, errors):
    recessed = recessed_camera(data)
    if data.get('camera_mount', 'external') not in ('external', 'recessed'):
        errors.append('field_batch.camera_mount · external 또는 recessed 필요')
    boxes = cfg.get('extra_obstacles')
    if not isinstance(boxes, list):
        errors.append('extra_obstacles · 추가 충돌체 목록 필요')
        boxes = []
    elif not boxes and not recessed:
        errors.append('extra_obstacles · 하부 카메라와 지지대의 실측 충돌체를 등록하세요.')
    names = set()
    for i, box in enumerate(boxes):
        key = f'extra_obstacles[{i}]'
        if not isinstance(box, dict):
            errors.append(f'{key} · name, xyz_mm, size_mm 및 rpy_deg 확인')
            continue
        name = box.get('name')
        if not isinstance(name, str) or not name.strip() or name in names:
            errors.append(f'{key}.name · 중복 없는 충돌체 이름 필요')
        else:
            names.add(name)
        triple(box.get('xyz_mm'), key + '.xyz_mm', errors)
        # Existing unrelated fixtures may omit rotation (axis-aligned).
        if 'rpy_deg' in box or name in (data.get('camera_obstacle'), data.get('support_obstacle')):
            triple(box.get('rpy_deg'), key + '.rpy_deg', errors)
        dims = triple(box.get('size_mm'), key + '.size_mm', errors)
        if dims and min(dims) <= 0:
            errors.append(f'{key}.size_mm · 폭, 깊이, 높이는 모두 양수여야 합니다.')
    if recessed:
        if any(data.get(key) is not None for key in ('camera_obstacle', 'support_obstacle')):
            errors.append('field_batch.camera_mount · 매립형과 별도 카메라·지지대 이름이 함께 지정됐습니다.')
        return
    for key, title in [('camera_obstacle', '하부 카메라'), ('support_obstacle', '지지대')]:
        name = data.get(key)
        if not isinstance(name, str) or name not in names:
            errors.append(f'field_batch.{key} · {title}에 해당하는 extra_obstacles의 name 필요')
    if data.get('camera_obstacle') and data['camera_obstacle'] == data.get('support_obstacle'):
        errors.append('field_batch.support_obstacle · 카메라와 지지대를 별도 충돌체로 등록하세요.')


def require_teach(cfg):
    """Check survey geometry. Supervised pickup reviews TF alignment and grip live.

    The written attestations in require_setup belong to two-slot transfers.
    Surveying a pose must never grant or persist any of those attestations.
    """
    if not isinstance(cfg, dict) or not isinstance(cfg.get('field_batch'), dict):
        raise ValueError('field_batch · 현장 설정을 확인하세요.')
    data = cfg['field_batch']
    errors = []
    if data.get('frame') != 'base_link':
        errors.append('field_batch.frame · base_link 필요')
    if (data.get('cylinder_diameter_mm'), data.get('cylinder_height_mm')) != MODELS['C']['C3']:
        errors.append('field_batch · cylinder_diameter_mm 72, cylinder_height_mm 110 실물 확인 필요')
    check_obstacles(cfg, data, errors)
    tray = 'station_input_xyz_mm' if cfg.get('station_input_xyz_mm') is not None else 'station_alignment_xyz_mm'
    triple(cfg.get(tray), tray, errors)
    triple(cfg.get('station_input_rpy_deg'), 'station_input_rpy_deg', errors)
    if errors:
        raise ValueError('키보드 위치 찾기 보류\n- ' + '\n- '.join(errors))


def placeholder_station(cfg, xyz):
    """Reject the provisional model centre and its printed copies at both known heights."""
    alignment = cfg.get('station_alignment_xyz_mm')
    if not any(xyz):
        return True
    if isinstance(alignment, (list, tuple)) and tuple(xyz) == tuple(alignment):
        return True
    # The old 135 mm scene may remain in logs after the surface height changes.
    return (tuple(xyz[:2]) in ((298.105808, -82.5), (298.11, -82.5), (298.1, -82.5))
            and (xyz[2] == 135. or (isinstance(alignment, (list, tuple))
                                     and len(alignment) == 3 and xyz[2] == alignment[2])))


def require_setup(cfg, code=None, bottom_mm=None):
    """Check the same setup before dispatch and again for the planned lift height."""
    if not isinstance(cfg, dict):
        raise ValueError('field_setup.yaml · 설정 형식을 확인하세요.')
    errors = []
    data = cfg.get('field_batch')
    if not isinstance(data, dict):
        errors.append('field_batch · 실물 묶음 설정 필요')
        data = {}
    if data.get('frame') != 'base_link':
        errors.append('field_batch.frame · NERO base_link 기준으로 실측하세요.')
    for key, title in [('tf_verified', 'D435i와 NERO의 현장 TF'),
                       ('g2_hold_verified', '해당 원기둥의 G2 파지와 유지'),
                       ('workspace_verified', '촬영점·받침·충돌체와 작업 공간')]:
        if data.get(key) is not True:
            errors.append(f'field_batch.{key} · {title} 검증 후에만 true')

    xyz = triple(data.get('label_tcp_xyz_mm'), 'field_batch.label_tcp_xyz_mm', errors)
    rpy = triple(data.get('label_tcp_rpy_deg'), 'field_batch.label_tcp_rpy_deg', errors)
    station = triple(cfg.get('station_input_xyz_mm'), 'station_input_xyz_mm', errors)
    triple(cfg.get('station_input_rpy_deg'), 'station_input_rpy_deg', errors)
    # Exact copies of the published preview points, including printed forms.
    # No proximity threshold and no loading coordinates from transfer_preview.yaml.
    if xyz and (xyz[:2] in ((237.907592, -162.350954), (237.91, -162.35), (237.9, -162.4))
                or not any(xyz)):
        errors.append('field_batch.label_tcp_xyz_mm · 임시 좌표 대신 촬영 자세의 tcp_link 실측값 필요')
    if station and placeholder_station(cfg, station):
        errors.append('station_input_xyz_mm · 정렬용 임시 좌표 대신 정지한 받침 상면 중앙 실측값 필요')

    size = data.get('cylinder_diameter_mm'), data.get('cylinder_height_mm')
    model = None
    if all(map(number, size)):
        model = next((k for k, dims in MODELS['C'].items() if dims == size), None)
    if model is None:
        errors.append('field_batch.cylinder_diameter_mm / cylinder_height_mm · '
                      '세운 원기둥의 지름·높이를 등록된 한 규격에 맞춰 입력하세요.')
    elif code is not None and code != model:
        errors.append(f'field_batch · 두 칸 모두 지름 {size[0]:g} × 높이 {size[1]:g} mm의 '
                      '세운 원기둥이어야 합니다.')

    bottom = data.get('bottom_mm')
    if not number(bottom) or bottom not in (165, 235):
        errors.append('field_batch.bottom_mm · 촬영 자세를 실측한 물체 밑면 Z 165 또는 235 mm 필요')
    else:
        if bottom_mm is not None and (not number(bottom_mm) or bottom != bottom_mm):
            errors.append(f'field_batch.bottom_mm · 실측한 밑면 Z {bottom:g} mm와 계획 높이가 다릅니다.')
        if station and station[2] >= bottom:
            errors.append('station_input_xyz_mm · 받침 상면이 인양한 물체의 밑면보다 낮아야 합니다.')

    check_obstacles(cfg, data, errors)
    effort = cfg.get('g2_effort')
    if not isinstance(effort, dict):
        effort = {}
    release = effort.get('release')
    count = effort.get('samples_per_event')
    if type(count) is not int or count <= 0:
        errors.append('g2_effort.samples_per_event · 한 번에 읽은 실측 표본 수를 양의 정수로 입력하세요.')
    if not isinstance(release, dict) or not release.get('empty'):
        errors.append('g2_effort.release.empty · 해당 물체의 정상 해제 부하 중앙값 목록 필요')
    elif type(count) is int and count > 0:
        try:
            reference(cfg, 'release')
        except ValueError as exc:
            errors.append(f'g2_effort.release · {exc}')
        except OverflowError:
            errors.append('g2_effort.release · 부하 표본의 숫자 범위를 확인하세요.')

    if errors:
        raise ValueError('실물 묶음 운전 보류\n- ' + '\n- '.join(errors))
    return FieldBatchSetup(xyz, rpy, int(bottom), model)


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 10**9 + stamp.nanosec


def tcp_text(tf):
    """Format the TF as a field_setup pose, using the same convention as frame_pose."""
    from scipy.spatial.transform import Rotation

    if tf.header.frame_id != 'base_link' or tf.child_frame_id != 'tcp_link':
        raise ValueError('base_link → tcp_link TF가 필요합니다.')
    t, q = tf.transform.translation, tf.transform.rotation
    xyz = [v * 1000. for v in (t.x, t.y, t.z)]
    quat = [q.x, q.y, q.z, q.w]
    if not all(map(number, xyz + quat)) or not any(quat):
        raise ValueError('TCP 위치 또는 회전값 오류')
    rpy = Rotation.from_quat(quat).as_euler('xyz', degrees=True).tolist()
    sec, nsec = divmod(stamp_ns(tf), 10**9)
    when = datetime.fromtimestamp(sec).astimezone().isoformat()
    return (f'정지 시점의 모델 TF · base_link → tcp_link · {when} (ROS {sec}.{nsec:09d})\n'
            f'label_tcp_xyz_mm: {xyz}\nlabel_tcp_rpy_deg: {rpy}  # 고정축 XYZ\n'
            f'받침 티칭 참고용 팁 XYZ(mm) · {xyz}\n'
            '받침 상면 중앙 바로 위일 때만 X·Y를 사용하고, Z에서 실측 수직 간격을 빼세요. '
            '받침 방향은 별도 확인하세요. 설정 저장·이동 요청 없음.')


def stationary_feedback(feedback, busy, start, now):
    # Match field_runtime.fresh, Feedback.positions and side_entry.check_hardware
    # without importing the MoveIt launch stack on the host.
    from grasp_model import ARM_JOINTS
    from power_on import stopped_for_endpoint

    if busy:
        raise ValueError('MoveIt 또는 팔 동작 진행 중')
    for key, max_age in [('arm_status', .25), ('joint_states', .25), ('motor_status', .5)]:
        if key not in feedback:
            raise ValueError(f'/feedback/{key} 수신 대기')
        stamp = stamp_ns(feedback[key])
        if stamp <= start or not -.04 <= (now - stamp) * 1e-9 <= max_age:
            raise ValueError(f'/feedback/{key} 최신값 대기')
    joints = feedback['joint_states']
    positions = dict(zip(joints.name, joints.position))
    if (len(joints.name) != len(joints.position) or len(positions) != len(joints.name)
            or not all(number(positions.get(name)) for name in ARM_JOINTS)):
        raise ValueError('NERO 7축 실측값 오류')
    motors = feedback['motor_status'].status
    if (any(s.level != s.OK for s in motors)
            or {s.name for s in motors if s.message == 'enabled'} != set(ARM_JOINTS)):
        raise ValueError('NERO 7축 모터 상태 확인 필요')
    status = feedback['arm_status'].status
    if len(status) != 1 or status[0].level != status[0].OK:
        raise ValueError('NERO 팔 진단 확인 필요')
    fields = {item.key: item.value for item in status[0].values}
    if not stopped_for_endpoint(fields, healthy=True):
        raise ValueError('NERO 정지·오류 비트 확인 필요')


def read_tcp():
    """Subscribe only, on the same local interface as compare.sh live."""
    if os.environ.get('ROS_DOMAIN_ID') != '32':
        raise ValueError('도메인 32 전용입니다. ROS_DOMAIN_ID=32 값으로 실행하세요.')
    profile = Path('/home/operator/environments/docker/cobot_design/ps_ws/src/'
                   'nero_g2_calibration/scripts/fastdds_udp.xml')
    if not profile.is_file():
        raise ValueError(f'로컬 통신 설정을 확인하세요 · {profile}')
    os.environ.update(ROS_LOCALHOST_ONLY='0', RMW_IMPLEMENTATION='rmw_fastrtps_cpp',
                      FASTRTPS_DEFAULT_PROFILES_FILE=str(profile))
    for key in ('ROS_AUTOMATIC_DISCOVERY_RANGE', 'ROS_STATIC_PEERS'):
        os.environ.pop(key, None)

    from action_msgs.msg import GoalStatusArray
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from tf2_ros import Buffer, TransformException, TransformListener

    context = Context()
    node = None
    context.init(args=[], domain_id=32, initialize_logging=False)
    try:
        node = Node('nero_tcp_reader', context=context, use_global_arguments=False,
                    enable_rosout=False, start_parameter_services=False)
        buffer = Buffer()  # Passing a node would also create the tf2_frames service.
        listener = TransformListener(buffer, node)
        feedback, busy = {}, {}
        for key in ('joint_states', 'arm_status', 'motor_status'):
            msg = JointState if key == 'joint_states' else DiagnosticArray
            node.create_subscription(msg, '/feedback/' + key,
                                     lambda m, k=key: feedback.update({k: m}), qos_profile_sensor_data)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for action in ('/arm_controller/follow_joint_trajectory', '/execute_trajectory', '/move_action'):
            def update(m, key=action):
                busy[key] = any(g.status in (1, 2, 3) for g in m.status_list)
            node.create_subscription(GoalStatusArray, action + '/_action/status', update, qos)

        start = node.get_clock().now().nanoseconds
        end = time.monotonic() + 4.
        since = sample = None
        reason = '새 정지 피드백 대기'
        with SingleThreadedExecutor(context=context) as executor:
            executor.add_node(node)
            while context.ok() and time.monotonic() < end:
                executor.spin_once(timeout_sec=.03)
                now = node.get_clock().now().nanoseconds
                try:
                    stationary_feedback(feedback, any(busy.values()), start, now)
                except ValueError as exc:
                    reason, since, sample = str(exc), None, None
                    continue
                # Require fresh stopped reports bracketing the sampled TF.
                if since is None:
                    since = now
                reason = '정지 후 새 base_link → tcp_link TF와 후속 피드백 대기'
                if sample is None:
                    try:
                        sample = buffer.lookup_transform('base_link', 'tcp_link', Time())
                    except TransformException:
                        continue
                stamp = stamp_ns(sample)
                if stamp <= since or not -.04 <= (now - stamp) * 1e-9 <= .5:
                    sample = None
                elif all(stamp_ns(m) >= stamp for m in feedback.values()):
                    return tcp_text(sample)
        raise ValueError(reason)
    finally:
        if node is not None:
            node.destroy_node()
        context.try_shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description='실물 묶음 설정 검사 또는 정지한 NERO 팁 좌표 읽기')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='장비 연결 없이 설정 검사 (기본값)')
    mode.add_argument('--tcp', action='store_true', help='도메인 32에서 정지한 팁의 TF만 읽고 종료')
    mode.add_argument('--teach-check', action='store_true', help='키보드 위치 찾기 사전 설정 검사')
    args = parser.parse_args(argv)
    if args.tcp:
        try:
            print(read_tcp())
        except ImportError as exc:
            print(f'호스트에서 source /opt/ros/jazzy/setup.bash 실행 후 재시도하세요 · {exc}')
            return 2
        except (ValueError, RuntimeError, OSError) as exc:
            print(f'TCP 측정 보류 · {exc}')
            return 2
        return 0

    path = Path(__file__).with_name('field_setup.yaml')
    try:
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        if args.teach_check:
            require_teach(cfg)
            print('④ 지름 72 × 높이 110 mm · 키보드 위치 찾기 설정 확인. 장비 연결·기동 없음.')
            return 0
        setup = require_setup(cfg)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        print(f'{path}\n{exc}')
        return 2
    diameter, height = MODELS['C'][setup.code]
    print(f'설정 항목 확인 · 지름 {diameter} × 높이 {height} mm · 밑면 Z {setup.bottom_mm} mm')
    print('장비 연결·기동 없음. 현장 상태와 실제 경로는 별도로 확인하세요.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
