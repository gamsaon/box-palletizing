"""Retire a single removed camera-pick cylinder after explicit empty-hand confirmation.

Only MoveIt planning-scene messages can be written here. There is no gripper,
power, joint or trajectory publisher, and no change to collision permissions.
"""
import math
import os
import sys
import time

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.msg import PlanningSceneComponents as Scene
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import SolidPrimitive

from field_batch_config import stamp_ns, stationary_feedback
from field_runtime import FINGERS, MAX_STROKE
from g2_effort import GRIP_STATE, GripStop
from object_identity import MODELS
from power_on import PICK_OBJECT


FLAGS = Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_GEOMETRY | Scene.ALLOWED_COLLISION_MATRIX
FIXTURES = {'field_nero_overhead_rail', 'field_worktable', 'field_supply'}
BUSY = {'field_b1', 'field_b1_on_tray', 'field_home_ceiling', 'field_hover_supply_volume',
        'field_d435i_other_sheet', 'field_d435i_mat'}


def identify(scene):
    world = {o.id: o for o in scene.world.collision_objects}
    attached = scene.robot_state.attached_collision_objects
    if (not FIXTURES <= world.keys() or BUSY & world.keys()
            or len(world) != len(scene.world.collision_objects)):
        raise ValueError('작업대·이전 작업 상태 확인 필요')
    if attached:
        a = attached[0]
        if (len(attached) != 1 or a.link_name != 'tcp_link' or a.object.id != PICK_OBJECT
                or a.object.header.frame_id != 'tcp_link' or PICK_OBJECT in world
                or set(a.touch_links) != set(FINGERS + ['tcp_link'])):
            raise ValueError('다른 부착 물체 또는 중복된 물체가 있습니다.')
        item, kind = a.object, 'attached'
    elif PICK_OBJECT in world:
        item, kind = world[PICK_OBJECT], 'world'
        if item.header.frame_id not in ('world', 'base_link'):
            raise ValueError('공급 물체 좌표계 확인 필요')
    else:
        return 'empty'
    if (len(item.primitives) != 1 or len(item.primitive_poses) != 1 or item.meshes
            or item.planes or item.subframe_names or item.primitives[0].type != SolidPrimitive.CYLINDER
            or tuple(item.primitives[0].dimensions) not in
            {(height/1000, diameter/2000) for diameter, height in MODELS['C'].values()}):
        raise ValueError('인식한 규격의 원기둥만 정리 가능합니다.')
    return kind


def snapshot(scene, omit_pick=False):
    # Ignore transport stamps and ordering. Preserve geometry, attachments and ACM.
    def geometry(o):
        return (o.header.frame_id, o.id, o.pose, o.primitives, o.primitive_poses, o.meshes,
                o.mesh_poses, o.planes, o.plane_poses, o.subframe_names, o.subframe_poses)
    objects = {o.id: geometry(o) for o in scene.world.collision_objects if not (omit_pick and o.id == PICK_OBJECT)}
    parts = [] if omit_pick else [geometry(a.object) for a in scene.robot_state.attached_collision_objects]
    return objects, parts, scene.allowed_collision_matrix


def clear_removed_cylinder(read, apply, guard):
    guard()
    before = read()
    kind = identify(before)
    guard()
    if kind == 'empty':
        return kind
    current = read()
    if identify(current) != kind or snapshot(current) != snapshot(before):
        raise RuntimeError('점검 중 장면이 변경되어 정리를 취소했습니다.')
    def remove():
        return CollisionObject(id=PICK_OBJECT, operation=CollisionObject.REMOVE)
    # MoveIt reinserts a detached object into the world. Remove both occurrences
    # in one diff. Never issue an empty-ID REMOVE or replace the world.
    attachments = ([AttachedCollisionObject(link_name='tcp_link', object=remove())]
                   if kind == 'attached' else [])
    guard()
    apply(world=[remove()], attached=attachments)
    after = read()
    if identify(after) != 'empty' or snapshot(after) != snapshot(before, omit_pick=True):
        raise RuntimeError('원기둥 정리 후 MoveIt 장면 재확인 필요')
    guard()
    return kind


def check_g2(message, start, now):
    if (message is None or list(message.name) != ['g2_joint']
            or len(message.position) != 1 or len(message.effort) != 1
            or not 0 <= message.position[0] <= MAX_STROKE or stamp_ns(message) <= start
            or not -.04 <= (now-stamp_ns(message))*1e-9 <= .1
            or not math.isfinite(message.effort[0]) or abs(message.effort[0]) >= GripStop.HOLD_MIN):
        raise ValueError('빈손 복구 보류 · G2 부하 또는 최신 개도 확인 필요')


def run(node, confirmed):
    from action_msgs.msg import GoalStatusArray
    from diagnostic_msgs.msg import DiagnosticArray
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, String, UInt8

    start = node.get_clock().now().nanoseconds
    data, flags, busy = {}, {}, set()
    def record(key, msg):
        data[key] = msg
    def g2(msg):
        # DDS can deliver a sample captured before this request. It can
        # neither grant nor revoke a new operation. Wait for new feedback.
        if stamp_ns(msg) <= start:
            return
        record('g2', msg)
        try:
            check_g2(msg, start, node.get_clock().now().nanoseconds)
        except ValueError:
            busy.add('부하·개도')
    for name in ('arm_status', 'motor_status', 'joint_states'):
        node.create_subscription(JointState if name == 'joint_states' else DiagnosticArray,
                                 '/feedback/'+name, lambda msg, k=name: record(k, msg), qos_profile_sensor_data)
    node.create_subscription(JointState, '/airbot/gripper/joint_states', g2, qos_profile_sensor_data)
    node.create_subscription(JointState, GRIP_STATE, lambda _: busy.add('G2 파지 동작'), 10)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for topic in ('/execute_trajectory', '/move_action', '/arm_controller/follow_joint_trajectory'):
        node.create_subscription(GoalStatusArray, topic+'/_action/status',
                                 lambda msg: busy.add('팔 동작') if any(
                                     s.status in (1, 2, 3) for s in msg.status_list) else None, qos)
    def flag(key, msg, expected):
        if msg.data != expected:
            busy.add(key)
        flags[key] = time.monotonic()
    for msgtype, topic, expected in ((Bool, '/inspection/g2_check_active', False),
                                     (Bool, '/airbot/gripper/enabled', True),
                                     (UInt8, '/airbot/gripper/motor_status', 1),
                                     (String, '/airbot/gripper/status', 'G2 enabled')):
        node.create_subscription(msgtype, topic, lambda m, t=topic, v=expected: flag(t, m, v), qos_profile_sensor_data)
    get = node.create_client(GetPlanningScene, '/get_planning_scene')
    put = node.create_client(ApplyPlanningScene, '/apply_planning_scene') if confirmed else None
    deadline = time.monotonic()+4.
    while time.monotonic()<deadline and (len(data)<4 or len(flags)<4 or not get.service_is_ready()
                                         or (put and not put.service_is_ready())
                                         or any(stamp_ns(msg)<=start for msg in data.values())):
        rclpy.spin_once(node, timeout_sec=.03)
    def guard():
        now = node.get_clock().now().nanoseconds
        if busy or len(flags)!=4 or time.monotonic()-min(flags.values()) > .25:
            raise RuntimeError('기동·정지·빈손 신호 확인 필요 · '+', '.join(sorted(busy)))
        stationary_feedback(data, False, start, now)
        check_g2(data.get('g2'), start, now)
    def call(client, request):
        if not client.service_is_ready():
            raise RuntimeError('MoveIt 장면 서비스 미연결')
        result = client.call_async(request)
        end = time.monotonic()+(1. if client is get else 4.)
        while rclpy.ok() and not result.done() and time.monotonic()<end:
            rclpy.spin_once(node, timeout_sec=.025)
        if not result.done():
            client.remove_pending_request(result)
            raise TimeoutError('MoveIt 응답 지연 · 장면 확인 필요')
        return result.result()
    def read():
        if not get.wait_for_service(timeout_sec=1.):
            raise RuntimeError('MoveIt 장면 조회 서비스 미연결')
        request = GetPlanningScene.Request(components=Scene(components=FLAGS))
        try:
            return call(get, request).scene
        except TimeoutError:
            # Initial DDS discovery can lose the first read. Never retry a write.
            guard()
            return call(get, request).scene
    def apply(*, world, attached):
        diff = PlanningScene(is_diff=True)
        diff.robot_state.is_diff = True
        diff.robot_state.attached_collision_objects = attached
        diff.world.collision_objects = world
        if not call(put, ApplyPlanningScene.Request(scene=diff)).success:
            raise RuntimeError('MoveIt 원기둥 정리 실패')
    if not confirmed:
        scene = read()
        guard()
        return 'CHECK '+identify(scene)
    return 'OK '+clear_removed_cylinder(read, apply, guard)


if __name__ == '__main__':
    import rclpy
    if os.environ.get('ROS_DOMAIN_ID') != '32' or sys.argv[1:] not in (['--check'], ['--removed-cylinder']):
        raise SystemExit('통합창의 빈손 복구 전용입니다.')
    rclpy.init(args=[])
    node = rclpy.create_node('nero_empty_pick_scene', enable_rosout=False, start_parameter_services=False)
    try:
        print(run(node, sys.argv[1] == '--removed-cylinder'))
    except (ValueError, RuntimeError, TimeoutError) as exc:
        raise SystemExit(str(exc))
    finally:
        node.destroy_node()
        rclpy.shutdown()
