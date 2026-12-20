"""Isolated NERO joint-home test, with a real MoveIt and synthetic hardware."""
import json
import os
from pathlib import Path
import signal
from subprocess import TimeoutExpired
import tempfile
import time
from copy import deepcopy
from threading import Thread
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
import yaml
from diagnostic_msgs.msg import KeyValue
from moveit_msgs.msg import AttachedCollisionObject, DisplayTrajectory, PlanningSceneComponents as Scene
from moveit_msgs.srv import GetStateValidity
from shape_msgs.msg import SolidPrimitive

from camera_hover import GuiHome
from field_runtime import (ARM_JOINTS, CONFIG, FINGERS, J7_UPPER, field_semantics, named_joints,
                           normalize_arm_feedback, values)
from grasp_model import JAWS, build_model
from field_pick import collision, remove
from nero_home import CEILING, Home, overhead_guard
from test_cycle import SyntheticCell
from test_field import start_background


def check_model(cfg):
    for tips in (True, False):
        robot = build_model(pickup_tips=tips)
        srdf = ET.fromstring(field_semantics(robot, cfg, pickup_tips=tips))
        group = srdf.find("group_state[@name='home'][@group='arm']")
        joints = {j.get('name'): float(j.get('value')) for j in group}
        assert tuple(joints) == ARM_JOINTS
        assert list(joints.values()) == [*np.deg2rad(cfg['home_deg'][:6]), J7_UPPER]
        assert (srdf.find("group_state[@name='camera_ready']") is not None) == tips
    for invalid in ([0.]*7, [1.]*6, [1.]*6+[90.001], [float('nan')]*7):
        try:
            named_joints(dict(cfg, home_deg=invalid), robot, 'home')
        except ValueError:
            continue
        raise AssertionError('invalid home accepted')
    for angle in (88.999, 89., 89.999, 90., 90.003, 90.999, 91., 91.001, -88.999, -89., -90.004, -91., -91.001):
        original = np.deg2rad([1., 2., 3., 4., 5., 6., angle])
        assert np.array_equal(normalize_arm_feedback(original), original)
        q = normalize_arm_feedback(original, stationary=True)
        assert q[6] == (np.copysign(J7_UPPER, angle) if 89. <= abs(angle) <= 91. else original[6])
        assert original[6] == np.deg2rad(angle) and np.array_equal(q[:6], original[:6])
    print('PASS 홈 모델 2종, 0° 복귀·잘못된 목표 거부, J7 경계와 실측 원본 보존')


def simulated_arm(peer):
    # Supply all the actual diagnostic keys used by the HOME interlock.
    publish = peer.arm.publish
    def status(msg):
        msg.status[0].values.extend(KeyValue(key=k, value=v) for k, v in {
            'ctrl_mode': '1', 'arm_status': '0', 'err_status': '0', 'teach_status': '0',
            'joint_angle_limit': '[0,0,0,0,0,0,0]',
            'communication_status_joint': '[0,0,0,0,0,0,0]'}.items())
        for pair in msg.status[0].values:
            pair.value = getattr(peer, 'rest_test', {}).get(pair.key, pair.value)
        publish(msg)
    peer.arm.publish = status


def reset_pose(node, peer, angles):
    peer.goal = np.deg2rad(angles)
    deadline = time.monotonic()+3.
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.02)
        if (np.array_equal(peer.q, peer.goal)
                and np.array_equal(values(node.joints, ARM_JOINTS), normalize_arm_feedback(peer.goal, stationary=True))):
            return
    raise AssertionError('synthetic pose unavailable')


def check_classification(node, peer, cfg):
    # Exercise the actual feedback bridge. Alter only this isolated device's
    # diagnostic messages, without requesting a trajectory.
    orig = peer.goal.copy()
    try:
        for deg, flags, expected in [
                (-89., {}, -J7_UPPER), (-91., {}, -J7_UPPER), (-90.004, {}, -J7_UPPER),
                (-91.001, {}, np.deg2rad(-91.001)),
                (-90.004, {'motion_status': '1'}, np.deg2rad(-90.004)),
                (89., {}, J7_UPPER), (91., {}, J7_UPPER),
                (91.001, {}, np.deg2rad(91.001)),
                (89.25, {'motion_status': '1'}, np.deg2rad(89.25)),
                (89.5, {'joint_angle_limit': '[0,0,0,0,0,0,1]'}, np.deg2rad(89.5)),
                (89.75, {'communication_status_joint': '[0,0,0,0,0,0,1]'}, np.deg2rad(89.75)),
                (89.2, {'err_status': '64'}, np.deg2rad(89.2))]:
            peer.rest_test = flags
            target = np.deg2rad([*cfg['home_deg'][:6], deg])
            peer.goal = target.copy()
            stamp = node.get_clock().now().nanoseconds
            deadline = time.monotonic()+3.
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.02)
                t = node.joints.header.stamp
                q = values(node.joints, ARM_JOINTS)
                if (t.sec*10**9+t.nanosec > stamp and np.array_equal(peer.q, target)
                        and q[6] == expected and np.array_equal(q[:6], target[:6])):
                    break
            else:
                raise AssertionError((deg, flags, q, expected))
    finally:
        peer.rest_test = {}
        reset_pose(node, peer, np.rad2deg(orig))
    assert not (peer.writes or peer.commands or peer.reserved)
    print('PASS 실측 토픽 재생 · 정지 |7축| 89~91°만 부호 유지 반영, 이동·진단 오류·초과 시 원본 유지')


def check_return_replanning(node):
    """Feed strict HOME checks three candidates for the same raised state."""
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from nero_home import SplineLimit

    target, start = node.target(), node.valid_start()
    goal, _ = node.plan_arm_joints(start, target, '저장 HOME')
    q = [target[j] for j in ARM_JOINTS]
    assert q[6] == J7_UPPER
    valid = RobotTrajectory()
    line = valid.joint_trajectory
    line.joint_names = list(ARM_JOINTS)
    line.points = [JointTrajectoryPoint(positions=p, velocities=[0.]*7)
                   for p in (values(start.joint_state, ARM_JOINTS).tolist(), q)]
    line.points[-1].time_from_start.sec = 1
    outside, overshoot = deepcopy(valid), deepcopy(valid)
    beyond = float(np.nextafter(J7_UPPER, np.inf))
    outside.joint_trajectory.points[-1].positions[6] = beyond
    overshoot.joint_trajectory.points[-1].velocities[6] = -.001

    def solve(candidates):
        with patch.object(node, 'plan_arm_joints',
                          side_effect=[(goal, t) for t in candidates]) as plan:
            try:
                return node.checked_return_home(start, target)
            finally:
                assert plan.call_count == len(candidates)
                for call in plan.call_args_list:
                    assert call.args[0] is start and call.args[1] == target

    _, back = solve((outside, overshoot, valid))
    assert back[0] is valid and list(line.points[-1].positions) == q
    assert outside.joint_trajectory.points[-1].positions[6] == beyond
    try:
        solve([deepcopy(outside) for _ in range(3)])
    except SplineLimit as exc:
        assert 'joint7' in str(exc) and 'rad' in str(exc)
    else:
        raise AssertionError('invalid return path accepted')
    print('PASS 퇴피 후 HOME · 동일 퇴피점에서 1 ULP 초과·보간 초과 거부, 정상 후보만 통과, 전부 초과 시 차단')


def exercise(node, peer, cfg):
    previews = []
    node.create_subscription(DisplayTrajectory, '/display_planned_path', previews.append, 1)
    with patch.object(node, 'confirm', side_effect=AssertionError('unneeded HOME')):
        node.run()
    assert not (peer.writes or peer.commands or peer.reserved)
    node.check_scene(False)
    print('PASS J7 실측 90.003°에서 홈 기동 · 명령 없음')
    check_classification(node, peer, cfg)
    # Check the forbidden straight pose only in an isolated collision query.
    node.apply(world=[overhead_guard(node.fixtures)])
    try:
        straight = deepcopy(node.state())
        for j in ARM_JOINTS:
            straight.joint_state.position[straight.joint_state.name.index(j)] = 0.
        result = node.call(node.valid, GetStateValidity.Request(robot_state=straight))
        assert not result.valid
        print('PASS 7축 모두 0°인 자세의 충돌 감지', [(c.contact_body_1, c.contact_body_2)
                                                for c in result.contacts[:3]])
    finally:
        node.apply(world=[remove(CEILING)])
    changed = list(cfg['home_deg'])
    changed[0] -= 1.
    with patch.dict(node.cfg, home_deg=changed):
        try:
            node.run()
        except ValueError as exc:
            assert 'MoveIt 홈이 다릅니다' in str(exc)
        else:
            raise AssertionError('mismatched home')
    assert not (peer.writes or peer.commands or peer.reserved)
    print('PASS 설정·MoveIt 불일치 시작 차단')
    # Replay another stationary sample from the same 5-second capture.
    reset_pose(node, peer, [89.620, -29.725, .003, 90.121, -.002, 45.145, 90.003])
    with patch.object(node, 'confirm', side_effect=AssertionError('stationary plan')):
        node.run()
    assert not (peer.writes or peer.commands or peer.reserved)
    print('PASS 정지 실측 재생 · 단일 시작점에 이동 없음')
    reset_pose(node, peer, cfg['camera_ready_deg'])
    with patch.object(node, 'confirm', side_effect=RuntimeError('cancel test')) as confirm:
        try:
            node.run()
        except RuntimeError as err:
            if str(err) != 'cancel test':
                raise
        confirm.assert_called_once()
    node.check_scene(False)
    assert previews and not (peer.writes or peer.commands or peer.reserved)
    print('PASS 홈 미리보기 취소 · 팔·G2 무명령, 임시 충돌체 회수')
    offset = np.array(cfg['home_deg'])
    offset[[0, 6]] -= np.rad2deg(.06)
    reset_pose(node, peer, offset)
    check_return_replanning(node)
    assert not (peer.writes or peer.commands or peer.reserved)
    with patch.object(node, 'confirm', return_value=None) as confirm:
        node.run()
        confirm.assert_called_once()
        assert confirm.call_args.args[0] == 'HOME'
    node.check_scene(False)
    assert peer.writes and not (peer.commands or peer.reserved)
    assert np.allclose(peer.q, normalize_arm_feedback(np.deg2rad(cfg['home_deg']), stationary=True))
    print('PASS 승인 후 모의 홈 도착 · G2 무명령, 임시 충돌체 회수')


def exercise_gui_home(node, peer, cfg):
    # Replay a measured startup pose in the isolated cell. Never approve this long leg.
    previews = []
    node.create_subscription(DisplayTrajectory, '/display_planned_path', previews.append, 10)
    node.connect()
    sample = [21.116, 29.658, -10.339, 103.497, 26.435, 19.005, 43.366]
    peer.stroke = .01136
    reset_pose(node, peer, sample)
    before = peer.writes
    signature = 'HOME '+json.dumps(cfg['home_deg'], separators=(',', ':'))
    with (patch.object(node, 'prompt', return_value=False) as prompt,
          patch.object(node.preview, 'publish', wraps=node.preview.publish) as publish):
        try:
            node.run()
        except RuntimeError as exc:
            assert '홈 이동 취소' in str(exc), exc
        else:
            raise AssertionError('cancelled GUI HOME did not stop')
        prompt.assert_called_once_with('home', signature)
    node.check_scene(False)
    assert not (node.sent_path or node.awaiting_arrival or peer.commands or peer.reserved)
    assert peer.writes == before and np.array_equal(peer.q, np.deg2rad(sample))
    # MoveIt may also publish the unscaled plan. Check exactly one operator
    # preview from this client, and its arrival on the ROS display topic.
    publish.assert_called_once()
    reviewed = publish.call_args.args[0]
    deadline = time.monotonic()+2.
    while reviewed not in previews and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.02)
    assert previews.count(reviewed) == 1 and len(reviewed.trajectory) == 1, len(previews)
    start = reviewed.trajectory_start.joint_state
    np.testing.assert_array_equal(values(start, ARM_JOINTS), np.deg2rad(sample))
    np.testing.assert_array_equal(values(start, JAWS), [.01136/2]*2)
    path = reviewed.trajectory[0].joint_trajectory
    assert set(path.joint_names) == set(ARM_JOINTS) and len(path.points) > 1
    print('PASS GUI 홈 · 현장 자세와 개도 11.36 mm 재생 · 경로 표시 후 취소, 추가 명령 없음')

    # Only approve a short synthetic leg. Mock the GUI pipe, not MoveIt.
    offset = np.array(cfg['home_deg'])
    offset[[0, 6]] -= np.rad2deg(.06)
    reset_pose(node, peer, offset)
    with (patch.object(node, 'prompt', return_value=True) as prompt,
          patch('camera_hover.select') as pipe,
          patch.object(node, 'commit_home', wraps=node.commit_home) as dispatch):
        pipe.select.return_value = ([], [], [])
        node.run()
        prompt.assert_called_once_with('home', signature)
        dispatch.assert_called_once()
        assert node.sent_path and not node.awaiting_arrival
        try:
            node.confirm('HOME', '')
        except RuntimeError:
            pass
        else:
            raise AssertionError('duplicate GUI HOME approval')
        assert prompt.call_count == 1
    node.check_scene(False)
    assert peer.writes > before and not (peer.commands or peer.reserved)
    assert peer.stroke == .01136
    assert np.allclose(peer.q, normalize_arm_feedback(np.deg2rad(cfg['home_deg']), stationary=True))
    print('PASS GUI 홈 · 짧은 모의 경로 한 번만 실행, 중복 승인 거부, G2 개도 유지')


def exercise_reset_home(peer, cfg):
    from camera_hover import ResetHome

    part = 'field_d435i_pick'
    pose = np.eye(4)
    pose[:3, 3] = [-.0182, -.4091, .0584]
    marker = collision(part, SolidPrimitive.CYLINDER, [.110, .036], pose)
    offset = np.array(cfg['home_deg'])
    offset[[0, 6]] -= np.rad2deg(.06)
    for case in ('closed', 'cancel', 'failed', 'move', 'stationary'):
        peer.stroke = .042 if case == 'closed' else .071
        node = ResetHome(cfg)
        try:
            node.create_subscription(DisplayTrajectory, '/display_planned_path', lambda _: None, 1)
            node.connect()
            reset_pose(node, peer, cfg['home_deg'] if case == 'stationary' else offset)
            if case in ('closed', 'stationary'):
                node.apply(world=[marker])

            def present():
                world = node.read(Scene.WORLD_OBJECT_NAMES).world.collision_objects
                return part in {obj.id for obj in world}

            def approve(event, signature):
                assert event == ('reset_only' if case == 'stationary' else 'reset_home')
                assert signature and peer.reserved and present()
                return case != 'cancel'

            move = node.move
            def checked_move(*args, **kwargs):
                assert present()
                if case == 'failed':
                    raise RuntimeError('synthetic move failure')
                move(*args, **kwargs)
                assert present()

            assert present()
            before = peer.writes
            success = case in ('move', 'stationary')
            with (patch.object(node, 'prompt', side_effect=approve) as prompt,
                  patch.object(node, 'move', side_effect=checked_move) as dispatch,
                  patch('camera_hover.select') as pipe):
                pipe.select.return_value = ([], [], [])
                try:
                    node.run()
                except (RuntimeError, ValueError):
                    if success:
                        raise
                else:
                    assert success
                assert prompt.call_count == int(case != 'closed')
                assert dispatch.call_count == int(case in ('failed', 'move'))
            assert present() == (not success)
            assert (peer.writes > before) == (case == 'move')
            assert not (peer.commands or peer.reserved)
            if success:
                np.testing.assert_allclose(peer.q, normalize_arm_feedback(np.deg2rad(cfg['home_deg']), stationary=True))
            print('PASS GUI 초기화 ·', case, '· G2 무명령, 잔여 물체 보존/정리 확인')
        finally:
            node.destroy_node()


def exercise_removed_cylinder(node, peer):
    """Retire only the confirmed stale cylinder in this isolated MoveIt scene."""
    from empty_pick import check_g2, clear_removed_cylinder
    from sensor_msgs.msg import JointState

    sample = JointState(name=['g2_joint'], position=[.0406], effort=[1.3])
    sample.header.stamp.sec = 2
    check_g2(sample, 1_999_000_000, 2_020_000_000)
    for when, effort in ((2_200_000_000, 1.3), (2_020_000_000, 15.),
                         (2_020_000_000, -15.), (2_020_000_000, float('nan'))):
        sample.effort = [effort]
        try:
            check_g2(sample, 1_999_000_000, when)
        except ValueError:
            continue
        raise AssertionError('stale or loaded G2 allowed empty recovery')

    part = 'field_d435i_pick'
    flags = (Scene.ROBOT_STATE_ATTACHED_OBJECTS | Scene.WORLD_OBJECT_GEOMETRY |
             Scene.ALLOWED_COLLISION_MATRIX)

    def read():
        return node.read(flags)

    def geometry(scene):
        # MoveIt can supply new header timestamps on every read.
        return {o.id: (o.header.frame_id, o.pose, o.primitives, o.primitive_poses,
                       o.meshes, o.mesh_poses, o.planes, o.plane_poses)
                for o in scene.world.collision_objects}

    def no_write(**kwargs):
        raise AssertionError('unexpected scene write')

    def reject(reader, guard=lambda: None):
        try:
            clear_removed_cylinder(reader, no_write, guard)
        except (ValueError, RuntimeError):
            return
        raise AssertionError('invalid recovery accepted')

    node.check_scene(False)
    baseline = read()
    assert baseline.allowed_collision_matrix.entry_names
    before = peer.writes, peer.stroke
    assert clear_removed_cylinder(read, no_write, lambda: None) == 'empty'
    pose = np.eye(4)
    pose[:3, 3] = [-.0182, -.4091, .0584]
    marker = collision(part, SolidPrimitive.CYLINDER, [.110, .036], pose)
    relative = np.diag([1., -1., -1., 1.])
    relative[2, 3] = -.0082
    held = AttachedCollisionObject(link_name='tcp_link', touch_links=FINGERS+['tcp_link'],
                                   object=collision(part, SolidPrimitive.CYLINDER, [.110, .036],
                                                    relative, 'tcp_link'))

    for mode in ('world', 'attached'):
        if mode == 'world':
            node.apply(world=[marker])
        else:
            node.apply(attached=[held])
        current = read()
        assert (part in geometry(current)) == (mode == 'world')
        assert [a.object.id for a in current.robot_state.attached_collision_objects] == (
            [part] if mode == 'attached' else [])
        duplicate = deepcopy(current)
        duplicate.world.collision_objects.append(marker)
        reject(lambda: duplicate)
        invalid = deepcopy(current)
        if mode == 'world':
            obj = next(o for o in invalid.world.collision_objects if o.id == part)
            obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[.072, .072, .110])]
        else:
            invalid.robot_state.attached_collision_objects[0].object.id = 'foreign_body'
        reject(lambda: invalid)

        def guard_failed():
            raise RuntimeError('synthetic feedback loss')

        reject(read, guard_failed)
        snapshots = iter((current, baseline))
        reject(lambda: next(snapshots, baseline))
        guarded = False

        def guard():
            nonlocal guarded
            guarded = True

        def apply(*, world=(), attached=()):
            assert guarded
            node.apply(world=world, attached=attached)

        assert clear_removed_cylinder(read, apply, guard) == mode
        after = read()
        assert not after.robot_state.attached_collision_objects
        assert geometry(after) == geometry(baseline)
        assert after.allowed_collision_matrix == baseline.allowed_collision_matrix
        node.check_scene(False)
        assert (peer.writes, peer.stroke) == before and not (peer.commands or peer.reserved)
        print('PASS 빈손 원기둥 기록 정리 ·', mode, '· 팔·G2 무명령, 장면과 충돌 규칙 보존')


def main():
    if os.environ.get('ROS_DOMAIN_ID') != '119' or set(os.listdir('/sys/class/net')) != {'lo'}:
        raise RuntimeError('isolated test-home network required')
    cfg = yaml.safe_load(CONFIG.read_text())
    check_model(cfg)
    rclpy.init(args=[])
    peer = SyntheticCell(cfg)
    simulated_arm(peer)
    peer.q = np.deg2rad(cfg['home_deg'])
    peer.q[6] = np.deg2rad(90.003)
    peer.goal = peer.q.copy()
    peer.stroke = .07104
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(peer)
    thread = Thread(target=executor.spin, daemon=True)
    thread.start()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp)/'moveit.log'
        with log.open('w') as sink:
            moveit = start_background(CONFIG, 'moveit', sink)
        node = Home(cfg)
        try:
            if not node.plan.wait_for_service(timeout_sec=25.):
                raise RuntimeError('Offline MoveIt unavailable')
            exercise(node, peer, cfg)
            node.destroy_node()
            node = GuiHome(cfg)
            exercise_gui_home(node, peer, cfg)
            exercise_reset_home(peer, cfg)
            exercise_removed_cylinder(node, peer)
        except BaseException:
            print('\n'.join(log.read_text(errors='replace').splitlines()[-12:]))
            raise
        finally:
            if moveit.poll() is None:
                os.killpg(moveit.pid, signal.SIGINT)
                try:
                    moveit.wait(timeout=6)
                except TimeoutExpired:
                    os.killpg(moveit.pid, signal.SIGKILL)
                    moveit.wait()
            node.destroy_node()
            executor.shutdown()
            thread.join(timeout=1.)
            peer.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
