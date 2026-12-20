"""Manual single-step alignment from an approved, stationary empty-hand hover."""
import re
import secrets

import numpy as np
from scipy.spatial.transform import Rotation


def jog_target(start, command, board_top):
    goal = np.array(start, dtype=float, copy=True)
    token = re.fullmatch(r'([xyzr])([+-](?:1|5|10))', command)
    if (not token or goal.shape != (4, 4) or not np.isfinite(goal).all()
            or not np.isfinite(board_top)):
        raise ValueError('단일 이동축과 이동 간격 확인 필요')
    axis, amount = token[1], int(token[2])
    if axis == 'r':
        goal[:3, :3] = Rotation.from_euler('z', amount, degrees=True).as_matrix() @ goal[:3, :3]
    else:
        goal['xyz'.index(axis), 3] += amount/1000.
    if min(goal[2, 3], start[2, 3]) <= board_top:
        raise ValueError('공급판 보호 높이 아래로 이동할 수 없습니다.')
    return goal


def command_for(req, reply):
    if (type(reply) is not dict or set(reply) != {'command', 'token', 'signature'}
            or reply['token'] != req['token'] or reply['signature'] != req['signature']
            or type(reply['command']) is not str):
        raise RuntimeError('정렬 세션 취소 또는 승인 불일치')
    cmd = reply['command']
    if req['stage'] == 'review' and cmd in ('confirm', 'skip'):
        return cmd
    if req['stage'] == 'ready' and (cmd == 'save' or re.fullmatch(r'[xyzr][+-](?:1|5|10)', cmd)):
        return cmd
    raise RuntimeError('현재 단계에서 사용할 수 없는 정렬 요청')


def measured_step(before, after, command):
    """Report the measured displacement along the requested base-frame axis."""
    axis = command[0]
    if axis == 'r':
        delta = Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T)
        value, unit = np.degrees(delta.as_rotvec()[2]), '°'
    else:
        value = (after[:3, 3]-before[:3, 3])['xyz'.index(axis)]*1000.
        unit = ' mm'
    report = f'{axis.upper()} 실측 변화 {value:+.3f}{unit}'
    if not np.isfinite(value) or value * int(command[1:]) <= 0:
        raise RuntimeError(report+' · 요청 방향 이동을 확인하지 못했습니다.')
    return report


def align(node, proposal, arrived, board_top, exchange, unchanged, *, save):
    from field_pick import NoPath, angle_error
    from moveit_msgs.msg import DisplayTrajectory
    from side_entry import slow_approach

    def ask(stage, xyz, notice):
        req = dict(event='jog', stage=stage, signature=proposal.signature, token=secrets.token_hex(16),
                   xyz=(xyz[:3, 3]*1000).round(3).tolist(), notice=notice)
        return command_for(req, exchange(node, req))

    def same(current, reference):
        # Reuse the existing Cartesian endpoint checks.
        if (np.linalg.norm(current[:3, 3]-reference[:3, 3]) > .002
                or angle_error(current, reference) > .04):
            raise RuntimeError('정지 위치가 확인한 위치와 다릅니다. 다시 측정하세요.')

    def sample(ref):
        unchanged()
        node.match_camera()
        node.guard_read()
        node.ready_arm()
        node.target()
        real, raw = node.read_stationary()
        current = node.valid_start()
        node.measured_opening(current)
        actual = node.fk_pose(current)
        same(real, ref)
        same(actual, real)
        return current, actual, (real, raw)

    def commit():
        if (not node.awaiting_arrival or not node.gripper_required or not node.reviewing
                or not node.preview.get_subscription_count() or not node.execute.server_is_ready()):
            raise RuntimeError('정렬 승인·경로 연결 확인 필요')
        unchanged()
        node.match_camera()
        node.monitor()
        node.ready_arm()
        node.reviewing = False

    if not node.sent_path or not node.completed:
        raise RuntimeError('상공 정지 확인 필요')
    with node.panel(True):
        notice = '빈손 정렬 · 이동할 축을 선택하고 경로를 확인하세요.'
        while True:
            _, start, measured = sample(arrived)
            cmd = ask('ready', measured[0], notice)
            if cmd == 'save':
                _, _, final = sample(measured[0])
                node.match_camera()
                node.monitor()
                unchanged()
                save(final)
                return True
            try:
                state, actual, _ = sample(start)
                goal = jog_target(actual, cmd, board_top)
                planned = node.plan_pose(goal, True, state=state, publish=False)
                points = planned[0].joint_trajectory.points
                if (len(points) < 2 or planned[0].multi_dof_joint_trajectory.points
                        or np.array_equal(points[0].positions, points[-1].positions)):
                    raise NoPath('제자리 또는 비정상 관절 경로 · 이동 없음')
                leg = slow_approach(planned)
                def check(current):
                    previous = actual if cmd[0] != 'r' else None
                    node.check_path(current, leg, goal, previous, above_z=board_top,
                                    jog_up=cmd.startswith('z+'))
                check(state)
                node.preview.publish(DisplayTrajectory(trajectory_start=state, trajectory=[leg[0]]))
                if ask('review', goal, cmd.upper()+' · 빈손·표시 경로·작업 공간 확인') == 'skip':
                    notice = '계획 취소 · 이동 없음'
                    continue
                current, _, before = sample(actual)
                check(current)
            except (NoPath, ValueError) as error:
                notice = '계획 보류 · '+str(error)[:105]
                continue
            node.awaiting_arrival = True
            try:
                node.move('빈손 정렬 '+cmd, goal, planned=leg, before_send=commit)
                arrived, _ = node.read_stationary()
                same(arrived, goal)
                change = measured_step(before[0], arrived, cmd)
            finally:
                node.awaiting_arrival = False
            notice = '정지 · '+change+' · 다음 계획 또는 보정점 저장'
