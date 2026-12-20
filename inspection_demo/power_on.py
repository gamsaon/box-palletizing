"""One operator request, handled by the existing G2 panel inside its container."""
import json
import math
import os
from pathlib import Path
import select
import socket
import sys
import time
from xml.etree import ElementTree as ET

# Older panels cannot verify the G2 motor separately from software enable.
LEGACY_SOCKET = '/tmp/nero_panel_power.sock'
SOCKET = '/tmp/nero_panel_power_v2.sock'
# Only this response permits the terminal launcher to offer a HOME preview.
FRESH_START = 'OK NERO 0/7→7/7 · G2 OFF→ON · 새 피드백 확인'
PANEL_ACTIONS = ('arm-on', 'arm-off', 'g2-on', 'g2-off', 'g2-recover', 'g2-open', 'g2-grip', 'g2-release')
STROKES = ('stroke', 'home-stroke')
QUERIES = ('status', 'check', 'check-release')
PICK_OBJECT = 'field_d435i_pick'


def request(mode):
    """A check has no authority to power anything. Never retry an on request."""
    console_on = mode == 'console-on'
    if console_on:
        mode = 'on'
    if mode not in (*QUERIES, 'on', *STROKES, *PANEL_ACTIONS):
        raise ValueError('invalid mode')
    monitor_pipe = console_on or mode in STROKES or mode in PANEL_ACTIONS
    if monitor_pipe and (sys.stdin.isatty() or select.select([sys.stdin], [], [], 0)[0]):
        print('BLOCK 통합 제어창의 새 승인 필요')
        return 1
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
        client.settimeout(14 if mode == 'on' else 3)
        try:
            client.connect(SOCKET)
            client.sendall(mode.encode())
            if monitor_pipe:
                # The GUI keeps this pipe open. EOF or other input revokes the
                # request. Closing the socket also stops the panel state machine.
                ready = select.select([client, sys.stdin], [], [], 14. if console_on else 40.)[0]
                if sys.stdin in ready or client not in ready:
                    print('BLOCK 제어창 연결 종료 또는 응답 시간 초과')
                    return 1
            answer = client.recv(4096).decode()
        except (FileNotFoundError, ConnectionRefusedError):
            if Path(LEGACY_SOCKET).is_socket():
                print('BLOCK 이전 제어판 실행 중 · 모터 상태를 확인하고 장비 절차에 따라 '
                      '안전하게 종료한 뒤 새 제어판을 사용하세요. 기동 요청 없음.')
                return 1
            print('NERO/G2 패널 연결 대기')
            return 3
        except OSError as exc:
            print('패널 응답 없음 · 모터 상태를 현장에서 확인하세요.', exc)
            return 1
    print(answer or '응답 종료 · 모터 상태 확인 필요')
    if answer.startswith('WAIT '):
        return 3
    return 0 if answer.startswith('OK ') else 1


def limits(robot, names):
    result = []
    for name in names:
        joint = robot.find(f"joint[@name='{name}']/limit")
        low, high = (float(joint.attrib[k]) for k in ('lower', 'upper'))
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError(name)
        result.append((low, high))
    return result


def installed_arm_limits():
    from grasp_model import ARM_JOINTS, VENDOR
    return limits(ET.parse(VENDOR/'agx_arm_urdf/nero/urdf/nero_description.urdf'), ARM_JOINTS)


def arm_flags_issue(fields):
    for field in ('joint_angle_limit', 'communication_status_joint'):
        if field in fields:
            try:
                flags = json.loads(fields[field])
            except (TypeError, ValueError):
                return 'NERO 진단 형식 확인 필요 · '+field
            if flags != [False]*7:
                return 'NERO 관절 진단 경고 · '+field
    return ''


def stopped_for_endpoint(fields, *, healthy):
    """Only classify stationary endpoints with an explicit, intact NERO report."""
    return (fields.get('motion_status') == '0' and fields.get('err_status') == '0'
            and fields.get('ctrl_mode') == '1' and fields.get('teach_status') == '0'
            and (fields.get('arm_status') == '6' or (healthy and fields.get('arm_status') == '0'))
            and {'joint_angle_limit', 'communication_status_joint'} <= fields.keys()
            and not arm_flags_issue(fields))


def opening_contacts(result, previous, fingers):
    """Only the initially overlapping finger/target pairs may stay in contact.

    No request changes the planning scene, the arm's collision rules or its pose.
    Empty contacts on an invalid result are never evidence of a safe opening.
    MoveIt reports a mesh contact, not a monotone distance. A different triangle
    may become the reported contact even as both prismatic joints open.
    """
    if result.valid:
        if result.contacts or previous is None:
            raise ValueError('복구할 파지 접촉 확인 필요')
        return set()
    if not result.contacts or result.constraint_result:
        raise ValueError('복구 개방 경로 검사 실패')
    touching = set()
    for c in result.contacts:
        part, finger = c.contact_body_1, c.contact_body_2
        part_type, finger_type = c.body_type_1, c.body_type_2
        if finger == PICK_OBJECT:
            part, finger = finger, part
            part_type, finger_type = finger_type, part_type
        if (part != PICK_OBJECT or finger not in fingers
                or part_type != c.WORLD_OBJECT or finger_type != c.ROBOT_LINK
                or not math.isfinite(c.depth) or c.depth < 0):
            raise ValueError('선택 물체와 양쪽 손가락 외 충돌 · 개방 보류')
        touching.add(finger)
    if previous is not None and not touching <= previous:
        raise ValueError('개방 중 새 접촉 · 개방 보류')
    return touching


class PowerOn:
    """Nonblocking state machine. The GUI retains G2 ownership and heartbeat."""
    def __init__(self, panel, path=SOCKET):
        from action_msgs.msg import GoalStatusArray
        from moveit_msgs.srv import GetPlanningScene, GetStateValidity
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        from std_srvs.srv import SetBool
        import yaml
        from field_runtime import CONFIG, normalize_arm_feedback
        from grasp_model import ARM_JOINTS

        self.p, self.names = panel, ARM_JOINTS
        self.normalize_arm_feedback = normalize_arm_feedback
        # Pin the same HOME as this driver session. Import the shared check
        # before the first poll so closing and opening never pause for imports.
        try:
            from local_cycle import check_home_joints
            self.check_home_joints = check_home_joints
            self.home_deg = tuple(yaml.safe_load(CONFIG.read_text())['home_deg'])
        except (ImportError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
            # HOME checks must fail closed without preventing motor shutdown.
            self.home_deg = None
        self.path = path
        self.peer = self.future = self.model = None
        self.stage = ''
        self.command = ''
        self.release_ticket = None
        self.panel_callback = False
        self.busy_goals = set()
        self.sent = False
        self.bounds = installed_arm_limits()
        node = panel.node
        self.arm = node.create_client(SetBool, '/enable_agx_arm')
        self.scene = node.create_client(GetStateValidity, '/check_state_validity')
        self.world = node.create_client(GetPlanningScene, '/get_planning_scene')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, '/robot_description', self.description, qos)
        for topic in ('/execute_trajectory', '/move_action'):
            node.create_subscription(GoalStatusArray, topic+'/_action/status',
                                     lambda m, t=topic: self.goals(t, m), qos)
        # Filesystem socket in the driver's private /tmp. No ROS trigger topic.
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.server.bind(path)
        os.chmod(path, 0o600)
        self.server.listen(1)
        self.server.setblocking(False)

    def goals(self, topic, msg):
        if any(g.status in (1, 2, 3) for g in msg.status_list):
            self.busy_goals.add(topic)
            self.p.failed_pick_ns = 0
        else:
            self.busy_goals.discard(topic)

    def description(self, msg):
        self.model = None
        try:
            self.model = limits(ET.fromstring(msg.data), self.names)
        except (ValueError, AttributeError, KeyError, ET.ParseError):
            pass

    def close(self):
        if self.peer:
            self.finish('BLOCK 패널 종료')
        self.server.close()
        Path(self.path).unlink(missing_ok=True)

    def finish(self, message):
        abort_stroke = self.stage == 'stroke' and bool(self.p.phase)
        cancel_grip = self.stage == 'manual' and self.p.phase == 'trial_close'
        if self.sent and message.startswith('BLOCK'):
            message += ' · 일부 모터가 켜졌을 수 있습니다. 현장 상태 확인 필요'
        if self.peer:
            try:
                self.peer.send(message.encode())
            except OSError:
                pass
            self.peer.close()
        self.peer = self.future = None
        self.sent = False
        self.stage = ''
        self.command = ''
        if abort_stroke:
            self.p.abort(message)
        if cancel_grip:
            self.p.cancel_grip('제어창 요청 종료')

    def panel_action(self, callback, *args):
        # The console acts as the one operator of the existing panel. Run the
        # same button handler synchronously from its single Qt event loop.
        # Never pump Qt or ROS events inside this scope.
        if not self.peer or self.panel_callback or self.command not in PANEL_ACTIONS:
            raise ValueError('통합 제어창 요청 상태 확인 필요')
        self.panel_callback = True
        try:
            callback(*args)
        finally:
            self.panel_callback = False

    def model_angles(self):
        # Keep raw encoder readings on the panel, adjust only the resting model.
        now = time.monotonic()
        if (self.p.at_rest and not self.p.running and not self.busy_goals
                and now-self.p.health_at <= .25 and now-self.p.joint_at <= .25
                and stopped_for_endpoint(self.p.arm_fields, healthy=not self.p.arm_issue)):
            return tuple(self.normalize_arm_feedback(self.p.arm, stationary=True, bounds=self.bounds).tolist())
        return self.p.arm

    def range_warning(self):
        if self.p.arm is None:
            return ''
        issue = arm_flags_issue(self.p.arm_fields)
        if issue:
            return issue
        errors = [f'{i}축 {math.degrees(q):.3f}° (범위 {math.degrees(lo):.2f}° ~ {math.degrees(hi):.2f}°)'
                  for i, (q, (lo, hi)) in enumerate(zip(self.model_angles(), self.bounds), 1) if not lo <= q <= hi]
        return '관절 범위 초과 · '+' / '.join(errors) if errors else ''

    def check(self, now):
        from diagnostic_msgs.msg import DiagnosticStatus
        p = self.p
        if p.arm is None or now-p.joint_at > .25:
            raise ValueError('NERO 관절 피드백 없음')
        # Rest-only model limits cannot be evaluated from an expired brake
        # report. Preserve device fault checks and wait without authorizing
        # anything until the fresh report can be checked against the angles.
        waiting_health = self.stage == 'arm' and now-p.health_at > .25
        warning = arm_flags_issue(p.arm_fields) if waiting_health else self.range_warning()
        if warning:
            raise ValueError(warning)
        own_phase = ((self.stage == 'stroke' and p.phase in ('close', 'open')) or
                     (self.stage == 'manual' and p.phase in ('trial_close', 'trial_open', 'trial_cancel')))
        if p.closing or (p.phase and not own_phase) or p.cycle_active or p.running or self.busy_goals:
            raise ValueError('이송·궤적·개폐 점검 또는 종료 중')
        if (not p.at_rest or p.arm_fields.get('err_status') != '0'
                or p.arm_fields.get('arm_status') not in ('0', '6')
                or (p.arm_fields.get('arm_status') == '0' and p.arm_issue)):
            raise ValueError(p.arm_issue or 'NERO 정지 상태 확인 필요')
        if p.arm_fields.get('ctrl_mode') != '1' or p.arm_fields.get('teach_status') != '0':
            raise ValueError('NERO CAN 제어·티칭 상태 확인 필요')
        m = p.motor_status
        motor_age = p.age(m.header.stamp) if m is not None else math.nan
        if (not math.isfinite(motor_age) or motor_age < -.04 or len(m.status) != 7
                or {s.name for s in m.status} != set(self.names)
                or any(s.level != DiagnosticStatus.OK or s.message not in ('enabled','disabled') for s in m.status)):
            raise ValueError('NERO 모터 오류 또는 상태 수신 지연')
        count = sum(s.message == 'enabled' for s in m.status)
        if self.stage != 'arm' and (count not in (0,7) or (count == 7 and p.arm_issue)):
            raise ValueError(f'NERO 모터 {count}/7 · 부분 기동 또는 브레이크 상태 확인 필요')
        if ((self.command in PANEL_ACTIONS or self.command == 'home-stroke')
                and not stopped_for_endpoint(p.arm_fields, healthy=not p.arm_issue)):
            raise ValueError('NERO 정지·관절 진단 신호 확인 필요')
        if self.command == 'home-stroke':
            if self.home_deg is None:
                raise ValueError('저장 HOME을 확인할 수 없습니다. field_setup.yaml과 드라이버를 확인하세요.')
            # check() runs on receipt and before each sweep or stroke step.
            # Use the seven raw encoders, never the normalized model angles.
            self.check_home_joints(p.arm, self.home_deg)
        if not p.live_feedback(now, enabling=self.stage == 'g2'):
            raise ValueError('G2 최신 피드백 없음')
        # Only an OFF confirmation may start from a motor/control mismatch.
        # Transient acknowledgements never permit an additional command.
        transitioning = self.stage in ('g2', 'off') or self.command == 'g2-recover'
        if not transitioning and p.motor_issue(now):
            raise ValueError(p.motor_issue(now)+' · G2 제어판에서 모터 상태 확인 필요')
        if not transitioning and (p.pending is not None or p.owns_enable != p.active
                                  or (p.active and count != 7)):
            raise ValueError('G2 제어권 또는 활성 상태 불일치')
        if now-p.health_at > .25 or motor_age > .25:
            # AGX publishes these two diagnostics from the same executor as
            # enable/disable. The joint stream and G2 are independent. Never
            # interpret the last pre-request brake report as a new result.
            if self.stage == 'arm':
                return None
            raise ValueError('NERO 팔·모터 진단 수신 지연')
        return count

    def begin(self, mode, now):
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene
        p = self.p
        self.command = mode.decode('ascii')
        if self.command not in (*QUERIES, 'on', *STROKES, *PANEL_ACTIONS):
            raise ValueError('지원하지 않는 요청')
        self.release = self.command in ('check-release', 'g2-release')
        self.reviewed_release, self.release_ticket = self.release_ticket, None
        if mode == b'status' and (p.arm is None or not p.health_at or p.motor_status is None
                                   or not p.active_at or not p.received_ns or not p.driver_at
                                   or not p.g2_motor_at or p.g2_motor == 255):
            self.finish('WAIT 초기 피드백 대기')
            return
        self.initial = self.check(now)
        summary = f'NERO {self.initial}/7 · G2 {"ON" if p.active else "OFF"} · 개도 {p.measured*1000:.2f} mm'
        if mode == b'status':
            self.finish('OK '+summary)
            return
        if self.command == 'g2-recover':
            if p.hold_seen_at is not None or p.external_closing:
                raise ValueError('파지 상태 확인 필요 · 복구 보류')
            self.request_off(now, recover=True)
            return
        if self.model is None or not self.scene.service_is_ready() or not self.world.service_is_ready():
            self.finish('WAIT MoveIt 모델·현재 자세 검사 연결 대기')
            return
        if self.model != self.bounds:
            raise ValueError('실행 중인 모델과 설치된 관절 범위 불일치')
        if not self.arm.service_is_ready() or not p.client.service_is_ready():
            raise ValueError('NERO 또는 G2 기동 서비스 없음')
        self.dry = mode in (b'check', b'check-release')
        self.stroke = self.command in STROKES
        self.manual = self.command in ('g2-open', 'g2-grip') or self.release
        self.start_active = p.active
        if self.release:
            from g2_effort import GripStop
            self.release_ns = p.failed_pick_ns
            self.touching = self.part = None
            self.validate_release()
            if (self.initial != 7 or not p.active or not 0 <= p.measured < GripStop.OPEN_MM/1000
                    or not stopped_for_endpoint(p.arm_fields, healthy=not p.arm_issue)):
                raise ValueError('복구 개방 전 정지·기동·개도 확인 필요')
        elif self.command in PANEL_ACTIONS:
            expected = {'arm-on': (0, False), 'arm-off': (7, False), 'g2-on': (7, False),
                        'g2-off': (7, True), 'g2-open': (7, True), 'g2-grip': (7, True)}
            if (self.initial, p.active) != expected[self.command]:
                raise ValueError('기동은 NERO → G2, 종료는 G2 → NERO 순서와 실측 상태를 확인하세요.')
            if p.disable_pending or p.external_closing or (p.hold_seen_at is not None and mode != b'g2-open'):
                raise ValueError('G2 파지 또는 이전 요청 확인 필요')
        if self.stroke:
            p.connection_check(now)
        self.start_angles = self.model_angles()
        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        if self.stroke or self.command in PANEL_ACTIONS or self.release:
            query.components.components |= PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        if self.release:
            query.components.components |= PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
            self.release_query = query
        self.world_result = self.world.call_async(query)
        self.sweep = []
        if self.stroke or self.manual:
            from g2_effort import GripStop
            # Same sampling as SlotMission.opening, at most 1 mm per finger.
            lo = (min(p.measured, GripStop.OPEN_MM/1000)/2 if mode == b'g2-open' or self.release
                  else GripStop.MANUAL_MIN_MM/2000)
            hi = max(p.measured, GripStop.OPEN_MM/1000)/2
            count = max(1, math.ceil((hi-lo)/.001))
            self.sweep = [lo+(hi-lo)*k/count for k in range(count+1)]
        self.validations = [self.valid_at(p.measured/2)]
        self.stage, self.deadline = 'scene', now+2.

    def validate_release(self):
        p = self.p
        if (not self.release_ns or self.release_ns != p.trial_ns or self.release_ns != p.failed_pick_ns
                or p.hold_seen_at is not None or p.external_closing or p.disable_pending
                or not p.owns_enable or p.cycle_active):
            raise ValueError('같은 정지 위치에서 실패한 카메라 파지 기록이 필요합니다.')

    def check_release_scene(self, scene, objects):
        from field_runtime import FINGERS
        self.validate_release()
        parts = [o for o in scene.world.collision_objects if o.id == PICK_OBJECT]
        if (scene.robot_state.attached_collision_objects or {'field_b1','field_b1_on_tray'} & objects
                or len(parts) != 1 or len(parts[0].primitives) != 1 or len(parts[0].primitive_poses) != 1
                or parts[0].header.frame_id not in ('world', 'base_link')):
            raise ValueError('공급판 대상 물체 또는 부착 상태 변경 · 복구 개방 보류')
        part = parts[0]
        # Compare geometry and pose, not a fresh MoveIt response timestamp.
        fingerprint = (self.release_ns, part.header.frame_id, part.pose, part.primitives, part.primitive_poses)
        if ((self.part is not None and fingerprint != self.part)
                or (not self.dry and self.reviewed_release != fingerprint)):
            raise ValueError('복구 개방 승인 또는 대상 물체 변경')
        self.part = fingerprint
        for f in self.validations:
            self.touching = opening_contacts(f.result(), self.touching, FINGERS)

    def valid_at(self, finger):
        from grasp_model import JAWS
        from moveit_msgs.srv import GetStateValidity
        from sensor_msgs.msg import JointState
        state = JointState(name=list(self.names + JAWS), position=[*self.start_angles, finger, finger])
        req = GetStateValidity.Request()
        req.robot_state.joint_state = state
        req.robot_state.is_diff = True
        return self.scene.call_async(req)

    def request_off(self, now, *, recover):
        p = self.p
        self.before = p.received_ns
        if recover:
            self.panel_action(p.request_off)
            self.future = p.recovery
        else:
            self.panel_action(p.enable, False)
            self.future = p.pending
        if self.future is None:
            raise ValueError('G2 OFF 요청 조건 확인 필요')
        self.feedback_after = time.monotonic()
        self.sent = True
        self.stage, self.deadline = 'off', now+4.

    def confirm_off(self):
        p = self.p
        if not self.future.done() or p.pending is not None or p.recovery is not None:
            return
        response = self.future.result()
        if not response.success:
            raise ValueError('G2 OFF 미확인 · '+response.message)
        if min(p.active_at, p.g2_motor_at, p.driver_at) <= self.feedback_after or p.received_ns <= self.before:
            return
        if not p.active and not p.owns_enable and p.g2_motor == 0 and not p.motor_issue(time.monotonic()):
            self.finish('OK G2 제어 OFF · 모터 OFF · 기동 및 개폐 없음')

    def start_manual(self, now):
        p = self.p
        opening = self.command in ('g2-open', 'g2-release')
        self.panel_action(p.open_for_grip if opening else p.close_for_grip)
        if p.phase != ('trial_open' if opening else 'trial_close'):
            raise ValueError('G2 개방·부하·파지 연결 확인 필요 · 닫기 전 71 mm 열기를 확인하세요.')
        self.stage, self.deadline = 'manual', now+21.

    def confirm_manual(self, now):
        p = self.p
        if p.phase:
            return
        if self.command in ('g2-open', 'g2-release') and p.open_confirmed:
            self.finish(f'OK G2 71 mm 목표 전송 · 실측 {p.measured*1000:.2f} mm · 실제 개방을 확인하세요.')
        elif self.command == 'g2-grip' and p.hold_seen_at is not None:
            if p.load_holding and now-p.hold_seen_at <= .25:
                self.finish('OK G2 '+p.grip_info.text()+' · 지지와 미끄러짐을 현장에서 확인하세요.')
        else:
            raise ValueError('G2 '+p.grip_info.text())

    def advance(self, now):
        from std_srvs.srv import SetBool
        p = self.p
        if self.stage != 'stroke' and now > self.deadline:
            if self.stage == 'arm':
                raise ValueError('NERO 모터 전환 시간 초과 · '+self.arm_wait+' · 기동 상태를 확인하세요.')
            raise ValueError('기동 단계 응답 시간 초과 · '+self.stage)
        count = self.check(now)
        if self.stage == 'off':
            self.confirm_off()
            return
        if self.model != self.bounds:
            raise ValueError('관절 모델 확인 필요')
        if self.stage == 'manual':
            self.confirm_manual(now)
            return
        if self.stage == 'stroke':
            done = p.connection_step(now)
            if done:
                self.finish('OK '+done)
            return
        if self.stage == 'scene':
            if self.stroke:
                p.connection_check(now)
            if not self.world_result.done() or not all(f.done() for f in self.validations):
                return
            scene = self.world_result.result().scene
            objects = {o.id for o in scene.world.collision_objects}
            if not {'field_nero_overhead_rail', 'field_worktable', 'field_supply'} <= objects:
                self.finish('WAIT MoveIt 작업공간 등록 대기')
                return
            if self.release:
                self.check_release_scene(scene, objects)
                if self.sweep:
                    self.validations = [self.valid_at(q) for q in self.sweep[:5]]
                    self.sweep = self.sweep[5:]
                    self.world_result = self.world.call_async(self.release_query)
                    return
                if self.touching or count != 7 or not p.active:
                    raise ValueError('71 mm 끝점 접촉 또는 모터 상태 변경 · 복구 개방 보류')
                if self.dry:
                    self.release_ticket = self.part
                    self.finish('OK 복구 개방 점검 완료')
                else:
                    self.start_manual(now)
                return
            if (self.stroke or self.command in PANEL_ACTIONS) and (
                    scene.robot_state.attached_collision_objects or
                    {'field_d435i_pick', 'field_b1', 'field_b1_on_tray'} & objects):
                raise ValueError('잔여 물체 또는 부착 물체가 있어 모터 전환·개폐 보류')
            if not all(f.result().valid for f in self.validations):
                raise ValueError('MoveIt 현재 자세 검사 실패')
            if (count != self.initial or p.active != self.start_active
                    or (not count and self.model_angles() != self.start_angles)):
                raise ValueError('점검 중 자세 또는 모터 상태 변경')
            if self.dry:
                self.finish(f'OK 점검만 완료 · NERO {count}/7, G2 {"ON" if p.active else "OFF"}')
                return
            if self.command in PANEL_ACTIONS and (p.external_closing or
                    (self.command != 'g2-open' and p.hold_seen_at is not None)):
                raise ValueError('G2 파지 상태 변경')
            if self.command == 'g2-off':
                self.request_off(now, recover=False)
                return
            if self.stroke or self.manual:
                if self.sweep:
                    self.validations = [self.valid_at(q) for q in self.sweep[:5]]
                    self.sweep = self.sweep[5:]
                    return
                if self.manual:
                    self.start_manual(now)
                    return
                self.stage = 'stroke'
                p.start_connection_stroke(now)
                return
            if not count or self.command == 'arm-off':
                self.sent = True
                self.arm_ack_ns = None
                self.arm_wait = '드라이버 응답 대기'
                self.future = self.arm.call_async(SetBool.Request(data=self.command != 'arm-off'))
                self.stage, self.deadline = 'arm', now+8.
                return
            if p.active:
                self.finish('OK NERO 7/7 · G2 이미 ON')
                return
        if self.stage == 'arm':
            from rclpy.time import Time
            if p.active or p.owns_enable:
                raise ValueError('G2 상태 변경')
            if not self.future.done():
                return
            reply = self.future.result()
            if not reply.success:
                raise ValueError('NERO 모터 요청 실패 · '+reply.message)
            # A successful service reply alone proves neither brake release
            # nor enablement. Wait for measurements *taken* after that reply.
            self.arm_wait = '응답 이후 새 관절·팔 상태·모터 진단 대기'
            if self.arm_ack_ns is None:
                self.arm_ack_ns = p.node.get_clock().now().nanoseconds
                return
            motor_ns = Time.from_msg(p.motor_status.header.stamp).nanoseconds
            if count is None or min(p.joint_ns, p.health_ns, motor_ns) <= self.arm_ack_ns:
                return
            self.arm_wait = f'모터 {count}/7 · 팔 상태 {p.arm_fields.get("arm_status")}'
            if self.command in ('arm-on', 'arm-off'):
                if self.command == 'arm-off' and count == 0:
                    self.finish('OK NERO 0/7 · G2 OFF · 새 피드백 확인')
                elif self.command == 'arm-on' and count == 7 and not p.arm_issue:
                    self.finish('OK NERO 7/7 · G2 OFF · 새 피드백 확인')
                return
            if count != 7 or p.arm_issue:
                return
        if count != 7:
            raise ValueError('NERO 7축 활성 미확인')
        if self.stage != 'g2':
            issue = p.issue(now, manual=True)
            if issue or p.active or p.owns_enable or not p.client.service_is_ready():
                raise ValueError(issue or 'G2 기동 상태 확인 필요')
            self.sent = True
            self.before = p.received_ns
            self.stage, self.deadline = 'g2', now+2.
            p.enable(True)  # GUI heartbeat and measured-width hold only. Never call begin().
            self.feedback_after = time.monotonic()
            return
        if p.pending is not None:
            return
        if not p.owns_enable:
            raise ValueError('G2 기동 실패 · '+p.result.text())
        if p.active and p.received_ns > self.before and not p.issue(now, manual=True):
            if self.initial == 0:
                # Only reached via a successful arm request in this same connection.
                # Require new observations from both devices after the G2 request.
                from rclpy.time import Time
                motor_ns = Time.from_msg(p.motor_status.header.stamp).nanoseconds
                updates = (p.joint_at, p.health_at, p.active_at, p.g2_motor_at, p.driver_at)
                if min(updates) <= self.feedback_after or min(p.received_ns, motor_ns) <= p.enable_after_ns:
                    return
                self.finish(FRESH_START)
                return
            self.finish(f'OK NERO 7/7 · G2 ON · 실측 개도 {p.measured*1000:.2f} mm')

    def poll(self, now):
        try:
            client, _ = self.server.accept()
        except BlockingIOError:
            client = None
        if client:
            client.setblocking(False)
            if self.peer:
                with client:
                    try:
                        client.send(b'BLOCK busy')
                    except OSError:
                        pass
            else:
                self.peer, self.stage, self.deadline = client, 'read', now+.5
        if not self.peer:
            return
        try:
            if self.stage == 'read':
                if now > self.deadline:
                    raise ValueError('요청 만료')
                try:
                    mode = self.peer.recv(64)
                except BlockingIOError:
                    return
                self.begin(mode, now)
            else:
                # Disconnects and extra commands cannot trigger a later stage.
                try:
                    self.peer.recv(1, socket.MSG_PEEK)
                except BlockingIOError:
                    self.advance(now)
                else:
                    self.finish('BLOCK 요청 중단')
        except Exception as exc:
            self.finish('BLOCK '+str(exc))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('start_nero.sh [--check]')
    sys.exit(request(sys.argv[1]))
