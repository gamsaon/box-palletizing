"""Match the trajectory received by the viewer to the exact driver preview."""
from hashlib import sha256
import json


def _pose(p):
    t, q = p.position, p.orientation
    return [t.x,t.y,t.z,q.x,q.y,q.z,q.w]


def digest(msg):
    start = msg.trajectory_start.joint_state
    parts = [msg.model_id, [list(start.name), list(start.position)]]
    for attached in msg.trajectory_start.attached_collision_objects:
        obj = attached.object
        parts.append([attached.link_name, obj.header.frame_id, _pose(obj.pose),
                      [[body.type, list(body.dimensions)] for body in obj.primitives],
                      [_pose(p) for p in obj.primitive_poses]])
    for part in msg.trajectory:
        line = part.joint_trajectory
        parts.append([list(line.joint_names), [
            [list(p.positions), list(p.velocities), list(p.accelerations), list(p.effort),
             p.time_from_start.sec, p.time_from_start.nanosec] for p in line.points]])
    data = json.dumps(parts, separators=(',', ':'), allow_nan=False)
    return sha256(data.encode('ascii')).hexdigest()


class Preview:
    def __init__(self, publisher):
        self.publisher = publisher
        self.last = None

    def publish(self, msg):
        key = digest(msg)
        self.publisher.publish(msg)
        self.last = key, msg
        print('NERO_PREVIEW '+key, flush=True)

    def repeat(self):
        """Repeat only the display message, never a goal or an approval."""
        if self.last is None:
            raise RuntimeError('재표시할 경로가 없습니다.')
        key, msg = self.last
        if digest(msg) != key:
            raise RuntimeError('검토 중 경로 변경 · 재표시 중단')
        self.publisher.publish(msg)

    def get_subscription_count(self):
        return self.publisher.get_subscription_count()
