"""Attach the stationary D435i driver tree to NERO without replacing existing TF."""
from pathlib import Path
from threading import RLock
import time

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

BASE = 'base_link'
ROOT = 'd435i_link'
OPTICAL = 'd435i_color_optical_frame'
PROFILE = Path(__file__).resolve().parents[1]/'inspection_demo'/'supply_d435i.yaml'


def _matrix(xyz, xyzw):
    t, q = np.asarray(xyz, dtype=float), np.asarray(xyzw, dtype=float)
    if (t.shape != (3,) or q.shape != (4,) or not np.isfinite(t).all()
            or not np.isclose(np.linalg.norm(q), 1.)):
        raise ValueError('D435i TF 좌표·회전값 오류')
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(q).as_matrix()
    m[:3, 3] = t
    return m


def _pose(msg):
    t, q = msg.transform.translation, msg.transform.rotation
    return _matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def _same(a, b):
    # Compare rotations, including equivalent q / -q. Allow float32 roundoff only.
    return np.allclose(a, b, rtol=0., atol=np.finfo(np.float32).eps)


class CameraTF:
    """Use a dedicated node. Call connect before spinning, then check while spinning."""

    def __init__(self, node, transform):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from tf2_msgs.msg import TFMessage
        from tf2_ros import Buffer

        self.node = node
        self.desired = _matrix(transform['translation'], transform['quaternion_xyzw'])
        cfg = yaml.safe_load(PROFILE.read_text())
        if (cfg['base_frame'], cfg['optical_frame'], cfg['camera_name']) != (BASE, OPTICAL, 'd435i'):
            raise ValueError('D435i 좌표계 설정 오류')
        internal = cfg['camera_link_in_optical']
        self.internal = _matrix(internal['translation_m'], internal['quaternion_xyzw'])
        self.buffer = Buffer()
        self.lock = RLock()
        self.error = ''
        self.edges = {}
        self.published = False
        self.broadcaster = None
        # Observe the individual edges before tf2 can overwrite one conflicting
        # static parent with another. The camera launch uses tf_publish_rate=0.
        node.create_subscription(TFMessage, '/tf_static', self._static, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(TFMessage, '/tf', self._dynamic, QoSProfile(
            depth=100, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _dynamic(self, msg):
        with self.lock:
            for tf in msg.transforms:
                if tf.child_frame_id.lstrip('/').startswith('d435i_'):
                    self.error = '고정 D435i에 동적 TF가 있습니다 · '+tf.child_frame_id
                    return
                self.buffer.set_transform(tf, 'hover')

    def _static(self, msg):
        with self.lock:
            for tf in msg.transforms:
                child, parent = tf.child_frame_id.lstrip('/'), tf.header.frame_id.lstrip('/')
                if child.startswith('d435i_'):
                    try:
                        pose = _pose(tf)
                    except ValueError as exc:
                        self.error = str(exc)
                        return
                    if child in self.edges:
                        old, previous = self.edges[child]
                        if old != parent or not _same(previous, pose):
                            self.error = '중복된 D435i TF 불일치 · '+child
                            return
                    self.edges[child] = (parent, pose)
                self.buffer.set_transform_static(tf, 'hover')

    def _lookup(self, target, source):
        from rclpy.time import Time
        from tf2_ros import TransformException

        if self.error:
            raise RuntimeError(self.error)
        try:
            return _pose(self.buffer.lookup_transform(target, source, Time()))
        except (TransformException, ValueError) as exc:
            raise RuntimeError(f'TF 확인 실패 · {target} ← {source} · {exc}') from exc

    def _driver(self):
        # An unrelated path through the robot must not substitute for the
        # optical frame being a descendant of the camera driver's root.
        child = OPTICAL
        seen = set()
        while child != ROOT:
            if child in seen or child not in self.edges:
                raise RuntimeError(self.error or 'D435i 내부 고정 TF 연결을 확인하세요.')
            seen.add(child)
            child = self.edges[child][0]
        optical_link = self._lookup(OPTICAL, ROOT)
        if not _same(optical_link, self.internal):
            raise RuntimeError('D435i 내부 TF가 등록된 카메라와 다릅니다.')
        return optical_link

    def check(self):
        """Check the latest received frames without spinning the worker's node."""
        with self.lock:
            self._driver()
            if ROOT not in self.edges or not _same(self._lookup(BASE, OPTICAL), self.desired):
                raise RuntimeError('NERO와 D435i의 TF가 선택한 보정값과 다릅니다.')

    def connect(self):
        """Wait for transient-local replay, use a matching tree or attach its free root."""
        from geometry_msgs.msg import TransformStamped
        import rclpy
        from rclpy.time import Time
        from tf2_ros import StaticTransformBroadcaster

        end = time.monotonic() + 5.
        while time.monotonic() < end:
            if self.error:
                raise RuntimeError(self.error)
            rclpy.spin_once(self.node, timeout_sec=.05)
        with self.lock:
            optical_link = self._driver()
            if ROOT in self.edges:
                return self.check()
            if self.buffer.can_transform(BASE, ROOT, Time()):
                raise RuntimeError('D435i와 NERO가 이미 연결되어 TF 순환 가능성이 있습니다.')
            base_link = self.desired @ optical_link
            msg = TransformStamped()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id, msg.child_frame_id = BASE, ROOT
            t, q = msg.transform.translation, msg.transform.rotation
            t.x, t.y, t.z = base_link[:3, 3].tolist()
            q.x, q.y, q.z, q.w = Rotation.from_matrix(base_link[:3, :3]).as_quat().tolist()
            self.broadcaster = StaticTransformBroadcaster(self.node)
            self.broadcaster.sendTransform(msg)
            self.published = True
        # Wait for our own subscription to receive the publication, not an
        # optimistic local buffer insertion that could hide DDS failures.
        end = time.monotonic() + 5.
        while ROOT not in self.edges and not self.error and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=.05)
        self.check()
