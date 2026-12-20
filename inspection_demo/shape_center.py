"""Read D435 RGB-D and display B/C/H centers in the color optical frame."""
import argparse
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, SimpleFilter
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from robot1.support_plane import fit_support_plane, plane_frame
from object_identity import identify_object
from shape_height import estimate_height
from supply_slots import WORK_ROI, add_grasp, assess_slots, draw_slots, map_roi, rays


CLASSES = ("B", "C", "H")
SPAN = {"B": "face diagonal", "C": "diameter", "H": "long diagonal"}
OPTICAL_TO_UP = np.diag([1., -1., -1., 1.])
WINDOW = "D435 | Shape centers"
GREEN, AMBER, WHITE = (80, 250, 100), (50, 185, 255), (240, 240, 240)
PREFIX = "/nero_supply/d435"
MODEL_NAME = "shape_train11.onnx"


def rect_bounds(rect, shape):
    h, w = shape[:2]
    x, y, width, height = rect or (0, 0, w, h)
    if min(x, y) < 0 or min(width, height) < 2 or x+width > w or y+height > h:
        raise ValueError(f"ROI {rect} outside {w}x{h}")
    return x, y, x+width, y+height


def corners(rect):
    x, y, right, bottom = rect
    return np.array([[x, y], [right-1, y], [right-1, bottom-1], [x, bottom-1]])


class ShapeModel:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(Path(__file__).with_name(MODEL_NAME)),
                                            sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, image):
        # Match the original full-frame preview's square letterbox and native-resolution masks.
        h, w = image.shape[:2]
        gain = 640 / max(h, w)
        nw, nh = round(w * gain), round(h * gain)
        dx, dy = (640-nw)//2, (640-nh)//2
        square = np.full((640, 640, 3), 114, np.uint8)
        square[dy:dy+nh, dx:dx+nw] = cv2.resize(image, (nw, nh))
        tensor = np.ascontiguousarray(square[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        rows, prototypes = self.session.run(None, {self.input_name: tensor})
        proto = prototypes[0]
        mh, mw = proto.shape[1:]
        # Use a finer prototype grid if a letterbox edge falls between prototype pixels.
        pad = (640-nw) | (640-nh)
        factor = 4 // math.gcd(4, pad | (pad//2))
        proto_gain = min(factor*mw/w, factor*mh/h)
        pw, ph = max(1, round(w*proto_gain)), max(1, round(h*proto_gain))
        px0, py0 = (factor*mw-pw)//2, (factor*mh-ph)//2
        found = []
        for row in rows[0]:
            if row[4] < .25:
                continue
            box = (row[:4] - [dx, dy, dx, dy]) / [nw/w, nh/h, nw/w, nh/h]
            box = np.clip(box, 0, [w, h, w, h])
            logits = (row[6:] @ proto.reshape(proto.shape[0], -1)).reshape(mh, mw)
            if factor > 1:
                logits = cv2.resize(logits, (mw*factor, mh*factor))
            logits = cv2.resize(logits[py0:py0+ph, px0:px0+pw], (w, h))
            left, top, end_x, end_y = np.ceil(box).astype(int)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[top:end_y, left:end_x] = logits[top:end_y, left:end_x] > 0
            found.append((CLASSES[int(row[5])], float(row[4]), box, mask))
        return found


def point(uv):
    return tuple(np.rint(uv).astype(int))


def rounded(values, digits=1):
    return np.round(np.asarray(values, dtype=float), digits).tolist()


def support_frame(depth, k, patch, occupied):
    x, y, right, bottom = patch
    blocked = occupied[y:bottom, x:right] != 0
    if np.count_nonzero(~blocked) < 200:
        return None, "insufficient visible floor around object"
    # Keep the uncovered part of the reference strip and reject measured object pixels.
    sample = depth[y:bottom, x:right].copy()
    sample[blocked] = 0.
    valid = np.isfinite(sample) & (sample > 0)
    interior = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    sample[interior] = cv2.medianBlur(sample, 5)[interior]
    local_k = k.copy()
    local_k[:2, 2] -= [x, y]
    # Raw samples of this mat showed ~5 mm absolute residual at the 80th percentile.
    plane = fit_support_plane(sample, local_k, OPTICAL_TO_UP, corners((0, 0, right-x, bottom-y)),
                              distance_threshold_m=.007, max_rms_m=.004, max_points=4000,
                              max_tilt_rad=np.deg2rad(50), iterations=80)
    if not plane["valid"]:
        return None, plane["reason"]
    status = f"support OK (RMS {1000*plane['residual_rms_m']:.1f} mm)"
    return np.linalg.inv(plane_frame(plane)) @ OPTICAL_TO_UP, status


def locate(detection, rect):
    family, confidence, box, mask = detection
    obj = {"class": family, "confidence": round(confidence, 3), "bbox_px": rounded(box),
           "span_kind": SPAN[family], "metric_valid": False, "reason": "waiting for depth top"}
    polygons, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(polygons) > 1:
        # Drop small disconnected segmentation specks without filling holes.
        main = max(polygons, key=cv2.contourArea)
        clean = np.zeros_like(mask)
        cv2.drawContours(clean, [main], -1, 1, cv2.FILLED)
        clean &= mask
        extra = int(mask.sum()) - int(clean.sum())
        if 0 < extra <= min(24, .005*mask.sum()):
            mask, polygons = clean, [main]
            obj["removed_speckle_pixels"] = extra
    if len(polygons) != 1 or cv2.contourArea(polygons[0]) < 6:
        return dict(obj, reason="empty or disconnected mask"), polygons, mask
    outline = polygons[0].reshape(-1, 2)
    x, y, right, bottom = rect
    if (box[0] <= x or box[1] <= y or box[2] >= right or box[3] >= bottom or
            outline[:, 0].min() <= x or outline[:, 1].min() <= y or
            outline[:, 0].max() >= right-1 or outline[:, 1].max() >= bottom-1):
        return dict(obj, reason="cut by ROI edge"), polygons, mask
    moments = cv2.moments(polygons[0])
    obj["mask_centroid_px"] = rounded([moments["m10"]/moments["m00"], moments["m01"]/moments["m00"]])
    return obj, polygons, mask


def unique_instances(detections, rect):
    observations = [locate(detection, rect) for detection in detections]
    # Per-class YOLO NMS can leave two labels on the very same pixels.
    observations.sort(key=lambda row: row[0]["confidence"], reverse=True)
    kept = []
    for obj, polygons, mask in observations:
        for previous, _, other in kept:
            intersection = np.count_nonzero(mask & other)
            if intersection and intersection >= .8*np.count_nonzero(mask | other):
                previous.setdefault("also_detected_as", []).append(obj["class"])
                break
        else:
            kept.append((obj, polygons, mask))
    return kept


@dataclass
class HeightTrack:
    family: str
    box: np.ndarray
    region: tuple
    samples: deque = field(default_factory=lambda: deque(maxlen=12))

    identity_history: deque = field(default_factory=lambda: deque(maxlen=3))
    identity_stamp: int = -1

    def matches(self, obj):
        return (self.family == obj["class"] and
                np.max(np.abs(np.asarray(obj["bbox_px"]) - self.box)) <= 3.)

    def filtered_depth(self, depth, frame_stamp):
        while self.samples and frame_stamp-self.samples[0][0] > 3_000_000_000:
            self.samples.popleft()
        if not self.samples or frame_stamp > self.samples[-1][0]:
            self.samples.append((frame_stamp, depth[self.region].copy()))
        count = len(self.samples)
        if count < 9:
            return None, count
        values = np.stack([sample for _, sample in self.samples])
        valid = np.isfinite(values) & (values > 0)
        valid_counts = valid.sum(axis=0, keepdims=True)
        # Sort missing samples below the positive depths and index the middle valid pair.
        ordered = np.sort(np.where(valid, values, 0.), axis=0)
        lower = count - valid_counts//2 - 1
        upper = np.minimum(count - (valid_counts+1)//2, count-1)
        median = (np.take_along_axis(ordered, lower, axis=0) +
                  np.take_along_axis(ordered, upper, axis=0)) / 2.
        median[valid_counts < (2*count+2)//3] = 0.
        fused = depth.copy()
        fused[self.region] = median[0]
        return fused, count


def new_height_track(obj, rect):
    box = np.asarray(obj["bbox_px"])
    x, y, right, bottom = rect
    bx, by, br, bb = box
    # Measure the floor around this object, excluding all detected foreground.
    margin = 88
    region = np.s_[max(y, int(by)-margin):min(bottom, int(bb)+1+margin),
                   max(x, int(bx)-margin):min(right, int(br)+1+margin)]
    return HeightTrack(obj["class"], box, region)


def project_px(points, k):
    uvw = np.asarray(points) @ k.T
    return uvw[..., :2] / uvw[..., 2:]


def round_face(obj, face, k):
    obj["diameter_mm"] = round(face["diameter_m"]*1000., 1)
    return dict(face, body_camera_m=face["center_camera_m"], center_camera_m=face["top_center_camera_m"],
                center_px=project_px(face["top_center_camera_m"], k), span_px=face["diameter_line_px"],
                span_m=face["diameter_m"], outline_px=face["top_outline_px"])


def lying_grasp(obj, prism, k):
    """Publish the contact midpoint and jaw closing direction in the optical frame."""
    center = np.asarray(prism["center_camera_m"])
    top = np.asarray(prism["top_center_camera_m"])
    axis = np.asarray(prism["axis_camera"])
    closing = np.asarray(prism["closing_axis_camera"])
    width, length = prism["across_vertices_m"], prism["length_m"]

    contacts = project_px([center - closing*width/2, center + closing*width/2], k)
    image_direction = contacts[1] - contacts[0]
    image_angle = np.degrees(np.arctan2(image_direction[1], image_direction[0])) % 180
    obj.update(pose_kind="lying_hexagonal_prism", span_kind="axis length",
               grasp_image_angle_deg=round(float(image_angle), 1) % 180.,
               grasp_height_mm=round(float(prism["height_m"])*500., 2),
               grasp_center_camera_mm=rounded(center*1000., 2),
               grasp_closing_axis_camera=rounded(closing, 6), prism_axis_camera=rounded(axis, 6),
               support_normal_camera=rounded(prism["normal_camera"], 6),
               grasp_width_mm=round(float(width)*1000., 1),
               prism_length_mm=round(float(length)*1000., 1),
               grasp_center_px=rounded(project_px(center, k)), grasp_line_px=rounded(contacts))
    return dict(valid=True, center_camera_m=top, body_camera_m=center, center_px=project_px(top, k),
                span_px=project_px([top - axis*length/2, top + axis*length/2], k), span_m=length,
                outline_px=prism["top_outline_px"], top_mask=prism["top_mask"],
                side_mask=prism["side_mask"], unknown_mask=prism["unknown_mask"])


def local_depth_samples(obj, depth, k, blocked, region):
    """Four measured clear depth patches around the open G2, in optical mm."""
    # Use the image of the detected part, independent of the board outline
    # or any named slot. A 160 mm square covers the 98.44 mm open tip gap.
    foot = np.asarray(obj["ground_center_camera_mm"])
    if not np.isfinite(foot).all() or foot[2] <= 0:
        return []
    focal = np.diag(k)[:2]
    uv = (k @ foot)[:2] / foot[2]
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    centers = np.rint(uv + offsets * (80. * focal / foot[2])).astype(int)
    ys, xs = region
    half = max(1, round(15. * min(focal) / foot[2]))
    depths = []
    for x, y in centers:
        if x-half < xs.start or x+half >= xs.stop or y-half < ys.start or y+half >= ys.stop:
            return []
        patch = np.s_[y-half:y+half+1, x-half:x+half+1]
        data = depth[patch]
        good = np.isfinite(data) & (data > 0) & (blocked[patch] == 0)
        if good.sum() < .80 * data.size:
            return []
        depths.append(float(np.median(data[good])))
    return rounded(rays(centers, k) * np.asarray(depths)[:, None] * 1000., 2)


class HeightTracker:
    """Fuse synchronized depth while each shape remains at a stable image position."""
    def __init__(self):
        self.tracks = []

    def update(self, observations, depth, k, rect, occupied, exclusion, depth_stamp, status, image=None,
               *, object_only=False):
        tracked = []
        object_tracks = {}
        for obj, _, mask in observations:
            if obj.get("reason") in ("cut by ROI edge", "empty or disconnected mask"):
                obj.update(height_valid=False, height_reason=obj["reason"])
                continue
            for index, track in enumerate(self.tracks):
                if track.matches(obj):
                    self.tracks.pop(index)
                    break
            else:
                track = new_height_track(obj, rect)
            tracked.append(track)
            object_tracks[id(obj)] = track
            if depth is None:
                obj.update(height_valid=False, height_reason=status)
                continue
            fused, count = track.filtered_depth(depth, depth_stamp)
            if object_only:
                obj['oldest_depth_ns'] = track.samples[0][0]
            if fused is None:
                obj.update(height_valid=False, height_reason="hold still", height_sample_count=count)
                continue
            y_range, x_range = track.region
            neighborhood = (x_range.start, y_range.start, x_range.stop, y_range.stop)
            plane, floor_status = support_frame(fused, k, neighborhood, exclusion)
            if plane is None:
                obj.update(height_valid=False, height_reason=floor_status, height_sample_count=count)
                continue
            measurement = estimate_height(fused, k, mask, plane, measurement_rect=rect,
                                          all_objects_mask=occupied, family=obj["class"], image=image)
            face = measurement.pop("top_face", None)
            prism = measurement.pop("lying_prism", None)
            height = measurement.pop("height_mm", None)
            obj.update(measurement, height_sample_count=count)
            if measurement["height_valid"]:
                obj["height_estimate_mm"] = height
                obj["height_mm"] = height
            if prism is not None:
                face = lying_grasp(obj, prism, k)
            if face is not None:
                if obj["class"] == "C" and face["valid"]:
                    face = round_face(obj, face, k)
                elif obj["class"] == "B" and face["valid"]:
                    length, width = sorted(face["dimension_m"], reverse=True)
                    obj.update(length_mm=round(length*1000, 1), width_mm=round(width*1000, 1),
                               box_outline_method=face.get("box_outline_method", "measured_top_outline"),
                               box_long_axis_camera=rounded(face["long_axis_camera"], 6),
                               box_short_axis_camera=rounded(face["short_axis_camera"], 6))
                obj["_top_face"] = face
                if not face["valid"]:
                    if "dimension_candidate_m" in face:
                        obj["box_base_candidate_mm"] = rounded(np.asarray(face["dimension_candidate_m"])*1000)
                    if "height_candidate_m" in face:
                        obj["box_height_candidate_mm"] = round(float(face["height_candidate_m"])*1000, 1)
                    obj["reason"] = face["reason"]
                    continue
                center = np.asarray(face["center_camera_m"])*1000.
                obj.pop("reason", None)
                obj.update(metric_valid=True, geometry_class=obj["class"],
                           depth_filter="temporal_prism_fit" if prism is not None else "temporal_top_plane",
                           body_center_camera_mm=rounded(np.asarray(face["body_camera_m"])*1000.),
                           top_center_camera_mm=rounded(center, 2), hover_top_camera_mm=rounded(center, 2),
                           top_center_px=rounded(face["center_px"]), top_line_px=rounded(face["span_px"]),
                           span_mm=round(float(face["span_m"])*1000., 1))
                add_grasp(obj, face, k)
                if object_only:
                    obj["local_depth_camera_mm"] = local_depth_samples(obj, fused, k, exclusion, track.region)
        for obj, _, _ in observations:
            track = object_tracks.get(id(obj))
            if track is None:
                obj["identity"] = identify_object(obj)
            elif depth is None or not obj["metric_valid"]:
                track.identity_history.clear()
                obj["identity"] = identify_object(obj)
            elif depth_stamp > track.identity_stamp:
                obj["identity"] = identify_object(obj, track.identity_history)
                track.identity_stamp = depth_stamp
            else:
                obj["identity"] = dict(status="pending", id=None, label="", reason="waiting for fresh depth")
        self.tracks = tracked


class CameraGeometry:
    """Convert the D435 driver's aligned native-Z samples to color optical Z."""
    def __init__(self, ci, color_from_depth):
        projection = np.asarray(ci.p).reshape(3, 4)
        if not np.allclose(np.array(ci.r).reshape(3, 3), np.eye(3)) or not np.allclose(projection[:, 3], 0):
            raise ValueError("unsupported color rectification")
        self.k = projection[:, :3].copy()
        if min(self.k[0, 0], self.k[1, 1]) <= 0:
            raise ValueError("missing color intrinsics")
        self.maps = None
        raw_k = np.array(ci.k).reshape(3, 3)
        if np.any(ci.d) or not np.allclose(raw_k, self.k):
            if ci.distortion_model not in ("plumb_bob", "rational_polynomial"):
                raise ValueError("unsupported color distortion")
            self.maps = cv2.initUndistortRectifyMap(raw_k, np.asarray(ci.d), None, self.k,
                                                    (ci.width, ci.height), cv2.CV_32FC1)
        t, q = color_from_depth.translation, color_from_depth.rotation
        depth_axis = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()[:, 2]
        self.offset = np.dot(depth_axis, [t.x, t.y, t.z])
        v, u = np.indices((ci.height, ci.width), dtype=np.float32)
        # z_depth = depth_axis . (z_color * color_ray - translation).
        denominator = (depth_axis[0]*(u-self.k[0, 2])/self.k[0, 0] +
                       depth_axis[1]*(v-self.k[1, 2])/self.k[1, 1] + depth_axis[2])
        if not np.isfinite(denominator).all() or np.any(denominator <= 0):
            raise ValueError("invalid optical-to-optical transform")
        self.scale = (1./denominator).astype(np.float32)

    def images(self, color, depth_msg, bridge):
        depth = bridge.imgmsg_to_cv2(depth_msg, "passthrough").astype(np.float32)
        if depth.shape != self.scale.shape or color.shape[:2] != depth.shape:
            raise ValueError("aligned RGB-D grid mismatch")
        if depth_msg.encoding == "16UC1":
            depth *= .001  # realsense2_camera publishes Z16 in millimeters.
        elif depth_msg.encoding != "32FC1":
            raise ValueError("unsupported aligned depth encoding")
        if self.maps:
            color = cv2.remap(color, *self.maps, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, *self.maps, cv2.INTER_NEAREST)
        valid = np.isfinite(depth) & (depth > 0)
        color_z = np.where(valid, (depth+self.offset)*self.scale, 0.).astype(np.float32)
        return color, color_z, self.k


def stamp(msg):
    return msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec


class CameraNode(Node):
    def __init__(self):
        super().__init__("d435_shape_center")
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(String, "/inspection/shape_centers", 1)
        self.watch = None
        self.create_subscription(String, "/inspection/watch_cylinder", self.watch_cylinder, 1)
        self.rgb = self.pair = None
        self.info = {}
        self.geometry = self.profile_key = None
        self.lock = threading.Lock()
        self.inputs = [SimpleFilter(), SimpleFilter()]
        self.image_subs = {}
        for sensor in ("depth", "color"):
            self.create_subscription(CameraInfo, f"{PREFIX}/{sensor}/camera_info",
                                     lambda msg, key=sensor: self.on_info(key, msg), qos_profile_sensor_data)
        self.inputs[0].registerCallback(self.on_rgb)
        # CameraInfo is calibration metadata. Pair the two actual exposure stamps independently.
        self.sync = ApproximateTimeSynchronizer(self.inputs, queue_size=10, slop=.016)
        self.sync.registerCallback(self.on_pair)
        self.update_image_qos()
        self.create_timer(1., self.update_image_qos)

    def watch_cylinder(self, msg):
        # The panel supplies a measured image location, never a robot goal.
        # Sample raw current depth even when the hand obscures the YOLO mask.
        try:
            data = json.loads(msg.data)
            center = np.asarray(data['top_m'], dtype=float)
            radius = float(data['radius_m'])
            if (center.shape != (3,) or not np.isfinite(center).all()
                    or not 0 < radius < center[2] or int(data['stamp_ns']) <= 0):
                raise ValueError
            self.watch = int(data['stamp_ns']), center, radius
        except (KeyError, TypeError, ValueError, OverflowError):
            self.watch = None

    def watch_depth(self, depth, k):
        watch = self.watch
        if watch is None or depth is None or k is None:
            return None
        stamp_ns, center, radius = watch
        u, v, _ = k @ (center / center[2])
        rx, ry = k[0, 0]*radius/center[2], k[1, 1]*radius/center[2]
        if not (rx <= u < depth.shape[1]-rx and ry <= v < depth.shape[0]-ry):
            return None
        y, x = np.ogrid[int(v-ry):int(v+ry)+1, int(u-rx):int(u+rx)+1]
        z = depth[y, x][((x-u)/rx)**2 + ((y-v)/ry)**2 <= 1]
        # Missing depth cannot be evidence of an obstruction.
        if not len(z) or np.count_nonzero(np.isfinite(z) & (z > 0)) <= len(z)//2:
            return None
        depth_m = float(np.median(z[np.isfinite(z) & (z > 0)]))
        return dict(stamp_ns=stamp_ns, depth_m=depth_m)

    def update_image_qos(self):
        # Reliable publishers can resend missing image fragments over loopback UDP.
        # Recheck discovery so a later camera or bag with best-effort QoS still matches.
        for stream, input_filter in zip(("color/image_raw", "aligned_depth_to_color/image_raw"), self.inputs):
            topic = f"{PREFIX}/{stream}"
            publishers = self.get_publishers_info_by_topic(self.resolve_topic_name(topic))
            old = self.image_subs.get(topic)
            if not publishers and old:
                continue
            reliable = bool(publishers) and all(
                p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in publishers)
            policy = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
            if old and policy == old[0]:
                continue
            qos = QoSProfile(depth=5, reliability=policy, durability=qos_profile_sensor_data.durability)
            subscription = self.create_subscription(
                Image, topic, lambda msg, *, dest=input_filter: dest.signalMessage(msg), qos)
            if old:
                self.destroy_subscription(old[1])
            self.image_subs[topic] = (policy, subscription)

    def on_info(self, key, msg):
        with self.lock:
            self.info[key] = msg

    def on_rgb(self, msg):
        with self.lock:
            self.rgb = (time.monotonic(), msg)

    def on_pair(self, rgb, depth):
        with self.lock:
            if all(key in self.info and abs(stamp(rgb)-stamp(self.info[key])) < 500_000_000
                   for key in ("color", "depth")):
                self.pair = (time.monotonic(), (rgb, depth, self.info["color"], self.info["depth"]))

    def latest(self):
        with self.lock:
            if self.rgb is None:
                return None
            arrival, rgb = self.rgb
            now = time.monotonic()
            if now-arrival >= 1. or abs(self.get_clock().now().nanoseconds-stamp(rgb)) >= 1_000_000_000:
                return None
            # Prefer a recent matched exposure over a newer unpaired color frame.
            # process() consumes each timestamp once, even when DDS delivers bursts.
            if self.pair and now-self.pair[0] < .7:
                pair_age = self.get_clock().now().nanoseconds - stamp(self.pair[1][0])
                if -50_000_000 <= pair_age < 700_000_000:
                    return self.pair[1]
            return (rgb,)

    def images(self, packet):
        rgb = packet[0]
        color = self.bridge.imgmsg_to_cv2(rgb, "bgr8")
        if len(packet) == 1:
            return color, None, None, "waiting for synced RGB-D"
        _, depth, ci, di = packet
        try:
            if (ci.header.frame_id != rgb.header.frame_id or depth.header.frame_id != rgb.header.frame_id
                    or di.header.frame_id == ci.header.frame_id):
                raise ValueError("CameraInfo frame mismatch")
            key = (ci.header.frame_id, di.header.frame_id, ci.width, ci.height,
                   tuple(ci.p), tuple(ci.k), tuple(ci.d), tuple(ci.r), ci.distortion_model)
            tf = self.tf.lookup_transform(rgb.header.frame_id, di.header.frame_id, Time.from_msg(rgb.header.stamp))
            t, q = tf.transform.translation, tf.transform.rotation
            key += (t.x, t.y, t.z, q.x, q.y, q.z, q.w)
            if key != self.profile_key:
                self.geometry = CameraGeometry(ci, tf.transform)
                self.profile_key = key
            return (*self.geometry.images(color, depth, self.bridge), "")
        except (TransformException, ValueError) as exc:
            return color, None, None, str(exc).splitlines()[0]

    def publish(self, report):
        self.pub.publish(String(data=json.dumps(report, allow_nan=False)))


def overlay(image, polygons, obj, face):
    cv2.drawContours(image, polygons, -1, (170, 170, 170), 1, cv2.LINE_AA)
    x, y = point(obj["bbox_px"][:2])
    name = f"{obj['class']} {obj['confidence']:.2f}"
    if face:
        for key, color in (("side_mask", AMBER), ("top_mask", GREEN)):
            if key in face:
                selected = face[key].astype(bool)
                image[selected] = np.rint(.75*image[selected] + .25*np.asarray(color)).astype(np.uint8)
    color = GREEN if obj["metric_valid"] else AMBER
    identity = obj["identity"]
    label = f"{name} {identity['id'] or identity['status']}"
    if obj["metric_valid"]:
        outline = np.rint(face["outline_px"]).astype(np.int32)
        cv2.polylines(image, [outline], True, GREEN, 1, cv2.LINE_AA)
        line = obj["top_line_px"]
        cv2.line(image, point(line[0]), point(line[1]), WHITE, 1, cv2.LINE_AA)
        cv2.drawMarker(image, point(obj["top_center_px"]), GREEN, cv2.MARKER_CROSS, 16, 2)
        if obj["class"] == "H" and "pose_kind" not in obj:
            label += f" | {obj['span_kind']} {obj['span_mm']:.1f} mm"
        cx, cy, cz = obj["body_center_camera_mm"]
        row = f"{name} | body XYZ {cx:.1f} {cy:.1f} {cz:.1f} mm | height {obj['height_estimate_mm']:.1f} mm"
        if "diameter_mm" in obj:
            row = f"Cylinder | diameter {obj['diameter_mm']:.1f} mm | height {obj['height_mm']:.1f} mm"
        elif "length_mm" in obj:
            row = (f"Box | long side {obj['length_mm']:.1f} mm | short side {obj['width_mm']:.1f} mm | "
                   f"height {obj['height_mm']:.1f} mm")
        if "grasp_line_px" in obj:
            contact_color = (230, 75, 230)
            a, b = obj["grasp_line_px"]
            cv2.line(image, point(a), point(b), contact_color, 2, cv2.LINE_AA)
            cv2.drawMarker(image, point(obj["grasp_center_px"]), contact_color, cv2.MARKER_CROSS, 14, 2)
        if obj.get("pose_kind") == "lying_hexagonal_prism":
            row = (f"Lying hex prism | height {obj['height_mm']:.1f} mm | "
                   f"grip center {obj['grasp_height_mm']:.1f} mm above mat | width {obj['grasp_width_mm']:.1f} mm")
    elif obj.get("height_valid"):
        row = f"{name} | Height {obj['height_estimate_mm']:.1f} mm | top: {obj['reason']}"
    else:
        row = f"{name} | Top: {obj.get('height_reason', obj['reason'])}"
    if "box_base_candidate_mm" in obj:
        length, width_mm = obj["box_base_candidate_mm"]
        h_mm = obj.get("box_height_candidate_mm", obj.get("height_mm"))
        h_text = f"{h_mm:.1f}" if h_mm is not None else "?"
        row = f"Box estimate (unconfirmed) | long {length:.1f} | short {width_mm:.1f} | height {h_text} mm"
    width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .46, 1)[0][0]
    text_x = max(2, min(x, image.shape[1]-width-3))
    cv2.putText(image, label, (text_x, max(y-5, 16)), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)
    return row


def panel(image, rows):
    display = cv2.copyMakeBorder(image, 0, 12+19*len(rows), 0, 0, cv2.BORDER_CONSTANT, value=(23, 23, 23))
    for index, line in enumerate(rows):
        cv2.putText(display, line, (8, image.shape[0]+17+19*index), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (235, 235, 235), 1, cv2.LINE_AA)
    return display


def process(node, model, packet, args, heights):
    rgb = packet[0]
    image, depth, k, status = node.images(packet)
    rect = rect_bounds(map_roi(args.roi, k, image.shape), image.shape)
    detections = model.detect(image)
    x, y, right, bottom = rect
    in_roi = [det for det in detections if det[3][y:bottom, x:right].any()]
    occupied = np.zeros(image.shape[:2], np.uint8)
    for _, _, _, mask in detections:
        occupied |= mask
    exclusion = cv2.dilate(occupied, np.ones((11, 11), np.uint8)) if depth is not None else None
    measurements = unique_instances(in_roi, rect)
    depth_stamp = stamp(packet[1]) if depth is not None else 0
    object_only = getattr(args, 'object_only', False)
    heights.update(measurements, depth, k, rect, occupied, exclusion, depth_stamp, status, image,
                   object_only=object_only)
    plane = None
    if depth is not None and not object_only:
        bx, by, bw, bh = map_roi(WORK_ROI, k, image.shape)
        patch = (max(x, bx), max(y, by), min(right, bx+bw), min(bottom, by+bh))
        if patch[2]-patch[0] >= 16 and patch[3]-patch[1] >= 16:
            plane, _ = support_frame(depth, k, patch, exclusion)
    slots, area = ({}, []) if object_only else assess_slots(measurements, depth, k, rect, plane, image.shape)
    objects, rows = [], []
    canvas = None if args.headless else image.copy()
    for obj, polygons, _ in measurements:
        face = obj.pop("_top_face", None)
        if face:
            for part in ("top", "side", "unknown", "floor"):
                key = part + "_mask"
                if key in face:
                    obj[part + "_pixel_count"] = int(np.count_nonzero(face[key]))
        objects.append(obj)
        if canvas is not None:
            rows.append(overlay(canvas, polygons, obj, face))
            if obj.get("nearest_slot") and obj["slot"] is None:
                rows[-1] += f" | to {obj['nearest_slot']}: {obj['nearest_slot_distance_mm']:.0f} mm"
            if obj.get("pose_kind") == "lying_hexagonal_prism":
                cx, cy, cz = obj["grasp_center_camera_mm"]
                rows.append(f"Grip XYZ camera (mm) {cx:.1f}  {cy:.1f}  {cz:.1f} | "
                            f"jaw angle in image {obj['grasp_image_angle_deg']:.1f} deg")
    measured = sum(obj["metric_valid"] for obj in objects)
    measured_height = sum(obj["height_valid"] for obj in objects)
    report = dict(frame_id=rgb.header.frame_id, stamp_ns=stamp(rgb), status=status, model=MODEL_NAME,
                  model_candidates=len(detections), roi_candidates=len(in_roi), valid_3d=measured,
                  valid_height=measured_height, objects=objects, slots=slots,
                  depth_stamp_ns=depth_stamp, work_area_corners_camera_mm=area)
    if object_only:
        report["target_mode"] = "single_object"
        report["cylinder_view"] = node.watch_depth(depth, k)
    if canvas is not None:
        if not object_only:
            draw_slots(canvas, slots, objects)
        banner = f"YOLO {len(detections)} | Height {measured_height} | Full 3D {measured} | Q/Esc: exit"
        legend = "A/B: 10 mm floor-center radius | Green: top | Amber: side | Magenta: grip"
        if object_only:
            legend = "Object only | Green: top | Amber: side | Magenta: grip"
        canvas = panel(canvas, [banner, legend]+rows)
    return report, canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                    help="measurement rectangle after full-frame detection")
    # Old launch commands can keep these four arguments. The floor is now found per object.
    ap.add_argument("--support-roi", type=int, nargs=4, help=argparse.SUPPRESS)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--object-only", action="store_true", help="Detect the part without A/B or a fixed board")
    ap.add_argument("--frames", type=int, help="finish after N fresh camera frames")
    args = ap.parse_args()
    if args.frames is not None and args.frames < 1:
        ap.error("--frames must be positive")
    cv2.setNumThreads(1)
    model = ShapeModel()
    heights = HeightTracker()
    rclpy.init()
    node = CameraNode()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    frames = last_stamp = 0
    last_frame = time.monotonic()
    last_log = 0.
    stale = False
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while rclpy.ok():
            packet = node.latest()
            now = time.monotonic()
            if packet and stamp(packet[0]) > last_stamp:
                report, canvas = process(node, model, packet, args, heights)
                node.publish(report)
                if now-last_log > 2 or (args.headless and args.frames):
                    print(json.dumps(report, allow_nan=False), flush=True)
                    last_log = now
                if canvas is not None:
                    cv2.imshow(WINDOW, canvas)
                frames += 1
                last_stamp, last_frame, stale = stamp(packet[0]), now, False
                if args.frames and frames >= args.frames:
                    break
            elif not stale and (last_stamp == 0 or now-last_frame > 1.0):
                heights.tracks.clear()
                report = dict(frame_id="", stamp_ns=0, status="waiting for fresh RGB", objects=[])
                node.publish(report)
                print(report["status"], flush=True)
                if not args.headless:
                    cv2.imshow(WINDOW, panel(np.zeros((480, 640, 3), np.uint8), [report["status"]]))
                stale = True
            if args.frames and now-last_frame > 12:
                raise SystemExit("No fresh RGB on "+PREFIX+"/color/image_raw")
            if args.headless:
                time.sleep(.01)
            else:
                if (cv2.waitKey(12) & 0xff) in (ord('q'), ord('Q'), 27):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE) < 0:
                        break
                except cv2.error:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()
        spin.join(timeout=2)
        node.destroy_node()


if __name__ == "__main__":
    main()
