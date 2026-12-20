"""Read-only D435 placement guide. Coordinates are in NERO base_link, millimetres.

Zones 2 and 4 follow the registered paper interiors in the D435i preview.
Nothing from this viewer is sent to a motion consumer.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from grid_policy import (Batch, ID_OBSERVATION_NS, STABLE_FRAMES, STALE_NS,
                         confirmation_order, footprint, sample_id)
from grid_models import CATALOG, PREVIEW_SAMPLES, SAMPLES, match_surface
from grid_grasp import side_preview
from object_identity import TOLERANCE_MM


# Nominal squares remain available for the original D435 and offline planning.
# The order also defines the compact rows in both viewers.
ZONE_CENTRES = {2: np.array([160., -440.]), 4: np.array([0., -465.])}
ZONES = tuple(ZONE_CENTRES)
CENTRES = np.stack(tuple(ZONE_CENTRES.values()))
# The longest lying cylinder spans up to hypot(110, 72) = 131.5 mm
# when rotated. Preserve the existing 140 mm placement squares.
SIDE_MM = 140
HALF_SIDE = SIDE_MM / 2
CORNERS = HALF_SIDE * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
CAMERA = os.environ.get("SUPPLY_CAMERA", "d435i")
WINDOW = f"{CAMERA.capitalize()} | NERO supply grid"
RESET_BUTTONS = {0: (1244, 53, 1370, 92),
                 **{zone: (1278, 148+150*n, 1358, 180+150*n) for n, zone in enumerate(ZONES)}}


def preview_config():
    """Keep trial calibration out of the arm and its ROS camera namespace."""
    folder = Path(__file__).parent
    cfg = yaml.safe_load((folder/"field_setup.yaml").read_text())
    if CAMERA == "d435":
        return cfg
    if CAMERA != "d435i":
        raise ValueError("Unknown supply camera")
    profile = yaml.safe_load((folder/"supply_d435i.yaml").read_text())
    prefix = "supply_paper" if "paper_zones_px" in profile else "supply_reference"
    if (profile["camera_name"] != CAMERA or profile.get("preview_only") is not True
            or profile["reference_name"] != f'{prefix}_{profile["camera_serial"]}.npz'):
        raise ValueError("Mismatched camera or reference profile")
    return dict(cfg, camera_serial=profile["camera_serial"], reference_name=profile["reference_name"],
                camera_link_in_optical=profile["camera_link_in_optical"], preview_profile=profile)


def preview_ros_args(name):
    args = ["--ros-args", "-r", "__node:="+name]
    if CAMERA != "d435":
        for topic in ("color/image_raw", "aligned_depth_to_color/image_raw",
                      "color/camera_info", "depth/camera_info"):
            args.extend(["-r", f"/nero_supply/d435/{topic}:=/nero_supply/{CAMERA}/{topic}"])
    return args


class TemporalDepth:
    """Preview-only Z16 temporal smoothing. No depth is created in holes."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.geometry = None
        self.stamp_ns = -1

    def apply(self, depth, geometry, stamp_ns):
        if depth is None:
            self.reset()
            return None
        if geometry is not self.geometry or stamp_ns-self.stamp_ns >= STALE_NS:
            self.reset()
        if stamp_ns <= self.stamp_ns:
            return depth
        # Recover native millimetres from the color-optical Z returned by
        # CameraGeometry. Apply the same quantization as the recorded SDK test.
        valid = np.isfinite(depth) & (depth > 0)
        mm = np.where(valid, np.rint((depth/geometry.scale-geometry.offset)*1000.), 0.).astype(np.float32)
        if self.previous is None:
            self.previous = mm.copy()
        else:
            close = valid & (self.previous > 0) & (np.abs(mm-self.previous) < 20.)
            mm = np.where(close, np.floor(.4*mm + .6*self.previous), mm)
            np.copyto(self.previous, mm, where=valid)
        self.stamp_ns, self.geometry = stamp_ns, geometry
        return np.where(valid, (mm*.001+geometry.offset)*geometry.scale, 0.).astype(np.float32)


def station(cfg):
    """Project the same swept cylinder as field_pick.workspace_objects."""
    measured = cfg.get("station_input_xyz_mm") is not None
    key = "station_input" if measured else "station_alignment"
    xyz = np.array(cfg[key+"_xyz_mm"], dtype=float)
    rot = Rotation.from_euler("xyz", cfg["station_input_rpy_deg"], degrees=True).as_matrix()
    # station_input_joint in photo_cell.urdf relative to turntable_base.
    pivot = xyz - rot @ np.array([-142.894192, -82.5, 130.])
    return pivot[:2], 165. + 65. + 15., measured


def station_clearance(xy, pivot, radius):
    """Shortest horizontal distance from each square to the swept circle."""
    nearest = np.maximum(np.abs(np.asarray(xy)-pivot) - HALF_SIDE, 0.)
    return np.linalg.norm(nearest, axis=-1) - radius


class PrintedFloor:
    """Registration and texture of the two fixed empty sheets in the colour frame."""
    def __init__(self, profile):
        zones = profile["paper_zones_px"]
        with np.load(Path(__file__).with_name(profile["reference_name"])) as ref:
            self.k = ref["k"]
            self.corners = np.array([zones[n] for n in ZONES], np.int32)
            self.sizes = ref["dimensions_mm"]
            image = ref["empty_bgr"]
            if (ref["serial"].item() != profile["camera_serial"]
                    or int(ref["ts"][0]) != profile["printed_floor"]["reference_stamp_ns"]
                    or tuple(ref["zones"]) != ZONES or self.corners.shape != (len(ZONES), 4, 2)
                    or not np.array_equal(self.corners, ref["corners_px"])
                    or image.shape[:2] != ref["depth_mm"].shape):
                raise ValueError("Supply paper polygons and empty reference do not match")
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.masks = []
        self.inside = np.zeros(self.gray.shape, np.uint8)
        for quad in self.corners:
            if (not cv2.isContourConvex(quad) or (quad < 0).any()
                    or (quad >= self.gray.shape[::-1]).any()):
                raise ValueError("Invalid paper outline")
            mask = cv2.fillConvexPoly(np.zeros_like(self.inside), quad, 1)
            if np.any(mask & self.inside):
                raise ValueError("Overlapping supply sheets")
            self.inside |= mask
            self.masks.append(mask.astype(bool))
        self.mean = cv2.blur(self.gray, (7, 7))
        self.variance = np.maximum(cv2.blur(self.gray**2, (7, 7))-self.mean**2, 0.)
        self.contrast = 2*np.sqrt(np.maximum(self.variance, 1.))

    def present(self, background, index):
        # Require some of the saved dot pattern around each parcel.
        return background[self.masks[index]].mean() >= .20

    def background(self, image, k):
        """Compare the local dot pattern, ignoring uniform changes in brightness."""
        if image.shape[:2] != self.gray.shape or not np.allclose(self.k, k):
            return np.zeros(image.shape[:2], np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = cv2.blur(gray, (7, 7))
        variance = cv2.blur(gray**2, (7, 7))-mean**2
        covariance = cv2.blur(self.gray*gray, (7, 7))-self.mean*mean
        # Low contrast on an object cannot by itself verify the printed pattern.
        same = covariance > .50*np.sqrt(np.maximum(self.variance*variance, 1.))
        return self.inside & same.astype(np.uint8)

    def isolate(self, image, locked, k):
        """Separate foreground for YOLO and contour fits, leaving camera/depth intact."""
        out = np.full_like(image, 114)
        if k is None or image.shape[:2] != self.gray.shape:
            return out
        bg = self.background(image, k)
        area = self.inside.copy()
        for index, zone in enumerate(ZONES):
            if zone in locked or not self.present(bg, index):
                area[self.masks[index]] = 0
        # A 7x7 neighbourhood straddles edges. Keep its interior, but only
        # extend it onto pixels clearly different from the local printed dots.
        changed = area & (1-bg)
        core = cv2.erode(changed, np.ones((7, 7), np.uint8))
        diff = np.abs(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)-self.mean)
        obj = changed & ((diff > self.contrast) | (core != 0)).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, kernel)
        obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, kernel)
        out[area != 0] = (130, 150, 20)
        cv2.copyTo(image, obj & area, out)
        return out


class Layout:
    """Map the NERO board plane into rectified colour pixels, never by image fractions."""

    def __init__(self, cfg):
        self.cfg = cfg
        calibration = cfg.get("preview_profile") or json.loads(Path(cfg["calibration_file"]).read_text())
        camera = calibration.get("camera_name", "d435")
        if (calibration["base_frame"], calibration["optical_frame"]) != ("base_link", camera+"_color_optical_frame"):
            raise ValueError("D435 / NERO calibration frames do not match")
        extrinsic = calibration["base_to_optical"]
        self.rot = Rotation.from_quat(extrinsic["quaternion_xyzw"]).as_matrix()
        self.cam = np.array(extrinsic["translation"]) * 1000.
        self.z = cfg["supply_xyz_mm"][2]
        self.pivot, self.radius, self.measured = station(cfg)
        self.paper = (PrintedFloor(calibration) if calibration.get("preview_only")
                      and "paper_zones_px" in calibration else None)
        if self.paper:
            self.bounds = {n: np.array([self.plane(uv, self.paper.k) for uv in quad])
                           for n, quad in zip(ZONES, self.paper.corners)}
        else:
            self.bounds = {n: centre+CORNERS for n, centre in ZONE_CENTRES.items()}
        self.centres = np.array([quad.mean(axis=0) for quad in self.bounds.values()])
        self.clearance = np.array([-cv2.pointPolygonTest(quad.astype(np.float32), tuple(self.pivot), True)
                                   - self.radius for quad in self.bounds.values()])
        theta = np.linspace(0., 2*np.pi, 180, endpoint=False)
        self.sweep = self.pivot + self.radius*np.column_stack((np.cos(theta), np.sin(theta)))

    def project(self, xy, k, height_mm=0.):
        xyz = np.column_stack((xy, np.full(len(xy), self.z+height_mm)))
        uvz = (xyz-self.cam) @ self.rot @ k.T
        if not np.all(uvz[:, 2] > 0):
            raise ValueError("Invalid projection of the NERO supply plane")
        return uvz[:, :2] / uvz[:, 2:]

    def plane(self, uv, k):
        direction = self.rot @ np.linalg.solve(k, [*uv, 1.])
        return (self.cam + direction*((self.z-self.cam[2])/direction[2]))[:2]

    def zone_index(self, xy):
        pt = tuple(map(float, xy))
        return next((i for i, q in enumerate(self.bounds.values())
                     if cv2.pointPolygonTest(q.astype(np.float32), pt, False) >= 0), None)

    def size_label(self, idx):
        if self.paper is None:
            return f"{SIDE_MM} × {SIDE_MM} mm"
        w, h = self.paper.sizes[idx]
        return f"약 {w:.0f} × {h:.0f} mm"

    def observe(self, obj, k):
        # Position from the depth-derived footprint. A mask-only result can
        # tag a pending detection in a square, but cannot confirm its ID.
        foot = obj.get("ground_center_camera_mm")
        if foot is not None:
            xy = (self.cam + self.rot @ foot)[:2]
        else:
            uv = obj.get("mask_centroid_px", np.reshape(obj["bbox_px"], (2, 2)).mean(axis=0))
            xy = self.plane(uv, k)
        ident = obj.get("identity", {})
        kind = obj["class"]
        valid = foot is not None and obj["metric_valid"] and obj["height_valid"]
        dims = []
        if valid:
            if kind == "B":
                dims = [obj["width_mm"], obj["length_mm"], obj["height_mm"]]
            elif kind == "C":
                dims = [obj["diameter_mm"], obj["height_mm"]]
            elif obj.get("pose_kind") == "lying_hexagonal_prism":
                dims = [obj["height_mm"], obj["prism_length_mm"]]
            elif obj.get("pose_kind") == "upright_hexagonal_prism":
                dims = [round(obj["span_mm"]*np.sqrt(3)/2, 1), obj["height_mm"]]
        model = sample_id(obj, dims, SAMPLES)
        estimate = obj.get("profile_estimate")
        pose = obj.get("pose_kind") or ("upright_cylinder" if kind == "C" else None)
        if model is None and not estimate and obj.get("rgb_proposal"):
            proposal = obj["rgb_proposal"]
            # An unregistered outline remains a display observation. Keep
            # its ID empty so that no lock or planning entry can be made.
            return np.asarray(proposal["xy_mm"]), dict(
                proposal, family="H", yolo=obj.get("yolo_class", kind),
                box=obj["bbox_px"], angle_deg=None, line=None)
        if estimate and (model is None or pose != estimate["pose"] or model != estimate["model"]):
            xy = np.asarray(estimate["xy_mm"])
            p, q = self.project(np.array([xy, xy+np.asarray(estimate["axis_base"])]), k)
            angle = round(float(np.degrees(np.arctan2(*(q-p)[::-1])) % 180), 1)
            return xy, dict(estimate, family=estimate["model"][0], yolo=obj.get("yolo_class", obj["class"]),
                            reason="nominal height only", box=obj["bbox_px"],
                            line=None, angle_deg=angle)
        reason = obj.get("height_reason") or obj.get("reason")
        data = dict(family=kind, pose=pose, model=model, dims_mm=dims,
                    yolo=obj.get("yolo_class", kind), method=obj.get("measurement", "local_depth"),
                    xy_mm=np.round(xy, 1).tolist() if valid else None,
                    angle_deg=obj.get("grasp_image_angle_deg"), box=obj["bbox_px"],
                    line=obj.get("grasp_line_px"), reason=reason or ident.get("reason", ""))
        if valid and "top_pixel_count" in obj and "side_pixel_count" in obj:
            data["face_support_px"] = dict(top=obj["top_pixel_count"], side=obj["side_pixel_count"])
        elif valid and "face_support_px" in obj:
            data["face_support_px"] = obj["face_support_px"]
        if obj.get("profile_candidates"):
            data["candidates"] = obj["profile_candidates"]
        if model and estimate and estimate["model"] == model and "outline" in estimate:
            data["outline"] = estimate["outline"]
        if data["line"] is not None:
            p, q = [self.plane(uv, k) for uv in data["line"]]
            if np.linalg.norm(q-p) > 0:
                data["axis_base"] = ((q-p)/np.linalg.norm(q-p)).round(7).tolist()
        if model in SAMPLES and data["pose"] != "lying_cuboid":
            reference = SAMPLES[model][1]
            data["delta_mm"] = np.round(np.subtract(dims, reference), 1).tolist()
        return xy, data


def locked_hull(layout, row, k):
    corners = layout.project(layout.bounds[row["zone"]], k)
    # The upper face can project beyond the square on the mat.
    x, y, right, bottom = row["items"][0]["box"]
    points = np.vstack((corners, [[x, y], [right, y], [right, bottom], [x, bottom]]))
    return cv2.convexHull(np.rint(points).astype(np.int32))


def supply_input(image, layout, locked, k):
    """Restrict recognition to the two supply volumes in full-frame coordinates."""
    if k is None:
        return np.full_like(image, 114)
    if layout.paper is not None:
        return layout.paper.isolate(image, locked, k)
    roi = np.zeros(image.shape[:2], np.uint8)
    # Include the projected top of a tall part even when it extends past the mat outline.
    tallest = max(max(dims) for _, dims in PREVIEW_SAMPLES.values())
    for zone, base in layout.bounds.items():
        if zone in locked:
            continue
        points = np.vstack((layout.project(base, k), layout.project(base, k, tallest)))
        hull = cv2.convexHull(np.rint(points).astype(np.int32))
        cv2.fillConvexPoly(roi, hull, 1)
    cropped = np.full_like(image, 114)
    cv2.copyTo(image, roi, cropped)
    return cropped


def detect_supply(detect, image, layout, locked, k):
    if k is None or len(locked) == len(ZONES):
        return []
    return open_detections(detect(supply_input(image, layout, locked, k)), layout, locked, k)


def open_detections(detections, layout, locked, k):
    """Reject off-zone and locked detections before depth tracking or ID assignment."""
    if k is None:
        return []
    squares = [layout.project(bounds, k).astype(np.float32)
               for zone, bounds in layout.bounds.items() if zone not in locked]
    covers = [locked_hull(layout, row, k) for row in locked.values()]
    result = []
    for detection in detections:
        x, y, right, bottom = detection[2]
        center = (float(x+right)/2, float(y+bottom)/2)
        if (any(cv2.pointPolygonTest(square, center, False) >= 0 for square in squares)
                and all(cv2.pointPolygonTest(hull, center, False) < 0 for hull in covers)):
            result.append(detection)
    return result


def mask_locked(layout, locked, image, depth, k):
    """Hide locked squares from YOLO but preserve the mat for nearby plane fits."""
    if not locked or k is None:
        return image, depth
    color, z = image.copy(), depth.copy()
    for row in locked.values():
        cv2.fillConvexPoly(color, locked_hull(layout, row, k), (114, 114, 114))
        x, y, right, bottom = row["items"][0]["box"]
        # The round-cap fitter needs real floor pixels around the open square.
        # Exclude both the frozen colour box and the raised depth footprint.
        a, b, c, d = row["region"]
        cv2.rectangle(z, (min(a, int(x)), min(b, int(y))),
                      (max(c, int(np.ceil(right))), max(d, int(np.ceil(bottom)))), 0, -1)
    return color, z


def clear_depth(heights, layout, k, zone=None):
    """Start the released square with fresh depth samples, keeping its neighbours."""
    for tracks in (heights.tracks, heights.parts):
        if zone is None or k is None:
            tracks.clear()
            continue
        corners = layout.project(layout.bounds[zone], k).astype(np.float32)
        tracks[:] = [t for t in tracks if cv2.pointPolygonTest(
            corners, tuple(t.box.reshape(2, 2).mean(axis=0)), False) < 0]


def object_footprint(green, height, corners, contour, item, obstacles, mat):
    """Keep the placement square fixed. Inspect a long part beyond its edges
    only if the contour is complete, on the mat and clear of other objects.
    """
    hull = np.asarray(contour, np.int32)
    if any(cv2.pointPolygonTest(mat, tuple(map(float, p)), False) < 0 for p in hull):
        return "blocked", None
    if any(cv2.intersectConvexConvex(hull, other)[0] > 0 for other in obstacles):
        return "multiple", None
    square = corners.astype(np.float32)
    # Compare the signed distance in pixels. The sign-only result is at most
    # one, so it used to mark even a centred outline as extended.
    if any(cv2.pointPolygonTest(square, tuple(map(float, p)), True) <= 1 for p in hull):
        margin = np.array([[-2, -2], [-2, 2], [2, 2], [2, -2]])
        expanded = (hull[:, None, :]+margin).reshape(-1, 2)
        corners = cv2.convexHull(np.vstack((square, expanded)).astype(np.float32)).reshape(-1, 2)
        item["extended"] = True
    return footprint(green, height, corners, hull)


def missed_surfaces(layout, k, height, green, available, obstacles):
    """Return isolated raised components missing a usable YOLO measurement."""
    if height is None or not available:
        return
    raised = ((green == 0) & np.isfinite(height) & (height > 10.)).astype(np.uint8)
    raised = cv2.morphologyEx(raised, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, centres = cv2.connectedComponentsWithStats(raised)
    for index, (x, y, w, h, count) in enumerate(stats[1:], 1):
        if min(w, h) < 12 or count < 144 or x <= 0 or y <= 0:
            continue
        if x+w >= green.shape[1] or y+h >= green.shape[0]:
            continue
        seed = layout.plane(centres[index], k)
        i = layout.zone_index(seed)
        if i is None or ZONES[i] not in available:
            continue
        mask = (labels == index).astype(np.uint8)
        hull = cv2.convexHull(cv2.findNonZero(mask))
        overlaps = [(obj, cv2.intersectConvexConvex(hull, poly)[0]) for obj, poly in obstacles]
        overlaps = [(obj, area) for obj, area in overlaps if area > 0]
        if len(overlaps) > 1:
            continue
        prior = None
        if overlaps:
            prior, area = overlaps[0]
            if (prior is None or prior["model"] or area < .65*cv2.contourArea(hull)
                    or prior.get("reason") == "hold still"):
                continue
        fit = match_surface(mask, height, layout, k)
        if fit:
            yield prior, {"class": fit["model"][0], "yolo_class": prior["yolo"] if prior else None,
                          "bbox_px": list(map(int, (x, y, x+w, y+h))), "metric_valid": False,
                          "height_valid": False, "profile_estimate": fit}


def review(layout, batch, image, k, report, height):
    if layout.paper is not None:
        green = layout.paper.background(image, k)
        # No depth-only detections on margins, in the gap or outside both sheets.
        if height is not None:
            height = np.where(layout.paper.inside, height, np.nan)
    else:
        green = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (79, 35, 35), (104, 255, 248))
        clean = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        contours = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 3., True) if contours else None
    rows = []
    for idx, (zone, bounds) in enumerate(layout.bounds.items()):
        if zone in batch.locked:
            rows.append(dict(zone=zone))
            continue
        corners = layout.project(bounds, k)
        if layout.paper is not None:
            on_mat = layout.paper.present(green, idx)
        else:
            on_mat = outline is not None and all(cv2.pointPolygonTest(outline, tuple(p), False) >= 0
                                                 for p in corners)
        state, region = footprint(green, height, corners) if on_mat else ("board", None)
        if layout.clearance[idx] <= 0:
            state = "station"
        rows.append(dict(zone=zone, status=state, region=region, items=[]))
    outside = 0
    contours = []
    for frozen in batch.locked.values():
        x, y, r, b = frozen["items"][0]["box"]
        contours.append((None, np.array([[x, y], [r, y], [r, b], [x, b]], np.float32)))
    available = {row["zone"] for row in rows if row.get("status") in ("blocked", "occupied")}

    for obj in report["objects"]:
        xy, data = layout.observe(obj, k)
        x, y, r, b = data["box"]
        polygon = data.get("outline", [[x, y], [r, y], [r, b], [x, b]])
        contours.append((data, np.asarray(polygon, np.float32)))
        slot = layout.zone_index(xy)
        if slot is None:
            outside += 1
            continue
        row = rows[slot]
        if data["model"] is not None:
            available.discard(row["zone"])
        if row["zone"] not in batch.locked:
            row["items"].append(data)
    for prior, obj in missed_surfaces(layout, k, height, green, available, contours):
        xy, data = layout.observe(obj, k)
        slot = layout.zone_index(xy)
        if slot is None or ZONES[slot] not in available:
            continue
        row = rows[slot]
        if prior is not None:
            if len(row["items"]) == 1 and row["items"][0] is prior:
                prior.update(data)
                data = prior
                contours[:] = [(item, poly) for item, poly in contours if item is not prior]
            else:
                continue
        else:
            row["items"].append(data)
        contours.append((data, np.asarray(data["outline"], np.float32)))
    for row in rows:
        if row["zone"] in batch.locked:
            continue
        if len(row["items"]) > 1:
            row["status"] = "multiple"
        elif (row["items"] and "outline" in row["items"][0]
              and row["status"] not in ("board", "station")):
            corners = layout.project(layout.bounds[row["zone"]], k)
            item = row["items"][0]
            others = [poly for obj, poly in contours if obj is not item]
            row["status"], row["region"] = object_footprint(
                green, height, corners, item.pop("outline"), item, others,
                corners.astype(np.float32) if layout.paper is not None else outline)
        elif row["items"] and row["status"] == "empty":
            row["status"] = "blocked"
    previous = set(batch.locked)
    order = batch.assign(rows, report["depth_stamp_ns"])
    if layout.paper is not None:
        order = []  # Printed ROIs belong to the display, not the nominal MoveIt scene.
    for row in rows:
        if row.get("locked") and row["zone"] not in previous:
            preview = side_preview(row["items"][0], layout.cfg, layout, k, height, green)
            row["grasp_preview"] = preview
            batch.locked[row["zone"]]["grasp_preview"] = deepcopy(preview)
    return dict(stamp_ns=report["stamp_ns"], depth_stamp_ns=report["depth_stamp_ns"],
                outside=outside, zones=rows, plan_order=order, confirmation_order=confirmation_order(rows))


def carry_display(snapshot, layout, batch, k):
    """Keep an explicitly supplied frozen test display during a viewer update.

    No camera measurement, new ID, new confirmation time or planning request.
    Normal launches always start empty. Do not infer unseen or partial locks.
    """
    rows = deepcopy(snapshot["zones"])
    if (snapshot["depth_stamp_ns"] is not None or tuple(r["zone"] for r in rows) != ZONES
            or not all(r.get("locked") and len(r["items"]) == 1 for r in rows)):
        raise ValueError("Both active supply zones must already be frozen")
    _restore_locks(snapshot, rows, layout, batch, k)
    return dict(snapshot, zones=rows, confirmation_order=confirmation_order(rows), plan_order=[], outside=None)


def resume_locked(snapshot, layout, batch, k):
    """Retain only previously confirmed rows. Open zones start from fresh frames."""
    rows = snapshot["zones"]
    locked = [deepcopy(r) for r in rows if r.get("locked")]
    if (tuple(r["zone"] for r in rows) != ZONES or not 0 < len(locked) < len(rows)
            or not snapshot.get("temporal") or snapshot["depth_stamp_ns"] is None
            or any(len(r["items"]) != 1 or not r["grasp_preview"]["preview_only"] for r in locked)):
        raise ValueError("Expected a live preview with explicitly locked and open zones")
    _restore_locks(snapshot, locked, layout, batch, k)


def _restore_locks(snapshot, rows, layout, batch, k):
    ids = set()
    for row in rows:
        item = row["items"][0]
        name = row["object_id"]
        if (name != item["object_id"] or name in ids or item["model"] not in batch.samples
                or item["model"] != row["confirmed_model"] or item["pose"] != row["confirmed_pose"]
                or row["confirmed_ns"] > snapshot["stamp_ns"]):
            raise ValueError("Inconsistent frozen display")
        ids.add(name)
        previous = row.get("grasp_preview")
        preview = side_preview(item, layout.cfg, layout, k)
        # A display-only refresh has no new depth. Keep the original pixel
        # counts only if the model and all projected geometry still agree.
        if previous and dict(previous, visible=None) == preview:
            preview["visible"] = previous.get("visible")
        row["grasp_preview"] = preview
    # A retired preferred ID must stay retired across a viewer refresh.
    retired = set(snapshot.get("retired_ids", ()))
    if retired & ids or any(not name.startswith("OBJ_") or not name[4:].isdigit() for name in retired):
        raise ValueError("Inconsistent retired IDs")
    ids.update(retired)
    batch.used.update(ids)
    batch.next_id = max(batch.next_id, max(int(n.removeprefix("OBJ_")) for n in ids)+1)
    batch.serial = max(r["track_id"] for r in rows)
    batch.last_ns = snapshot["stamp_ns"]
    batch.locked = {r["zone"]: deepcopy(r) for r in rows}


def face_summary(row):
    """Describe evidence separately from the two projected contact points."""
    if len(row.get("items", ())) != 1:
        return ""
    evidence = row["items"][0].get("face_support_px")
    if evidence is not None:
        return f'윗면 {evidence["top"]} · 옆면 {evidence["side"]} 화소 일치'
    projected = (row.get("grasp_preview") or {}).get("visible")
    if projected is not None:
        return f'모델 대조  윗면 {projected["upper_px"]} · 옆면 {projected["side_px"]} 화소'
    return "옆면 실측 미확인" if row.get("locked") else ""


def height_mismatch(item):
    """UI text only. Never select a model based on the footprint alone."""
    if (not item or item.get("model") is not None or
            item.get("reason") != "dimensions outside model tolerance"):
        return ""
    dims, pose = item.get("dims_mm", []), item.get("pose")
    if pose == "upright_cylinder" and len(dims) == 2:
        basis = "지름"
    elif pose in ("upright_cuboid", "lying_cuboid") and len(dims) == 3:
        basis = "가로·세로"
    else:
        return ""
    if not np.isfinite(dims).all() or min(dims) <= 0:
        return ""
    heights = {s.height for s, _ in CATALOG if s.pose == pose
               and abs(s.width-dims[0]) <= TOLERANCE_MM
               and (len(dims) == 2 or abs(s.length-dims[1]) <= TOLERANCE_MM)}
    if not heights or any(abs(h-dims[-1]) <= TOLERANCE_MM for h in heights):
        return ""
    choices = "/".join(f"{h:g}" for h in sorted(heights))
    return f"{basis} 기준 높이 후보   {choices} mm"


class Display:
    """Draw the live preview and queue reset clicks on the UI thread."""

    def __init__(self, layout):
        from PIL import ImageFont
        self.layout = layout
        self.pressed = None
        self.resets = []
        self.notice_until = 0.
        path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        self.font = {size: ImageFont.truetype(path, size, index=1) for size in (16, 18, 20, 23)}
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW, 110, 270)
        cv2.setMouseCallback(WINDOW, self.mouse)

    def mouse(self, event, x, y, flags, param):
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            return
        hit = next((n for n, (a, b, c, d) in RESET_BUTTONS.items()
                    if a <= x <= c and b <= y <= d), None)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pressed = hit
        else:
            if hit is not None and hit == self.pressed:
                self.resets.append(hit)
                self.notice = (f"{hit}번 칸" if hit else "전체") + " 초기화 완료"
                self.notice_until = time.monotonic()+2.
            self.pressed = None

    def draw(self, image=None, k=None, result=None):
        from PIL import Image, ImageDraw
        canvas = np.full((764, 1390, 3), (38, 29, 18), np.uint8)
        view = canvas[:720, :960]
        confirmed = {}
        if image is not None:
            cv2.resize(image, (960, 720), dst=view)
        if result is not None:
            scale = np.array([960/image.shape[1], 720/image.shape[0]])

            def pixels(points):
                return np.rint(np.asarray(points)*scale).astype(np.int32)

            def project(xy):
                return pixels(self.layout.project(xy, k))

            station_px = project(self.layout.sweep)
            tint = view.copy()
            cv2.fillPoly(tint, [station_px], (38, 38, 212))
            cv2.addWeighted(tint, .24, view, .76, 0., view)
            cv2.polylines(view, [station_px], True, (74, 92, 251), 3, cv2.LINE_AA)
            for centre, row in zip(self.layout.centres, result["zones"]):
                corners = project(self.layout.bounds[row["zone"]])
                color = (65, 221, 255)
                if row["status"] in ("station", "board", "multiple", "unrecognized", "blocked"):
                    color = (80, 98, 255)
                elif row.get("locked") and row["status"] != "estimated":
                    color = (177, 237, 84)
                cv2.polylines(view, [corners], True, (22, 57, 63), 4, cv2.LINE_AA)
                cv2.polylines(view, [corners], True, color, 2, cv2.LINE_AA)
                u, v = corners[1]
                if row.get("locked"):
                    x = corners[:, 0].max()+14
                    confirmed[row["zone"]] = (int(x), int(corners[:, 1].mean())-15)
                cv2.circle(view, (u, v), 14, color, -1, cv2.LINE_AA)
                cv2.putText(view, str(row["zone"]), (u-7, v+7), cv2.FONT_HERSHEY_SIMPLEX,
                            .69, (20, 42, 46), 2, cv2.LINE_AA)
                cv2.drawMarker(view, tuple(project([centre])[0]), color, cv2.MARKER_CROSS, 18, 2)
                preview = row.get("grasp_preview", {})
                if len(row.get("items", ())) == 1 and row["status"] in ("pending", "unrecognized"):
                    obj = row["items"][0]
                    if obj.get("method") == "rgb_candidate":
                        top = pixels(obj["rgb_top_px"])
                        cv2.polylines(view, [top], True, (241, 210, 29), 2, cv2.LINE_AA)
                        cv2.drawMarker(view, tuple(np.rint(top.mean(axis=0)).astype(int)),
                                       (241, 210, 29), cv2.MARKER_CROSS, 12, 2)
                if "pair_px" in preview:
                    # The upper outline and the widest side section lie at
                    # different heights. Never draw either on the mat plane.
                    upper = pixels(preview["upper_px"])
                    p, q = pixels(preview["pair_px"])
                    marked = preview["status"] == "depth"
                    tint = (251, 104, 214) if marked else (26, 197, 255)
                    for thickness, edge, axis in ((4, (41, 38, 28), (41, 38, 28)),
                                                  (2, (241, 210, 29), tint)):
                        cv2.polylines(view, [upper], len(upper) > 2, edge, thickness, cv2.LINE_AA)
                        cv2.line(view, tuple(p), tuple(q), axis, thickness, cv2.LINE_AA)
                    for point in (tuple(p), tuple(q)):
                        cv2.circle(view, point, 5, (41, 38, 28), -1, cv2.LINE_AA)
                        cv2.circle(view, point, 4, tint, -1 if marked else 2, cv2.LINE_AA)
        frame = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pen = ImageDraw.Draw(frame)
        white, grey, gold, mint, red = "#eef6f7", "#afc3d1", "#ffdd41", "#66eabe", "#ff9286"

        def label(x, y, text, size=18, ink=white):
            pen.text((x, y), text, fill=ink, font=self.font[size], anchor="lt")

        def locked_badge(x, y, estimated):
            dark = "#07392e"
            if estimated:
                pen.rounded_rectangle((x, y, x+80, y+30), 8, fill=gold, outline=dark, width=2)
                label(x+9, y+7, "추정 고정", 16, dark)
                return
            pen.rounded_rectangle((x, y, x+80, y+30), 8, fill=mint, outline=dark, width=2)
            pen.line([(x+10, y+15), (x+15, y+20), (x+24, y+10)], fill=dark, width=3)
            label(x+33, y+6, "확정", 18, dark)

        label(986, 24, "NERO   /   파지 미리보기", 20)
        if result is None:
            label(1218, 29, "인식 전용", 16, mint)
        else:
            estimates = sum(row["status"] == "estimated" for row in result["zones"])
            if estimates:
                label(1218, 27, f"확정 {len(confirmed)-estimates}  ·  추정 고정 {estimates}", 16, gold)
            else:
                label(1218, 27, f'규격 확정   {len(confirmed)} / {len(result["zones"])}', 18, mint)
        order = " → ".join(str(n) for n in result["confirmation_order"]) if result else ""
        label(986, 64, "고정 순서    " + (order or "대기 중"), 18, grey)
        if result is None:
            label(340, 342, "컬러와 깊이 영상 대기 중", 23, gold)
            label(986, 125, "동기화된 새 영상이 필요해요", 18, red)
        else:
            origin = "설정 실측값" if self.layout.measured else "설계 위치"
            if self.layout.cfg.get("preview_profile"):
                pen.rounded_rectangle((666, 16, 942, 59), 7, fill="#38304b")
                label(681, 28, "D435i   ·   TF 추정   ·   구동 없음", 16, gold)
            pen.rounded_rectangle((16, 16, 299, 59), 7, fill="#652f36")
            label(28, 27, f"검사대  R{self.layout.radius:.0f} mm   ·   {origin}", 18)
            if result.get("temporal"):
                pen.rounded_rectangle((318, 16, 650, 59), 7, fill="#123d45")
                label(333, 28, "시간 필터   ·   첫 일치 후 1초 관측", 18, mint)
            summaries = [(row["zone"], face_summary(row)) for row in result["zones"]]
            if any(text for _, text in summaries):
                # Leave the bottom of the lower print visible during measurement.
                pen.rounded_rectangle((16, 584, 436, 662), 8, fill="#132331")
                label(32, 592, "깊이 일치 화소  ·  파지점은 도형 기반 후보", 16, gold)
                for i, (n, text) in enumerate(summaries):
                    if text:
                        label(32, 615+22*i, f"{n}번   {text}", 16)
            pen.rounded_rectangle((16, 670, 944, 710), 8, fill="#132331")
            label(32, 682, "상단 윤곽", 16, "#35daf3")
            label(126, 682, "●  양쪽 파지 후보", 16, "#fa8ce2")
            label(284, 682, "○  규격 추정", 16, gold)
            label(421, 682, "base_link 기준 mm    /    닫힘축은 +X 기준    /    TCP는 팁 끝 중점", 16)
            states = {"empty": "검출 없음", "board": "용지 위치 확인" if self.layout.paper else "판 가장자리 확인", "station": "검사대와 겹침",
                      "multiple": "여러 물체 겹침", "blocked": "가림 · 깊이 확인",
                      "pending": "확인 중", "matched": "확정", "estimated": "규격 추정",
                      "measured_only": "치수 확인",
                      "unrecognized": "3초 미식별"}
            family = {"B": "상자", "C": "원기둥", "H": "육각기둥"}
            for i, row in enumerate(result["zones"]):
                y = 103 + 150*i
                status = row["status"]
                ready = row.get("locked", False)
                ink = mint if row["zone"] in confirmed else gold if status in ("empty", "pending") else red
                pen.rounded_rectangle((979, y, 1371, y+140), 9, fill="#1c2c3a")
                if row["zone"] in confirmed:
                    locked_badge(*confirmed[row["zone"]], status == "estimated")
                    locked_badge(1278, y+8, status == "estimated")
                label(996, y+14, f'{row["zone"]:02d}', 20, ink)
                obj = row["items"][0] if len(row["items"]) == 1 else None
                title = states[status]
                if obj and obj.get("method") == "rgb_candidate" and status in ("pending", "unrecognized"):
                    x, b = obj["xy_mm"]
                    flats, length = obj["dims_mm"]
                    angle = np.degrees(np.arctan2(*obj["axis_base"][::-1])) % 180.
                    label(1040, y+14, "RGB 누운 육각기둥 후보", 20, gold)
                    label(996, y+49, f"추정   대면 {flats:g}  ×  길이 {length:g} mm", 16)
                    label(996, y+79, f"중심   X {x:.1f}   Y {b:.1f} mm    축 {angle:.1f}°", 16)
                    reason = ("등록 규격 불일치" if obj["reason"] == "outline outside catalogue"
                              else "경사면 근거 부족")
                    label(996, y+110, f"{reason}   ·   ID 및 TCP 보류", 16, gold)
                    continue
                if status == "unrecognized":
                    label(1040, y+14, title, 20, red)
                    if obj and obj.get("reason") == "check box vs lying prism":
                        label(996, y+54, "YOLO 상자 · 육각기둥 중복", 18, gold)
                        label(996, y+91, "모서리와 윗면 깊이 대조 중", 16, grey)
                        continue
                    if obj and obj.get("yolo") in family and obj.get("reason") in (
                            "silhouette disagrees with upright cylinder", "check contour and reference"):
                        reason = ("원기둥 윤곽 불일치" if obj["reason"].startswith("silhouette")
                                  else "윤곽 또는 빈 판 깊이 불일치")
                        label(996, y+54, f'YOLO {family[obj["yolo"]]} 검출   ·   규격 보류')
                        label(996, y+91, reason + "   ·   다시 확인 중", 16, grey)
                        continue
                    mismatch = height_mismatch(obj)
                    if mismatch:
                        label(996, y+54, f'측정 높이 {obj["dims_mm"][-1]:g} mm   ·   TCP 보류', 16, gold)
                        label(996, y+91, mismatch, 16, grey)
                        continue
                    choices = obj.get("candidates") if obj else None
                    label(996, y+54, "규격 후보    " + " / ".join(choices) if choices else "미식별 물체    ·    분리 후보", 18)
                    label(996, y+91, "새 인식이 들어오면 다시 확인", 16, grey)
                    continue
                if status == "pending":
                    title = f'확인 {row["hits"]}/{STABLE_FRAMES}    미식별 {row["missing_s"]:.1f}초'
                    if row.get("required_ns") and row["hits"]:
                        tenths = min(row["observed_ns"], row["required_ns"])//100_000_000
                        title = f'일치 {row["hits"]}/{STABLE_FRAMES}   관측 {tenths/10:.1f} / {row["required_ns"]/1e9:g}초'
                if status in ("board", "station", "blocked", "multiple"):
                    obj = None
                if obj:
                    shape = family[obj["family"]]
                    if obj["reason"] == "check box vs lying prism":
                        shape = "형상 미정"
                    if obj["family"] in ("H", "C") and obj["pose"]:
                        shape = ("누운 " if obj["pose"].startswith("lying") else "세운 ") + shape
                    if obj["pose"] == "lying_cuboid":
                        shape = "누운 상자"
                    if ready:
                        title = f'{shape}   {obj["object_id"]}'
                label(1040, y+14, title, 20, ink)
                if not obj:
                    x, b = self.layout.centres[i]
                    label(996, y+54, f"중심   X {x:.0f}    Y {b:.0f} mm", 18)
                    distance = round(self.layout.clearance[i])
                    label(996, y+91, f"검사대 회전 경계까지   {distance} mm", 16, grey)
                    continue
                dims = " × ".join(f"{v:g}" for v in obj["dims_mm"])
                kind = {"white_profile": "윤곽", "surface_model": "규격"}.get(
                    obj.get("method"), "고정" if ready else "측정")
                if ready:
                    g = row["grasp_preview"]
                    if "tip_midpoint_mm" in g:
                        values = "×".join(f"{v:g}" for v in obj["dims_mm"])
                        line = f'{obj["model"]}  측정 {values} mm'
                    elif obj.get("source") in ("local_facets", "rgb_lying"):
                        flats, length = PREVIEW_SAMPLES[obj["model"]][1]
                        values = "×".join(f"{v:g}" for v in obj["dims_mm"])
                        line = f'규격 {flats}×{length}  ·  윤곽 {values} mm'
                    elif obj.get("source") in ("rgb_upright", "rgbd_upright"):
                        width = "지름" if obj["family"] == "C" else "대면"
                        line = f'윤곽 {width} {dims} mm  ·  규격 높이 {obj["nominal_height_mm"]} mm'
                    else:
                        line = f'{obj["model"]}  {kind}   {dims} mm'
                    label(996, y+48, line, 16)
                    x, b = obj["xy_mm"]
                    if "pair_px" in g:
                        pair = {"box_faces": "평행 옆면", "diameter": "원주 양쪽",
                                "flats": "마주 보는 면", "barrel": "곡면 양쪽",
                                "ridges": "양쪽 모서리"}[g["side_kind"]]
                        if "tip_midpoint_mm" in g:
                            line = (f'{pair}  폭 {g["span_mm"]:g}  축 {g["closing_deg"]:.1f}°'
                                    f'  ·  규격 높이 {g["model_height_mm"]:g} mm')
                        else:
                            line = f'{pair}   폭 {g["span_mm"]:.1f} mm    닫힘축 {g["closing_deg"]:.1f}°'
                        label(996, y+79, line, 16)
                    elif g["status"] == "ambiguous":
                        choices = " / ".join(f"{h:g}" for h in g["heights_mm"])
                        label(996, y+79, f"높이 후보   {choices} mm   ·   파지면 보류", 16, gold)
                    else:
                        label(996, y+79, "파지면 또는 높이 확인 필요", 16, gold)
                    if "tip_midpoint_mm" in g:
                        z = g["tip_midpoint_mm"][2]
                        note = "경로 보류" if status != "matched" else f'홈 Z {g["groove_z_mm"]:.1f}'
                        label(996, y+110, f"TCP   X {x:.1f}   Y {b:.1f}   Z {z:.1f}    {note}", 16, mint)
                    else:
                        hint = f'높이 {g["model_height_mm"]:g} 추정' if g["status"] == "estimate" else "Z 미정"
                        if obj.get("source") == "rgb_lying":
                            yolo = "·".join(obj.get("yolo_candidates") or [obj.get("yolo") or "–"])
                            label(996, y+110, f'YOLO {yolo}   ·   모서리 {obj["rgb_ridges"]}개   ·   깊이 {obj["depth_support_px"]} px   ·   TCP 보류', 16, gold)
                        elif obj.get("supported_flanks") == 1:
                            label(996, y+110, "경사면 한쪽만 확인   ·   반대쪽 미확인   ·   TCP 보류", 16, gold)
                        elif obj.get("source") == "local_facets":
                            left, right = obj["flank_drop_mm"]
                            label(996, y+110, f"양쪽 경사면 단차  {left:g} / {right:g} mm   ·   TCP 보류", 16, gold)
                        else:
                            label(996, y+110, f"X {x:.1f}   Y {b:.1f}   {hint}   ·   TCP 보류", 16, gold)
                    continue
                label(996, y+49, f"{kind}   {dims} mm" if dims else "깊이와 윗면 확인 중")
                if obj.get("method") in ("white_profile", "surface_model"):
                    heights = obj.get("height_choices_mm", [obj["nominal_height_mm"]])
                    hint = " / ".join(f"{h:g}" for h in heights)
                    prefix = "높이 후보" if len(heights) > 1 else "규격 높이"
                    source = "깊이" if obj.get("yolo") is None else "추정"
                    label(996, y+80, f'{obj["model"]} {source}  ·  {prefix} {hint} mm  ·  경로 보류', 16, gold)
                elif obj["pose"] == "lying_cuboid" and obj["model"]:
                    label(996, y+80, f'{obj["model"]}   ·   측정 높이 {obj["dims_mm"][2]:g} mm   ·   경로 보류', 16, gold)
                elif "delta_mm" in obj:
                    delta = "   ".join(f"{v:+.1f}" for v in obj["delta_mm"])
                    label(996, y+80, "기준 차이   " + delta + " mm", 16, grey)
                elif obj["reason"]:
                    reasons = {"hold still": "정지한 물체의 깊이 수집 중",
                               "check prism facet depths": "양쪽 경사면과 높이 재확인 중",
                               "check box vs lying prism": "상자와 누운 육각기둥 구분 보류",
                               "waiting for stable model": "같은 규격의 관측 누적 중",
                               "dimensions outside model tolerance": "규격과 측정 치수 불일치",
                               "check contour and reference": "물체 윤곽과 빈 판 깊이 확인",
                               "check empty mat and camera": "빈 판 또는 카메라 설정 확인"}
                    hint = height_mismatch(obj) or reasons.get(obj["reason"], obj["reason"][:36])
                    label(996, y+80, hint, 16, grey)
                if obj["xy_mm"] is not None:
                    x, b = obj["xy_mm"]
                    angle = obj["angle_deg"]
                    suffix = "" if angle is None else f"     영상축 {angle:.0f}°"
                    label(996, y+110, f"X {x:.1f}    Y {b:.1f} mm" + suffix, 16, grey)
            # Live colour crops are for the operator. Locked dimensions stay frozen.
            label(984, 432, "실시간 공급 위치", 20)
            label(1225, 435, "한 칸에 한 개씩", 16, grey)
            for i, (zone, bounds) in enumerate(self.layout.bounds.items()):
                x = 981+200*i
                quad = self.layout.project(bounds, k).astype(np.float32)
                a, b, w, h = cv2.boundingRect(quad)
                if 0 <= a and 0 <= b and a+w <= image.shape[1] and b+h <= image.shape[0]:
                    width, height = (186, round(186*h/w)) if self.layout.paper else (186, 186)
                    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
                    tile = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (width, height))
                    frame.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (x, 468+(186-height)//2))
                label(x+1, 666, f"{zone}번  ·  {self.layout.size_label(i)}", 16, mint)
            tm = time.strftime("%H:%M:%S", time.gmtime(result["stamp_ns"]/1e9+9*3600))
            state = "두 칸 측정 정지" if len(confirmed) == len(ZONES) else "두 칸 확인 중"
            label(986, 726, f'{tm} KST    ·    {state}    ·    Q 종료', 16, grey)
        for n, box in RESET_BUTTONS.items():
            a, b, _, _ = box
            pen.rounded_rectangle(box, 7, fill="#306489" if self.pressed == n else "#203f5b",
                                  outline="#83bee8", width=1)
            label(a+17, b+(8 if n else 9), "초기화" if n else "전체 초기화", 16 if n else 18)
        if time.monotonic() < self.notice_until:
            label(20, 730, self.notice+"    ·    새 영상으로 다시 확인해요", 18, mint)
        else:
            label(20, 732, "인쇄 무늬 안쪽만 인식" if self.layout.paper else self.layout.size_label(0), 16, mint)
            label(210, 732, "3회 확인 후 고정    /    물체 이동 후 해당 칸 초기화    /    경로와 실물 접촉 미검증    /    구동 없음", 16)
        cv2.imshow(WINDOW, cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))

    def closed(self):
        if cv2.waitKey(10) & 0xff in (ord("q"), ord("Q"), 27):
            return True
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE) < 0
        except cv2.error:
            return True


def main():
    import rclpy
    from shape_center import CameraNode, ShapeModel, process, stamp
    from grid_depth import GridDepth

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--temporal", action="store_true",
                        help="Preview only. Smooth depth over time and observe a matching ID for at least 1 s")
    transfer = parser.add_mutually_exclusive_group()
    transfer.add_argument("--carry-display", action="store_true",
                        help="Transfer a frozen viewer snapshot on stdin for display only")
    transfer.add_argument("--resume-locked", action="store_true",
                          help="Restore only locked rows from an active temporal viewer snapshot on stdin")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if (args.carry_display or args.resume_locked) and (args.headless or args.frames is not None):
        parser.error("Restoring a display requires the interactive preview")
    if args.resume_locked and not args.temporal:
        parser.error("--resume-locked requires --temporal")
    cv2.setNumThreads(1)
    cfg = preview_config()
    layout = Layout(cfg)
    display = None if args.headless else Display(layout)
    temporal = TemporalDepth() if args.temporal else None
    samples = PREVIEW_SAMPLES if args.temporal else SAMPLES
    batch = Batch(samples, min_observation_ns=ID_OBSERVATION_NS if args.temporal else 0)
    # Do not send the preview to /inspection/shape_centers. Do not feed the
    # detections into the existing A/B or single-object controller.
    options = argparse.Namespace(headless=True, object_only=True, roi=None)
    rclpy.init(args=preview_ros_args("supply_grid_viewer"))

    class Reader(CameraNode):
        k = None

        def images(self, packet):
            self.image, raw, self.k, status = super().images(packet)
            image, self.depth = mask_locked(layout, batch.locked, self.image, raw, self.k)
            if temporal is not None:
                self.depth = temporal.apply(self.depth, self.geometry, stamp(packet[1]))
            if layout.paper is not None:
                image = supply_input(image, layout, batch.locked, self.k)
            return image, self.depth, self.k, status

    class GridModel(ShapeModel):
        def detect(self, image):
            if layout.paper is not None:
                return open_detections(super().detect(image), layout, batch.locked, node.k)
            return detect_supply(super().detect, image, layout, batch.locked, node.k)

    model = GridModel()
    node = Reader()
    heights = GridDepth(cfg, layout, node, samples, facet_ids=args.temporal)
    result = None
    if args.carry_display or args.resume_locked:
        import sys
        node.k = heights.k
        if args.resume_locked:
            resume_locked(json.load(sys.stdin), layout, batch, node.k)
        else:
            result = carry_display(json.load(sys.stdin), layout, batch, node.k)
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    last_stamp = frames = 0
    last_pair, last_log = time.monotonic(), 0.
    waiting = False
    try:
        while rclpy.ok():
            if display and display.resets:
                for number in display.resets:
                    zone = number or None
                    batch.reset(zone)
                    clear_depth(heights, layout, node.k, zone)
                    if temporal is not None:
                        temporal.reset()
                    print("Manual grid reset", zone or "all", flush=True)
                display.resets.clear()
                # Ignore images already queued before the click.
                last_stamp = max(last_stamp, node.get_clock().now().nanoseconds)
                last_log = 0.
            packet = node.latest()
            now = time.monotonic()
            if packet and len(packet) == 4 and stamp(packet[0]) > last_stamp:
                last_stamp = stamp(packet[0])
                frozen = len(batch.locked) == len(ZONES)
                if frozen:
                    # Live colour is for the operator only. Skip depth and the
                    # detector completely, and never invent a new depth stamp.
                    node.image = node.bridge.imgmsg_to_cv2(packet[0], "bgr8")
                    result = dict(result, stamp_ns=last_stamp, depth_stamp_ns=None, outside=None,
                                  plan_order=[])
                else:
                    report, _ = process(node, model, packet, options, heights)
                if node.k is not None and packet[0].header.frame_id == CAMERA+"_color_optical_frame":
                    if not frozen:
                        height = None
                        if heights.reference(node.k):
                            valid = (heights.ref > 0) & (node.depth > 0)
                            height = np.where(valid, (heights.ref-node.depth*1000.)*heights.factor, np.nan)
                        previous = set(batch.locked)
                        result = review(layout, batch, node.image, node.k, report, height)
                        if cfg.get("preview_profile"):
                            result.update(camera_serial=cfg["camera_serial"], preview_only=True, plan_order=[])
                        if temporal is not None:
                            result["temporal"] = True
                        retired = batch.used - {r["object_id"] for r in batch.locked.values()}
                        if retired:
                            result["retired_ids"] = sorted(retired)
                        if previous != batch.locked.keys():
                            last_log = 0.
                            if len(batch.locked) == len(ZONES):
                                clear_depth(heights, layout, node.k)
                    if display:
                        display.draw(node.image, node.k, result)
                    if now-last_log >= 2. or (args.frames and args.headless):
                        print(json.dumps(result, allow_nan=False), flush=True)
                        last_log = now
                    last_pair, waiting = now, False
                    frames += 1
                    if args.frames and frames >= args.frames:
                        break
            if not waiting and (not frames or now-last_pair > 1.):
                heights.tracks.clear()
                heights.parts.clear()
                batch.pause()
                if temporal is not None:
                    temporal.reset()
                if display:
                    display.draw()
                print(f"Waiting for synchronized {CAMERA} frames", flush=True)
                waiting = True
            if args.frames and now-last_pair > 12.:
                raise SystemExit(f"No fresh synchronized {CAMERA} data")
            if display:
                if display.closed():
                    break
            else:
                time.sleep(.01)
    except KeyboardInterrupt:
        pass
    finally:
        if display:
            cv2.destroyAllWindows()
        rclpy.try_shutdown()
        spin.join(timeout=2)
        node.destroy_node()


if __name__ == "__main__":
    main()
