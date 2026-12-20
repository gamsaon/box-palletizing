"""Geometry of opposite sides in NERO base_link. Display data only, in mm.

Neither a new depth measurement nor a command. The input is one previously
confirmed grid observation. Hidden sides are reconstructed from the solid.
"""
import math

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from grid_models import CATALOG, FIELD_POSES
from object_identity import TOLERANCE_MM

# Same axial body extent as side_entry.G2_BODY_FACE_MM. Keep this display
# usable outside the ROS/MoveIt container.
G2_BODY_FACE_MM = 67.3
SIDES = {"upright_cuboid": "box_faces", "lying_cuboid": "box_faces",
         "upright_cylinder": "diameter", "lying_cylinder": "barrel",
         "upright_hexagonal_prism": "flats", "lying_hexagonal_prism": "ridges"}


def profiles(item):
    """Only unambiguous upright/lying support configurations have a single Z."""
    model, pose = item["model"], item["pose"]
    candidates = [s for s, _ in CATALOG if s.code == model and s.pose == pose]
    if item.get("method") == "surface_model":
        candidates.extend(s for s in FIELD_POSES if s.code == model and s.pose == pose)
    choices = item.get("height_choices_mm") or [item.get("nominal_height_mm")]
    if choices != [None]:
        return [s for s in candidates if s.height in choices]
    dims = np.asarray(item["dims_mm"], dtype=float)
    if not np.isfinite(dims).all() or np.any(dims <= 0):
        return []
    if model[0] == "B":
        return [s for s in candidates if dims.shape == (3,) and
                np.max(np.abs(dims-[s.width, s.length, s.height])) <= TOLERANCE_MM]
    if dims.shape != (2,):
        return []
    return candidates


def project(xyz, layout, k):
    uvz = (np.asarray(xyz)-layout.cam) @ layout.rot @ k.T
    if np.any(uvz[:, 2] <= 0):
        raise ValueError("Model lies behind the camera")
    return uvz[:, :2]/uvz[:, 2:]


def visible_faces(vertices, layout, k, height, green, barrel):
    """Count depth-supported pixels on the first visible face of each ray.

    Do not count a foreground pixel as a side just because it is below the
    top. It must match the projected visible surface, including sloping faces.
    Never use these diagnostic counts to admit a motion or fill depth holes.
    """
    if height is None:
        return None
    uv = project(vertices, layout, k)
    x, y, w, h = cv2.boundingRect(uv.astype(np.float32))
    if x < 0 or y < 0 or x+w > height.shape[1] or y+h > height.shape[0]:
        return None
    # Match the existing local empty-mat correction outside the object.
    outer = np.s_[max(0, y-26):y+h+26, max(0, x-26):x+w+26]
    floor = height[outer]
    ring = (green[outer] != 0) & np.isfinite(floor)
    v, u = np.ogrid[outer[0], outer[1]]
    ring &= (u < x-16) | (u >= x+w+16) | (v < y-16) | (v >= y+h+16)
    if ring.sum() < 100:
        return None
    bias = float(np.median(floor[ring]))
    if np.median(np.abs(floor[ring])) > 7.:
        return None
    planes = np.unique(ConvexHull(vertices).equations.round(8), axis=0)
    normals = planes[:, :3]
    v, u = np.mgrid[y:y+h, x:x+w].reshape(2, -1)
    rays = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(k).T @ layout.rot.T
    den = np.einsum("ij,kj->ik", rays, normals)
    with np.errstate(invalid="ignore", divide="ignore"):
        distances = -(normals @ layout.cam+planes[:, 3])/den
    entry = np.where(den < 0., distances, -np.inf)
    idx = entry.argmax(axis=1)
    near = entry[np.arange(len(idx)), idx]
    far = np.where(den > 0., distances, np.inf).min(axis=1)
    inside = (near > 0.) & (near <= far)
    expected = layout.cam[2]+near*rays[:, 2]-layout.z
    observed = height[v, u]-bias
    supported = inside & (observed > 0.) & (np.abs(expected-observed) <= TOLERANCE_MM)
    # A lying cylinder has a curved barrel and circular ends, no level cap.
    upper = normals[idx, 2] > 0 if barrel else np.isclose(normals[idx, 2], 1.)
    return dict(upper_kind="barrel" if barrel else "flat", mat_offset_mm=round(bias, 2),
                upper_px=int((upper & supported).sum()), side_px=int((~upper & supported).sum()),
                unverified_px=int((inside & ~supported).sum()))


def side_preview(item, cfg, layout, k, height=None, green=None):
    """One primary closing axis and the midpoints of the two opposing sides.

    The tip midpoint is the TCP. The deepest groove is above it. The pair
    describes the widest section, not a promise of physical tip contact.
    """
    result = dict(frame="base_link", preview_only=True, status="unavailable")
    xy, axis = (np.asarray(item.get(name), float) for name in ("xy_mm", "axis_base"))
    if (item.get("pose") not in SIDES or xy.shape != (2,) or axis.shape != (2,)
            or not np.isfinite([xy, axis]).all() or not np.isclose(np.linalg.norm(axis), 1.)):
        return result
    matches = profiles(item)
    if len(matches) != 1:
        return dict(result, status="ambiguous" if matches else "unavailable",
                    heights_mm=sorted(s.height for s in matches))
    spec = matches[0]
    kind = SIDES[spec.pose]
    yaw = math.atan2(axis[1], axis[0]) % math.pi
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    along = np.array([-axis[1], axis[0]])
    w, h = spec.width, spec.height
    if kind == "flats":
        w *= math.sqrt(3.)/2
    center = np.r_[xy, layout.z+h/2]
    pair = center+np.outer([-w/2, w/2], np.r_[axis, 0.])
    vertices = spec.vertices()
    vertices[:, :2] = xy+vertices[:, :2] @ np.stack((axis, along))
    vertices[:, 2] += layout.z
    top = vertices[np.isclose(vertices[:, 2], layout.z+h)]
    if len(top) > 2:
        top = top[ConvexHull(top[:, :2]).vertices]
    estimated = item.get("method") in ("white_profile", "surface_model")
    result.update(status="estimate" if estimated else "depth", side_kind=kind,
                  model_height_mm=h, span_mm=round(w, 2), closing_deg=round(math.degrees(yaw), 2) % 180,
                  center_mm=center.round(2).tolist(), side_pair_mm=pair.round(2).tolist(),
                  pair_px=project(pair, layout, k).round(2).tolist(),
                  upper_px=project(top, layout, k).round(2).tolist(),
                  visible=visible_faces(vertices, layout, k, height, green, kind == "barrel"))
    if estimated:
        return result
    # Same tip and body clearance geometry as the existing side-entry preview.
    # Tool X follows the closing line, Z points down. Equivalent 180° flips and
    # alternative face pairs require an independent planner and collision check.
    band = cfg["tip_contact_to_end_mm"]
    minimum = cfg["tip_above_support_mm"]
    reach = cfg["tcp_z_mm"]-G2_BODY_FACE_MM
    recess = max(h/2, band+minimum, h+band+minimum-reach)
    if recess >= h:
        return dict(result, status="no_clearance")
    result.update(tip_midpoint_mm=np.r_[xy, layout.z+recess-band].round(2).tolist(),
                  groove_z_mm=round(layout.z+recess, 2),
                  hover_mm=np.r_[xy, layout.z+h+cfg["hover_above_top_mm"]].round(2).tolist(),
                  tool_quaternion_xyzw=[round(math.cos(yaw/2), 8), round(math.sin(yaw/2), 8), 0., 0.])
    return result
