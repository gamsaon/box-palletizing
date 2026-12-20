"""Fit a regular hexagonal prism resting on a rectangular face of the local mat."""
import cv2
import numpy as np
from scipy.optimize import least_squares


# Each end cap has six corners across the prism and above its support face,
# expressed in units of the hexagon side and the flat-to-flat height, respectively.
_SECTION = np.array([[-.5, 0.], [-1., .5], [-.5, 1.], [.5, 1.], [1., .5], [.5, 0.]])
_TOP = [2, 3, 9, 8]
_ANGLES = np.linspace(0., 2*np.pi, 48, endpoint=False)
_DIRECTIONS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _failure(reason, candidate=False, **evidence):
    return {"valid": False, "reason": reason, "lying_candidate": candidate, **evidence}


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _faces(image, mask):
    """Get coherent bright or dark facets inside the detected object's silhouette."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inside = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    values = gray[inside]
    if len(values) < 80 or np.ptp(np.percentile(values, [10, 90])) < 12:
        return
    level = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    count = np.count_nonzero(mask)
    for selected in (gray > level, gray <= level):
        binary = (selected & (mask != 0)).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not .22*count < area < .74*count:
                continue
            rect = cv2.minAreaRect(contour)
            w, h = rect[1]
            if min(w, h) < 9 or area < .84*w*h:
                continue
            yield contour.reshape(-1, 2), cv2.boxPoints(rect).astype(float)


def _rays(uv, k):
    return np.column_stack(((uv-k[:2, 2]) / k.diagonal()[:2], np.ones(len(uv))))


def _vertices(params, floor_center, plane_basis, normal):
    x, y, angle, length, height = params
    direction = np.array([np.cos(angle), np.sin(angle)])
    axis = direction @ plane_basis
    across = np.cross(normal, axis)
    base = floor_center + np.array([x, y]) @ plane_basis
    ends = base + np.array([-.5, .5])[:, None]*length*axis
    section = _SECTION[:, :1]*(height/np.sqrt(3.))*across + _SECTION[:, 1:] * height*normal
    return (ends[:, None] + section).reshape(12, 3), base, axis, across


def _project(points, k):
    return points[:, :2] / points[:, 2:] * k.diagonal()[:2] + k[:2, 2]


def _depth_band(depth, mask, k, quad, normal, floor_distance):
    # Sample only the middle of the visible facet, away from mixed stereo pixels.
    along, across = np.meshgrid(np.linspace(.18, .82, 15), np.linspace(.40, .74, 7))
    a, b = along.ravel()[:, None], across.ravel()[:, None]
    points = (1.-a)*((1.-b)*quad[0] + b*quad[3]) + a*((1.-b)*quad[1] + b*quad[2])
    uv = np.rint(_project(points, k)).astype(int)
    u, v = np.unique(uv, axis=0).T
    if len(u) < 12 or u.min() < 0 or v.min() < 0 or u.max() >= depth.shape[1] or v.max() >= depth.shape[0]:
        return None
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0) & (mask[v, u] != 0)
    if np.mean(valid) < .65:
        return None
    return _rays(np.column_stack((u[valid], v[valid])), k) @ normal * z[valid] - floor_distance


def _visible_faces(vertices, projected, k, depth, mask, x, y, w, h):
    """Label only pixels consistent with the nearest visible model face and observed depth."""
    u, v = np.meshgrid(np.arange(x, x+w), np.arange(y, y+h))
    rays = _rays(np.column_stack((u.ravel(), v.ravel())), k).reshape(h, w, 3)
    nearest = np.full((h, w), np.inf)
    surfaces = np.zeros((h, w), np.uint8)
    faces = [list(range(6)), list(range(6, 12))]
    faces += [[a, a+6, (a+1)%6+6, (a+1)%6] for a in range(6)]
    for index, face in enumerate(faces, 1):
        poly = vertices[face]
        face_normal = np.cross(poly[1]-poly[0], poly[-1]-poly[0])
        denom = rays @ face_normal
        pred = np.divide(poly[0] @ face_normal, denom, out=np.full_like(denom, np.inf),
                         where=np.abs(denom)>1.e-10)
        inside = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(inside, np.rint(projected[face]-[x, y]).astype(np.int32), 1)
        visible = (inside != 0) & (pred < nearest) & (pred > 0)
        nearest[visible] = pred[visible]
        surfaces[visible] = index
    roi = np.s_[y:y+h, x:x+w]
    measured = depth[roi]
    valid = (mask[roi] != 0) & np.isfinite(measured) & (measured > 0)
    # Stereo mixing is strongest along edges. Leave uncertain and missing samples unlabelled.
    agrees = valid & (np.abs(nearest-measured) <= .009)
    top, side = np.zeros_like(mask), np.zeros_like(mask)
    for index in range(1, len(faces)+1):
        interior = cv2.erode((surfaces==index).astype(np.uint8), np.ones((3, 3), np.uint8))
        target = top if set(faces[index-1]) == set(_TOP) else side
        target[roi] |= interior & agrees
    return {"top_mask": top, "side_mask": side, "unknown_mask": (mask != 0) & ~(top.astype(bool) | side.astype(bool))}


def fit_lying_prism(image, depth, k, mask, floor_from_camera, origin_xy, floor_coeffs,
                    *, preview_outline=False):
    """Infer unknown length, height, axis and center from two RGB outlines and RGB-D.

    Call on a YOLO hexagonal-prism mask with aligned optical Z in metres. The local
    support plane is z = (xy - origin_xy) @ floor_coeffs[:2] + floor_coeffs[2] in
    floor coordinates. Successful points, unit axes and the normal are camera-frame.
    """
    mask = np.asarray(mask, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if (image is None or depth is None or depth.shape != mask.shape
            or image.shape[:2] != mask.shape or min(w, h) < 18):
        return _failure("lying hex needs a resolved RGB-D silhouette")
    crop = np.s_[y:y+h, x:x+w]
    local = (mask[crop] != 0).astype(np.uint8)
    contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return _failure("lying hex needs one silhouette")
    offset = np.array([x, y])
    outline = contours[0].reshape(-1, 2) + offset
    rotation = floor_from_camera[:3, :3]
    normal = rotation.T @ _unit(np.r_[-floor_coeffs[:2], 1.])
    floor_center = rotation.T @ (np.r_[origin_xy, floor_coeffs[2]] - floor_from_camera[:3, 3])
    floor_distance = normal @ floor_center
    tangent = _unit(rotation[0] - (rotation[0] @ normal)*normal)
    basis = np.stack((tangent, np.cross(normal, tangent)))
    # A support function encodes the projected convex boundary in every sampled
    # direction, using the original boundary pixels of the segmentation.
    outer_support = (outline @ _DIRECTIONS).max(axis=0)
    candidates = []
    for face, box in _faces(image[crop], local):
        face = face + offset
        box += offset
        face_support = (face @ _DIRECTIONS).max(axis=0)
        # Intersect the rectangle rays with a plane parallel to the mat to seed
        # the fit. Both edge assignments are tried, even on a nearly square prism.
        rays = _rays(box, k)
        if np.max(rays @ normal) >= -.20:
            continue
        on_floor = rays * (floor_distance / (rays @ normal))[:, None]
        delta = np.diff(on_floor[:3], axis=0)
        edges = np.linalg.norm(delta, axis=1)
        span = max(edges)
        center_xy = (on_floor.mean(axis=0)-floor_center) @ basis.T
        for i in (0, 1):
            along_x, along_y = delta[i] @ basis.T
            angle = np.arctan2(along_y, along_x)
            init = np.r_[center_xy, angle, edges[i], np.sqrt(3.)*edges[1-i]]
            lower = np.r_[center_xy-span, angle-.6, .4*init[3:]]
            upper = np.r_[center_xy+span, angle+.6, 1.8*init[3:]]
            # Avoid projecting a vertex through the optical origin.
            upper[-1] = min(upper[-1], -.75*floor_distance)
            if upper[-1] <= init[-1]:
                continue

            def residuals(params):
                vertices = _vertices(params, floor_center, basis, normal)[0]
                projected = _project(vertices, k)
                return np.r_[(projected @ _DIRECTIONS).max(0) - outer_support,
                             (projected[_TOP] @ _DIRECTIONS).max(0) - face_support]

            fit = least_squares(residuals, init, bounds=(lower, upper), loss="soft_l1", max_nfev=30)
            residual = np.abs(fit.fun).reshape(2, -1)
            error = np.percentile(residual, 90, axis=1)
            candidates.append((max(error), fit.x, error))
    if not candidates:
        return _failure("no rectangular hex prism facet")
    candidates.sort(key=lambda row: row[0])
    error, params, outline_errors = candidates[0]
    limit = min(3., max(1.7, .045*min(w, h)))
    if error > limit:
        return _failure("hex prism outlines disagree")
    if len(candidates) > 1 and candidates[1][0] < limit:
        difference = params[2] - candidates[1][1][2]
        if abs(np.sin(difference)) > .35:
            return _failure("ambiguous hex prism axis", True)

    vertices, base, axis, across = _vertices(params, floor_center, basis, normal)
    projected = _project(vertices, k)
    silhouette = np.zeros_like(local)
    hull = cv2.convexHull(np.rint(projected - offset).astype(np.int32))
    cv2.fillConvexPoly(silhouette, hull, 1)
    outline_iou = np.count_nonzero(local & silhouette) / np.count_nonzero(local | silhouette)
    if outline_iou < .88:
        return _failure("incomplete hex prism silhouette", True)
    length, height = params[3:]
    # Agreement at individual pixels remains observable even when depth cannot
    # confirm a whole pose. Keep all such dimensions out of the valid grasp fields.
    observed = _visible_faces(vertices, projected, k, depth, mask, x, y, w, h)
    quality = {"outline_height_candidate_m": float(height), "outline_iou": float(outline_iou),
               "outline_error_px": outline_errors.tolist()}
    # Two axial ridges must bound a raised plateau with a depth drop on BOTH
    # sides. A printed bright rectangle on an upright end face can mimic its RGB.
    bands = []
    for a, b in ((2, 3), (2, 1), (3, 4)):
        band = _depth_band(depth, mask, k, vertices[[a, a+6, b+6, b]], normal, floor_distance)
        if band is None:
            return _failure("incomplete depth on hex prism facets", True, **observed, **quality)
        bands.append(float(np.median(band)))
    top, left, right = bands
    drops = top - np.asarray([left, right])
    quality.update(top_depth_height_m=top, flank_depth_drop_m=drops.tolist())
    if abs(height-top) > max(.005, .18*height):
        return _failure("depth and projected hex prism height disagree", True, **observed, **quality)
    rejected = (drops < max(.003, .065*height)) | (drops > .58*height)
    if np.any(rejected):
        # Keep the pose invalid. The optional display can compare the RGB
        # outline with the catalogue, without filling any valid grasp fields.
        if preview_outline and rejected.sum() == 1 and np.isfinite(drops).all():
            quality["outline_candidate"] = dict(length_m=float(length), height_m=float(height),
                                                 center_camera_m=base + normal*(height/2.),
                                                 closing_axis_camera=across)
        return _failure("depth does not confirm two sloping hex prism faces", True, **observed, **quality)
    # Give the undirected axis a repeatable sign in camera coordinates.
    if axis[np.argmax(np.abs(axis))] < 0:
        axis, across = -axis, -across
    return {"valid": True, "lying_candidate": True, "height_m": float(height),
            "center_camera_m": base + normal*(height/2.), "top_center_camera_m": base + normal*height,
            "axis_camera": axis, "closing_axis_camera": across, "normal_camera": normal,
            "length_m": float(length), "across_vertices_m": float(2*height/np.sqrt(3.)),
            "top_outline_px": projected[_TOP], **observed, **quality}
