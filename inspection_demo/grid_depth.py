"""Additional RGB-D measurements for the stationary four-part preview only.

The reference is a median of the empty green mat, aligned Z16 in mm.
No arm controller consumes these estimates. The optional white profile
is a separate catalogue hypothesis, never a measured height or grasp.
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

from grid_policy import box_faces, preview_identity
from grid_models import CATALOG, Pose, match_surface
from lying_prism import fit_lying_prism
from object_identity import MODELS, TOLERANCE_MM
from shape_center import HeightTracker, new_height_track
from shape_top_face import TOP_BAND_M
from supply_slots import project


def small_box_top(mask, valid, core, short_px, height_mm):
    """Require a connected, measured patch around the upper depth percentile."""
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5) > max(3., .16*short_px)
    measured = inside & valid & np.isfinite(height_mm)
    if measured.sum() < max(30, .8*inside.sum()):
        return None
    # Smooth only complete neighbourhoods, never a hole or a mask boundary.
    complete = cv2.erode(measured.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    median = cv2.medianBlur(height_mm.astype(np.float32), 3)
    surface = np.where(complete, median, height_mm)
    level = float(np.percentile(surface[measured], 85))
    band = measured & (np.abs(surface-level) <= 1000.*TOP_BAND_M)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
    if count <= 1:
        return None
    main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    patch = labels == main
    if patch.sum() < max(30, .20*measured.sum()) or not np.any(core & patch):
        return None
    return level, int(patch.sum())


def rectangle(contour, layout, k, height):
    """Remove perspective enlargement by intersecting top and floor silhouettes."""
    rectangle_px = cv2.boxPoints(cv2.minAreaRect(contour))
    axes = np.diff([layout.plane(p, k) for p in rectangle_px], axis=0)[:2]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    uv = contour.reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T @ layout.rot.T
    limits = []
    for z in [layout.z, layout.z+height]:
        points = layout.cam + rays*((z-layout.cam[2])/rays[:, 2:])
        limits.append(np.percentile(points[:, :2] @ axes.T, [5, 95], axis=0))
    lo, hi = np.max(np.array(limits)[:, 0], 0), np.min(np.array(limits)[:, 1], 0)
    # Each outer contour pixel represents a full cell, not a zero-width point.
    size = hi-lo + (layout.cam[2]-layout.z-height)/np.mean(k.diagonal()[:2])
    short = np.argmin(size)
    centre = np.linalg.solve(axes, (lo+hi)*.5)
    return centre, axes[short], size[short], size[1-short]


def upright_hex(contour, layout, k, height):
    """Fit both hexagonal end rings of a standing prism against the measured hull."""
    angle = np.arange(72)*np.pi/36
    directions = np.stack([np.cos(angle), np.sin(angle)])
    support = (contour.reshape(-1, 2) @ directions).max(0)+.5
    centre, dims, _ = cv2.minAreaRect(contour)
    seed = layout.plane(centre, k)
    span = min(dims)*(layout.cam[2]-layout.z)/k[0, 0]
    ring = np.arange(6)*np.pi/3
    z = layout.z + np.repeat([0., height], 6)

    def residual(params):
        x, y, yaw, flats = params
        cap = np.column_stack((np.cos(ring+yaw), np.sin(ring+yaw))) * flats/np.sqrt(3.)
        xyz = np.column_stack((np.tile(cap, (2, 1))+[x, y], z))
        pixels = project((xyz-layout.cam) @ layout.rot, k)
        return (pixels @ directions).max(0)-support

    fits = [least_squares(residual, [*seed, t, span], loss="soft_l1", max_nfev=20)
            for t in (0., np.pi/6.)]
    best = min(fits, key=lambda result: result.cost)
    if np.percentile(np.abs(best.fun), 90) > 2.:
        return None
    x, y, yaw, flats = best.x
    axis = np.array([np.cos(yaw+np.pi/6), np.sin(yaw+np.pi/6)])
    return np.array([x, y]), axis, flats


def upright_round(contour, layout, k, height):
    """Fit a cylinder to the combined silhouette of its top and base circles."""
    uv = contour.reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T @ layout.rot.T
    angles = np.arange(72)*np.pi/36
    directions = np.stack([np.cos(angles), np.sin(angles)])
    support = []
    for level in (layout.z, layout.z+height):
        xy = layout.cam + rays*((level-layout.cam[2])/rays[:, 2:])
        support.append((xy[:, :2] @ directions).max(axis=0))
    limits = np.minimum(*support)
    design = np.column_stack((directions.T, np.ones(len(limits))))
    fit = np.linalg.lstsq(design, limits, rcond=None)[0]
    if np.percentile(np.abs(design @ fit-limits), 90) > 2.:
        return None
    pixel = (layout.cam[2]-layout.z-height)/np.mean(k.diagonal()[:2])
    return fit[:2], np.array([1., 0.]), 2*fit[2]+pixel


def white_profile(family, mask, image, height_map, occupied, layout, k, samples):
    """Check competing models against colour and partial depth.

    White surfaces can return floor depths at the centre. The contour is
    projected at each catalogue height. Pixels near that height support a
    hypothesis but do not constitute an independent height measurement.
    """
    if not samples or family not in MODELS:
        return None
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 12:
        return None
    sx, sy = max(0, x-30), max(0, y-30)
    region = np.s_[sy:y+h+30, sx:x+w+30]
    local, rgb, z = mask[region], image[region], height_map[region]
    white = ((rgb.min(axis=2) > 140) & (np.ptp(rgb, axis=2) < 60)).astype(np.uint8)
    if np.count_nonzero(white & local) < .8*local.sum():
        return None
    _, labels = cv2.connectedComponents(white)
    label = np.bincount(labels[(local & white) != 0]).argmax()
    silhouette = (labels == label).astype(np.uint8)
    if (silhouette & local).sum() < .8*(silhouette | local).sum():
        return None
    contour = max(cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                  key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    if cv2.contourArea(contour) < .85*cv2.contourArea(hull):
        return None
    vertices = len(cv2.approxPolyDP(hull, .02*cv2.arcLength(hull, True), True))
    ring = cv2.dilate(silhouette, np.ones((53, 53), np.uint8)) != 0
    ring &= cv2.dilate(occupied[region], np.ones((33, 33), np.uint8)) == 0
    ring &= np.isfinite(z)
    if ring.sum() < 100 or np.median(np.abs(z[ring])) > 7.:
        return None
    observed = z[(silhouette > 0) & np.isfinite(z)] - np.median(z[ring])
    if len(observed) < .8*silhouette.sum():
        return None
    contour = contour + np.array([sx, sy], dtype=np.int32)
    if family in ("H", "B") and vertices == 4:
        stripe = ridge_mask(rgb, silhouette, silhouette)
        if stripe is not None and (observed > 10).sum() >= 30:
            band = cv2.findNonZero(stripe[:, :, 0])
            if band is not None:
                estimate = lying_profile(band+[sx, sy], contour, layout, k, samples)
                if estimate is not None:
                    return estimate
    if not {"B": vertices == 4, "C": vertices >= 8, "H": vertices == 6}[family]:
        return None
    candidates = []
    for key, nominal in MODELS[family].items():
        dims = samples[key][1] if key in samples else nominal
        for face in box_faces(dims) if family == "B" else (dims,):
            height = face[-1]
            count = np.count_nonzero(np.abs(observed-height) <= TOLERANCE_MM)
            if count < 30:
                continue
            if family == "B":
                xy, axis, width, length = rectangle(contour, layout, k, height)
                planar = [width, length]
            else:
                fit = (upright_hex if family == "H" else upright_round)(contour, layout, k, height)
                if fit is None:
                    continue
                xy, axis, width = fit
                planar = [width]
            if np.all(np.abs(np.subtract(planar, face[:-1])) <= TOLERANCE_MM):
                candidates.append((key, xy, axis, planar, height, count))
    if not candidates:
        return None
    # Interior stereo readings on white plastic often extend down to the mat.
    # Resolve competing models only when the upper surface supports just one.
    codes = {item[0] for item in candidates}
    if len(codes) > 1:
        upper = np.percentile(observed, 85)
        supported = {key for key, _, _, _, h, _ in candidates if abs(h-upper) <= TOLERANCE_MM}
        if len(supported) != 1:
            return dict(candidates=sorted(codes))
        candidates = [c for c in candidates if c[0] in supported]
    key, xy, axis, planar, height, count = candidates[0]
    if key not in samples:
        return None
    choices = sorted({c[4] for c in candidates})
    if len(choices) > 1:
        # If two short edges fit, keep both heights, never pick one arbitrarily.
        if family != "B" or max(samples[key][1]) in choices:
            return dict(candidates=[key])
        xy = np.mean([c[1] for c in candidates], axis=0)
        planar = np.mean([c[3] for c in candidates], axis=0)
    pose = {"B": "lying_cuboid" if height < max(samples[key][1]) else "upright_cuboid",
            "H": "upright_hexagonal_prism", "C": "upright_cylinder"}
    return dict(model=key, pose=pose[family], method="white_profile",
                xy_mm=xy.round(1).tolist(), axis_base=axis.round(7).tolist(),
                dims_mm=np.round(planar, 1).tolist(), height_choices_mm=choices,
                nominal_height_mm=height if len(choices) == 1 else None,
                depth_support_px=int(count), outline=cv2.convexHull(contour).reshape(-1, 2).tolist())


def lying_profile(band, contour, layout, k, samples):
    """Fit the two ridges and cap span of a bright prism for classification only."""
    box = cv2.boxPoints(cv2.minAreaRect(band.astype(np.float32)))
    outline = contour.reshape(-1, 2)
    rays = np.column_stack((np.vstack((box, outline)), np.ones(4+len(outline)))) @ np.linalg.inv(k).T
    rays = rays @ layout.rot.T
    choices = []
    for key, nominal in MODELS["H"].items():
        flats, length = samples[key][1] if key in samples else nominal
        levels = np.r_[np.full(4, flats), np.full(len(outline), flats/2)]
        xy = (layout.cam + rays*((layout.z+levels-layout.cam[2])/rays[:, 2])[:, None])[:, :2]
        edges = np.diff(xy[:3], axis=0)
        sizes = np.linalg.norm(edges, axis=1)
        short = np.argmin(sizes)
        if sizes[short] <= 0:
            continue
        closing = edges[short]/sizes[short]
        axis = edges[1-short]/sizes[1-short]
        # The top facet is one side of the hexagon. The full projected width
        # spans two sides. Both long edges must agree with the axial length.
        top = sizes[short]*np.sqrt(3.)
        full = np.ptp(xy[4:] @ closing)*np.sqrt(3.)/2
        along = np.ptp(xy[4:] @ axis)
        errors = [top-flats, full-flats, sizes[1-short]-length, along-length]
        if max(map(abs, errors)) <= TOLERANCE_MM:
            choices.append((key, flats, full, sizes[1-short], xy[:4].mean(axis=0), closing))
    if len(choices) != 1 or choices[0][0] not in samples:
        return None
    key, flats, height, length, xy, closing = choices[0]
    return dict(model=key, pose="lying_hexagonal_prism", method="white_profile",
                xy_mm=xy.round(1).tolist(), axis_base=closing.round(7).tolist(),
                dims_mm=np.round([height, length], 1).tolist(), nominal_height_mm=flats,
                outline=cv2.convexHull(contour).reshape(-1, 2).tolist())


def ridge_mask(image, silhouette, local):
    """Locate the two long ridges by a robust transverse intensity profile."""
    contour = max(cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
    centre, size, angle = cv2.minAreaRect(contour)
    theta = np.deg2rad(angle + (90 if size[1] > size[0] else 0))
    axis = np.array([np.cos(theta), np.sin(theta)])
    y, x = np.indices(local.shape)
    u = (x-centre[0])*axis[0] + (y-centre[1])*axis[1]
    v = -(x-centre[0])*axis[1] + (y-centre[1])*axis[0]
    # Ignore coloured stickers around the edge while locating intensity breaks.
    b, g, r = cv2.split(image.astype(np.float32))
    usable = (silhouette > 0) & (np.abs(u) < .34*max(size)) & (r <= 1.30*b)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rows = np.rint(v).astype(int)
    lo, hi = np.percentile(v[silhouette > 0], [1, 99]).round().astype(int)
    line = []
    for index in range(lo, hi+1):
        values = gray[usable & (rows == index)]
        line.append(np.median(values) if values.size >= 4 else np.nan)
    line = np.array(line)
    seen = np.flatnonzero(np.isfinite(line))
    n = len(line)
    if n < 18 or len(seen) < .75*n:
        return None
    gradient = np.abs(np.gradient(np.interp(np.arange(n), seen, line[seen])))
    left = np.arange(round(.12*n), round(.40*n))
    right = np.arange(round(.60*n), round(.88*n))
    i, j = [idx[np.argmax(gradient[idx])] for idx in (left, right)]
    if not .35*n < j-i < .65*n or min(gradient[i], gradient[j]) < 3.:
        return None
    stripe = ((v >= lo+i) & (v <= lo+j) & (silhouette != 0))
    return cv2.cvtColor(stripe.astype(np.uint8)*255, cv2.COLOR_GRAY2BGR)


def check_facets(image, depth, mask, layout, k, floor_bias, *, preview_outline=False):
    """Recover a dark flank cut off by YOLO, while excluding a bright sticker.

    A possible lying prism still needs a rectangular facet, a consistent
    projected silhouette and a measured depth drop on each side. This uses
    the existing prism fitter, including all of its depth checks.
    """
    x, y, w, h = cv2.boundingRect(mask)
    r = min(w, h)//2
    x0, y0 = max(0, x-r-10), max(0, y-r-10)
    area = np.s_[y0:y+h+r+10, x0:x+w+r+10]
    local = mask[area]
    gray = cv2.cvtColor(image[area], cv2.COLOR_BGR2GRAY)
    expanded = cv2.dilate(local, np.ones((2*r+1, 2*r+1), np.uint8))
    if not (expanded == 0).any():
        return None
    background = np.median(gray[expanded == 0])
    dark = ((gray < background*.5) & (expanded > 0)).astype(np.uint8)
    whole = cv2.morphologyEx(dark | local, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(whole)
    label = np.bincount(labels[local != 0]).argmax()
    whole = (labels == label).astype(np.uint8)
    intrinsics = k.copy()
    intrinsics[:2, 2] -= [x0, y0]
    floor = np.eye(4)
    floor[:3, :3] = layout.rot
    floor[:3, 3] = (layout.cam - [0., 0., layout.z+floor_bias])/1000.
    # Use the measured long ridges even when the sticker splits the upper face.
    stripe = ridge_mask(image[area], whole, local)
    pending = None
    for color in (stripe, image[area]):
        if color is None:
            continue
        result = fit_lying_prism(color, depth[area], intrinsics, whole,
                                 floor, np.zeros(2), np.zeros(3), preview_outline=preview_outline)
        if result["valid"]:
            return result
        if result.get("lying_candidate") and not (pending and pending.get("outline_candidate")):
            pending = result
    # The dark flank can extend into its shadow along the prism axis.
    # Keep its width, but use the axial endpoints supported by the YOLO mask.
    if pending is None and np.median(gray[local > 0]) < background:
        body = local | (dark & (image[area][:, :, 0] < background*.5))
        _, labels = cv2.connectedComponents(body)
        body = (labels == np.bincount(labels[local > 0]).argmax()).astype(np.uint8)
        ridge = ridge_mask(image[area], body, body)
        if ridge is not None and np.any(ridge[:, :, 0]):
            origin, size, angle = cv2.minAreaRect(cv2.findNonZero(ridge[:, :, 0]))
            theta = np.deg2rad(angle + (90 if size[1] > size[0] else 0))
            yy, xx = np.indices(local.shape)
            along = (xx-origin[0])*np.cos(theta)+(yy-origin[1])*np.sin(theta)
            overlap = (ridge[:, :, 0] > 0) & (local > 0)
            if overlap.any():
                lo, hi = np.percentile(along[overlap], [1, 99])
                keep = (along >= lo) & (along <= hi)
                ridge[~keep] = 0
                retry = fit_lying_prism(ridge, depth[area], intrinsics, body*keep,
                                         floor, np.zeros(2), np.zeros(3))
                if retry["valid"]:
                    return retry
    return pending


def rgb_contour(image, mask, *, upright_depth=None):
    """Extract a single silhouette from colour, using YOLO only to locate it."""
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 12:
        return None
    x0, y0 = max(0, x-10), max(0, y-10)
    area = np.s_[y0:y+h+10, x0:x+w+10]
    rgb, local = image[area], mask[area] != 0
    # Bright neutral faces and the dark neutral top of a prism can both
    # have the same hue as the mat. Use a local chroma difference instead.
    white = (rgb.min(axis=2) > 140) & (np.ptp(rgb, axis=2) < 60)
    if np.mean(white[local]) >= .8:
        foreground = white.astype(np.uint8)
    else:
        b, g, r = cv2.split(rgb.astype(np.float32))
        chroma = np.clip(.5*(b+g)-r, 0, 255).astype(np.uint8)
        _, foreground = cv2.threshold(chroma, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(foreground)
    if count < 2:
        return None
    sizes = np.bincount(labels[local], minlength=count)
    sizes[0] = 0
    component = labels == sizes.argmax()
    if not sizes.max() or (component & local).sum() < .8*(component | local).sum():
        return None
    if np.any(component[[0, -1]]) or np.any(component[:, [0, -1]]):
        # A dark patch on the mat can join the object to the crop edge.
        # Only try to separate an upright candidate, inside a complete YOLO
        # mask, using pixels independently observed above the local floor.
        if (upright_depth is None or x <= 0 or y <= 0
                or x+w >= mask.shape[1] or y+h >= mask.shape[0]):
            return None
        component &= local & np.isfinite(upright_depth[area]) & (upright_depth[area] > 10.)
        if component.sum() < max(30, .8*local.sum()):
            return None
    hull = cv2.convexHull(cv2.findNonZero(component.astype(np.uint8)))
    if component.sum() < .85*cv2.contourArea(hull):
        return None
    return hull + np.array([x0, y0], np.int32)


def projected_ridge(gray, edge):
    """Check contrast across the predicted ridge along most of its length."""
    a, b = edge
    delta = b-a
    normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
    line = a + np.linspace(.16, .84, 32)[:, None, None]*delta
    band = line + np.arange(-4, 5)[None, :, None]*normal
    u, v = np.moveaxis(band.astype(np.float32), -1, 0)
    profiles = cv2.remap(gray, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return bool(np.max(np.abs(np.gradient(np.median(profiles, axis=0)))) >= 3.)


def compare_outlines(vertices, seed, layout, projection, directions, support):
    """Compare fixed dimensions on equal terms, fitting only X, Y and yaw."""
    def residual(q, solid):
        x, y, yaw = q
        s, c = np.sin(yaw), np.cos(yaw)
        xyz = solid @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) + [x, y, layout.z]
        pix = (xyz-layout.cam) @ projection
        return ((pix[:, :2]/pix[:, 2:]) @ directions).max(axis=0)-support

    def fit(solid, q):
        return np.abs(least_squares(residual, q, args=(solid,), loss="soft_l1", max_nfev=12).fun)

    prism = fit(vertices, seed)
    if np.percentile(prism, 90) > 2.5:
        return None
    best = {"B": np.inf, "C": np.inf}
    for spec, solid in CATALOG:
        family = spec.code[0]
        if family not in best:
            continue
        for offset in ((0.,) if spec.pose == "upright_cylinder" else (0., np.pi/2)):
            q = seed + [0., 0., offset]
            if np.median(np.abs(residual(q, solid))) <= 5.:
                best[family] = min(best[family], float(np.mean(fit(solid, q))))
    if min(best.values()) < np.mean(prism)+.15:
        return None
    return dict(prism_error_px=round(float(np.mean(prism)), 3),
                box_error_px=round(best["B"], 3) if np.isfinite(best["B"]) else None,
                cylinder_error_px=round(best["C"], 3) if np.isfinite(best["C"]) else None)


def rgb_prism_profile(yolo, mask, image, heights, layout, k, samples, *, paper_check=False):
    """Recover the centre independently of a weak depth map, for display only.

    Do not force an unmatched silhouette into the closest catalogue entry.
    Depth is an independent cross-check here, never a substituted measurement.
    """
    hull = rgb_contour(image, mask)
    separated = hull is None
    if separated and yolo in ("H", "C"):
        hull = rgb_contour(image, mask, upright_depth=heights)
    if hull is None:
        return None
    if paper_check:
        # Mixed pixels at the dot pattern can enlarge the colour outline.
        # Keep the silhouette supported by both segmentation and colour.
        shared = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1) & mask
        if np.count_nonzero(shared) < 144:
            return None
        hull = cv2.convexHull(cv2.findNonZero(shared))
    valid = heights[(mask != 0) & np.isfinite(heights)]
    if np.count_nonzero(valid > 10.) < 30:
        return None
    specs = [(key, dims) for key, (_, dims) in samples.items() if key.startswith("H")]
    polygon = cv2.approxPolyDP(hull, .02*cv2.arcLength(hull, True), True)
    # The silhouette may include two base corners as well as the top hexagon.
    # Test the actual two-ring reprojection rather than just the cap count.
    if (yolo == "H" and 6 <= len(polygon) <= 8) or (yolo == "C" and len(polygon) >= 8):
        # Only a catalogue estimate. A valid height with a rejected circular
        # silhouette still cannot serve as a direct diameter measurement.
        is_round = yolo == "C"
        fit_cap = upright_round if is_round else upright_hex
        pose = "upright_cylinder" if is_round else "upright_hexagonal_prism"
        options = []
        for key, (_, dims) in samples.items():
            if not key.startswith(yolo):
                continue
            width, height = dims
            count = int(np.count_nonzero(np.abs(valid-height) <= TOLERANCE_MM))
            if count < 30 or abs(np.percentile(valid, 95)-height) > TOLERANCE_MM:
                continue
            fit = fit_cap(hull, layout, k, height)
            if fit is not None and abs(fit[2]-width) <= TOLERANCE_MM:
                xy, axis, measured = fit
                options.append(dict(model=key, pose=pose, method="surface_model",
                                    nominal_height_mm=height, depth_support_px=count,
                                    xy_mm=xy.round(1).tolist(), axis_base=axis.round(7).tolist(),
                                    dims_mm=[round(float(measured), 1)],
                                    source="rgbd_upright" if separated else "rgb_upright",
                                    outline=hull.reshape(-1, 2).tolist()))
        if len(options) == 1:
            return options[0]
    if separated:
        return None
    # The two possible axes of a nearly square projection give different
    # predictions for the side edges. Fit the silhouette and test those edges.
    centre, size, angle = cv2.minAreaRect(hull)
    if min(size) < 18:
        return None
    directions = np.arange(36)*np.pi/18
    directions = np.stack([np.cos(directions), np.sin(directions)])
    support = (hull.reshape(-1, 2) @ directions).max(axis=0)+.5
    transform = np.linalg.inv(k).T @ layout.rot.T
    ray = np.r_[centre, 1.] @ transform
    seed = (layout.cam + ray*((layout.z+30.-layout.cam[2])/ray[2]))[:2]
    angle = np.deg2rad(angle)
    vector = np.r_[np.cos(angle), np.sin(angle), 0.] @ transform
    theta = np.arctan2(vector[1], vector[0])
    base = Pose("H", "lying_hexagonal_prism", 2/np.sqrt(3.), 1., 1.).vertices()
    projection = layout.rot @ k.T
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if paper_check and np.median(gray[mask != 0]) < 64:
        # Amplify the dark faces only for the projected edge test. Keep the
        # silhouette, camera pixels used by YOLO and depth samples unchanged.
        gray = cv2.convertScaleAbs(gray, alpha=2.)

    def projected(q):
        x, y, yaw, flats, length = q
        s, c = np.sin(yaw), np.cos(yaw)
        rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        xyz = (base*[flats, length, flats]) @ rotation + [x, y, layout.z]
        uvz = (xyz-layout.cam) @ projection
        return uvz[:, :2]/uvz[:, 2:]

    def error(q):
        return (projected(q) @ directions).max(axis=0)-support

    options = []
    pixel = (layout.cam[2]-layout.z)/k[0, 0]
    for yaw, (width, length) in ((theta, size), (theta+np.pi/2, size[::-1])):
        fit = least_squares(error, [*seed, yaw, width*pixel*np.sqrt(3.)/2, length*pixel],
                            loss="soft_l1", max_nfev=20)
        xy = fit.x[:2]
        yaw, flats, length = fit.x[2:]
        if min(flats, length) <= 0 or np.percentile(np.abs(fit.fun), 90) > 2.5:
            continue
        uv = projected(fit.x)
        # The rectangular top of the unit lying prism spans vertices 1,2,7,8.
        ridges = sum(projected_ridge(gray, uv[[i, i+6]]) for i in (1, 2))
        if not ridges:
            continue
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        matches = [(key, f) for key, (f, span) in specs
                   if max(abs(flats-f), abs(length-span)) <= TOLERANCE_MM]
        count = int(np.count_nonzero(np.abs(valid-flats) <= TOLERANCE_MM))
        row = dict(pose="lying_hexagonal_prism", source="rgb_lying", rgb_ridges=ridges,
                   xy_mm=xy.round(1).tolist(), axis_base=axis.round(7).tolist(),
                   dims_mm=[round(float(flats), 1), round(float(length), 1)],
                   outline=hull.reshape(-1, 2).tolist(), depth_support_px=count,
                   rgb_top_px=uv[[1, 2, 8, 7]].round(1).tolist())
        # In a saturated image only one ridge may be visible. Require a
        # unique catalogue match and compare its projected silhouette to
        # the alternative box and cylinder poses, even if YOLO favoured one.
        if len(matches) == 1 and (yolo != "H" or (ridges == 1 and count < 30)):
            nominal, span = samples[matches[0][0]][1]
            comparison = compare_outlines(base*[nominal, span, nominal], fit.x[:3],
                                          layout, projection, directions, support)
            if comparison:
                row.update(comparison)
        if len(matches) == 1 and ("prism_error_px" in row or (yolo == "H" and (ridges == 2 or count >= 30))):
            key, nominal = matches[0]
            row.update(model=key, method="surface_model", nominal_height_mm=nominal)
        else:
            row.update(model=None, method="rgb_candidate",
                       reason="outline outside catalogue" if not matches else "check prism facet depths")
        options.append((np.mean(np.abs(fit.fun)), row))
    options.sort(key=lambda q: q[0])
    if not options or (len(options) > 1 and options[1][0]-options[0][0] < .15):
        return None
    return options[0][1]


def paper_prism(mask, image, heights, layout, k, samples):
    """Check a box-like silhouette for a lying prism, even if YOLO only saw a box."""
    # No preferred family. Require a unique size and a better reprojection
    # than the competing cuboids and cylinders, including both orientations.
    fit = rgb_prism_profile(None, mask, image, heights, layout, k, samples, paper_check=True)
    if not fit or not fit.get("model") or "prism_error_px" not in fit:
        return None
    # Count aligned depth on the projected top face only. Keep the nominal
    # height separate from measurements and do not emit a TCP.
    top = np.rint(fit["rgb_top_px"]).astype(np.int32)
    inside = cv2.fillConvexPoly(np.zeros_like(mask), top, 1) & mask
    support = np.abs(heights[inside != 0]-fit["nominal_height_mm"]) <= TOLERANCE_MM
    if support.sum() < 30:
        return None
    return dict(fit, depth_support_px=int(support.sum()))


def facet_counts(prism):
    """Only the observed, depth-supported portion of the fitted prism."""
    return dict(top=int(np.count_nonzero(prism["top_mask"])),
                side=int(np.count_nonzero(prism["side_mask"])))


def facet_profile(prism, layout, samples, yolo):
    """Catalogue-only ID from a supported top, silhouette and facet depth.

    One flank alone requires independent YOLO agreement. A stale empty mat
    or incomplete pose still precludes measured height, TCP and planning.
    """
    if not prism:
        return None
    fit = prism if prism["valid"] else prism.get("outline_candidate")
    if not fit or (not prism["valid"] and yolo != "H"):
        return None
    height, top, length = np.array([fit["height_m"], prism["top_depth_height_m"],
                                    fit["length_m"]])*1000.
    if not np.isfinite([height, top, length]).all():
        return None
    candidates = []
    for key, (_, dims) in samples.items():
        if key.startswith("H"):
            flats, span = dims
            if max(abs(height-flats), abs(top-flats), abs(length-span)) <= TOLERANCE_MM:
                candidates.append((key, flats))
    if len(candidates) != 1:
        return None
    key, nominal = candidates[0]
    xy = (layout.cam + layout.rot @ (fit["center_camera_m"]*1000.))[:2]
    axis = (layout.rot @ fit["closing_axis_camera"])[:2]
    if not np.isfinite([xy, axis]).all() or not np.linalg.norm(axis):
        return None
    axis = axis / np.linalg.norm(axis)
    return dict(model=key, pose="lying_hexagonal_prism", method="surface_model",
                source="local_facets", nominal_height_mm=nominal, supported_flanks=2 if prism["valid"] else 1,
                dims_mm=[round(float(height), 1), round(float(length), 1)],
                xy_mm=xy.round(1).tolist(), axis_base=axis.round(7).tolist(),
                face_support_px=facet_counts(prism),
                flank_drop_mm=np.round(np.asarray(prism["flank_depth_drop_m"])*1000., 1).tolist())


class GridDepth(HeightTracker):
    """Keep a separate history for each stationary mask and one empty-board reference."""

    def __init__(self, cfg, layout, reader, samples=None, *, facet_ids=False):
        super().__init__()
        self.layout, self.reader = layout, reader
        self.samples = samples
        self.facet_ids = facet_ids
        self.parts = []
        self.printed_floor = None
        self.floor_factor = None
        with np.load(Path(__file__).with_name(cfg.get("reference_name", "supply_reference.npz"))) as ref:
            if str(ref["serial"]) != cfg["camera_serial"]:
                raise ValueError("Empty mat belongs to another camera")
            self.raw, self.k = ref["depth_mm"], ref["k"]
            preview = cfg.get("preview_profile") or {}
            plane = preview.get("printed_floor")
            if (preview.get("preview_only") and plane and "ts" in ref and
                    preview["camera_serial"] == cfg["camera_serial"] and
                    plane["reference_stamp_ns"] == int(ref["ts"][0])):
                self.printed_floor = plane
        self.profile = None

    def reference(self, k):
        geometry = self.reader.geometry
        if self.profile is not geometry:
            if (not np.allclose(k, self.k) or geometry.maps is not None or
                    geometry.scale.shape != self.raw.shape):
                return False
            self.ref = np.where(self.raw > 0, (self.raw + 1000.*geometry.offset)*geometry.scale, 0.)
            y, x = np.indices(self.raw.shape)
            rays = np.linalg.inv(k) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
            self.factor = -(self.layout.rot[2] @ rays).reshape(x.shape)
            if self.printed_floor:
                normal = np.asarray(self.printed_floor["normal"])
                self.floor_factor = -(normal @ rays).reshape(x.shape)
            self.profile = geometry
        return True

    def fit(self, obj, mask, depth, image, k, occupied, *, diagnostics=None):
        """Optionally explain a rejected fit to the read-only depth viewer."""
        layout = self.layout
        contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                      key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 12 or cv2.contourArea(contour) < .85*cv2.contourArea(cv2.convexHull(contour)):
            if diagnostics is not None:
                diagnostics["reason"] = "outline"
            return None
        region = np.s_[max(0, y-30):y+h+30, max(0, x-30):x+w+30]
        local = mask[region]
        valid = (depth[region] > 0) & (self.ref[region] > 0)
        ring = cv2.dilate(local, np.ones((53, 53), np.uint8)) != 0
        ring &= cv2.dilate(occupied[region], np.ones((33, 33), np.uint8)) == 0
        ring &= valid
        if ring.sum() < 100:
            if diagnostics is not None:
                diagnostics["reason"] = "floor_samples"
            return None
        actual = depth[region]*1000.
        difference = (self.ref[region]-actual)*self.factor[region]
        # The previous mat cannot replace current measurements. Stop using
        # it when the exposed support no longer agrees with the reference.
        if np.median(np.abs(difference[ring])) > 7.:
            if diagnostics is not None:
                diagnostics["reason"] = "floor_reference"
            return None
        bias = np.median((layout.cam[2]-layout.z-actual*self.factor[region])[ring])
        centre, dims, _ = cv2.minAreaRect(contour)
        yy, xx = np.indices(local.shape)
        radius = .20 if obj["class"] == "B" else .31
        core = ((xx+max(0, x-30)-centre[0])**2 + (yy+max(0, y-30)-centre[1])**2
                < (radius*min(dims))**2) & (local != 0)
        if np.count_nonzero(core & valid) < max(30, .8*core.sum()):
            if diagnostics is not None:
                diagnostics["reason"] = "center_samples"
            return None
        heights = difference[core & valid]
        # Remove the live offset also seen on the exposed strip of this
        # mat. Keep this correction local to the box in the current frame.
        top, floor = np.median(heights), np.median(difference[ring])
        height = top - floor
        spread = np.percentile(heights, 90)-np.percentile(heights, 10)
        if diagnostics is not None:
            diagnostics.update(top_mm=float(top), floor_mm=float(floor), spread_mm=float(spread))
        if height < 10. or spread > 22.:
            if diagnostics is not None:
                diagnostics["reason"] = "low" if height < 10. else "spread"
            return None
        family = obj["class"]
        if family == "H" or height < min(dims)*(layout.cam[2]-layout.z)/k[0, 0]*1.15:
            prism = check_facets(image, depth, mask, layout, k, bias)
            if prism is not None:
                if not prism["valid"]:
                    return {"class": "H", "pose_kind": "lying_hexagonal_prism",
                            "height_reason": "check prism facet depths", "metric_valid": False,
                            "height_valid": False}
                axis = (layout.rot @ prism["closing_axis_camera"])[:2]
                xy = (layout.cam + layout.rot @ (prism["center_camera_m"]*1000))[:2]
                height = prism["height_m"]*1000
                width = prism["across_vertices_m"]*1000
                fields = dict(pose_kind="lying_hexagonal_prism", prism_length_mm=round(prism["length_m"]*1000, 1),
                              face_support_px=facet_counts(prism))
                return self.geometry("H", xy, axis, width, height, k, fields)
        if family == "B":
            xy, axis, width, length = rectangle(contour, layout, k, height)
            if min(width, length) <= 0:
                return None
            patch = None
            # Only small upright boxes in the calibrated viewer use the
            # printed plane. Keep the original floor and centre checks.
            if self.floor_factor is not None and length <= 50. and length < height:
                above = self.printed_floor["distance_mm"] - actual*self.floor_factor[region]
                if np.median(np.abs(above[ring])) <= 7.:
                    patch = small_box_top(local, valid, core, min(dims), above)
                if patch and patch[0] > length:
                    if diagnostics is not None:
                        diagnostics.update(original_mm=float(height), patch_px=patch[1])
                    height = patch[0]
                    xy, axis, width, length = rectangle(contour, layout, k, height)
                else:
                    patch = None
            pose = "lying_cuboid" if length > height else "upright_cuboid"
            fields = dict(width_mm=round(width, 1), length_mm=round(length, 1), pose_kind=pose)
            result = self.geometry("B", xy, axis, width, height, k, fields)
            if patch:
                result.update(measurement="printed_plane", top_pixel_count=patch[1])
            return result
        # The raised plateau excludes lower edge pixels on the hexagonal cap.
        height = np.percentile(heights, 75)
        fit = upright_hex(contour, layout, k, height)
        if fit is not None:
            xy, axis, width = fit
            fields = dict(span_mm=round(width*2/np.sqrt(3), 1), span_kind="long diagonal",
                          pose_kind="upright_hexagonal_prism")
            return self.geometry("H", xy, axis, width, height, k, fields)
        return None

    def geometry(self, family, xy, axis, width, height, k, fields):
        layout = self.layout
        foot = (np.r_[xy, layout.z]-layout.cam) @ layout.rot
        middle = np.r_[xy, layout.z+height/2]
        delta = np.r_[axis, 0.]*width/2
        line = project((np.array([middle-delta, middle+delta])-layout.cam) @ layout.rot, k)
        du, dv = line[1]-line[0]
        return {**fields, "class": family, "metric_valid": True, "height_valid": True,
                "height_mm": round(float(height), 1), "ground_center_camera_mm": foot.tolist(),
                "grasp_line_px": line.round(1).tolist(),
                "grasp_image_angle_deg": round(float(np.rad2deg(np.arctan2(dv, du)) % 180), 1),
                "measurement": "mat_reference"}

    def update(self, observations, depth, k, rect, occupied, exclusion, depth_stamp, status, image=None,
               *, object_only=False):
        # Preserve the original round-cap fitter, including its depth rejection.
        rounds = [entry for entry in observations if entry[0]["class"] == "C"]
        super().update(rounds, depth, k, rect, occupied, exclusion, depth_stamp, status, image,
                       object_only=object_only)
        previous, self.parts = self.parts, []
        for obj, _, mask in observations:
            if obj["class"] == "C":
                if self.samples and depth is not None and self.reference(k):
                    track = next((t for t in self.tracks if t.matches(obj)), None)
                    if track is not None:
                        filtered, _ = track.filtered_depth(depth, depth_stamp)
                        self.preview_profile(obj, mask, filtered, image, k, occupied)
                continue
            obj["height_valid"] = False
            if ("mask_centroid_px" not in obj or depth is None or not self.reference(k)):
                obj["reason"] = "check empty mat and camera"
                continue
            # YOLO can return B and H on the same silhouette. Track that
            # pair by its geometry despite changes in rank. Preserve the
            # original labels and never merge different physical detections.
            conflict = (self.facet_ids and self.layout.paper is not None
                        and {obj["class"], *obj.get("also_detected_as", ())} == {"B", "H"})
            key = {**obj, "class": "B/H"} if conflict else obj
            index = next((i for i, t in enumerate(previous) if t.matches(key)), None)
            track = new_height_track(key, rect) if index is None else previous.pop(index)
            self.parts.append(track)
            filtered, _ = track.filtered_depth(depth, depth_stamp)
            if filtered is None:
                obj["reason"] = "hold still"
                continue
            if conflict:
                obj["reason"] = "check box vs lying prism"
                self.preview_profile(obj, mask, filtered, image, k, occupied, conflict=True)
                continue
            result = self.fit(obj, mask, filtered, image, k, occupied)
            if not result:
                track.identity_history.clear()
                obj["reason"] = "check contour and reference"
                self.preview_profile(obj, mask, filtered, image, k, occupied)
                continue
            obj["yolo_class"] = obj["class"]
            obj.update(result)
            obj.pop("reason", None)
            if depth_stamp > track.identity_stamp:
                obj["identity"] = preview_identity(obj, track.identity_history)
                track.identity_stamp = depth_stamp
            self.preview_profile(obj, mask, filtered, image, k, occupied)

    def preview_profile(self, obj, mask, depth, image, k, occupied, *, conflict=False):
        if (not self.samples or depth is None or image is None or "mask_centroid_px" not in obj
                or (obj.get("also_detected_as") and not conflict)):
            return
        z = np.where((depth > 0) & (self.ref > 0),
                     (self.ref-depth*1000.)*self.factor, np.nan)
        x, y, w, h = cv2.boundingRect(mask)
        region = np.s_[max(0, y-30):y+h+30, max(0, x-30):x+w+30]
        ring = cv2.dilate(mask[region], np.ones((53, 53), np.uint8)) != 0
        ring &= cv2.dilate(occupied[region], np.ones((33, 33), np.uint8)) == 0
        ring &= np.isfinite(z[region])
        if ring.sum() < 100:
            return
        needs_outline = (self.facet_ids and obj["class"] in ("B", "H", "C")
                         and (not obj.get("height_valid") or
                              (obj["class"] == "C" and not obj.get("metric_valid"))))
        if np.median(np.abs(z[region][ring])) > 7.:
            # Leave the measured fit rejected. The independent local check
            # uses the current floor. Try the colour outline independently
            # if the measured flanks cannot identify a prism.
            if needs_outline and not conflict:
                observed = self.layout.cam[2]-self.layout.z-depth[region]*1000.*self.factor[region]
                bias = float(np.median(observed[ring]))
                yolo = obj.get("yolo_class", obj["class"])
                prism = check_facets(image, depth, mask, self.layout, k, bias, preview_outline=yolo == "H")
                candidate = facet_profile(prism, self.layout, self.samples, yolo)
                if candidate:
                    obj["profile_estimate"] = candidate
                else:
                    self.rgb_preview(obj, mask, depth, image, k, bias)
            return
        local_height = z-np.median(z[region][ring])
        estimate = match_surface(mask, local_height, self.layout, k)
        if self.facet_ids and self.layout.paper is not None and (conflict or obj["class"] == "B"):
            if estimate is None:
                estimate = paper_prism(mask, image, local_height, self.layout, k, self.samples)
            if conflict:
                if estimate and estimate["model"][0] in ("B", "H"):
                    obj["profile_estimate"] = dict(estimate, yolo_candidates=["B", "H"])
                return
        if estimate is None:
            # Only for the outline estimate. Use actual readings in this
            # exposure if the temporal median dropped intermittent pixels.
            current = getattr(self.reader, "depth", None)
            if current is not None:
                extra = (mask != 0) & (depth == 0) & (current > 0) & (self.ref > 0)
                z[extra] = (self.ref[extra]-current[extra]*1000.)*self.factor[extra]
            estimate = white_profile(obj["class"], mask, image, z, occupied,
                                     self.layout, k, self.samples)
        if estimate and "candidates" in estimate:
            obj["profile_candidates"] = estimate["candidates"]
            return
        if estimate is not None:
            obj["profile_estimate"] = estimate
        elif needs_outline:
            observed = self.layout.cam[2]-self.layout.z-depth[region]*1000.*self.factor[region]
            self.rgb_preview(obj, mask, depth, image, k, float(np.median(observed[ring])))

    def rgb_preview(self, obj, mask, depth, image, k, bias):
        heights = np.where(depth > 0, self.layout.cam[2]-self.layout.z-depth*1000.*self.factor-bias, np.nan)
        proposal = rgb_prism_profile(obj.get("yolo_class", obj["class"]), mask, image, heights,
                                     self.layout, k, self.samples)
        if proposal:
            key = "profile_estimate" if proposal["model"] else "rgb_proposal"
            obj[key] = proposal
