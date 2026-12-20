"""Rank known cuboids in a single D435i sheet using calibrated image geometry.

Input is an RGB + board-relative height crop from prepare.rgbd. Candidate
dimensions are catalogue references, not physical measurements. The caller
decides the shape family. A cylinder or prism can also have a best box fit.
No training images, capture names or fitted annotation polygons are read.

The fixed sheet calibration gives ~0.68 mm per half pixel at board level.
White depth underestimates justified weighting height error by 1/20 versus
1/3 on black, using the median of the eroded interior (5 px rim removed).
Multiple thresholds and weights were checked on these development captures.
If the input is a box, its nominal size matched 1,918/1,920 recorded frames
(64/64 placement majorities). This is not an independent hardware test.
"""

import cv2
import numpy as np

from annotate import D, K, M, U, V, normal, size
from prepare import SHEETS, region
from recording import MASKS


def _poses():
    for key, edges in size.items():
        if not key.startswith('box'):
            continue
        for h in sorted(set(edges)):
            face = list(edges)
            face.remove(h)
            yield key, h, sorted(face)


_POSES = tuple(_poses())
_HEIGHT = np.array([p[1] for p in _POSES], dtype=float)[:, None]
_FACE = np.array([p[2] for p in _POSES], dtype=float)
_SCALE = (D - _HEIGHT) / D
_BASIS = np.column_stack([U, V])
_HALF_PIXEL = 0.5 * D / np.mean([K[0, 0], K[1, 1]])
_OPEN = np.ones((5, 5), 'u1')
_ERODE = np.ones((11, 11), 'u1')


def _contour(gray, zone):
    area = region(MASKS[zone], zone)
    binary = ((gray < 93) | (gray > 214)).astype('u1') & area
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN)
    count, ids, stats, _ = cv2.connectedComponentsWithStats(clean)
    if count < 2:
        return None
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    if stats[largest, cv2.CC_STAT_AREA] < 210:
        return None
    hit = ids == largest
    bright = np.median(gray[hit]) > 145
    if bright:
        # On white parts the illuminated face stands out against the darker
        # sides. Adapt to exposure rather than following a single white level.
        threshold = (np.percentile(gray[hit], 85) + 192.) / 2
        binary = (gray > threshold).astype('u1') & area
        front = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN)
        if (hit & (front > 0)).sum() < 210:
            return None
    else:
        # Dark tops and sides form one connected silhouette.
        front = hit.astype('u1')
    contours = cv2.findContours(front, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))[:, 0]
    if len(hull) < 3:
        return None
    return hull, bool(bright)


def _project(hull, zone):
    # Intersections with the board, in an orthonormal basis whose origin is
    # the foot of the camera's perpendicular to the board.
    uv = hull + np.asarray(SHEETS[zone][:2])
    rays = np.column_stack([uv, np.ones(len(uv))]) @ M.T
    points = (rays @ _BASIS) * (-D / (rays @ normal))[:, None]
    points = points.astype('f')
    _, (width, length), angle = cv2.minAreaRect(points)
    if min(width, length) < 1:
        return None
    rectangularity = cv2.contourArea(points) / (width * length)
    theta = np.radians(angle)
    c, s = np.cos(theta), np.sin(theta)
    uv_board = points @ np.array([[c, -s], [s, c]])
    lo = uv_board.min(0) - _HALF_PIXEL
    hi = uv_board.max(0) + _HALF_PIXEL
    return lo, hi, float(np.clip(rectangularity, 0, 1))


def rank_boxes(frame, zone):
    """Return scores for box1..box6, or None if no usable foreground.

    Lower scores indicate better agreement. Scores depend on the camera
    calibration and appearance of this workcell. They are not probabilities,
    motion tolerances or a test that the object is necessarily a cuboid.
    """
    if zone not in SHEETS:
        raise ValueError('Expected sheet 2 or 4')
    x, y, r, b = SHEETS[zone]
    if frame.shape != (b-y, r-x, 4) or frame.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB + relative height for one sheet')
    gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
    result = _contour(gray, zone)
    if result is None:
        return None
    hull, bright = result
    rect = _project(hull, zone)
    if rect is None:
        return None
    lo, hi, rectangularity = rect
    # A point at height h moves radially by D/(D-h) on the board image.
    # Invert this for each height. For a whole silhouette only the farther
    # extreme on each side of the origin is displaced by the upper face.
    if bright:
        edges = (hi-lo) * _SCALE
    else:
        edges = np.minimum(hi, hi*_SCALE) - np.maximum(lo, lo*_SCALE)
    residual = np.sort(edges, axis=1) - _FACE
    cost_sq = np.sum(residual**2, axis=1)
    interior = cv2.fillConvexPoly(np.zeros_like(gray), hull, 1)
    interior = cv2.erode(interior, _ERODE)
    z = frame[:, :, 3]
    samples = z[(interior > 0) & (z > 0) & (z < 255)]
    measured = None
    if samples.size >= 20:
        measured = float(np.median(samples) * (120. / 255.))
        # White plastic yields frequent depth underestimates in this camera.
        # These weights were explored on existing development recordings.
        weight = 1 / 20 if bright else 1 / 3
        cost_sq += (weight * (measured - _HEIGHT[:, 0]))**2
    costs = {}
    for (key, _, _), loss in zip(_POSES, np.sqrt(cost_sq)):
        costs[key] = min(float(loss), costs.get(key, float('inf')))
    best = min(costs, key=costs.get)
    return dict(key=best, costs=costs, rectangularity=rectangularity,
                bright=bright, interior_height_mm=measured)
