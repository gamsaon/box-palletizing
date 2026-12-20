"""Catalogue fits for the four-zone preview only. All distances in mm."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares

from grid_policy import box_faces
from object_identity import MODELS, TOLERANCE_MM

# Keep the first four demonstration IDs and allocate further IDs on demand.
_IDS = {"B1": "OBJ_001", "B3": "OBJ_002", "C4": "OBJ_003", "H1": "OBJ_004"}
_MEASURED = {"B3": (55, 57, 71), "H1": (51, 70)}
SAMPLES = {key: (_IDS.get(key), _MEASURED.get(key, dims))
           for family in MODELS.values() for key, dims in family.items()}
# Operator-measured sample for the temporal viewer, separate from the 13 STL
# models and their IDs. A lying prism rests on one of its rectangular faces.
FIELD_SAMPLES = {"H60x70": (None, (60, 70))}
PREVIEW_SAMPLES = {**SAMPLES, **FIELD_SAMPLES}


@dataclass(frozen=True)
class Pose:
    code: str
    pose: str
    width: float
    length: float
    height: float

    def vertices(self):
        """Local X is the short box edge, cap normal or transverse axis."""
        w, l, h = self.width, self.length, self.height
        if self.code.startswith("B"):
            return np.array([[x, y, z] for x in (-w/2, w/2)
                             for y in (-l/2, l/2) for z in (0., h)])
        n = 6 if self.code.startswith("H") else 32
        phase = np.arange(n)*(2*np.pi/n)
        if self.pose == "upright_hexagonal_prism":
            phase += np.pi/6
        x, y = w/2*np.cos(phase), w/2*np.sin(phase)
        if self.pose.startswith("lying"):
            return np.vstack([np.column_stack((x, np.full(n, v), y+h/2))
                              for v in (-l/2, l/2)])
        return np.vstack([np.column_stack((x, y, np.full(n, v))) for v in (0., h)])

    def surface(self, points, axis, centre):
        if not self.pose.startswith("lying") or self.code.startswith("B"):
            return self.height
        x = np.abs((points-centre) @ axis)
        if self.code.startswith("C"):
            r = self.width/2
            return r + np.sqrt(np.maximum(0., r*r-x*x))
        return np.minimum(self.height, 1.5*self.height-np.sqrt(3.)*x)

    def profile(self, axis, centre, hull, support):
        if self.code.startswith("B"):
            planar = [self.width, self.length]
        elif self.pose == "upright_hexagonal_prism":
            planar = [self.width*np.sqrt(3.)/2]
        elif self.pose == "upright_cylinder":
            planar = [self.width]
        else:
            planar = [self.height, self.length]
        return dict(model=self.code, pose=self.pose, method="surface_model",
                    xy_mm=centre.round(1).tolist(), axis_base=axis.round(7).tolist(),
                    dims_mm=np.round(planar, 1).tolist(), nominal_height_mm=self.height,
                    depth_support_px=int(support), outline=hull.reshape(-1, 2).tolist())


def poses(samples=SAMPLES):
    for key, (_, dims) in samples.items():
        if key.startswith("B"):
            for w, l, h in box_faces(dims):
                pose = "upright_cuboid" if h == max(dims) else "lying_cuboid"
                yield Pose(key, pose, w, l, h)
        elif key.startswith("C"):
            d, length = dims
            yield Pose(key, "upright_cylinder", d, d, length)
            yield Pose(key, "lying_cylinder", d, length, d)
        else:
            flats, length = dims
            span = 2*flats/np.sqrt(3.)
            yield Pose(key, "upright_hexagonal_prism", span, span, length)
            yield Pose(key, "lying_hexagonal_prism", span, length, flats)


CATALOG = [(spec, spec.vertices()) for spec in poses()]
FIELD_POSES = tuple(poses(FIELD_SAMPLES))
_ANGLES = np.arange(36)*(np.pi/18)
_DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def match_surface(mask, height_map, layout, k):
    """Check a silhouette and an independent depth profile across all families."""
    contour = cv2.findNonZero(mask)
    if contour is None or len(contour) < 144:
        return None
    hull = cv2.convexHull(contour)
    if cv2.contourArea(hull) < 144 or len(contour) < .85*cv2.contourArea(hull):
        return None
    centre, size, theta = cv2.minAreaRect(hull)
    if min(size) < 12:
        return None
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    selected = inner & np.isfinite(height_map) & (height_map > 10.)
    if selected.sum() < max(30, .8*inner.sum()):
        return None
    v, u = np.nonzero(selected)
    stride = max(1, len(u)//400)
    uv = np.column_stack((u[::stride], v[::stride]))
    z = height_map[v[::stride], u[::stride]]
    upper = np.percentile(z, 85)
    transform = np.linalg.inv(k).T @ layout.rot.T
    rays = np.column_stack((uv, np.ones(len(uv)))) @ transform
    xyz = layout.cam + rays*((layout.z+z-layout.cam[2])/rays[:, 2])[:, None]
    ray = np.r_[centre, 1.] @ transform
    seed = (layout.cam + ray*((layout.z+upper/2-layout.cam[2])/ray[2]))[:2]
    angle = np.deg2rad(theta)
    unit = np.r_[np.cos(angle), np.sin(angle), 0.] @ transform
    angle = np.arctan2(unit[1], unit[0])
    boundary = (hull.reshape(-1, 2) @ _DIRECTIONS).max(axis=0) + .5
    projection = layout.rot @ k.T
    choices = []
    for spec, vertices in CATALOG:
        if abs(spec.height-upper) > 2*TOLERANCE_MM:
            continue

        def error(params):
            x, y, yaw = params
            c, s = np.cos(yaw), np.sin(yaw)
            points = vertices @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
            proj = (points + ([x, y, layout.z]-layout.cam)) @ projection
            return ((proj[:, :2]/proj[:, 2:]) @ _DIRECTIONS).max(axis=0)-boundary

        # C4 can be wider than its axis is long.
        seeds = [angle] if spec.pose == "upright_cylinder" else [angle, angle+np.pi/2]
        for yaw in seeds:
            initial = [*seed, yaw]
            if np.median(np.abs(error(initial))) > 5.:
                continue
            fit = least_squares(error, initial, loss="soft_l1", max_nfev=12)
            if np.percentile(np.abs(fit.fun), 90) > 2.5:
                continue
            xy = fit.x[:2]
            axis = np.array([np.cos(fit.x[2]), np.sin(fit.x[2])])
            if spec.pose == "upright_cylinder":
                axis = np.array([1., 0.])
            residual = np.abs(spec.surface(xyz[:, :2], axis, xy)-z)
            support = np.count_nonzero(residual <= TOLERANCE_MM)
            if support < .65*len(z):
                continue
            score = np.mean(np.abs(fit.fun)) + np.median(residual)/TOLERANCE_MM
            choices.append((score, spec, axis, xy, support))
    if not choices:
        return None
    choices.sort(key=lambda choice: choice[0])
    score, spec, axis, xy, support = choices[0]
    if any(item != spec and value-score < .15 for value, item, *_ in choices):
        return None
    return spec.profile(axis, xy, hull, support)
