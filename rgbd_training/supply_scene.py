"""Offline D435i printed-sheet renderer in calibrated colour-camera coordinates.

The camera model and the blank paper image are measured. Lighting, reflectance
and stereo artefacts are random approximations. The renderer never reads object
captures or model predictions. Geometry, ray distances and heights use mm.
"""
from functools import lru_cache

import cv2
import numpy as np

from annotate import D, K, M, U, V, normal, size
from prepare import SHEETS, region
from recording import MASKS, QUADS, REF, SAMPLES


def catalogue():
    """Boxes use width, length and vertical height. Other entries use the original pair."""
    entries = []
    for key, kind, _ in SAMPLES:
        if key not in size:
            continue
        dims = size[key]
        entries.append((key, "upright", dims))
        if kind == "H":
            entries.append((key, "_side", dims))
        if kind == "B":
            a, b, h = dims
            entries.append((key, "_side", (b, h, a)))
            if a != b:
                entries.append((key, "_other", (a, h, b)))
    return entries


_DIMS = {(key, pose): dims for key, pose, dims in catalogue()}
_KIND = {key: kind for key, kind, _ in SAMPLES}
with np.load(REF, allow_pickle=False) as _data:
    _EMPTY = _data["empty_bgr"][:, :, ::-1].copy()
_PLANE = np.stack([U, V])
_ORIGIN = -D*normal
_CROSS = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@lru_cache(maxsize=2)
def _sheet(zone):
    x, y, x1, y1 = SHEETS[zone]
    yy, xx = np.mgrid[y:y1, x:x1]
    rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ M.T
    paper = region(_EMPTY, zone).astype("f")
    valid = region(MASKS[zone], zone).astype(bool)
    quad = QUADS[(2, 4).index(zone)].astype(float)
    # Inward edge equations in pixel coordinates, with 3 px clearance.
    edges = np.roll(quad, -1, axis=0)-quad
    n = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    border = np.column_stack((n, -(n*quad).sum(axis=1)-3.))
    cones = border @ K
    return np.array([x, y]), rays, paper, valid, cones


@lru_cache(maxsize=26)
def _solid(key, pose):
    # All points are relative to the centre of the footprint.
    dims = _DIMS[key, pose]
    kind = _KIND[key]
    if kind == "B":
        a, b, h = dims
        xy = np.array([[-a,-b], [a,-b], [a,b], [-a,b]], float)/2
        n = np.eye(3)
        limits = np.array([a,b,h], float)/2
    else:
        width, h = dims
        k = 6 if kind == "H" else 64
        angles = 2*np.pi*np.arange(k)/k
        # The outer polygon is used for bounds and shadow only on cylinders.
        xy = np.stack([np.cos(angles), np.sin(angles)], axis=1)*(width/2/np.cos(np.pi/k))
        phi = np.pi/6 + np.arange(3)*np.pi/3
        n = np.vstack([np.column_stack((np.cos(phi),np.sin(phi),np.zeros(3))), [0,0,1]])
        limits = np.array([width,width,width,h], float)/2
    vertices = np.vstack([np.column_stack((xy,np.full(len(xy),z))) for z in (0,h)])
    if pose == "_side" and kind == "H":
        vertices = vertices[:, [0,2,1]]
        vertices[:, 1] -= h/2
        vertices[:, 2] += width/2
        n = n[:, [0,2,1]]
        h = width
    return vertices, n, limits, h


def _placement(offsets, cones, rng):
    # For every edge, shrink the feasible contact area by the most extreme
    # projected vertex. This also accounts for a top face moving outwards.
    a = cones @ _PLANE.T
    b = -(cones @ _ORIGIN) - (cones @ offsets.T).min(axis=1)
    mat = np.stack([a, np.roll(a,-1,axis=0)],axis=1)
    rhs = np.stack([b, np.roll(b,-1)],axis=1)
    corners = np.linalg.solve(mat, rhs[..., None])[..., 0]
    if np.any(corners @ a.T < b - 1e-5):
        raise ValueError("Projected object cannot fit in this sheet")
    # Sample the convex quad uniformly by choosing a triangle by area.
    u, v, w = corners[1:]-corners[0]
    cross = lambda p, q: abs(p[0]*q[1]-p[1]*q[0])
    p = cross(u,v)
    r = u if rng.random()*(p+cross(v,w)) < p else w
    s, t = rng.random(2)
    if s+t > 1:
        s, t = 1-s, 1-t
    return _ORIGIN + (corners[0]+s*r+t*v) @ _PLANE


def _project(points, offset):
    uvw = points @ K.T
    return uvw[..., :2]/uvw[..., 2:]-offset


def _trace(rays, basis, center, n, limits, h, radius):
    """Compute first positive ray intersections and camera-facing normals."""
    if radius is not None:
        # Exact cylinder barrel quadratic and finite cap interval.
        p = center @ basis[:2].T
        d = rays @ basis[:2].T
        a = (d*d).sum(1)
        b = d @ p
        c = p @ p - radius**2
        dis = b*b-a*c
        valid = dis >= 0
        root = np.sqrt(np.maximum(dis, 0))
        a = np.maximum(a, 1e-18)
        front, rear = (b-root)/a, (b+root)/a
        parallel = a <= 1e-18
        if c <= 0:
            rear[parallel] = np.inf
        nz = rays @ normal
        cap = (h-D)/nz
        t = np.maximum(front, cap)
        valid &= (t <= np.minimum(rear,-D/nz))
        normals = (d[valid]*t[valid,None]-p) @ basis[:2]/radius
        normals[cap[valid] >= front[valid]] = normal
    else:
        # Intersect three box slabs or four regular prism slabs.
        axes = n @ basis
        directions = rays @ axes.T
        origin = center @ axes.T
        with np.errstate(divide="ignore"):
            left = (origin-limits)/directions
            right = (origin+limits)/directions
        enter = np.minimum(left,right)
        t = enter.max(axis=1)
        valid = t <= np.maximum(left,right).min(axis=1)
        face = enter[valid].argmax(axis=1)
        sense = np.sign(directions[valid][np.arange(len(face)),face])
        normals = -sense[:,None]*axes[face]
    heights = D + t[valid]*(rays[valid] @ normal)
    return valid, heights.clip(0,h).astype("f"), normals


def _depth(clean, mask, white, rng):
    # Spatially correlated depth offsets plus independent noise, missing
    # returns and foreground/background mixing near discontinuities.
    h, w = mask.shape
    bias = rng.uniform(-5., 2.) if not white else rng.uniform(-13., 2.)
    miss = rng.uniform(.005, .08) if not white else rng.uniform(.03, .25)
    if white and rng.random() < .2:
        bias -= rng.uniform(8., 25.)
    edges = cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_GRADIENT, _CROSS).astype(bool)
    noise = rng.standard_normal((h,w), dtype="f")*rng.uniform(.9, 3.)
    coarse = rng.standard_normal((15,22), dtype="f")*rng.uniform(1., 4.)
    offset = cv2.resize(coarse,(w,h),interpolation=cv2.INTER_CUBIC)
    smooth = cv2.GaussianBlur(clean,(5,5),rng.uniform(.6,1.4))
    noisy = np.where(edges, smooth, clean) + noise + offset*.5
    noisy[mask] += bias+.5*offset[mask]
    holes = rng.random((h,w),dtype="f") < (miss*mask+.25*edges)
    gaps = cv2.resize(rng.random((20,31),dtype="f"),(w,h),interpolation=cv2.INTER_NEAREST)
    noisy[holes | (mask & (gaps < miss*.3))] = 0
    return np.rint(np.clip(noisy,0,120)*(255./120)).astype("u1"), bias, miss


def render(zone, key, pose, color, yaw, rng, light):
    """Return RGB+height uint8, ideal mask, ideal height in mm and metadata.

    Yaw is in degrees from board U toward V. A lying prism's long axis
    follows the second footprint axis. Illumination angles refer to the
    direction from the board toward the source. All random draws use rng.
    """
    if zone not in (2,4) or color not in ("black","white"):
        raise ValueError("Expected zone 2/4 and black/white")
    offset, rays, paper, valid, cones = _sheet(zone)
    theta, az, el = np.deg2rad([yaw, light["azimuth"], light["elevation"]])
    a = U*np.cos(theta) + V*np.sin(theta)
    b = V*np.cos(theta) - U*np.sin(theta)
    basis = np.stack([a,b,normal])
    vertices, n, limits, h = _solid(key, pose)
    offsets = vertices @ basis
    foot = _placement(offsets, cones, rng)
    center = foot + normal*h/2
    points = foot+offsets
    uv = _project(points, offset)
    x0,y0 = np.floor(uv.min(axis=0)).astype(int)-1
    x1,y1 = np.ceil(uv.max(axis=0)).astype(int)+2
    roi = np.s_[y0:y1, x0:x1]
    radius = _DIMS[key,pose][0]/2 if _KIND[key]=="C" else None
    hit, heights, normals = _trace(rays[roi].reshape(-1,3), basis, center, n, limits, h, radius)
    mask = np.zeros_like(valid)
    mask[roi] = hit.reshape(y1-y0, x1-x0)
    if not hit.any() or (mask & ~valid).any():
        raise RuntimeError("Invalid ray coverage")
    clean = np.zeros(mask.shape,"f")
    clean[mask] = heights
    source = (U*np.cos(az)+V*np.sin(az))*np.cos(el) + normal*np.sin(el)
    if source @ normal <= 0:
        raise ValueError("Light elevation must be above the plane")
    # Cast each vertex back to the sheet along the direction of illumination.
    shadow_points = points - np.outer(vertices[:, 2]/(source@normal),source)
    outline = _project(shadow_points, offset)
    hull = cv2.convexHull(np.rint(outline*16).astype("i"))
    shadow = cv2.fillConvexPoly(np.zeros_like(clean),hull,1.,shift=4)
    shadow = cv2.GaussianBlur(shadow,(0,0),rng.uniform(2.,5.))
    background = paper*(1-light["shadow"]*shadow[:,:,None])
    # Diffuse fill from the ceiling preserves the difference between a lit
    # cap and a light-coloured side even with grazing directional light.
    white = color=="white"
    ndotl = np.maximum(0., normals @ source)
    upward = np.maximum(0., normals @ normal)
    if white:
        luminance = rng.uniform(156.,170.)+65.*upward+30.*ndotl
        tint = np.array([2.,1.,-3.])
    else:
        luminance = rng.uniform(33.,50.)+6.*upward+14.*ndotl
        tint = np.array([2.,0.,0.])
    albedo = (luminance[:,None]+tint+rng.normal(0,2.,3)).astype("f")
    # Fourfold subpixel silhouette, centre-ray heights and nearest visible
    # surface colour along the subpixel boundary.
    shape = mask[roi].shape
    alpha = np.zeros((shape[0]*4,shape[1]*4),"u1")
    poly = cv2.convexHull(np.rint(((uv-[x0,y0])+.5)*64-8).astype("i"))
    cv2.fillConvexPoly(alpha,poly,255,shift=4)
    alpha = cv2.resize(alpha,shape[::-1],interpolation=cv2.INTER_AREA).astype("f")/255.
    foreground = np.zeros((*shape,3),"f")
    foreground[mask[roi]] = albedo
    fray = (alpha>0) & ~mask[roi]
    foreground[fray] = cv2.dilate(foreground,np.ones((3,3),"u1"))[fray]
    sigma = float(light["blur"])
    premul = cv2.GaussianBlur(foreground*alpha[:,:,None],(5,5),sigma)
    alpha = cv2.GaussianBlur(alpha,(5,5),sigma)
    background[roi] = premul+(1-alpha[:,:,None])*background[roi]
    background *= float(light["exposure"])
    background += rng.standard_normal(background.shape,dtype="f")*rng.uniform(.8,3.)
    frame = np.empty((*mask.shape,4),"u1")
    frame[:,:,:3] = np.rint(background).clip(0,255)
    frame[:,:,3], bias, miss = _depth(clean, mask, white, rng)
    meta = dict(center_px=_project(foot, offset).tolist(), height_mm=float(h),
                depth_bias_mm=float(bias), dropout_probability=float(miss))
    return frame, mask, clean, meta
