"""Synthetic handling stickers projected onto the visible top of a rendered solid.

No photographs, printed labels or predictions are used. Coordinates are in mm
in the calibrated colour camera frame, matching supply_scene.render.
"""
import cv2
import numpy as np

from annotate import D, K, M, U, V, normal
from prepare import SHEETS


_PAPER = {'white': (236, 235, 231), 'outline': (242, 241, 235),
          'yellow': (241, 199, 64), 'blue': (42, 108, 185)}
_N = 96
_SRC = np.array([[-.5, -.5], [_N-.5, -.5], [_N-.5, _N-.5], [-.5, _N-.5]], 'f')
_CORNERS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def _print(style, rng):
    """Original rounded label, high-contrast simple marks for a ~20 px print."""
    scale = rng.uniform(.90, 1.05)
    bg = np.asarray(_PAPER[style]) * scale + rng.normal(0., 3., 3)
    fg = (236., 239., 247.) if style == 'blue' else (38., 38., 45.)
    rgba = np.empty((_N, _N, 4), 'f')
    rgba[:, :, :3] = bg
    rgba[:, :, 3] = 0
    radius = int(rng.integers(7, 16))
    # Rounded rectangle with a narrow margin for the dark border.
    for x in (radius, 95-radius):
        for y in (radius, 95-radius):
            cv2.circle(rgba, (x,y), radius, (*bg, 1.), -1)
    cv2.rectangle(rgba, (radius,0), (95-radius,95), (*bg,1.), -1)
    cv2.rectangle(rgba, (0,radius), (95,95-radius), (*bg,1.), -1)
    pen = (*fg, 1.)
    if style == 'outline' or rng.random() < .65:
        cv2.rectangle(rgba, (9,9), (86,86), pen, int(rng.integers(2,5)))
    variant = 0 if style == 'outline' else int(rng.integers(0, 4))
    if variant == 0:
        word = ('N', 'H', 'F', 'UP')[int(rng.integers(4))]
        font = cv2.FONT_HERSHEY_SIMPLEX
        w = cv2.getTextSize(word, font, 1.15, 3)[0][0]
        cv2.putText(rgba, word, ((96-w)//2,46), font, 1.15, pen, 3)
        for y in (57, 66, 73):
            cv2.line(rgba, (21,y), (int(rng.integers(53,77)),y), pen, 3)
    elif variant == 1:
        for x in (31, 65):
            cv2.arrowedLine(rgba, (x,66), (x,23), pen, 6, tipLength=.34)
        cv2.line(rgba, (17,75), (79,75), pen, 5)
    elif variant == 2:
        glass = np.array([[25,20],[71,20],[67,43],[48,56],[29,43]], 'i')
        cv2.fillConvexPoly(rgba, glass, pen)
        cv2.line(rgba, (48,50), (48,74), pen, 6)
        cv2.line(rgba, (30,74), (66,74), pen, 5)
    else:
        cv2.fillConvexPoly(rgba, np.array([[48,15],[81,75],[15,75]], 'i'), pen)
        cv2.line(rgba, (48,36), (48,53), (*bg,1.), 5)
        cv2.circle(rgba, (48,64), 3, (*bg,1.), -1)
    rgba[:, :, :3] *= rgba[:, :, 3:4]
    return rgba


def _layout(label, requested, rng):
    """Fit a rotated square with clearance, allowing placement near either end."""
    key, pose = label['key'], label['pose']
    dims = label['dims_mm']
    phi = rng.integers(4)*np.pi/2 + rng.uniform(-.085, .085)
    c, s = np.cos(phi), np.sin(phi)
    axes = np.array([[c,s],[-s,c]])
    if key.startswith('box') or pose == '_side':
        # A resting hexagonal prism presents a single upper facet, not the
        # entire width across opposite vertices. Its longer axis follows V.
        a,b = dims[:2]
        if key.startswith('hex'):
            a /= np.sqrt(3.)
        room = np.array([a,b],float)*.5 - .75
        span = abs(c)+abs(s)
        half = min(requested*.5, room.min()/span)
        slack = np.maximum(room-half*span, 0)
        along = int(np.argmax(slack))
        offset = rng.uniform(-.65,.65,2)
        if rng.random() < .65:
            offset[along] = rng.choice((-1.,1.))*rng.uniform(.68,1.)
        offset *= slack
    else:
        # Circle or inscribed circle of an upright hexagon. All four corners
        # remain inside even at the largest displacement.
        radius = dims[0]*.5-.75
        half = min(requested*.5, radius/np.sqrt(2.))
        angle = rng.uniform(0.,2*np.pi)
        offset = np.array([np.cos(angle),np.sin(angle)]) * (
            max(radius-np.sqrt(2.)*half, 0.)*np.sqrt(rng.random()))
    return offset + half*(_CORNERS @ axes)


def apply_sticker(frame, mask, clean, meta, label, yaw, rng, style, size_mm):
    """Paint RGB in place and return the affected boolean mask. Depth stays intact.

    The first four arguments are render outputs, label is a collect_scenes.plan
    entry, yaw is in degrees and size_mm is the requested square side length.
    The size is reduced if needed for the available upward-facing surface.
    """
    if style not in _PAPER or not np.isfinite(size_mm) or size_mm <= 0:
        raise ValueError('Expected white, outline, yellow or blue and a positive size in mm')
    origin = np.asarray(SHEETS[label['zone']][:2])
    ray = M @ np.r_[origin+meta['center_px'], 1.]
    height = meta['height_mm']
    top = (-D/(ray @ normal))*ray + height*normal
    theta = np.deg2rad(yaw)
    c, s = np.cos(theta), np.sin(theta)
    basis = np.stack((c*U+s*V,c*V-s*U))
    xyz = top + _layout(label, size_mm, rng) @ basis
    projected = xyz @ K.T
    uv = projected[:,:2] / projected[:,2:3] - origin

    # Project at twice camera resolution, then integrate pixels and apply a
    # finite point spread to both the printed ink and the coverage channel.
    x,y = np.maximum(np.floor(uv.min(0)).astype(int)-3, 0)
    r,b = np.minimum(np.ceil(uv.max(0)).astype(int)+4, mask.shape[::-1])
    roi = np.s_[y:b,x:r]
    dst = ((uv-[x,y]+.5)*2-.5).astype('f')
    transform = cv2.getPerspectiveTransform(_SRC,dst)
    stamp = cv2.warpPerspective(_print(style,rng),transform,(2*(r-x),2*(b-y)))
    stamp = cv2.resize(stamp,(r-x,b-y),interpolation=cv2.INTER_AREA)
    stamp = cv2.GaussianBlur(stamp,(5,5),rng.uniform(.36,.75))
    inside = mask[roi] & (np.abs(clean[roi]-height) < .01) & (stamp[:,:,3] > .015)
    painted = np.zeros(mask.shape, bool)
    painted[roi] = inside
    alpha = stamp[inside,3:4]
    rgb = frame[roi][:,:,:3]
    noise = rng.normal(0.,rng.uniform(.7,2.6),(len(alpha),3))
    rgb[inside] = np.rint(stamp[inside,:3]+rgb[inside]*(1-alpha)+noise*alpha).clip(0,255)
    return painted
