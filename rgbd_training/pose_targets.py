"""Auxiliary pose regression for unwarped, detector-centred RGB-D crops.

The input remains the ordinary normalized view, without rotation, flip, scale
or centre jitter. Training labels below must never be appended to that view.
Units are original camera pixels, degrees and millimetres in the D435i colour
optical frame. These are object centre estimates, not robot grasp commands.
"""
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from annotate import D, K, M, normal, size
from prepare import SHEETS

WIDTH = 5
PIXELS = 4.
HEIGHT_OFFSET = 70.
HEIGHT_SCALE = 30.
RUNS = Path(__file__).resolve().parent / 'runs'
# Labels: scaled du,dv,height,cos(k*yaw),sin(k*yaw), symmetry k (0 for
# cylinders), full-image detector u,v, valid-height flag, valid-XYZ flag.
# Last two flags separate real nominal heights from synthetic ground truth.


def symmetry(key, side):
    if key.startswith('cyl'):
        return 0
    if not side:
        if key.startswith('hex'):
            return 6
        if size[key][0] == size[key][1]:
            return 4
    return 2


def _xyz(uv, elevation):
    """Intersect colour-camera rays with a plane above the measured empty mat."""
    rays = np.column_stack((uv, np.ones(len(uv)))) @ M.T
    return rays * ((elevation-D)/(rays @ normal))[:, None]


def _pixels(xyz):
    p = xyz @ K.T
    return p[:, :2] / p[:, 2:]


def _offset(zones):
    return np.asarray([SHEETS[int(z)][:2] for z in zones], dtype=float).reshape(-1, 2)


def simulated(centers, labels, feet, yaw, present=None):
    """Make N×10 labels from renderer metadata. Both input pixel arrays are sheet-local."""
    n = len(labels)
    xy = _offset(r['zone'] for r in labels)
    det = np.asarray(centers) + xy
    heights = np.array([r['height_mm'] for r in labels], dtype=float)
    k = np.array([symmetry(r['key'], r['pose'] != 'upright') for r in labels])
    origin = _xyz(np.asarray(feet)+xy, 0.)
    mid = origin + normal * (heights[:, None]/2.)
    angle = np.deg2rad(np.asarray(yaw)*k)
    valid = np.ones(n) if present is None else np.asarray(present).astype(float)
    result = np.column_stack(((_pixels(mid)-det)/PIXELS,
                              (heights-HEIGHT_OFFSET)/HEIGHT_SCALE,
                              np.cos(angle), np.sin(angle), k, det, valid, valid))
    if result.shape != (n, 10) or not np.isfinite(result).all():
        raise ValueError('Invalid synthetic pose labels')
    return result.astype('f')


def build(d):
    """Match hour_data.Dataset row order: real bursts, prior files, one-hour batches."""
    root = RUNS/'scene_hour'
    labels = json.loads((root/'settings.json').read_text())['labels']
    prior = RUNS/'supply_scene/data'
    earlier = json.loads((prior/'manifest.json').read_text())['rows']
    result = np.zeros((d.n, 10), 'f')
    start = 0
    for r in d.rows:
        sl = slice(start, start+30)
        dimensions = size[r['key']]
        side = r['pose'] != 'upright'
        # Without verified side labels the vertical edge can be ambiguous.
        if not (side and r['key'].startswith('box') and dimensions[0]!=dimensions[1]):
            height = dimensions[0] if side else dimensions[-1]
            result[sl, 2] = (height-HEIGHT_OFFSET)/HEIGHT_SCALE
            result[sl, 8] = d.present[sl]
        result[sl, 6:8] = d.centers[sl]+SHEETS[r['zone']][:2]
        start += 30
    if start != 3120:
        raise ValueError('Unexpected real burst count')
    order = []
    def append(path, items, cycle=None):
        nonlocal start
        sl = slice(start,start+len(items))
        with np.load(path,allow_pickle=False) as a:
            if cycle is not None:
                if int(a['cycle'])!=cycle or a['names'].tolist()!=[r['name'] for r in items]:
                    raise ValueError(f'Pose sample order changed in {path}')
            result[sl] = simulated(d.centers[sl],items,a['center_px'],a['yaw'],d.present[sl])
        order.extend((r['key'],r['pose'] != 'upright') for r in items)
        start = sl.stop
    for row in earlier:
        append(prior/row['file'], [row]*row['n'])
    if start != 3120+6240 or (d.n-start)%len(labels):
        raise ValueError('Unexpected prior/random split')
    for i in range((d.n-start)//len(labels)):
        append(root/'batches'/f'{i:04d}.npz',labels,i)
    if start != d.n or not np.isfinite(result).all():
        raise ValueError('Dataset length or coordinates invalid')
    if hasattr(d,'keys') and hasattr(d,'target'):
        idx = d.target[3120:]
        if not np.array_equal(np.asarray(d.keys)[idx[:,0]],[key for key,_ in order]) or not np.array_equal(
                idx[:,2],[side for _,side in order]):
            raise ValueError('Pose order differs from classification labels')
    return result


def loss(pred, target):
    """Return one scalar. Real images never supervise XY or yaw."""
    p, t = pred.float(), target.float()
    xy, height = t[:,9],t[:,8]
    rotation = xy * (t[:,5]>0)
    def masked(value, mask):
        return (value*mask).sum() / mask.sum().clamp_min(1.)
    residual = F.smooth_l1_loss(p[:,:3],t[:,:3],reduction='none',beta=.5)
    phase = (p[:,3:5]-t[:,3:5]).square().sum(1)
    return (masked(residual[:,:2].mean(1), xy) + masked(residual[:,2],height)
            + .5*masked(phase,rotation))


def _numpy(x):
    if torch.is_tensor(x):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def _estimate(pred, det):
    p = _numpy(pred)
    uv = det + p[:,:2]*PIXELS
    h = p[:,2]*HEIGHT_SCALE+HEIGHT_OFFSET
    return uv, h, _xyz(uv,h/2)


def decode(pred, centers, zones, keys, sides):
    """Decode a batch using predicted catalogue keys and predicted side booleans.

    centers are detected (u,v) coordinates in the original sheet crops.
    Return full-image pixels, colour-frame XYZ, height above mat, and yaw
    (degrees from the mat U axis towards V, modulo symmetry). Cylinders
    and undefined yaw vectors return NaN for yaw; no orientation is implied.
    """
    p = _numpy(pred)
    det = _numpy(centers)+_offset(zones)
    k = np.asarray([symmetry(key,bool(side)) for key,side in zip(keys,sides)])
    if p.shape != (len(k),WIDTH) or det.shape != (len(k),2):
        raise ValueError('Supply one prediction, centre, zone, key and side flag per object')
    uv,h,xyz = _estimate(p,det)
    phase = np.degrees(np.arctan2(p[:,4],p[:,3]))%360.
    valid = (k>0) & (np.linalg.norm(p[:,3:5],axis=1)>0)
    yaw = np.divide(phase,k,out=np.full(len(k),np.nan),where=valid)
    return dict(center_px=uv,center_mm=xyz,height_mm=h,yaw_deg=yaw,symmetry=k)


def _stats(values):
    if not len(values):
        return dict(n=0, mean=None, median=None, p95=None, max=None)
    if not np.isfinite(values).all():
        raise FloatingPointError('Non-finite pose output')
    mid, p95 = np.percentile(values,[50,95])
    return dict(n=len(values),mean=float(np.mean(values)),median=float(mid),
                p95=float(p95),max=float(np.max(values)))


def metrics(pred, target):
    """Report absolute errors. Yaw uses true symmetry to isolate the regression head."""
    t,p = _numpy(target),_numpy(pred)
    if t.ndim!=2 or t.shape[1]!=10 or p.shape!=(len(t),WIDTH):
        raise ValueError('Expected N×5 pose outputs and N×10 labels')
    xy = t[:,9]>0
    real = (t[:,8]>0)&~xy
    rot = xy & (t[:,5]>0)
    uv,h,xyz = _estimate(p,t[:,6:8])
    gt_uv,gt_h,gt_xyz = _estimate(t,t[:,6:8])
    phase_error = np.arctan2(p[rot,4],p[rot,3])-np.arctan2(t[rot,4],t[rot,3])
    angle = np.abs((np.degrees(phase_error)+180.)%360.-180.)
    # A missing vector has no well-defined direction; charge maximal phase error.
    angle[np.linalg.norm(p[rot,3:5],axis=1)==0] = 180.
    return dict(center_mm=_stats(np.linalg.norm((xyz-gt_xyz)[xy],axis=1)),
                center_px=_stats(np.linalg.norm((uv-gt_uv)[xy],axis=1)),
                height_mm=_stats(np.abs(h[xy]-gt_h[xy])),
                yaw_deg=_stats(angle/t[rot,5]),
                real_nominal_height_mm=_stats(np.abs(h[real]-gt_h[real])))
