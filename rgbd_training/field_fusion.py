"""Offline colour-routed RGB-D inference and conservative size fusion.

The previous deployment is never replaced. The candidate returns one size per
region; the regressed camera-frame pose is a separate estimate. No NERO or
G2 command, safety tolerance, TF or robot-frame coordinates are produced.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import check_box_sizes as boxes
import color_pose_results as color
import field_cache as data
import pose_targets as pose
import train_catalog as base

KEYS = np.asarray(base.KEYS)
METHODS = ('routed', 'joint', 'mean', 'confirm')


def classify(q, ok):
    return np.where(ok, KEYS[q[:, :13].argmax(1)], '-')


def choices(routed, joint, ok, geometry, specialist, cost, rect):
    """Use an independent shape estimate only as a tie breaker.

    Matched neural decisions always stand. A cuboid shape vote is eligible
    only when the full projection, the six-box specialist and the calibrated
    face fit all name that box. Shape evidence can break a disagreement
    only in favour of one of the two neural candidates. Otherwise use the
    average of the two class distributions.
    """
    direct = classify(routed, ok)
    common = classify(joint, ok)
    mean = classify((routed+joint)*.5, ok)
    box = np.isin(geometry, boxes.KEYS)
    learned = boxes.KEYS[specialist.argmax(1)]
    good_fit = np.isfinite(cost).all(1)
    fitted = np.where(good_fit, boxes.KEYS[cost.argmin(1)], '-')
    supported = (~box | ((geometry == learned) & (geometry == fitted))) & (geometry != '-')
    supported &= (direct == geometry) | (common == geometry)
    confirm = np.where(direct == common, direct, np.where(supported, geometry, mean))
    old = boxes.merge(direct, geometry, specialist, rect, cost)['combined']
    old_joint = boxes.merge(common, geometry, specialist, rect, cost)['combined']
    assert np.all(confirm[~ok] == '-') and np.all(old[~ok] == '-')
    return dict(routed=direct, joint=common, mean=mean, confirm=confirm,
                old_merge=old, old_joint=old_joint)


class Predictor:
    """Supports any complete set of black, white and joint exports."""
    def __init__(self, folder, device='cpu', expected=8):
        self.device = device
        self.folder = Path(folder)
        self.model = color.OfflineModels(self.folder, device)
        counts = {len(x) for x in self.model.models.values()}
        if len(counts) != 1 or (expected is not None and counts != {expected}):
            raise ValueError('Three compatible ensembles are required')
        self.count = counts.pop()
        self.expert = boxes.load_model(data.RUN/'scene_hour/box_catalog.pt', device)[1]

    @torch.inference_mode()
    def infer(self, pixels, xy, ok, white, uv, features, size=104):
        """No expected object key, pose, colour, or reference geometry is accepted."""
        n = len(ok)
        if not n or any(len(a) != n for a in (pixels, xy, white, uv, features)):
            raise ValueError('One RGB-D region and matching observed features per observation')
        out = {k: np.zeros((self.count, n, 23), dtype='f') for k in ('routed', 'joint')}
        for branch, nets in self.model.models.items():
            ids = np.flatnonzero(ok if branch == 'joint' else ok & (white == (branch == 'white')))
            name = 'joint' if branch == 'joint' else 'routed'
            for j in range(0, len(ids), size):
                ix = ids[j:j+size]
                view = base.view(*base.tensor_data(pixels[ix], xy[ix], self.device))
                rays = torch.as_tensor(uv[ix], device=self.device)
                for k, net in enumerate(nets):
                    out[name][k, ix] = color.parts(net(view, rays).float().cpu().numpy())
        for raw in out.values():
            if not np.isfinite(raw).all() or not np.allclose(raw[:, ok, :13].sum(-1), 1, atol=2e-6):
                raise FloatingPointError('Invalid class or geometry prediction')
        out['specialist'] = boxes.boxes.probs(self.expert, features, self.device).mean(0)
        return out

    def predict(self, frames, zones):
        """Return the same records as compare_core for offline or manual replay only."""
        from field_replay import appearance
        if not len(frames) or len(frames) != len(zones) or not set(zones).issubset({2, 4}):
            raise ValueError('Use RGB-D crops from sheets 2 and 4')
        x = SimpleNamespace(**appearance(frames, zones))
        votes = self.infer(x.pixels, x.xy, x.ok, x.white, x.uv, x.features)
        return records(x, votes)


def arrays(x, votes):
    a = votes['routed'].mean(0)
    b = votes['joint'].mean(0)
    mean = (a+b)*.5
    pick = choices(a, b, x.ok, x.geometry, votes['specialist'], x.cost, x.rect)
    return pick, dict(routed=a, joint=b, mean=mean, confirm=mean)


def records(x, votes):
    pick, nets = arrays(x, votes)
    rows = [{} for _ in x.ok]
    for name in METHODS:
        q = nets[name]
        side = q[:, 16:18].argmax(1).astype(bool)
        keys = pick[name]
        fused = pick[dict(routed='old_merge', joint='old_joint').get(name, 'confirm')]
        decode_keys = np.where(x.ok, keys, KEYS[0])  # Missing detections are never emitted as objects.
        result = pose.decode(q[:, 18:], x.xy, x.zone, decode_keys, side)
        for i, row in enumerate(rows):
            r = row[name] = dict(direct=keys[i].item(), combined=fused[i].item(),
                                 color=None, pose=None, center_mm=None, height_mm=None, yaw_deg=None)
            if x.ok[i]:
                r.update(color='white' if x.white[i] else 'black',
                         pose='side' if side[i] else 'upright',
                         height_mm=float(result['height_mm'][i]),
                         center_mm=result['center_mm'][i].tolist())
                if np.isfinite(result['yaw_deg'][i]):
                    r['yaw_deg'] = float(result['yaw_deg'][i])
    return rows
