"""Read-only RGB-D inference. Four candidates share the same image and box specialist."""
import numpy as np
import torch

import audit_coordinates as geometry
import check_box_sizes as boxes
import color_pose_results as color
import pose_targets as pose
import train_catalog as base
from recording import ZONES, KINDS
from prepare import region, rgbd, height

RUN = base.BASE / 'runs'
EXPORTS = RUN / 'color_pose_2h' / 'exports'
OLD = RUN / 'scene_hour' / 'box_catalog.pt'
OUTPUT = RUN / 'field_test'
METHODS = dict(legacy='기존', first='색상별 1차', final='색상별 8차', joint='공통 8차')
LABEL = {'-': '빈칸', **{key: KINDS[base.FAMILIES[key]] + ' ' + base.CAT[key]
                       for key in base.KEYS}}


def stage(branch, n):
    if n == 8:
        return branch
    if n == 1 and branch == 'final':
        return 'first'
    return f'{branch}_{n}'


ALL = {'legacy': METHODS['legacy'], **{stage(branch, n): f'{label} {n}차'
        for branch, label in [('final', '색상별'), ('joint', '공통')] for n in range(1, 9)}}


def crops(bgr, depth):
    if (bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8 or
            depth.shape != (480, 640) or depth.dtype != np.uint16):
        raise ValueError('D435i 640×480 BGR8, aligned depth in millimetres required')
    rise = height(depth)
    return [rgbd(region(bgr, zone), region(rise, zone)) for zone in ZONES]


def legacy_pose(frame, zone, key):
    fit = geometry.fit_catalogue(frame, zone, key)
    if not fit:
        return {}
    angle = fit['fit_yaw_deg']
    return dict(pose=fit['fit_pose'], height_mm=float(fit['fit_h_mm']),
                center_mm=[float(fit['fit_' + axis + '_mm']) for axis in 'xyz'],
                yaw_deg=None if angle == '' else float(angle))


class Engine:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.legacy = boxes.load_model(OLD, self.device)
        self.new = color.OfflineModels(EXPORTS, self.device)
        if any(len(nets) != 8 for nets in self.new.models.values()):
            raise ValueError('Expected the eight-round black, white and joint exports')

    @torch.inference_mode()
    def predict(self, frames, zones, detailed=False):
        if not len(frames) or len(frames) != len(zones) or any(z not in ZONES for z in zones):
            raise ValueError('One sheet 2 or 4 per frame required')
        if len(frames) > 104:
            return [row for i in range(0, len(frames), 104) for row in
                    self.predict(frames[i:i+104], zones[i:i+104], detailed)]
        device = self.device
        x, xy, ok, features, rect, cost, _ = boxes.features(frames, zones)
        white = color.routing(x)
        geo = np.asarray([boxes.geometric_key(a, z) if good else '-'
                          for a, z, good in zip(x, zones, ok)])
        expert = boxes.boxes.probs(self.legacy[1], features, device).mean(0)
        old = base.probabilities(self.legacy[0], *base.tensor_data(x, xy, device))
        methods = ALL if detailed else METHODS
        outputs = {k: np.zeros((len(x), 23), dtype='f') for k in methods if k != 'legacy'}
        rays = color.camera_features(xy, zones)
        for task, nets in self.new.models.items():
            ids = np.flatnonzero(ok if task == 'joint' else ok & (white == (task == 'white')))
            if not len(ids):
                continue
            view = base.view(*base.tensor_data(x[ids], xy[ids], device))
            uv = torch.as_tensor(rays[ids], device=device)
            # First is member zero of each colour export. Final averages probabilities,
            # not logits, just like the standalone inference code.
            predictions = [color.parts(net(view, uv).float().cpu().numpy()) for net in nets]
            for n in range(1, 9):
                name = stage('joint' if task == 'joint' else 'final', n)
                if name in outputs:
                    outputs[name][ids] = np.mean(predictions[:n], axis=0)

        rows = [{} for _ in frames]
        for name in methods:
            preds = old if name == 'legacy' else outputs[name]
            if not np.isfinite(preds).all():
                raise ValueError('Non-finite network output')
            keys = np.asarray(base.KEYS)[preds[:, :13].argmax(1)]
            direct = np.where(ok, keys, '-')
            combined = boxes.merge(direct, geo, expert, rect, cost)['combined']
            if name != 'legacy':
                sides = preds[:, 16:18].argmax(1).astype(bool)
                decoded = pose.decode(preds[:, 18:], xy, np.asarray(zones), keys, sides)
            for i, row in enumerate(rows):
                r = row[name] = dict(direct=str(direct[i]), combined=str(combined[i]), color=None,
                                     pose=None, center_mm=None, height_mm=None, yaw_deg=None)
                if not ok[i]:
                    continue
                r['color'] = 'white' if white[i] else 'black'
                if name == 'legacy':
                    r.update(legacy_pose(frames[i], zones[i], r['direct']))
                else:
                    yaw = decoded['yaw_deg'][i]
                    r.update(pose='side' if sides[i] else 'upright',
                             center_mm=decoded['center_mm'][i].tolist(),
                             height_mm=float(decoded['height_mm'][i]),
                             yaw_deg=float(yaw) if np.isfinite(yaw) else None)
        return rows


def aggregate(block):
    """One vote per paired timestamp. A split vote stays undecided."""
    from collections import Counter

    def winner(seq):
        if not seq:
            return None, 0
        value, hits = Counter(seq).most_common(1)[0]
        return (value if hits > len(seq)//2 else None), hits

    def summarize(rows):
        key, votes = winner([r['direct'] for r in rows])
        fused, joint_votes = winner([r['combined'] for r in rows])
        color, _ = winner([r['color'] for r in rows])
        eligible = [r for r in rows if r['direct'] == key]
        posture, _ = winner([r['pose'] for r in eligible])
        valid = [r for r in eligible if posture and r['pose'] == posture and r['center_mm'] is not None]
        result = dict(direct=key, direct_votes=votes, combined=fused, combined_votes=joint_votes,
                      color=color, pose=posture, height_mm=None, center_mm=None, yaw_deg=None)
        if valid:
            result['height_mm'] = float(np.median([r['height_mm'] for r in valid]))
            result['center_mm'] = np.median([r['center_mm'] for r in valid], axis=0).tolist()
            k = pose.symmetry(key, posture == 'side')
            angles = [r['yaw_deg'] for r in valid if r['yaw_deg'] is not None]
            if k and angles:
                # Wrap at 60/90/180 degrees according to object symmetry.
                vector = np.mean(np.exp(1j * np.deg2rad(np.array(angles)*k)))
                if abs(vector) > 1e-8:
                    result['yaw_deg'] = float((np.rad2deg(np.angle(vector)) % 360.) / k)
        return result

    if not block or len(block) % 2:
        raise ValueError('Paired predictions required')
    return [{name: summarize([r[name] for r in block[j::2]]) for name in block[0]}
            for j in (0, 1)]


def grade(result, truth):
    """Score only supplied truth. Missing predictions on labelled objects count as misses."""
    out = {}
    key = truth['key']
    for field in ('direct', 'combined'):
        out[field+'_ok'] = None if key is None else int(result[field] == key)
    for field in ('pose', 'color'):
        expected = truth[field]
        out[field+'_ok'] = None if expected is None else int(result[field] == expected)
    for field in ('height_mm', 'center_mm'):
        expected = truth[field]
        value = result[field]
        out[field+'_error'] = None if expected is None or value is None else float(
            np.linalg.norm(np.asarray(value) - np.asarray(expected)))
    angle = truth.get('yaw_deg')
    out['yaw_deg_error'] = None
    if angle is not None and out['direct_ok'] and out['pose_ok'] and result['yaw_deg'] is not None:
        k = pose.symmetry(key, truth['pose'] == 'side')
        if k:
            half = 180 / k
            out['yaw_deg_error'] = abs((angle-result['yaw_deg']+half) % (half*2)-half)
    return out


def total_scores(entries):
    scores = []
    for name, title in ALL.items():
        selected = [r for r in entries if r['method'] == name]
        out = dict(method=name, name=title)
        for field in ('direct', 'combined', 'pose', 'color'):
            values = [r[field+'_ok'] for r in selected if r[field+'_ok'] is not None
                      and (field not in ('direct', 'combined') or r['expected'] != '-')]
            out[field+'_hits'] = sum(values)
            out[field+'_n'] = len(values)
        empty = [r for r in selected if r['expected'] == '-']
        out.update(blank_n=len(empty), false_objects=sum(r['direct'] != '-' for r in empty))
        for field in ('height_mm', 'center_mm', 'yaw_deg'):
            values = [r[field+'_error'] for r in selected if r[field+'_error'] is not None]
            out[field+'_n'] = len(values)
            out[field+'_mean_error'] = round(float(np.mean(values)), 3) if values else None
        scores.append(out)
    return scores


class Session:
    """Preserve paired input and predictions. Keep demo and live sessions distinct."""
    def __init__(self, mode, root=OUTPUT):
        from datetime import datetime
        self.path = root / (mode + datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
        self.mode, self.entries, self.count = mode, [], 0
        self.fingerprints = {p.name: base.sha(p) for p in [base.REF, OLD, *sorted(EXPORTS.glob('*.pt'))]}

    @staticmethod
    def _csv(path, rows):
        import csv
        tmp = path.with_suffix('.csv.part')
        with tmp.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)

    def save(self, video, block, truth, scene):
        ts, bgr, depth = zip(*video)
        if len(block) != 2*len(ts) or not np.all(np.diff(ts) > 0) or len(truth) != 2:
            raise ValueError('동기화된 영상과 결과 수를 확인해 주세요.')
        self.path.mkdir(parents=True, exist_ok=True)
        trial = self.count + 1
        prefix = self.path / f'trial_{trial:03d}'
        summary = aggregate(block)
        rows = []
        for z, data, label in zip(ZONES, summary, truth):
            for name, pred in data.items():
                x, y, distance = pred['center_mm'] or [None]*3
                rows.append(dict(trial=trial, zone=z, method=name, name=ALL[name], expected=label['key'],
                    expected_pose=label['pose'], expected_color=label['color'], expected_height_mm=label['height_mm'],
                    expected_yaw_deg=label.get('yaw_deg'), expected_center_mm=label['center_mm'],
                    direct_label=LABEL.get(pred['direct'], '보류'), combined_label=LABEL.get(pred['combined'], '보류'),
                    x_mm=x, y_mm=y, z_mm=distance,
                    **{k:v for k,v in pred.items() if k != 'center_mm'}, **grade(pred,label)))
        # The JSON contains all 15 x 2 x 17 predictions. Preserve raw frames without repainting.
        meta = dict(mode=self.mode, source=scene, serial=base.SERIAL, sha256=self.fingerprints,
                    frame='d435i_color_optical_frame', zones=ZONES, catalogue=LABEL, methods=ALL,
                    timestamps_ns=ts, truth=truth, summary=summary, frames=block)
        tmp = prefix.with_suffix('.npz.part')
        with tmp.open('wb') as f:
            np.savez_compressed(f, ts=np.asarray(ts), bgr=np.stack(bgr), depth=np.stack(depth),
                                serial=base.SERIAL, k=base.K, color_from_depth=base.T)
        tmp.replace(prefix.with_suffix('.npz'))
        base.write_json(prefix.with_suffix('.json'), meta)
        combined = self.entries + rows
        self._csv(self.path/'placements.csv', combined)
        self._csv(self.path/'summary.csv', total_scores(combined))
        self.entries, self.count = combined, trial
        print(f'{trial}회 저장  {self.path}', flush=True)
