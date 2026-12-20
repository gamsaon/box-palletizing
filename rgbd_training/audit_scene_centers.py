"""CPU-only validation on unseen synthetic placements. No sensor or robot access.

All outputs refer to the D435i colour optical frame, in mm unless labelled px.
Only rendered RGB and noisy height reach the detector. Hidden geometry is used
after inference for scoring and the explicitly labelled true-height diagnostic.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import check_box_sizes as cls
import collect_scenes as data
import supply_scene as scene
from train_catalog import support
from audit_coordinates import fit_catalogue

ROOT = data.BASE / 'runs' / 'scene_hour'
MODEL = ROOT / 'box_catalog.pt'
METRICS = ('center_px', 'midplane_mm', 'surface_mm', 'top_center_mm', 'height_abs_mm',
           'fit_center_mm', 'fit_top_mm', 'fit_height_abs_mm', 'fit_yaw_deg', 'fit_top_common_mm', 'direct_center_mm', 'direct_top_mm')


def check_seeds(seed, schedules):
    """Check both the schedule and every per-object random seed."""
    previous = data.ROOT / 'data'
    cfg = json.loads((ROOT / 'settings.json').read_text())
    prior = json.loads((previous / 'settings.json').read_text())
    assert data.sha(scene.__file__) == cfg['renderer']
    assert data.sha(data.__file__) == cfg['generator']
    assert seed != prior['seed'] and seed not in range(cfg['first_seed'], cfg['first_seed']+cfg['count'])
    new = [x[-1] for jobs in schedules.values() for x in jobs]
    seen = set(new)
    assert len(seen) == len(new)
    total = 0
    for root, count in [(previous, prior['count'] * 104), (ROOT / 'batches', cfg['count'] * 104)]:
        n = 0
        for file in sorted(root.glob('*.npz')):
            with np.load(file, allow_pickle=False) as f:
                prior_seeds = f['seed']
                assert seen.isdisjoint(prior_seeds)
                n += len(prior_seeds)
        assert n == count
        total += n
    return total


def ray_at(uv, offset):
    return scene.M @ np.r_[uv + offset, 1.]


def intersect(ray, height):
    return ray * ((height - scene.D) / (ray @ scene.normal))


def score(frame, row, meta, yaw, predicted, direct):
    """Assess centroid first, then the 5x5 measured-height surface point."""
    z = row['zone']
    normed, _ = cls.lighting(frame, z)
    mask, xy, ok = support(normed, z)
    out = dict(detected=ok, available=False)
    if not ok:
        return out
    # The renderer's center_px is the footprint's centre on the paper.
    offset = np.asarray(scene.SHEETS[z][:2])
    foot = intersect(ray_at(meta['center_px'], offset), 0.)
    h = meta['height_mm']
    assert h == row['height_mm']
    center = foot + scene.normal * (h/2)
    top = foot + scene.normal * h
    fitted = fit_catalogue(frame,z,predicted)
    alternative=fitted if direct==predicted else fit_catalogue(frame,z,direct)
    if alternative:
        ctr=np.array([alternative[k] for k in ('fit_x_mm','fit_y_mm','fit_z_mm')])
        out['direct_center_mm']=np.linalg.norm(ctr-center)
        out['direct_top_mm']=np.linalg.norm(ctr+scene.normal*alternative['fit_h_mm']/2-top)
        out['direct_exact']=(direct==row['key'] and alternative['fit_h_mm']==round(h)
                             and alternative['fit_pose']==('upright' if row['pose']=='upright' else 'side'))
    if fitted:
        mid=np.array([fitted[k] for k in ('fit_x_mm','fit_y_mm','fit_z_mm')])
        fit_top=mid+scene.normal*fitted['fit_h_mm']/2
        out['fit_center_mm']=np.linalg.norm(mid-center)
        out['fit_top_mm']=np.linalg.norm(fit_top-top)
        out['fit_height_abs_mm']=abs(fitted['fit_h_mm']-h)
        out['fit_pose_correct']=(fitted['fit_pose']==('upright' if row['pose']=='upright' else 'side'))
        exact=predicted==row['key'] and out['fit_pose_correct'] and out['fit_height_abs_mm']<.01
        out['fit_size_pose_correct']=exact
        if exact and not predicted.startswith('cyl'):
            period=180
            if row['pose']=='upright' and predicted.startswith('hex'):
                period=60
            elif row['pose']=='upright' and row['dims_mm'][0]==row['dims_mm'][1]:
                period=90
            out['fit_yaw_deg']=abs((fitted['fit_yaw_deg']-yaw+period/2)%period-period/2)
    ray = ray_at(xy, offset)
    out['center_px'] = np.linalg.norm(xy - scene._project(center, offset))
    # Oracle diagnostic only. The deployed detector does not know the true pose.
    out['midplane_mm'] = np.linalg.norm(intersect(ray, h/2) - center)
    x, y = np.rint(xy).astype(int)
    patch = np.s_[y-2:y+3, x-2:x+3]
    measured = frame[patch][:, :, 3]
    valid = measured[(mask[patch] > 0) & (measured > 0)]
    if not valid.size:
        return out
    if fitted:
        out['fit_top_common_mm']=out['fit_top_mm']
    height = float(np.median(valid)) * 120. / 255.
    point = intersect(ray, height)
    out.update(available=True, height_abs_mm=abs(height-h),
               top_center_mm=np.linalg.norm(point-top))
    # Find the first intersection at the subpixel centroid, even on a side face.
    theta = np.deg2rad(yaw)
    a = scene.U*np.cos(theta) + scene.V*np.sin(theta)
    b = scene.V*np.cos(theta) - scene.U*np.sin(theta)
    basis = np.stack([a, b, scene.normal])
    key, pose = row['key'], row['pose']
    _, normals, limits, _ = scene._solid(key, pose)
    radius = scene.size[key][0]/2 if key.startswith('cyl') else None
    hit, ideal, _ = scene._trace(ray[None, :], basis, center, normals, limits, h, radius)
    if hit[0]:
        out['surface_mm'] = np.linalg.norm(point - intersect(ray, ideal[0]))
    return out


def summary(rows):
    out = dict(n=len(rows))
    for name in ('detected', 'available', 'direct_correct', 'combined_correct'):
        out[name] = sum(int(r[name]) for r in rows)
    for key in ('fit_pose_correct','fit_size_pose_correct','direct_exact'):
        out[key]=sum(int(r.get(key,False)) for r in rows)
    for name in METRICS:
        values = np.array([r[name] for r in rows if name in r])
        if values.size:
            mean, median, p95, mx = values.mean(), *np.percentile(values, [50, 95]), values.max()
            out[name] = dict(n=len(values), mean=mean, median=median, p95=p95, max=mx)
        else:
            out[name] = dict(n=0, mean=None, median=None, p95=None, max=None)
    return out


def validate(seed, repeats):
    labels, pairs, schedules = data.plan(repeats, seed)
    train_count = check_seeds(seed, schedules)
    models = cls.load_model(MODEL, 'cpu')
    all_rows = []
    paired = defaultdict(list)
    for cycle in range(repeats):
        frames, cases = [], []
        for name, row in labels.items():
            pair, yaw, light, rs = schedules[name][cycle]
            rgbd, _, _, meta = scene.render(row['zone'], row['key'], row['pose'], row['color'],
                                             yaw, np.random.default_rng(rs), light)
            frames.append(rgbd)
            cases.append((pair, row, meta, yaw))
        pred = cls.predict(models, frames, [r['zone'] for _,r,_,_ in cases], 'cpu')
        for j, (pair, row, meta, yaw) in enumerate(cases):
            result = score(frames[j], row, meta, yaw, str(pred['combined'][j]), str(pred['direct'][j]))
            for k in ('direct', 'combined'):
                result[k+'_correct'] = pred[k][j] == row['key']
                result[k] = str(pred[k][j])
            result.update({k: row[k] for k in ('key','color','pose','zone','name')})
            result['yaw_bin'] = int(yaw//15)
            all_rows.append(result)
            paired[pair].append(result)
        if cycle % 8 == 0 or cycle+1 == repeats:
            print('processed', len(all_rows), '/', repeats*104, flush=True)
    assert len(pairs) == len(paired) == len(all_rows)//2
    assert all(len(p)==2 and {r['zone'] for r in p}=={2,4} for p in paired.values())
    assert Counter(r['name'] for r in all_rows) == {k: repeats for k in labels}
    report = dict(seed=seed, repeats=repeats, frames=len(all_rows), pairs=len(pairs),
                  training_seeds_checked=train_count, model_sha256=data.sha(MODEL),
                  renderer_sha256=data.sha(scene.__file__), audit_sha256=data.sha(__file__),
                  yaw_bins_15deg=sorted(Counter(r['yaw_bin'] for r in all_rows).items()),
                  overall=summary(all_rows), scope='New placements, same synthetic renderer and measured paper.',
                  units='D435i colour coordinates, mm. No measured or NERO-frame pose accuracy.',
                  notes=dict(center_px='Centroid to projected 3D solid centre, pixels.',
                             midplane_mm='Centroid ray vs 3D solid centre on the true mid-height plane, oracle.',
                             available='Any positive simulated height inside the detected mask in the central 5x5.',
                             surface_mm='3D error vs true first surface intersection on the detected ray, when hit.',
                             top_center_mm='3D distance from the detected surface point to the upper face centre.',
                             height_abs_mm='Absolute difference between median positive masked height and true height.'))
    report['notes'].update(fit_center_mm='Predicted catalogue projection vs true centre. Includes wrong predictions.',
                           fit_top_mm='Top face centre inferred by projection vs true top centre.',
                           fit_yaw_deg='Symmetry adjusted for correctly predicted noncircular solids, pose and vertical side.')
    from inspect import getsource
    import hashlib
    from audit_coordinates import templates
    report['fit_sha256']=hashlib.sha256((getsource(templates)+getsource(fit_catalogue)).encode()).hexdigest()
    report['notes']['fit_top_common_mm']='Fitted top face centre error restricted to available 5x5 surface observations.'
    report['notes']['direct_center_mm']='Same projection fit with the image classification branch as size input.'
    report['notes']['direct_top_mm']='Top face centre error using the direct classification branch.'
    report['both_direct_exact']=sum(all(r.get('direct_exact',False) for r in p) for p in paired.values())
    report['both_size_pose_correct']=sum(all(r.get('fit_size_pose_correct',False) for r in p) for p in paired.values())
    for k in ('available', 'combined_correct', 'direct_correct'):
        report['both_'+k] = sum(all(r[k] for r in p) for p in paired.values())
    report['both_correct_and_available'] = sum(
        all(r['combined_correct'] and r['available'] for r in p) for p in paired.values())
    for k in ('key', 'color', 'zone', 'pose', 'name'):
        groups = defaultdict(list)
        for row in all_rows:
            groups[row[k]].append(row)
        report['by_'+k] = {key: summary(rows) for key, rows in sorted(groups.items())}
    errors = Counter((r['key'], r['combined']) for r in all_rows if not r['combined_correct'])
    report['confusions'] = [{'true': k, 'predicted': p, 'n': n} for (k,p), n in errors.most_common()]
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=815239104712)
    parser.add_argument('--repeats', type=int, default=48)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.out.suffix != '.json':
        parser.error('Use at least one repeat and specify a JSON file.')
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    report = validate(args.seed, args.repeats)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['overall'], indent=2))
