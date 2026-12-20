"""Paired, held-out synthetic comparison. No cameras, robot APIs or training."""
import json
from collections import Counter

import cv2
import numpy as np
import torch

import audit_scene_centers as audit
import collect_scenes as data
import supply_scene as scene
from pose_targets import symmetry

from compare_core import ALL as METHODS, EXPORTS, OLD, base
RUNS = data.BASE / 'runs'
OUTPUT = RUNS / 'field_test' / 'simulated.json'
SEED, REPEATS = 907315682019, 20


def score(row, meta, yaw, pred):
    """Only RGB-D and zone reach the engine. Evaluate the direct pose even on wrong IDs."""
    height = meta['height_mm']
    assert row['height_mm'] == height
    ray = audit.ray_at(meta['center_px'], np.array(scene.SHEETS[row['zone']][:2]))
    center = audit.intersect(ray, 0.) + scene.normal * (height / 2)
    side = row['pose'] != 'upright'
    k = symmetry(row['key'], side)
    # Only compare equivalent axes on the same set of objects for all methods.
    common_yaw = k and all(p['direct'] == row['key'] and
                           p['pose'] == ('side' if side else 'upright') and
                           p['yaw_deg'] is not None for p in pred.values())
    scores = {}
    for method in METHODS:
        p = pred[method]
        hits = {a: int(p[a] == row['key']) for a in ('direct', 'combined')}
        hits['pose'] = int(p['pose'] == ('side' if side else 'upright'))
        hits['color'] = int(p['color'] == row['color'])
        if p['center_mm'] is not None:
            hits['center_mm'] = np.linalg.norm(np.asarray(p['center_mm']) - center)
        if p['height_mm'] is not None:
            hits['height_mm'] = abs(p['height_mm'] - height)
        if common_yaw:
            half = 180. / k
            hits['yaw_deg'] = abs((p['yaw_deg'] - yaw + half) % (2 * half) - half)
        scores[method] = hits
    return scores


def summarize(rows, detailed=False):
    result = dict(n=len(rows))
    for name in ('direct', 'combined', 'pose', 'color'):
        result[name] = sum(r[name] for r in rows)
    if detailed:
        for name in ('center_mm', 'height_mm', 'yaw_deg'):
            values = [r[name] for r in rows if name in r]
            result[name] = dict(n=len(values))
            if values:
                assert np.isfinite(values).all()
                result[name].update(mean=round(float(np.mean(values)), 4),
                                    median=round(float(np.median(values)), 4),
                                    p95=round(float(np.percentile(values, 95)), 4))
    return result


def run(engine, seed=SEED, repeats=REPEATS):
    if not __debug__ or repeats < 1:
        raise ValueError('Use Python without -O and at least one repeat')
    labels, pairs, schedules = data.plan(repeats, seed)
    count = audit.check_seeds(seed, schedules)
    prior = json.loads((RUNS / 'coordinate_audit' / 'scene_metrics.json').read_text())
    assert seed != prior['seed']
    _, _, old = data.plan(prior['repeats'], prior['seed'])
    seeds = {job[-1] for jobs in schedules.values() for job in jobs}
    assert seeds.isdisjoint(job[-1] for jobs in old.values() for job in jobs)
    results = []
    for i in range(repeats):
        frames, cases = [], []
        for name, row in labels.items():
            pair, yaw, light, rs = schedules[name][i]
            frame, _, _, meta = scene.render(row['zone'], row['key'], row['pose'], row['color'],
                                             yaw, np.random.default_rng(rs), light)
            frames.append(frame)
            cases.append((row, meta, yaw, pair))
        predictions = engine.predict(frames, [r['zone'] for r, *_ in cases], detailed=True)
        for (row, meta, yaw, pair), pred in zip(cases, predictions, strict=True):
            results.append((row, pair, score(row, meta, yaw, pred)))
        print(f'Compared {i + 1}/{repeats} batches of 104 objects', flush=True)
    assert Counter(r['name'] for r, _, _ in results) == {k: repeats for k in labels}
    assert Counter((p, r['zone']) for r, p, _ in results) == {
        (pair['id'], z): 1 for pair in pairs for z in (2, 4)}
    report = dict(seed=seed, repeats=repeats, objects=len(results), pairs=len(pairs),
                  training_seeds_checked=count, previous_test_seeds_checked=prior['frames'],
                  scope='New placements and lights on the same renderer and printed sheets. '
                        'Counts of correct predictions. Position and absolute height errors use all '
                        'available direct poses in D435i colour mm. Symmetry-adjusted yaw errors only '
                        'for non-cylinders with correct direct ID and pose and known yaw in every method.',
                  renderer_sha256=data.sha(scene.__file__),
                  weights={p.name: base.sha(p) for p in [OLD, *sorted(EXPORTS.glob('*.pt'))]}, models={})
    for method in METHODS:
        overall = summarize([scores[method] for _, _, scores in results], detailed=True)
        for a in ('direct', 'combined'):
            overall['both_' + a] = len(pairs) - len({p for _, p, s in results if not s[method][a]})
        stats = dict(overall=overall)
        for attr in ('color', 'zone', 'key', 'pose'):
            stats['by_' + attr] = {
                key: summarize([s[method] for row, _, s in results if row[attr] == key])
                for key in sorted({row[attr] for row in labels.values()})}
        report['models'][method] = stats
    return report


if __name__ == '__main__':
    from compare_core import Engine

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    report = run(Engine('cuda' if torch.cuda.is_available() else 'cpu'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.write(OUTPUT, report)
    print(json.dumps({k: s['overall'] for k, s in report['models'].items()}, indent=2))
