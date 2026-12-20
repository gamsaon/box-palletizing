"""Recompute cross-position scores and run exported weights on the same two-sheet video."""
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

from compare_core import (Engine, RUN, OUTPUT, ALL, OLD, EXPORTS, base, boxes, stage, crops)
from recording import K, SERIAL, ZONES
from validate_catalog import ARCHIVE

ANNOTATIONS = RUN / 'coordinate_frames.csv'
SCENES = {'pair': ('H', 'B'), 'long': ('H', 'H'), 'blank': ('-', '-')}


def recordings(scene):
    with np.load(ARCHIVE, allow_pickle=False) as a:
        assert str(a['serial']) == SERIAL and np.allclose(a['k'], K)
        x, y, r, b = a['crop_xyxy']
        start = 80 if scene == 'blank' else 0
        stamps, images, depths = [a[scene+'_'+key][start:] for key in ('ts', 'bgr', 'depth')]
    assert np.all(np.diff(stamps) > 0)
    for ts, c, d in zip(stamps, images, depths, strict=True):
        img, z = np.zeros((480, 640, 3), 'u1'), np.zeros((480, 640), 'u2')
        img[y:b, x:r], z[y:b, x:r] = c, d
        yield int(ts), img, z


def history():
    rows = json.loads((base.OUT / 'manifest.json').read_text())['rows']
    root = RUN / 'color_pose_2h'
    n = len(rows)*30
    truth = np.repeat([r['key'] for r in rows], 30)
    side = np.repeat([r['pose'] != 'upright' for r in rows], 30)
    white = np.repeat([r['color'] == 'white' for r in rows], 30)
    zone = np.repeat([r['zone'] for r in rows], 30)
    with np.load(RUN / 'scene_hour/evaluation/blend.npz') as a:
        assert np.array_equal(a['truth'], truth)
        old, fused = a['direct'], a['combined']
    with np.load(boxes.ROOT/'replay.npz') as b, np.load(base.OUT/'predictions.npz') as p:
        evidence = (p['projection'], b['zone_prob'], b['rect'], b['cost'])
    with ANNOTATIONS.open(encoding='utf-8-sig') as f:
        ann = [r for r in csv.DictReader(f) if r['source'] == 'real']
    assert len(ann) == n == 3120
    assert all(r['file'] == rows[i//30]['file'] and int(r['frame']) == i % 30 and
               r['cross_zone_direct'] == old[i] for i, r in enumerate(ann))
    nominal = np.array([float(r['guide_mm'] or 'nan') for r in ann])
    valid = np.isfinite(nominal) & np.array([r['reference'] == 'nominal' for r in ann])
    assert valid.sum() == 2160
    methods = {}
    def score(name, direct, pose, height):
        comb = boxes.merge(direct, *evidence)['combined']
        if name == 'legacy':
            assert np.array_equal(comb, fused)
        correct, voted = direct == truth, comb == truth
        def majority(v):
            return int((v.reshape(-1,30).sum(1) > 15).sum())
        def cases(v):
            return {r['name']: int(count) for r, count in zip(rows, v.reshape(-1,30).sum(1))
                    if count < 30}
        methods[name] = dict(direct=int(correct.sum()), combined=int(voted.sum()),
            direct_majority=majority(correct), combined_majority=majority(voted),
            direct_black=int(correct[~white].sum()), direct_white=int(correct[white].sum()),
            pose=int((pose == side).sum()), direct_pose=int(((pose == side) & correct).sum()),
            mae_nominal_mm=float(np.abs(height[valid]-nominal[valid]).mean()),
            direct_incomplete=cases(correct), combined_incomplete=cases(voted),
            pose_incomplete=cases(pose == side))
    assert all(r['direct_fit_pose'] in ('upright','side') for r in ann)
    score('legacy', old, np.array([r['direct_fit_pose'] == 'side' for r in ann]),
          np.array([float(r['direct_fit_h_mm']) for r in ann]))
    with np.load(root/'validation.npz') as a:
        assert np.array_equal(a['ids'][:n], np.arange(n)) and np.array_equal(a['white'][:n], white)
        official = {'final': a['routed'][:n], 'joint': a['joint'][:n]}
    for branch, tasks in [('final', ('black', 'white')), ('joint', ('joint',))]:
        rounds = []
        for j in range(8):
            values, count = np.zeros((n, 23), 'f'), np.zeros(n, 'i')
            for task in tasks:
                for train_zone in ZONES:
                    key = f'r{j:02d}_{task}_z{train_zone}'
                    with np.load(root / 'predictions' / (key+'.npz')) as a:
                        assert str(a['key']) == base.sha(root/'models'/(key+'.pt'))
                        idx = a['ids']
                        assert np.all(zone[idx] != train_zone)
                        assert task == 'joint' or np.all(white[idx] == (task == 'white'))
                        values[idx] = a['values']
                        np.add.at(count, idx, 1)
            assert np.all(count == 1)
            rounds.append(values)
            raw = np.mean(rounds, axis=0)
            score(stage(branch, j+1), np.asarray(base.KEYS)[raw[:,:13].argmax(1)],
                  raw[:,16:18].argmax(1), 70. + raw[:,20]*30.)
        assert np.allclose(official[branch], raw)
    return dict(frames=n, placements=len(rows), valid_nominal=int(valid.sum()), methods=methods)


def replay(engine):
    results = {}
    for scene, families in SCENES.items():
        video = list(recordings(scene))
        frames = [f for ts, img, depth in video for f in crops(img, depth)]
        zones = list(ZONES) * len(video)
        rows = engine.predict(frames, zones, detailed=True)
        # Independent checks against the existing inference entry points.
        old = boxes.predict(engine.legacy, frames, zones, engine.device)
        # Match the inference batch boundaries to avoid CUDA rounding differences.
        reference = {'joint': [], 'routed': []}
        for start in range(0, len(frames), 104):
            ref = engine.new.predict(frames[start:start+104], zones[start:start+104])
            for key in reference:
                reference[key].extend(ref[key])
        for i, row in enumerate(rows):
            for attr in ('direct', 'combined'):
                assert row['legacy'][attr] == old[attr][i]
            for name, attr in [('final','routed'), ('joint','joint')]:
                pred = reference[attr][i]
                rec = row[name]
                if pred is None:
                    assert rec['direct'] == '-' and rec['center_mm'] is None
                else:
                    assert pred['key'] == rec['direct'] and pred['side'] == (rec['pose']=='side')
                    assert np.allclose(pred['center_mm'], rec['center_mm'], atol=1e-4)
                    assert np.isclose(pred['height_mm'], rec['height_mm'], atol=1e-4)
        out = results[scene] = dict(pairs=len(video), expected_family=families, methods={})
        for name in ALL:
            data = [row[name] for row in rows]
            stats = out['methods'][name] = {}
            for field in ('direct', 'combined'):
                hits = np.asarray([base.FAMILIES.get(r[field], '-') == families[i%2]
                                   for i, r in enumerate(data)]).reshape(-1, 2)
                stats[field] = dict(hits=int(hits.sum()), both=int(hits.all(1).sum()),
                    keys=[dict(Counter(r[field] for r in data[i::2])) for i in (0,1)])
            if scene != 'blank':
                stats['pose'] = sum(r['pose'] == ('side' if scene=='long' else 'upright') for r in data)
    return results


def audit(engine):
    saved = history()
    archive = replay(engine)
    report = dict(camera=SERIAL, frame='d435i_color_optical_frame', reference=base.sha(base.REF),
                  weights={p.name:base.sha(p) for p in [OLD, *sorted(EXPORTS.glob('*.pt'))]},
                  cross_zone=saved, replay=archive)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT/'recorded.json'
    base.write_json(path, report)
    print('방식   교차 단독·결합 / 2개 동시 촬영 도형 단독·결합 / 빈칸 오검출')
    for name, label in ALL.items():
        m = saved['methods'][name]
        checks = [sum(archive[s]['methods'][name][a]['hits'] for s in ('pair','long'))
                  for a in ('direct','combined')]
        print(label, m['direct'], m['combined'], *checks, 80-archive['blank']['methods'][name]['direct']['hits'])
    print(path)
