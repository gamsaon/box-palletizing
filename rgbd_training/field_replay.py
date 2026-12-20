"""Make disposable, read-only replay inputs for the unchanged D435i comparison pipeline.

The field set uses the operator's 52 selected steps, including the retake.
No label, nominal dimension or score is provided to the inference functions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import check_box_sizes as boxes
import color_pose_results as color
from compare_core import ZONES, crops
import field_cache as data
import field_data
import pose_targets as pose
import train_catalog as base
from validate_catalog import batches_archive

SELECTION = data.RUN / 'field_test/auto_20261217_181537_945495/retake_23/selection.json'
COUNTS = dict(dev=1328, prior_dev=1560, prior_test=1560, challenge=4992, field=1560, blank=170)


def appearance(frames, zones):
    """Inputs only. Do not pass keys, colours, masks, ideal depth or target poses."""
    x, xy, ok, features, rect, cost, gain = boxes.features(frames, zones)
    geometry = [boxes.geometric_key(a, z) if good else '-'
                for a, z, good in zip(x, zones, ok, strict=True)]
    return dict(pixels=x, xy=xy, ok=ok, features=features, rect=rect, cost=cost, gain=gain,
                zone=np.asarray(zones), geometry=np.asarray(geometry), white=color.routing(x),
                uv=color.camera_features(xy, zones))


def signatures(x):
    return np.array([hashlib.sha256(v).digest()[:16] for v in x], dtype='V16')


def synthetic(split, cache):
    cfg, manifest = field_data.index(data.AUG)
    if split in ('prior_dev', 'prior_test'):
        labels = data.read(data.PARENT/'settings.json')['labels']
        for i, item in enumerate(data.read(data.PARENT/'records.json')):
            if i%60 != (29 if split == 'prior_dev' else 59):
                continue
            p = data.RUN/'scene_hour/batches'/f'{i:04d}.npz'
            assert i == item['idx'] and base.sha(p) == item['sha256']
            yield p, labels, 'prior'
    elif split == 'challenge':
        root = cache/'evaluation/challenge'
        info = data.read(root/'challenge.json')
        for path, sha in info['batches'].items():
            yield root/path, cfg['labels'], sha
    elif split == 'dev':
        for item in manifest['batches']:
            if item['split'] == 'dev':
                path = data.AUG/item['file']
                assert base.sha(path) == item['sha256']
                yield path, cfg['labels'], 'dev'
    else:
        raise ValueError(split)


def render_inputs(spec):
    path, config, mode = spec
    with np.load(path, allow_pickle=False) as a:
        frames, names, angles = a['frames'], a['names'], a['yaw']
        if mode == 'prior':
            labels = config
            assert [r['name'] for r in labels] == names.tolist()
            styles = np.full(len(names), 'none')
        else:
            labels = [config[n] for n in names]
            styles = a['style']
        zones = [r['zone'] for r in labels]
        common = appearance(frames, zones)
        batch = int(path.stem)
        targets = pose.simulated(common['xy'], labels, a['center_px'], angles, common['ok'])
        sig = signatures(common['pixels'])
        if mode == 'prior':
            # The previous corpus originally trained on the raw exposure.
            # The replay always uses the real comparison-window exposure policy.
            sig = signatures(base.preprocess(frames, zones)[0])
        elif mode != 'dev':
            assert hashlib.sha256(sig).hexdigest() == mode
    return dict(**common, key=np.array([r['key'] for r in labels]),
                truth_white=np.array([r['color']=='white' for r in labels]),
                side=np.array([r['pose']!='upright' for r in labels]),
                aux=targets, name=names, style=styles, yaw=angles,
                batch=np.full(len(labels), batch), image_hash=sig)


def field_record(spec):
    item, hashes, last_train = spec
    meta, raw = Path(item['metadata']), Path(item['rgbd'])
    d = data.read(meta)
    assert meta.with_suffix('.npz') == raw and meta.stem == f"trial_{item['trial']:03d}"
    assert d['serial'] == base.SERIAL and d['sha256'] == hashes
    assert d['step'] == item['step'] == d['case']['step'] and d['trial'] == item['trial']
    assert list(ZONES) == d['zones'] and len(d['truth']) == len(ZONES) == 2
    assert all(r['key'] == d['case']['key'] and r['pose'] == d['case']['pose'] and
               r['color'] == c and all(r[k] is None for k in ('yaw_deg', 'center_mm', 'height_mm'))
               for r, c in zip(d['truth'], d['case']['colors'], strict=True))
    with np.load(raw, allow_pickle=False) as a:
        ts = a['ts']
        assert str(a['serial']) == base.SERIAL and np.allclose(a['k'], base.K)
        assert np.allclose(a['color_from_depth'], base.T)
        assert len(ts) == 15 and ts.tolist() == d['timestamps_ns']
        assert np.all(np.diff(ts)>0) and ts.min()>last_train
        frames = [f for b, h in zip(a['bgr'], a['depth'], strict=True) for f in crops(b, h)]
    zones = list(ZONES)*len(ts)
    assert len(frames) == 30
    labels = d['truth'] * len(ts)
    common = appearance(frames, zones)
    manifest = dict(step=item['step'], trial=item['trial'], rgbd=base.sha(raw), metadata=base.sha(meta))
    return manifest, dict(**common, step=np.full(30, item['step']), trial=np.full(30, item['trial']),
                          ts=np.repeat(ts, 2), nominal=np.full(30, d['case']['nominal_mm']),
                          key=np.array([r['key'] for r in labels]),
                          truth_white=np.array([r['color']=='white' for r in labels]),
                          side=np.array([r['pose']=='side' for r in labels]),
                          image_hash=signatures(common['pixels']),
                          raw_hash=signatures(base.preprocess(frames, zones)[0]))


def blank_inputs():
    raw, zones = [], []
    for name, _, frames in batches_archive():
        if name.startswith('blank_'):
            raw.extend(frames)
            zones.extend([int(name[-1])] * len(frames))
    assert len(raw) == 80  # 40 held-out timestamps on both sheets.
    # These are negative controls. Some sheets also supplied backgrounds for augmentation.
    with np.load(data.AUG/'background.npz', allow_pickle=False) as a:
        for z in ZONES:
            channel = np.rint(a[f'height_{z}'].astype('f').clip(0,1200)*(255/1200)).astype('u1')
            rgbd = np.concatenate((a[f'rgb_{z}'], channel[..., None]), axis=3)
            raw.extend(rgbd)
            zones.extend([z]*len(rgbd))
    return appearance(raw, zones)


def combine(items):
    return {k: np.concatenate([row[k] for row in items]) for k in items[0]}


def load(cache, split):
    path = Path(cache)/'evaluation'/(split+'.npz')
    with np.load(path, allow_pickle=False) as a:
        return SimpleNamespace(**{k: a[k] for k in a.files})


def build(cache, workers=3):
    cache = Path(cache)
    root = cache/'evaluation'
    root.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    d = data.load(cache)
    s = data.read(SELECTION)
    assert s['placements'] == 104 and s['pending'] is None
    assert [r['step'] for r in s['selected']] == list(range(1, 53))
    assert set(s['excluded_original']).isdisjoint(r['metadata'] for r in s['selected'])
    assert s['selected'][22]['trial'] == 62 and s['retake_step'] == 23
    assert all(r['trial'] not in (26, 27) for r in s['selected'])
    meta = dict(selection=str(SELECTION), selection_sha=base.sha(SELECTION),
                code=base.sha(Path(__file__)), samples={},
                challenge=data.read(root/'challenge/challenge.json'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, n in COUNTS.items():
            if split == 'field':
                packed = pool.map(field_record, ((r, d.info['source']['weights'],
                                  d.info['latest_capture_ns']) for r in s['selected']))
                records, shots = zip(*packed)
                block = combine(shots)
                assert len(np.unique(block['ts'])) == 780
                assert np.array_equal(block['zone'], np.tile(ZONES, n//2))
                assert not np.isin(np.r_[block['image_hash'],block['raw_hash']], d.image_hash).any()
                assert len(set(zip(*(block[k][np.arange(n)%30<2].tolist() for k in
                                   ('zone','key','truth_white','nominal','side'))))) == 104
                meta.update(field_records=records, field_training_overlap=0)
            elif split == 'blank':
                block = blank_inputs()
            else:
                block = combine(list(pool.map(render_inputs, synthetic(split, cache))))
                if split == 'challenge':
                    assert hashlib.sha256(block['image_hash']).hexdigest() == meta['challenge']['sha256']
                else:
                    ids = d.part == dict(dev=5, prior_dev=3, prior_test=4)[split]
                    assert np.array_equal(block['image_hash'], d.image_hash[ids])
                    assert np.array_equal(block['key'], np.asarray(base.KEYS)[d.target[ids, 0]])
                    assert np.array_equal(block['side'], d.target[ids, 2])
                    assert np.array_equal(block['truth_white'], d.white[ids])
            assert all(len(v) == n for v in block.values())
            tmp = root/(split+'.part')
            with tmp.open('wb') as f:
                np.savez(f, **block)
            tmp.replace(root/(split+'.npz'))
            details = dict(n=n, found=int(block['ok'].sum()),
                           sha256=hashlib.sha256(block['pixels']).hexdigest())
            meta['samples'][split] = details
            print(split, n, 'checked, found', details['found'], flush=True)
            del block
    base.write_json(root/'inputs.json', meta)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    build(args.cache, args.workers)
