"""Generate new, paired RGB-D test views without modifying the training corpus.

Each of the 104 physical configurations gets every 15-degree angular bin
once. Each scene is rendered once, both with and without a sticker. Only the
six background timestamps already reserved for validation are eligible.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np

import field_augment as gen
import field_cache as data
import field_data
import scene_sticker
import train_catalog as base

SEED = 618743255
CYCLES = 24
STYLES = ('white', 'outline', 'yellow', 'blue')


def jobs():
    labels, pairs, _ = gen.scenes.plan(CYCLES, SEED)
    schedule = [[] for _ in range(CYCLES)]
    rng = np.random.default_rng(SEED + 1)
    bins = {name: rng.permutation(CYCLES) for name in labels}
    films = {name: rng.permutation(np.repeat(STYLES, 6)) for name in labels}
    for pair in pairs:
        bg = int(rng.integers(39, 45))
        for pane in ('two', 'four'):
            name, cycle = pair[pane]
            job = dict(seed=int(rng.integers(0, 2**62)), light=pair['light'], background=bg,
                       yaw=float(15*bins[name][cycle]+rng.uniform(0., 15.)),
                       style=str(films[name][cycle]), requested_mm=float(rng.uniform(22., 32.)))
            schedule[cycle].append((labels[name], job))
    return schedule


def render(spec):
    path, work = spec
    frames, names, centers, angles, styles, seeds, backgrounds = [], [], [], [], [], [], []
    for label, job in work:
        twins, mask, clean, meta, _ = gen.draw(label, job, True)
        assert len(twins) == 2 and twins[0][2] == 'none' and twins[1][2] in STYLES
        a, b = twins[0][0], twins[1][0]
        assert np.array_equal(a[:, :, 3], b[:, :, 3]) and np.any(a[:, :, :3] != b[:, :, :3])
        assert np.array_equal(a[~mask], b[~mask]) and abs(clean.max()-label['height_mm']) < .01
        for image, _, style in twins:
            frames.append(image)
            names.append(label['name'])
            centers.append(meta['center_px'])
            angles.append(job['yaw'])
            styles.append(style)
            seeds.append(job['seed'])
            backgrounds.append(job['background'])
    x = field_data.processed(frames, [row for row, _ in work for _ in range(2)], centers, angles)
    sig = np.asarray([hashlib.sha256(v).digest()[:16] for v in x['pixels']], dtype='V16')
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f, frames=frames, names=names, center_px=centers, yaw=angles, style=styles,
                 seed=seeds, background=backgrounds, image_hash=sig, found=x['present'])
    tmp.replace(path)
    return path.name, hashlib.sha256(sig).hexdigest()


def build(cache, workers=3):
    cv2.setNumThreads(1)
    cfg, old = field_data.index(data.AUG)
    assert SEED != cfg['seed'] and cfg['labels'] == gen.scenes.plan(1, SEED)[0]
    for k, file in [('source', gen.__file__), ('renderer', gen.scene.__file__),
                    ('stickers', scene_sticker.__file__), ('sampler', gen.scenes.__file__)]:
        assert cfg[k] == gen.scenes.sha(file)
    root = Path(cache) / 'evaluation' / 'challenge'
    root.mkdir(exist_ok=True, parents=True)
    origin = data.load(cache)
    tasks = [(root/f'{i:02d}.npz', rows) for i, rows in enumerate(jobs())]
    assert len(tasks) == 24 and all(len(w) == 104 for _, w in tasks)
    with ProcessPoolExecutor(max_workers=workers, initializer=gen.init_render,
                             initargs=(data.AUG,)) as pool:
        digests = dict(pool.map(render, tasks))
    counts, styles = Counter(), Counter()
    sigs, seeds, bgs = [], [], set()
    found = 0
    for path, _ in tasks:
        with np.load(path, allow_pickle=False) as a:
            sigs.append(a['image_hash'])
            assert hashlib.sha256(sigs[-1]).hexdigest() == digests[path.name]
            assert (a['style'][::2] == 'none').all() and (a['style'][1::2] != 'none').all()
            counts.update(zip(a['names'][::2], (a['yaw'][::2]//15).astype('i')))
            styles.update(zip(a['names'][1::2], a['style'][1::2]))
            seeds.extend(a['seed'][::2].tolist())
            bgs.update(a['background'].tolist())
            found += int(a['found'].sum())
    assert len(counts) == 104*24 and set(counts.values()) == {1}
    assert len(styles) == 104*4 and set(styles.values()) == {6}
    assert bgs == set(range(39, 45)) and len(set(seeds)) == 104*24
    observed = np.concatenate(sigs)
    assert len(np.unique(observed)) == len(observed) == 4992
    assert not np.isin(observed, origin.image_hash).any()
    for rec in old['batches']:
        with np.load(data.AUG/rec['file'], allow_pickle=False) as a:
            assert not set(seeds).intersection(a['seed'].tolist())
            if rec['split'] == 'train':
                assert not bgs.intersection(a['background'].tolist())
    out = dict(generator=base.sha(Path(__file__)), seed=SEED, angles=24, angle_bin_deg=15,
               conditions=104, per_style=624, styles=list(STYLES), backgrounds=sorted(bgs),
               background_sha=base.sha(data.AUG/'background.npz'), development_backgrounds_reused=True,
               clean_sticker_pairs=len(seeds), detector_found=found, frames=len(observed),
               train_or_development_image_overlap=0, prior_augmentation_seed_overlap=0,
               sha256=hashlib.sha256(observed).hexdigest(), batches=digests)
    base.write_json(root/'challenge.json', out)
    print('Challenge validated', len(seeds), 'new placements,', found, '/', len(observed), 'detected.')
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    build(args.cache, args.workers)
