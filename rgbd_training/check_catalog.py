"""Offline 13-way feasibility check for one object per sheet. No robot or model writes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import BASE, INDICES, RAW, REF, SHEETS, height, region, rgbd
from recording import JOBS, MASKS, SAMPLES, SERIAL, session

DATA = BASE / 'paper_quick' / 'placements.json'
WEIGHTS = BASE / 'runs' / 'shapes_quick' / 'weights' / 'best.pt'
CAT = {key: label for key, _, label in SAMPLES if not key.endswith('_extra')}
KEYS = list(CAT)
MODES = ('rgbd_plain', 'depth', 'rgb', 'rgbd')
SINGLE = INDICES.index(16)
SEEDS = [42, 43, 44]
STEPS = 300
BATCH = 52
SIDE = 80
SPAN = 136.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sheets(full_validation=False):
    # No human polygons, file names or pose information are input to the classifier.
    meta = json.loads(DATA.read_text())
    if meta['reference_sha256'] != sha(REF) or meta['regions'] != {str(k): list(v) for k, v in SHEETS.items()}:
        raise ValueError('Check the printed sheet reference')
    jobs = {j['name']: j for j in JOBS}
    saved = session()['saved']
    groups = {2: [], 4: []}
    stamps = set()
    for source in meta['sources']:
        name = source['name']
        job = jobs[name]
        n = job['zone']
        key = job['group'].split('_', 1)[1]
        assert key in CAT and n == source['zone'] and job['group'] == source['group']
        assert source['split'] == {2: 'train', 4: 'val'}[n] and saved[name] == source['file']
        assert source['indices'] == INDICES
        with np.load(RAW / source['file'], allow_pickle=False) as f:
            bgr, depth, ts = f['bgr'], f['depth'], f['ts']
            assert str(f['serial']) == SERIAL and len(ts) == len(depth) == len(bgr) == 30
            assert ts[INDICES].tolist() == source['stamps'] and (np.diff(ts) > 0).all()
            assert stamps.isdisjoint(ts.tolist())
            stamps.update(ts.tolist())
        indices = range(30) if full_validation and n == 4 else INDICES
        frames = [rgbd(region(bgr[i], n), region(height(depth[i]), n)) for i in indices]
        groups[n].append((name, key, frames))
    assert len(KEYS) == 13 and len(stamps) == 3120
    for n in groups:
        assert len(groups[n]) == 52 and {v[1] for v in groups[n]} == set(KEYS)
    assert {name.replace('_02', '_04') for name, _, _ in groups[2]} == {r[0] for r in groups[4]}
    return groups


def centre(frame, zone, use_depth):
    # Two independent automatic centring methods. No RGB access in the depth-only run.
    if use_depth:
        foreground = cv2.medianBlur(frame[:, :, 3], 5) > 15 * 255 / 120
    else:
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
        foreground = (gray < 93) | (gray > 214)
    plane = foreground.astype('u1') & region(MASKS[zone], zone)
    plane = cv2.morphologyEx(plane, cv2.MORPH_OPEN, np.ones((5, 5), 'u1'))
    k, _, stats, centres = cv2.connectedComponentsWithStats(plane)
    if k == 1:
        return np.array(frame.shape[1::-1]) * .5
    return centres[1 + stats[1:, cv2.CC_STAT_AREA].argmax()]


def tensors(rows, zone):
    frames = [img for _, _, burst in rows for img in burst]
    xy = [np.array([centre(f, zone, d) for f in frames]) for d in (False, True)]
    data = torch.as_tensor(np.stack(frames), device='cuda').float().permute(0, 3, 1, 2) / 255
    pos = torch.as_tensor(np.stack(xy), device='cuda', dtype=torch.float32)
    truth = torch.tensor([KEYS.index(r[1]) for r in rows], device='cuda')
    return data, pos, truth


def build_net():
    layers = []
    channels = 4
    for width in (16, 32, 48, 80):
        for stride in (2, 1):
            layers += [nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                       nn.BatchNorm2d(width), nn.SiLU()]
            channels = width
    layers += [nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(80 * 9, len(KEYS))]
    return nn.Sequential(*layers).cuda().to(memory_format=torch.channels_last)


def crops(frames, centres, mode, augment):
    # Rotate around the estimated object centre in sensor pixels. The field of
    # view is fixed so the 40 mm and 42 mm boxes retain their size difference.
    n, _, h, w = frames.shape
    rand = torch.rand(n, 7, 1, 1, device=frames.device) * 2 - 1
    if not augment:
        rand.zero_()
    angle = rand[:, 0] * torch.pi
    c, s = angle.cos(), angle.sin()
    lin = (torch.arange(SIDE, device=frames.device) + .5 - SIDE / 2) * (SPAN / SIDE)
    y, x = torch.meshgrid(lin, lin, indexing='ij')
    u = centres[:, 0, None, None] + x * c - y * s + 3 * rand[:, 1]
    v = centres[:, 1, None, None] + y * c + x * s + 3 * rand[:, 2]
    grid = torch.stack([(u + .5) * 2 / w - 1, (v + .5) * 2 / h - 1], -1)
    # Reflect the RGB boundary only. Carry heights with nearest neighbours to
    # avoid inventing depths across holes. Keep the original paper pattern.
    col = F.grid_sample(frames[:, :3], grid, padding_mode='reflection', align_corners=False)
    z = F.grid_sample(frames[:, 3:], grid, mode='nearest', align_corners=False)
    if augment:
        col = (col * (1 + .10 * rand[:, 3:4]) + .055 * rand[:, 4:5]).clamp_(0, 1)
        keep = (z > 0) & (torch.rand_like(z) > .04 * (1 + rand[:, 5:6]))
        z = (z + (torch.randn_like(z) * 1.5 + 2 * rand[:, 6:7]) / 120).clamp_(0, 1) * keep
    col = (col - .65) * 2
    if mode == 'depth':
        col.zero_()
    if mode == 'rgb':
        z.zero_()
    return torch.cat([col, z], 1).contiguous(memory_format=torch.channels_last)

def fit_predict(train, val, mode, seed, steps=STEPS):
    torch.manual_seed(seed)
    net = build_net()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00006)
    t, xy, labels = train
    loc = int(mode == 'depth')
    # Same training frame schedule in all conditions. Sample every class equally.
    bucket = [torch.where(labels == j)[0] for j in range(len(KEYS))]
    generator = torch.Generator(device='cuda').manual_seed(seed)
    indices = torch.stack([b[torch.randint(len(b), (steps, BATCH // len(KEYS)),
                            generator=generator, device='cuda')] for b in bucket], 1).flatten(1)
    times = torch.randint(len(INDICES), indices.shape, generator=generator, device='cuda')
    for batch, step in zip(indices, times):
        ids = batch * len(INDICES) + step
        a = crops(t[ids], xy[loc, ids], mode, mode != 'rgbd_plain')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = net(a)
            loss = F.cross_entropy(logits, labels[batch])
        loss.backward()
        opt.step()
        scheduler.step()
    net.eval()
    x, xy, _ = val
    with torch.no_grad():
        probs = []
        for frames, pos in zip(x.split(BATCH), xy[loc].split(BATCH)):
            probs.append(net(crops(frames, pos, mode, False)).softmax(1))
        scores = torch.cat(probs).cpu().numpy().reshape(len(val[2]), -1, len(KEYS))
        assert np.isfinite(scores).all()
        return scores


def summary(expected, single, voted):
    def count(preds):
        return sum(a == b for a, b in zip(expected, preds))
    assert len(expected) == len(single) == len(voted)
    return dict(single=count(single), burst=count(voted), single_predictions=single, burst_predictions=voted)


def describe(expected, scores):
    keys = np.array(KEYS)
    return summary(expected, keys[scores[:, SINGLE].argmax(1)].tolist(),
                   keys[scores.mean(1).argmax(1)].tolist())


def geometry(rows):
    # Existing three-family RGB-D YOLO supplies the mask only. Count the actual
    # catalogue key selected by the current projection fit, with misses included.
    from shape_compare import compare
    from surfaces import silhouette
    from ultralytics import YOLO
    net = YOLO(WEIGHTS)
    single, voted = [], []
    for _, _, frames in rows:
        masks = silhouette(net, frames)
        preds = [fit['key'] if (fit := compare(frame, 4, m)) else '-' for frame, m in zip(frames, masks)]
        single.append(preds[SINGLE])
        key, votes = Counter(preds).most_common(1)[0]
        voted.append(key if votes > len(preds) / 2 else '-')
    return summary([r[1] for r in rows], single, voted)



FAMILIES = {key: kind for key, kind, _ in SAMPLES if key in CAT}
LONG_STEPS = 1500


def agreement_gate(direct, fit):
    """Use the learned size if families agree or the projection fit is missing."""
    return direct if fit == '-' or FAMILIES[direct] == FAMILIES[fit] else fit


def check_times(info):
    """Test all frames individually. Each row remains a single static placement."""
    from shape_compare import compare
    from surfaces import silhouette
    from ultralytics import YOLO
    groups = read_sheets(full_validation=True)
    rows = groups[4]
    assert info['validation'] == [r[0] for r in rows]
    expected = [r[1] for r in rows]
    assert info['expected'] == expected
    train, val = tensors(groups[2], 2), tensors(rows, 4)
    each_seed, outputs = [], []
    for seed in SEEDS:
        scores = fit_predict(train, val, 'rgbd', seed, steps=LONG_STEPS)
        one = describe(expected, scores[:, INDICES])
        each_seed.append(one)
        outputs.append(scores)
        print('extended', seed, one['single'], one['burst'], flush=True)
    del train, val
    torch.cuda.empty_cache()
    net = YOLO(WEIGHTS)
    raw = []
    for _, _, frames in rows:
        preds = []
        for i in range(0, len(frames), 8):
            block = frames[i:i+8]
            for frame, mask in zip(block, silhouette(net, block)):
                fit = compare(frame, 4, mask)
                preds.append(fit['key'] if fit else '-')
        raw.append(preds)
    geo = np.asarray(raw)
    scores = np.mean(outputs, axis=0)
    direct = np.asarray(KEYS)[scores.argmax(2)]
    hybrid = np.vectorize(agreement_gate)(direct, geo)
    y = np.asarray(expected)[:, None]
    def stats(matrix):
        assert matrix.shape == (52, 30)
        correct = matrix == y
        return dict(frame16=int(correct[:, 16].sum()), hits_per_time=correct.sum(0).tolist(),
                    hits_per_placement=correct.sum(1).tolist(), total=int(correct.sum()),
                    hits_outside_eight=int(correct[:, [i for i in range(30) if i not in INDICES]].sum()),
                    stable_majority=int((correct.sum(1) > 15).sum()), predictions=matrix.tolist())
    result = dict(steps=LONG_STEPS, inputs_per_seed=LONG_STEPS * BATCH, seeds=SEEDS,
                  note='Exploratory fusion chosen after looking at zone 4. Same objects and '
                       'background. The 30 frames are repeated views, not independent examples.',
                  rule='Use CNN if same family or geometry missing. Use geometry otherwise.',
                  runs=each_seed, ensemble=describe(expected, scores[:, INDICES]),
                  direct=stats(direct), geometry=stats(geo), hybrid=stats(hybrid))
    for name in ('direct', 'geometry', 'hybrid'):
        m = result[name]
        print(name, m['frame16'], m['total'], min(m['hits_per_time']), max(m['hits_per_time']))
    info['extended'] = result


def main(output):
    if output is not None and output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    groups = read_sheets()
    rows = groups[4]
    truth = [r[1] for r in rows]
    info = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                source=str(DATA), source_sha256=sha(DATA), reference_sha256=sha(REF),
                baseline_weights_sha256=sha(WEIGHTS), script_sha256=sha(Path(__file__)),
                dimensions_mm=CAT, train_zone=2, validation_zone=4, placements_per_zone=len(rows),
                frames=INDICES, single_frame=INDICES[SINGLE], seeds=SEEDS, steps=STEPS,
                batch=BATCH, validation=[r[0] for r in rows], expected=truth,
                scope='One known object per sheet, same physical objects, development data. '
                      'Labels from capture plan, not independently measured. No robot or deployment.',
                aggregation='CNN burst mean probabilities, geometry strict majority. A dash is a miss.',
                models={})
    print(info['device'], 'train 2, check 4, pairs', len(rows) * len(INDICES), flush=True)
    train, val = [tensors(groups[z], z) for z in (2, 4)]
    for mode in MODES:
        repeats, predictions = [], []
        for seed in SEEDS:
            p = fit_predict(train, val, mode, seed)
            result = describe(truth, p)
            print(mode, seed, result['single'], result['burst'], flush=True)
            repeats.append(result)
            predictions.append(p)
        info['models'][mode] = dict(runs=repeats, ensemble=describe(truth, np.mean(predictions, axis=0)))
    info['peak_mib_classifier'] = round(torch.cuda.max_memory_allocated() / 2**20)
    del train, val
    torch.cuda.empty_cache()
    info['geometry'] = geometry(rows)
    print('geometry', info['geometry']['single'], info['geometry']['burst'], flush=True)
    check_times(info)
    if output is not None:
        with output.open('x', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
            f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Save metrics and predictions to a new JSON file')
    main(parser.parse_args().output)
