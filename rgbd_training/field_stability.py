"""Extra offline checks. Real video replays and altered-input experiments stay separate.

No additional optimiser steps, model selection or adjustment to the on-site
detector. Changed inputs are never written back as training or camera frames.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

import color_pose_results as color
import compare_core as core
import field_cache as data
import field_evaluate as score
import field_fusion as fusion
import field_replay as replay
import train_catalog as base

CASES = ('unchanged', 'dim_10', 'bright_10', 'missing_40', 'no_depth')
METHODS = ('routed', 'joint')
SEED = 423371972


def raw_frames():
    pairs = []
    for item in data.read(replay.SELECTION)['selected']:
        with np.load(item['rgbd'],allow_pickle=False) as a:
            for rgb, depth in zip(a['bgr'],a['depth'],strict=True):
                pairs.extend(core.crops(rgb,depth))
    assert len(pairs)==1560
    return np.stack(pairs)


def alter(frames, case):
    if case == 'unchanged':
        return frames
    x = frames.copy()
    if case in ('dim_10', 'bright_10'):
        factor = .90 if case == 'dim_10' else 1.10
        for im in x:
            im[:,:,:3] = np.rint(im[:,:,:3]*factor).clip(0,255).astype('u1')
    elif case == 'missing_40':
        # Deliberately extreme, locally correlated 8-pixel blocks. Keep the RGB signal intact.
        rng = np.random.default_rng(SEED)
        for im in x:
            keep = rng.uniform(size=(19,28)) >= .40
            im[:,:,3] *= keep.repeat(8,0).repeat(8,1)[:148]
    elif case == 'no_depth':
        x[:,:,:,3] = 0
    else:
        raise ValueError(case)
    return x


def direct_records(predictor, frames, zones):
    """Use the original deployment loader as a check independent of the new fusion module."""
    rows = []
    for i in range(0,len(frames),104):
        block = predictor.predict(list(frames[i:i+104]),list(zones[i:i+104]))
        for pair in zip(*(block[m] for m in METHODS),strict=True):
            row = {}
            for name, item in zip(METHODS, pair, strict=True):
                key = '-' if item is None else str(item['key'])
                row[name] = dict(direct=key, combined=key, color=None, pose=None,
                                 center_mm=None, height_mm=None, yaw_deg=None)
                if item is not None:
                    row[name].update(color=item['color'], pose='side' if item['side'] else 'upright')
            rows.append(row)
    return rows


def decisions(rows, x, window=15, start=0):
    assert 0 <= start <= 15-window and len(rows)==1560
    values = defaultdict(list)
    for j in range(0,len(rows),30):
        left = j + 2*start
        results = core.aggregate(rows[left:left+2*window])
        for offset, output in enumerate(results):
            i = j+offset
            for name, r in output.items():
                correct = r['direct']==x.key[i]
                posture = r['pose']==('side' if x.side[i] else 'upright')
                colour = r['color']==('white' if x.truth_white[i] else 'black')
                values[name].append([correct, posture, colour, correct and posture and colour,
                                     r['direct']=='-', r['direct'] is None])
    return {k:np.asarray(v, bool) for k,v in values.items()}


def timing(rows, x):
    sections = {}
    stamps = x.ts[::2].reshape(52,15)
    for length in (1,3,5,9,15):
        all_votes = [decisions(rows,x,length,j) for j in range(16-length)]
        elapsed = (stamps[:,length-1:] - stamps[:,:16-length])*1e-6
        loop = dict(median_span_ms=float(np.median(elapsed)), windows_per_placement=len(all_votes))
        for name in all_votes[0]:
            a = np.stack([v[name] for v in all_votes])
            per = a.sum(axis=1)
            loop[name] = {
                k:dict(min=int(per[:,i].min()),max=int(per[:,i].max()),
                       mean=float(per[:,i].mean()), always=int(a[:,:,i].all(0).sum()))
                for i,k in enumerate(('direct','pose','color','all_three'))}
        sections[str(length)] = loop
    return sections


def test(cache, old, device):
    tag = 'before' if old else 'after'
    dst = score.DEST/tag
    summary = data.read(dst/'scores.json')
    path = (data.PARENT if old else data.ROOT)/'exports'
    assert summary['weights'] == score.packed_weights(path)
    x = replay.load(cache,'field')
    with np.load(dst/'field.npz', allow_pickle=False) as src:
        rows = fusion.records(x,src)
    spec = dict(version=tag, seed=SEED, source=base.sha(Path(__file__)), images=1560,
                model=summary['weights'], scores=base.sha(dst/'scores.json'), device=device,
                temporal=timing(rows,x), experiments={})
    model = color.OfflineModels(path,device)
    orig = raw_frames()
    blank = replay.blank_inputs()
    assert not blank['ok'].any()
    for case in CASES:
        frames = alter(orig,case)
        direct = direct_records(model,frames,x.zone)
        if case == 'unchanged':
            mismatch = 0
            for a,b in zip(rows,direct,strict=True):
                mismatch += sum(a[k][v]!=b[k][v] for k in METHODS for v in ('direct','color','pose'))
            spec.update(loader_checks=6*len(rows),mismatches=int(mismatch))
            assert mismatch == 0
        stats = decisions(direct,x)
        labels = ('direct','pose','color','all_three','empty','undecided')
        result = {m:{k:int(a[:,i].sum()) for i,k in enumerate(labels)} for m,a in stats.items()}
        result['input_hash'] = hashlib.sha256(frames).hexdigest()
        result['observed_regions'] = int(sum(r['routed']['direct']!='-' for r in direct))
        if case == 'unchanged':
            for m in METHODS:
                assert all(result[m][k] == summary['tests']['field'][m]['all'][k] for k in labels[:4])
        spec['experiments'][case] = result
        print(tag, case, result['routed'], flush=True)
        del frames
    base.write_json(dst/'stability.json',spec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--stage',choices=('before','after'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    test(args.cache,args.stage=='before',args.device)
