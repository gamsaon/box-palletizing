"""Repeatable offline comparisons on locked inputs and fixed decision rules.

Run field_cache, field_challenge, field_replay, then this file with --freeze
before scoring. A prior run with --baseline-only checks the replay against
the operator's saved decisions. Neither path writes to any old model or data.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import compare_core as original
import field_cache as data
import field_challenge as challenge
import field_fusion as fusion
import field_replay as replay
import pose_targets as pose
import train_catalog as base

DEST = data.ROOT/'evaluation'
METHODS = fusion.METHODS
METRICS = ('direct', 'combined', 'pose', 'color', 'all_three', 'combined_all', 'fixed', 'broken')


def write_csv(path, rows):
    tmp = path.with_suffix('.part')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def contract(cache):
    sources = [Path(m.__file__) for m in (data, challenge, replay, fusion, base, original, pose,
               original.boxes, original.color, original.boxes.boxes)]
    inputs = data.read(cache/'evaluation/inputs.json')
    assert inputs['code'] == base.sha(Path(replay.__file__))
    assert inputs['challenge']['generator'] == base.sha(Path(challenge.__file__))
    assert inputs['selection_sha'] == base.sha(replay.SELECTION)
    return dict(appearance_and_fusion={p.name:base.sha(p) for p in sources},
                plan=base.sha(data.ROOT/'plan.json'), sources=data.sources(), inputs=inputs,
                targets=dict(real_direct=0.99, real_pose=0.99, focus_marked=0.97,
                             preserve_color_hits=104, reduce_old_merge_harm_from=5),
                primary='routed', diagnostic='joint', candidate='confirm',
                candidate_rule='Equal mean of routed and joint posteriors. Preserve agreement. '
                               'Only resolve disagreements using a supported projection.',
                field_unit='one placement per sheet per step after 15 timestamp votes',
                selection='No test images or test predictions used for fitting or early stopping.')


def freeze(cache):
    DEST.mkdir(exist_ok=True)
    path = DEST/'protocol.json'
    info = contract(cache)
    if path.exists():
        actual = data.read(path)
        assert actual['locked'] == info, 'Evaluation contract changed'
        return
    base.write_json(path, dict(utc=datetime.now(timezone.utc).isoformat(), locked=info))
    print('Locked input hashes and size-fusion rule', base.sha(path), flush=True)


def summarize(measures, ix):
    return dict(n=int(ix.sum()), **{k:int(v[ix].sum()) for k,v in measures.items()})


def outcomes(direct, fused, posture, colour):
    return dict(direct=direct, combined=fused, pose=posture, color=colour,
                all_three=direct & posture & colour, combined_all=fused & posture & colour,
                fixed=~direct & fused, broken=direct & ~fused)


def grade_synthetic(x, votes, split):
    labels, raw = fusion.arrays(x, votes)
    cols = x.ok & (x.white == x.truth_white)
    groups = dict(all=np.ones(len(x.ok), bool), black=~x.truth_white, white=x.truth_white,
                  sheet_2=x.zone==2, sheet_4=x.zone==4, upright=~x.side, side=x.side)
    if split in ('dev', 'challenge'):
        marked = x.style != 'none'
        groups.update(marked=marked, clean=~marked)
        if split == 'dev':
            groups.update(focus_marked=marked & (x.batch >= 72),
                          focus_clean=~marked & (x.batch >= 72))
        for style in challenge.STYLES:
            groups['style_'+style] = x.style == style
    groups.update({k: x.key == k for k in base.KEYS})
    if split == 'challenge':
        groups.update({f'angle_{j*15:03d}': x.yaw//15 == j for j in range(24)})
        assert all(groups[f'angle_{j*15:03d}'].sum() == 208 for j in range(24))
    results = {}
    for method in METHODS:
        key, q = labels[method], raw[method]
        old = labels[{'routed':'old_merge', 'joint':'old_joint'}.get(method, 'confirm')]
        pose_ok = x.ok & (q[:,16:18].argmax(1) == x.side)
        vals = outcomes(key==x.key, old==x.key, pose_ok, cols)
        res = {g:summarize(vals, rows) for g,rows in groups.items()}
        conf = q[:,:13].max(1)
        eligible = x.ok & vals['all_three']
        res['geometry_detected'] = pose.metrics(q[:,18:], x.aux)
        res['geometry_matched'] = pose.metrics(q[eligible,18:], x.aux[eligible])
        res['uncertain'] = dict(detector_misses=int((~x.ok).sum()),
                                overconfident_errors=int(((conf>.90)&~vals['direct']).sum()))
        if split == 'challenge':
            assert np.array_equal(x.name[::2], x.name[1::2])
            assert np.all(x.style[::2]=='none') and np.all(x.style[1::2]!='none')
            res['sticker_changes'] = {'new_errors': int((vals['direct'][::2] & ~vals['direct'][1::2]).sum()),
                                      'corrected': int((~vals['direct'][::2] & vals['direct'][1::2]).sum())}
        res['errors'] = [dict(index=int(i), name=str(x.name[i]), style=str(x.style[i]),
                              batch=int(x.batch[i]), yaw=float(x.yaw[i]), prediction=str(key[i]),
                              detected=bool(x.ok[i]), pose_ok=bool(pose_ok[i]), color_ok=bool(cols[i]))
                         for i in np.flatnonzero(~vals['all_three'])]
        results[method] = res
    return results


def scalar(v):
    return v.item() if isinstance(v, np.generic) else v


def placement_rows(x, votes, old):
    block = fusion.records(x, votes)
    raw = fusion.arrays(x, votes)[1]
    rows = []
    audit = Counter()
    selected = data.read(replay.SELECTION)['selected']
    for start in range(0, len(block), 30):
        step = int(x.step[start])
        assert np.all(x.step[start:start+30]==step) and step == start//30+1
        entry = selected[step-1]
        assert entry['trial'] == int(x.trial[start])
        meta = data.read(entry['metadata'])
        chunk = block[start:start+30]
        aggregate = original.aggregate(chunk)
        if old:
            for guessed, saved in zip(chunk, meta['frames'], strict=True):
                for name, src in [('routed','final'),('joint','joint')]:
                    for prop in ('direct','combined','pose','color'):
                        audit['frame_checks'] += 1
                        audit['frame_mismatches'] += int(guessed[name][prop]!=saved[src][prop])
        for i in range(2):
            j = start+i
            ix = np.arange(j,start+30,2)
            for name, r in aggregate[i].items():
                if old and name in ('routed','joint'):
                    src = 'final' if name=='routed' else 'joint'
                    saved = meta['summary'][i][src]
                    for k in ('direct','direct_votes','combined','combined_votes','color','pose'):
                        audit['summary_checks'] += 1
                        if r[k] != saved[k]:
                            raise ValueError((step, int(x.zone[j]), src, k, r[k], saved[k]))
                ref = meta['truth'][i]
                grade = original.grade(r, ref)
                assert all(grade[f+'_error'] is None for f in ('height_mm','center_mm','yaw_deg'))
                attrs = {k:scalar(v) for k,v in r.items()}
                attrs['confidence'] = float(np.median(raw[name][ix,:13].max(1)))
                row = dict(step=step, trial=int(x.trial[j]), zone=int(x.zone[j]),
                           expected=ref['key'], expected_color=ref['color'],
                           expected_pose=ref['pose'], nominal_mm=int(x.nominal[j]),
                           base_face=meta['case']['base_face'], method=name, **attrs)
                row.update({k:int(v) for k,v in grade.items() if k.endswith('_ok')})
                row['all_three_ok'] = row['direct_ok']*row['pose_ok']*row['color_ok']
                row['combined_all_ok'] = row['combined_ok']*row['pose_ok']*row['color_ok']
                rows.append(row)
    assert len(rows) == 104*len(METHODS)
    if old:
        assert audit['frame_checks'] == 12480 and audit['summary_checks'] == 1248
    return rows, dict(audit)


def grade_placements(rows):
    scores = {}
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        assert len(group) == 104
        key, col, loc = (np.array([r[k] for r in group]) for k in ('expected','expected_color','zone'))
        values = outcomes(*(np.array([r[k+'_ok'] for r in group],bool)
                            for k in ('direct','combined','pose','color')))
        filters = dict(all=np.ones(104,bool), black=col=='black', white=col=='white',
                       sheet_2=loc==2, sheet_4=loc==4, upright=np.array([r['expected_pose']=='upright'
                       for r in group]), side=np.array([r['expected_pose']=='side' for r in group]))
        filters.update({k:key==k for k in base.KEYS})
        detail = {g:summarize(values, ix) for g,ix in filters.items()}
        detail['errors'] = [r for r in group if not (r['all_three_ok'] and r['combined_ok'])]
        # The case sheet supplies nominal dimensions only. They are never fed back to inference.
        gap = [abs(r['height_mm']-r['nominal_mm']) for r in group if r['height_mm'] is not None]
        detail['nominal_difference_mm'] = pose._stats(np.asarray(gap))
        detail['undecided'] = {k:sum(r[k] is None for r in group) for k in ('direct','combined','pose')}
        scores[method] = detail
    return scores


def packed_weights(folder):
    return {f:base.sha(folder/f) for f in ('black.pt','white.pt','joint.pt')}


def compare(cache, old, device):
    label = 'before' if old else 'after'
    target = DEST/label
    target.mkdir(exist_ok=True)
    folder = (data.PARENT if old else data.ROOT)/'exports'
    previous = data.fingerprints()
    checksums = packed_weights(folder)
    if not old:
        assert checksums == data.read(data.ROOT/'complete.json')['weights']
    else:
        assert all(previous[name] == h for name,h in checksums.items())
    protocol = data.read(DEST/'protocol.json')['locked']
    engine = fusion.Predictor(folder, device)
    report = dict(version=label, weights=checksums, device=device, tests={}, output_hashes={},
                  protocol=base.sha(DEST/'protocol.json'), evaluator=base.sha(Path(__file__)))
    for split, count in replay.COUNTS.items():
        x = replay.load(cache, split)
        expected = protocol['inputs']['samples'][split]
        assert count == len(x.ok) and hashlib.sha256(x.pixels).hexdigest() == expected['sha256']
        logits = engine.infer(x.pixels,x.xy,x.ok,x.white,x.uv,x.features)
        # Save numerical evidence, without storing any new camera images.
        saved = target/(split+'.npz')
        tmp = saved.with_suffix('.part')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **logits)
        tmp.replace(saved)
        report['output_hashes'][saved.name] = base.sha(saved)
        if split == 'field':
            rows, report['replay_checks'] = placement_rows(x, logits, old)
            write_csv(target/'placements.csv',rows)
            metrics = grade_placements(rows)
            if old:
                r = metrics['routed']['all']
                assert (r['direct'], r['combined'], r['pose'], r['color'], r['all_three'])==(100,97,101,104,97)
                assert (r['fixed'],r['broken']) == (2,5)
                print('Original replay', report['replay_checks'])
        elif split == 'blank':
            pred, _ = fusion.arrays(x, logits)
            metrics = {k:dict(n=count, false_objects=int((v!='-').sum()),
                              archived=int((v[:80]!='-').sum()), printed_board=int((v[80:]!='-').sum()))
                       for k,v in pred.items()}
        else:
            metrics = grade_synthetic(x, logits, split)
            if old and split=='dev':
                r = metrics['routed']['all']
                assert (r['direct'],r['combined'],r['pose'],r['color']) == (1254,1201,1290,1328)
                assert metrics['routed']['focus_marked']['direct'] == 307
        report['tests'][split] = metrics
        if split != 'blank':
            info = [tuple(metrics[k]['all'][p] for p in ('direct','combined','pose','all_three'))
                    for k in ('routed','joint','confirm')]
        else:
            info = metrics['routed']
        print(label, split, count, info, flush=True)
        del x, logits
    assert previous == data.fingerprints() and checksums == packed_weights(folder)
    base.write_json(target/'scores.json', report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--baseline-only', action='store_true')
    p.add_argument('--reuse-baseline', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.freeze:
        freeze(args.cache)
        return
    protocol = DEST/'protocol.json'
    if data.read(protocol)['locked'] != contract(args.cache):
        raise ValueError('Evaluation inputs or method changed')
    if not args.baseline_only and not (data.ROOT/'complete.json').is_file():
        raise RuntimeError('Wait until all exports are finished')
    if args.reuse_baseline:
        before = data.read(DEST/'before/scores.json')
        assert before['protocol'] == base.sha(protocol) and before['evaluator']==base.sha(Path(__file__))
        assert before['device']==args.device
        assert all(base.sha(DEST/'before'/k)==v for k,v in before['output_hashes'].items())
    else:
        compare(args.cache, True, args.device)
    if not args.baseline_only:
        compare(args.cache, False, args.device)


if __name__ == '__main__':
    main()
