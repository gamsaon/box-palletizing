"""Post-evaluation analysis, never part of the locked trial or a live robot.

The field replays motivated this hypothesis. They cannot validate its
generalisation. Test the same fixed rule on new simulated placements too.
No model fitting, per-object rules, nominal test labels or numeric motion
thresholds enter decide().
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

import compare_core as core
import field_cache as data
import field_challenge as ch
import field_data
import field_evaluate as ev
import field_fusion as fusion
import field_replay as replay
import pose_targets as pose
import train_catalog as base

SEED = 2045017406
KEYS = fusion.KEYS
FAMILY = np.asarray(['BCH'.index(base.FAMILIES[k]) for k in KEYS])
BOX_KEYS = fusion.boxes.KEYS


def hierarchy(p, ok):
    family = p[:,13:16].argmax(1)
    # Each family has at least two objects. Rank members within that family.
    score = np.where(family[:,None]==FAMILY[None,:],p[:,:13],-1.)
    order = np.argsort(-score,axis=1,kind='stable')
    return tuple(np.where(ok, KEYS[order[:,j]], '-') for j in (0,1))


def decide(routed, joint, ok, projection, expert, residual):
    """Coarse shape then size. Only boxes have an independent dimensional expert.

    Promote the next box only with three agreeing geometric/specialist
    estimates and a closer predicted height at the inferred posture.
    """
    average = .5*(routed+joint)
    top, runner = hierarchy(average,ok)
    side = joint[:,16:18].argmax(1).astype(bool)
    height_mm = average[:,20]*pose.HEIGHT_SCALE + pose.HEIGHT_OFFSET
    net_box = BOX_KEYS[expert.argmax(1)]
    face_box = np.where(np.isfinite(residual).all(1), BOX_KEYS[residual.argmin(1)], '-')
    check = ok & (projection==runner) & (net_box==runner) & (face_box==runner)
    result = top.copy()
    for i in np.flatnonzero(check):
        def gap(k):
            dims = pose.size[k]
            return min(abs(height_mm[i]-s) for s in (dims[:2] if side[i] else dims[-1:]))
        if gap(runner[i]) < gap(top[i]):
            result[i] = runner[i]
    return dict(routed= fusion.classify(routed,ok), joint=fusion.classify(joint,ok),
                family_routed=hierarchy(routed,ok)[0], family_joint=hierarchy(joint,ok)[0],
                family_mean=top, checked=result)


def predict(x,v):
    a,b = v['routed'].mean(0),v['joint'].mean(0)
    keys = decide(a,b,x.ok,x.geometry,v['specialist'],x.cost)
    sides = {k: (a if k in ('routed','family_routed') else b)[:,16:18].argmax(1).astype(bool)
             for k in keys}
    return keys,sides


def objects(keys, side, ok, white):
    rows = []
    for i, present in enumerate(ok):
        row = {}
        for name, vec in keys.items():
            row[name] = dict(direct=str(vec[i]),combined=str(vec[i]),
                    color=('white' if white[i] else 'black') if present else None,
                    pose=('side' if side[name][i] else 'upright') if present else None,
                    center_mm=None,height_mm=None,yaw_deg=None)
        rows.append(row)
    return rows


def field(cache):
    x = replay.load(cache,'field')
    with np.load(ev.DEST/'after/field.npz',allow_pickle=False) as v:
        keys,posture = predict(x,v)
    records = objects(keys,posture,x.ok,x.white)
    rows=[]
    for start in range(0,len(x.ok),30):
        for z, aggregate in enumerate(core.aggregate(records[start:start+30])):
            i = start+z
            target = dict(key=str(x.key[i]),color='white' if x.truth_white[i] else 'black',
                          pose='side' if x.side[i] else 'upright',height_mm=None,center_mm=None)
            for name, preds in aggregate.items():
                grades=core.grade(preds,target)
                rows.append(dict(step=int(x.step[i]),zone=int(x.zone[i]),method=name,
                        expected=target['key'],expected_color=target['color'],expected_pose=target['pose'],
                        direct=preds['direct'],direct_votes=preds['direct_votes'],pose=preds['pose'],
                        color=preds['color'],direct_ok=grades['direct_ok'],combined_ok=grades['direct_ok'],
                        color_ok=grades['color_ok'],pose_ok=grades['pose_ok'],
                        all_three_ok=grades['color_ok']*grades['pose_ok']*grades['direct_ok']))
    results={}
    for k in keys:
        group=[r for r in rows if r['method']==k]
        assert len(group)==104
        results[k]=dict(n=104,errors=[r for r in group if not r['all_three_ok']],
                        **{v:sum(r[v+'_ok'] for r in group) for v in ('direct','pose','color','all_three')})
    ev.write_csv(ev.DEST/'exploration.csv',rows)
    return results


def statistics(x,v):
    ids,side = predict(x,v)
    result={}
    for name,k in ids.items():
        right = k==x.key
        correct = x.ok & (side[name]==x.side)
        three = right & correct & (x.white==x.truth_white)
        matched = x.style!='none'
        result[name]=dict(n=len(k),direct=int(right.sum()),pose=int(correct.sum()),
                          all_three=int(three.sum()),marked_n=int(matched.sum()),
                          marked_direct=int((right & matched).sum()),
                          fixed=int(((ids['routed']!=x.key) & right).sum()),
                          broken=int(((ids['routed']==x.key) & ~right).sum()))
    return result


def fresh(cache,workers):
    """Second reserved random draw. Shared renderer and six backgrounds, different seeds and poses."""
    p = cache/'evaluation'/'fresh'
    p.mkdir(exist_ok=True)
    orig = ch.SEED
    assert orig != SEED
    try:
        ch.SEED = SEED
        tasks=[(p/f'{i:02d}.npz',work) for i,work in enumerate(ch.jobs())]
    finally:
        ch.SEED=orig
    cfg, manifest=field_data.index(data.AUG)
    old=cache/'evaluation/challenge'
    with ProcessPoolExecutor(max_workers=workers,initializer=ch.gen.init_render,
                             initargs=(data.AUG,)) as pool:
        hashes=dict(pool.map(ch.render,tasks))
        inputs=pool.map(replay.render_inputs,((path,cfg['labels'],hashes[path.name]) for path,_ in tasks))
        from types import SimpleNamespace
        d=SimpleNamespace(**replay.combine(list(inputs)))
    seeds=set()
    for path,_ in tasks:
        with np.load(path,allow_pickle=False) as a:
            seeds.update(a['seed'].tolist())
            assert (a['background']>=39).all()
    assert len(seeds)==2496
    for file in [data.AUG/rec['file'] for rec in manifest['batches']]+list(old.glob('*.npz')):
        with np.load(file,allow_pickle=False) as a:
            assert seeds.isdisjoint(a['seed'].tolist())
    known=np.concatenate((data.load(cache).image_hash,replay.load(cache,'challenge').image_hash))
    assert not np.isin(d.image_hash,known).any()
    assert len(d.image_hash)==len(np.unique(d.image_hash))==4992 and len(np.unique(d.name))==104
    assert all(np.unique(d.yaw[d.name==k]//15).size==24 for k in np.unique(d.name))
    return d,dict(seed=SEED,hashes=hashes,unique_pairs=len(seeds),detected=int(d.ok.sum()),
                  image_overlap=0,seed_overlap=0,sha256=hashlib.sha256(d.image_hash).hexdigest())


def run(cache, workers, device):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    folder=data.ROOT/'exports'
    weights=ev.packed_weights(folder)
    locked=data.read(ev.DEST/'after/scores.json')
    assert weights==locked['weights']
    details=dict(type='Exploratory follow-up after inspecting field errors. No new training.',
                 source=base.sha(Path(__file__)),weights=weights,seed=SEED,
                 core_evaluation_sha=base.sha(ev.DEST/'after/scores.json'))
    # Commit the rule before producing the additional simulated sample.
    tag=ev.DEST/'exploration_plan.json'
    if tag.exists():
        assert data.read(tag)==details
    else:
        base.write_json(tag,details)
    d,report=fresh(cache,workers)
    net=fusion.Predictor(folder,device)
    v=net.infer(d.pixels,d.xy,d.ok,d.white,d.uv,d.features)
    details['fresh_inputs']=report
    details['fresh']=statistics(d,v)
    del d,v
    for split in ('challenge','dev','prior_test'):
        d=replay.load(cache,split)
        with np.load(ev.DEST/'after'/(split+'.npz'),allow_pickle=False) as v:
            details[split]=statistics(d,v)
        for name in ['routed','joint']:
            assert details[split][name]['direct']==locked['tests'][split][name]['all']['direct']
    details['field']=field(cache)
    for name in ['routed','joint']:
        for m in ['direct','pose','all_three','color']:
            assert details['field'][name][m]==locked['tests']['field'][name]['all'][m]
    assert base.sha(Path(__file__))==details['source'] and ev.packed_weights(folder)==weights
    base.write_json(ev.DEST/'exploration.json',details)
    for s in ['field','fresh','challenge','prior_test']:
        print(s,{k:(r['direct'],r['pose'],r['all_three']) for k,r in details[s].items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    run(args.cache,args.workers,args.device)
