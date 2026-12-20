"""Replay a D435i NPZ without ROS, the camera or a robot connection.

Run with a single recorded 15-frame NPZ to compare the exported predictors
without reading an answer key. --audit also checks the experimental rule
under sensor perturbations and on earlier unlabelled-size family clips.
"""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import compare_core as core
import field_cache as data
import field_evaluate as ev
import field_fusion as fusion
import field_hierarchy as follow
import field_replay as replay
import field_stability as stress
import train_catalog as base
from validate_catalog import batches_archive


def load_model(device):
    folder=data.ROOT/'exports'
    spec=data.read(ev.DEST/'exploration.json')
    if spec['weights']!=ev.packed_weights(folder) or spec['source']!=base.sha(Path(follow.__file__)):
        raise RuntimeError('Current models or the exploratory rule differ from the evaluation.')
    return fusion.Predictor(folder,device)


def infer(net, frames, zones):
    """Only the images and the sheet IDs enter detection and inference."""
    x=SimpleNamespace(**replay.appearance(frames, zones))
    v=net.infer(x.pixels,x.xy,x.ok,x.white,x.uv,x.features)
    ids,sides=follow.predict(x,v)
    rows=follow.objects(ids,sides,x.ok,x.white)
    frozen=fusion.records(x,v)
    for i,r in enumerate(rows):
        r['confirm']=frozen[i]['confirm']
    return rows


def trial(net,path):
    with np.load(path,allow_pickle=False) as a:
        if not ({'ts','bgr','depth','k','serial','color_from_depth'}<=set(a.files)
                and str(a['serial'])==base.SERIAL and np.allclose(a['k'],base.K)
                and np.allclose(a['color_from_depth'],base.T) and len(a['ts'])==15
                and np.all(np.diff(a['ts'])>0)):
            raise ValueError('Use a matching D435i 15-frame comparison NPZ.')
        frames=[im for b,d in zip(a['bgr'],a['depth'],strict=True) for im in core.crops(b,d)]
    if len(frames)!=30:
        raise ValueError('Expected 15 paired frames')
    votes=core.aggregate(infer(net,frames,list(core.ZONES)*15))
    for zone,regions in zip(core.ZONES,votes,strict=True):
        print(f'무늬판 {zone}')
        for name, title in [('routed','색상별'), ('joint','공통'), ('confirm','기본 결합 후보'),
                             ('family_joint','공통 도형 우선'),('checked','도형·높이 대조 실험')]:
            row=regions[name]
            color={'black':'검정','white':'흰색'}.get(row['color'],'미정')
            pose={'side':'누움','upright':'세움'}.get(row['pose'],'미정')
            key=core.LABEL.get(row['direct'],'보류')
            print(f"  {title} · {color} · {key} · {pose} · 규격 {row['direct_votes']}/15")
    return votes


def audit(net,cache):
    record=data.read(ev.DEST/'exploration.json')
    x=replay.load(cache,'field')
    check=data.read(ev.DEST/'after/stability.json')
    raw=stress.raw_frames()
    result=dict(source=base.sha(Path(__file__)), rule=record['source'], weights=record['weights'],
                device=net.device, archive={}, experiments={})
    for name,truth,frames in batches_archive():
        rows=infer(net,frames,[int(name[-1])]*len(frames))
        result['archive'][name]=dict(family=truth,n=len(rows),**{
            m:sum(base.FAMILIES.get(r[m]['direct'],'-')==truth for r in rows) for m in rows[0]})
    for case in stress.CASES:
        import hashlib
        images=stress.alter(raw,case)
        assert hashlib.sha256(images).hexdigest()==check['experiments'][case]['input_hash']
        rows=infer(net,images,x.zone)
        stats=stress.decisions(rows,x)
        fields=('direct','pose','color','all_three','empty','undecided')
        result['experiments'][case]={m:dict(zip(fields,s.sum(0).tolist())) for m,s in stats.items()}
        if case=='unchanged':
            for m, summary in record['field'].items():
                assert all(result['experiments'][case][m][k]==summary[k] for k in fields[:4])
            result['temporal']=stress.timing(rows,x)
            result['frame_hits']={m:sum(r[m]['direct']==key for r,key in zip(rows,x.key,strict=True))
                                  for m in rows[0]}
            result['fixes']=[]
            for i in range(0,len(rows),30):
                for j,item in enumerate(core.aggregate(rows[i:i+30])):
                    if any(item['routed'][k]!=item['checked'][k] for k in ('pose','direct')):
                        detail = dict(step=int(x.step[i+j]),zone=int(x.zone[i+j]),
                                      previous=item['routed'],checked=item['checked'])
                        detail['sizes']=dict(Counter(r['checked']['direct'] for r in rows[i+j:i+30:2]))
                        result['fixes'].append(detail)
        print(case, result['experiments'][case]['checked'],flush=True)
    assert record['weights']==ev.packed_weights(data.ROOT/'exports')
    base.write_json(ev.DEST/'robustness.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--trial',type=Path)
    g.add_argument('--audit',type=Path,metavar='CACHE')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model=load_model(args.device)
    if args.trial is not None:
        trial(model,args.trial)
    else:
        audit(model,args.audit)
