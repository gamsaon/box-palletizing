"""Replay D435i RGB-D pairs. No ROS connection, TF or robot actions."""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from annotate import detect
from check_catalog import FAMILIES, agreement_gate, WEIGHTS
from shape_compare import compare
from train_catalog import (OUT, BASE, CAT, KEYS, CODES, SEEDS, VIEW, SIDE,
                           REF, BATCH, SCHEDULE, RAW, DATA, LABELS, height, region,
                           rgbd, load_data, preprocess, restore, probabilities,
                           tensor_data, sha, train_one, write_json)

ANGLES = tuple((np.pi * i / 2, flip) for flip in (False, True) for i in range(4))
ARCHIVE = BASE.parent / 'log' / 'paper_zones_20261216.npz'


def load_run(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['code'] == sha(BASE/'train_catalog.py') and manifest['labels']==sha(LABELS)
    assert manifest['source'] == sha(DATA) and manifest['reference']==sha(REF)
    rows, x, xy, present = load_data()
    assert rows == manifest['rows'] and len(rows)==104
    return rows, x, xy, present


def color_study(folder, rows, inputs):
    # Independent stress test. No weights from this split enter the final classifier.
    sub = folder / 'color_check'
    sub.mkdir(exist_ok=True)
    steps = SCHEDULE['z2'][1]
    for color in ('black', 'white'):
        path = sub/f'train_{color}.pt'
        ids = [i for i,r in enumerate(rows) if r['color']==color]
        assert len(ids) == 52
        if path.exists():
            _,meta = restore(path)
            assert meta['manifest'] == sha(folder/'manifest.json') and meta['train_ids']==ids
            continue
        states = [train_one(rows,inputs,ids,steps,seed,color,sub) for seed in SEEDS]
        tmp = path.with_suffix('.part')
        torch.save(dict(states=states, keys=KEYS,codes=CODES,dimensions_mm=CAT,view=VIEW,side=SIDE,
                        reference=sha(REF),train_ids=ids,seeds=SEEDS,steps=steps,batch=BATCH,
                        manifest=sha(folder/'manifest.json'),version=1),tmp)
        restore(tmp)
        os.replace(tmp,path)
        print('Color check saved',color,flush=True)


def geometric_key(frame, zone):
    # Recover the visible footprint without training masks or colour annotations.
    core = frame[:,:,4] > 0
    if core.sum()<210:
        return '-'
    bgr = np.ascontiguousarray(frame[:,:,2::-1])
    color = 'white' if np.median(frame[:,:,:3][core])>135 else 'black'
    try:
        contour = detect(bgr,dict(zone=zone,color=color))
    except ValueError:
        return '-'
    mask = cv2.fillConvexPoly(np.zeros(core.shape,'u1'),contour.astype('i'),1)
    found = compare(frame[:,:,:4],zone,mask)
    return found['key'] if found else '-'


def decide(probs, present):
    return np.where(present,np.asarray(KEYS)[probs.argmax(1)],'-')


def combine(labels, geometry):
    return np.array([agreement_gate(a,b) if a!='-' else '-' for a,b in zip(labels,geometry)])


def summary(rows, predictions):
    labels = np.asarray(predictions).reshape(len(rows),30)
    expected = np.array([r['key'] for r in rows])
    hits = (labels == expected[:,None])
    counts = hits.sum(1)
    by_group = {}
    for field in ['key','zone','color','pose']:
        by_group[field] = {}
        for val in sorted(set(r[field] for r in rows)):
            idx = np.array([r[field]==val for r in rows])
            by_group[field][val] = [int(hits[idx].sum()),int(hits[idx].size),int((counts[idx]>=16).sum()),int(idx.sum())]
    per_class = by_group['key'].values()
    cm = [[int((labels[expected==y]==p).sum()) for p in KEYS+['-']] for y in KEYS]
    return dict(n=int(hits.size),correct=int(hits.sum()),macro=float(np.mean([x[0]/x[1] for x in per_class])),
                groups=len(rows),majority=int((counts>=16).sum()),all=int((counts==30).sum()),
                none=int((counts==0).sum()),missing=int((labels=='-').sum()),confusion=cm,
                per_frame=hits.sum(0).tolist(),per_placement=counts.tolist(),subsets=by_group)


def sample(folder, path, zone, index):
    nets, _ = restore(folder/'catalog_13.pt','cuda' if torch.cuda.is_available() else 'cpu')
    with np.load(path,allow_pickle=False) as a:
        if not 0<=index<len(a['ts']):
            raise IndexError(index)
        from recording import K, T, SERIAL
        assert str(a['serial']) == SERIAL and np.allclose(a['k'],K) and np.allclose(a['T_depth'],T)
        frame = rgbd(region(a['bgr'][index],zone),region(height(a['depth'][index]),zone))
    x,xy,ok = preprocess([frame],[zone])
    if not ok[0]:
        return {'zone':zone,'present':False}
    y = probabilities(nets,*tensor_data(x,xy,next(nets[0].parameters()).device))
    raw = decide(y,ok)[0]
    geo = geometric_key(x[0],zone)
    key = agreement_gate(raw,geo)
    return dict(zone=zone,present=True,classification=CODES[raw],projection=CODES.get(geo),
                combined=CODES[key],catalog_dimensions_mm=CAT[key],
                top3=[(CODES[KEYS[j]],round(float(y[0,j]),4)) for j in y[0].argsort()[::-1][:3]],
                source='offline catalogue estimate, not a measurement')


def perturb(x, zones, case, seed):
    # Alter only the held-out pixels in RAM. Any changes precede automatic
    # centre estimation and can therefore also reveal missed detections.
    rng = np.random.default_rng(seed)
    frames=[]
    for src in x:
        frame=src[:,:,:4].copy()
        if case=='depth_missing':
            frame[:,:,3]=0
        elif case=='depth_patch':
            h,w = frame.shape[:2]
            holes = rng.random(((h+7)//8,(w+7)//8))<.25
            frame[:,:,3][holes.repeat(8,0).repeat(8,1)[:h,:w]]=0
        elif case=='depth_noise':
            z=frame[:,:,3]
            dist=(rng.normal(0,3,z.shape)+rng.uniform(-3,3))*(255/120)
            z[:] = np.where(z>0,np.rint(z+dist).clip(0,255),0).astype('u1')
        elif case in ('dim','bright'):
            factor=.90 if case=='dim' else 1.10
            frame[:,:,:3]=np.rint(frame[:,:,:3]*factor).clip(0,255).astype('u1')
        else:
            raise ValueError(case)
        frames.append(frame)
    return preprocess(frames,zones)


def archive_check(nets):
    report={}
    for name,expected,frames in batches_archive():
        zone=int(name[-1])
        x,xy,present = preprocess(frames,[zone]*len(frames))
        direct = decide(probabilities(nets,*tensor_data(x,xy)),present)
        geo = [geometric_key(f,zone) for f in x]
        mix = combine(direct,geo)
        report[name]=dict(frames=len(x),family=expected,found=int(present.sum()),
                          direct=dict(Counter(direct.tolist())),combined=dict(Counter(mix.tolist())),
                          family_correct=sum(FAMILIES.get(k,'-')==expected for k in mix))
    return report


def batches_archive():
    from recording import SERIAL
    from prepare import SHEETS
    with np.load(ARCHIVE,allow_pickle=False) as a:
        assert str(a['serial'])==SERIAL
        x,y,r,b=a['crop_xyxy']
        for key, truth in [('blank',('-','-')),('pair',('H','B')),('long',('H','H'))]:
            start=80 if key=='blank' else 0
            cs,ds=a[key+'_bgr'][start:],a[key+'_depth'][start:]
            for zone,target in zip((2,4),truth):
                l,t,u,v=SHEETS[zone]
                assert x<=l<u<=r and y<=t<v<=b
                frames=[]
                for c,d in zip(cs,ds):
                    depth=np.zeros((480,640),'u2')
                    depth[y:b,x:r]=d
                    frames.append(rgbd(c[t-y:v-y,l-x:u-x],region(height(depth),zone)))
                yield key+'_'+str(zone),target,frames


def validate(folder):
    rows,x,xy,present=load_run(folder)
    info=dict(version=1,keys=KEYS,codes=CODES,dimensions_mm=CAT,manifest=sha(folder/'manifest.json'),
              validation_script=sha(Path(__file__)),timestamp=time.strftime('%F %T'),
              units='30 consecutive RGB-D pairs per placement. All aggregate tests are offline.',
              subset_fields=['frames_correct','frames','placements_with_16_or_more_correct','placements'],
              conditions={},models={},archive_source=sha(ARCHIVE))
    raw={}
    geo_file=folder/'projection.npz'
    if geo_file.exists():
        with np.load(geo_file,allow_pickle=False) as g:
            assert str(g['manifest'])==info['manifest'] and str(g['code'])==info['validation_script']
            projection=g['projection']
    else:
        projection=np.array([geometric_key(f,rows[i//30]['zone']) for i,f in enumerate(x)])
        np.savez_compressed(geo_file,projection=projection,manifest=info['manifest'],code=info['validation_script'])
    info['conditions']['projection']=summary(rows,projection)
    raw['projection']=projection
    print('Projection baseline',info['conditions']['projection']['correct'],flush=True)
    inputs=tensor_data(x,xy)
    color_files = [folder/'color_check'/f'train_{c}.pt' for c in ('white','black')]
    split_files = [folder/'train_z2.pt',folder/'train_z4.pt']
    rngs = [('zone',split_files),('color',color_files),('all',[folder/'catalog_13.pt'])]
    # One prediction per frame in each cross-validation, from a model that
    # never saw this placement. The all-data replay is explicitly separate.
    for study, paths in rngs:
        covered=np.zeros(len(x),'i')
        individual=np.zeros((len(SEEDS),len(x),len(KEYS)),'f')
        tta=np.zeros((len(x),len(KEYS)),'f')
        stress={}
        conditions=['depth_noise','depth_patch','depth_missing','dim','bright']
        if study=='zone':
            for case in conditions:
                stress[case]=np.full(len(x),'-',dtype='U6')
        for path in paths:
            nets,meta=restore(path)
            assert meta['manifest']==info['manifest']
            train_ids=set(meta['train_ids'])
            targets=[i for i in range(len(rows)) if study=='all' or i not in train_ids]
            if study!='all':
                assert len(train_ids)==len(targets)==52
                assert {rows[i][study] for i in train_ids}.isdisjoint({rows[i][study] for i in targets})
            else:
                assert len(train_ids)==len(rows)
            idx=(np.array(targets)[:,None]*30+np.arange(30)).ravel()
            covered[idx]+=1
            gpu_idx=torch.as_tensor(idx,device='cuda')
            subset=tuple(t[gpu_idx] for t in inputs)
            for k,net in enumerate(nets):
                individual[k,idx]=probabilities([net],*subset)
            pred=individual[:,idx].mean(0)
            repeated=probabilities(nets,*subset)
            assert np.allclose(pred,repeated,atol=1e-5)
            tta[idx]=probabilities(nets,*subset,transforms=ANGLES)
            direct=decide(pred,present[idx])
            mixed=combine(direct,projection[idx])
            rr=[rows[i] for i in targets]
            fields = dict(sha256=sha(path), train=sorted(train_ids), check=targets,
                          direct=summary(rr,direct), combined=summary(rr,mixed),
                          per_seed=[summary(rr,decide(q,present[idx]))['correct'] for q in individual[:,idx]],
                          repeat_matches=int((decide(repeated,present[idx])==direct).sum()))
            info['models'][path.name]=fields
            print(path.name, 'direct',fields['direct']['correct'],'combined',fields['combined']['correct'],
                  'seed hits',fields['per_seed'], 'out of',len(idx),flush=True)
            if study=='zone':
                zones=[rows[j//30]['zone'] for j in idx]
                for number,case in enumerate(conditions):
                    xx, cc, ok=perturb(x[idx],zones,case,seed=20261217+number)
                    stress[case][idx]=decide(probabilities(nets,*tensor_data(xx,cc)),ok)
                    del xx
            if study=='all':
                info['archive']=archive_check(nets)
        assert (covered==1).all()
        p=individual.mean(0)
        direct=decide(p,present)
        voted=decide(tta,present)
        raw[study+'_seed_probabilities']=individual
        raw[study+'_tta_probabilities']=tta
        for name,values in [('direct',direct),('combined',combine(direct,projection)),
                            ('tta',voted),('tta_combined',combine(voted,projection)),*stress.items()]:
            key=study+'_'+name
            info['conditions'][key]=summary(rows,values)
            raw[key]=values
        if study=='zone':
            old=json.loads((BASE/'runs/catalog_check.json').read_text())
            if old['baseline_weights_sha256']==sha(WEIGHTS) and old['source_sha256']==sha(DATA):
                test=[i for i,r in enumerate(rows) if r['zone']==4]
                assert old['validation']==[rows[i]['name'] for i in test]
                idx=(np.asarray(test)[:,None]*30+np.arange(30)).ravel()
                prev=old['extended']
                g=np.asarray(prev['geometry']['predictions']).ravel()
                new=combine(direct[idx],g)
                raw['zone4_same_yolo']=new
                info['same_yolo'] = dict(previous=prev['hybrid']['total'],
                    reference=sha(BASE/'runs/catalog_check.json'), new=summary([rows[i] for i in test],new))
    info['peak_mib']=round(torch.cuda.max_memory_allocated()/2**20)
    info['finished']=time.strftime('%F %T')
    np.savez_compressed(folder/'predictions.npz',**raw)
    info['predictions_sha256']=sha(folder/'predictions.npz')
    write_json(folder/'validation.json',info)
    for k,v in info['conditions'].items():
        print(k,v['correct'],'/',v['n'],'majority',v['majority'],'all',v['all'],'miss',v['missing'])
    print('same YOLO',info.get('same_yolo',{}).get('new',{}).get('correct'))
    print('archive',info['archive'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUT)
    parser.add_argument('--sample',type=Path)
    parser.add_argument('--zone',type=int,choices=(2,4))
    parser.add_argument('--frame',type=int,default=16)
    parser.add_argument('--train-colors',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.sample:
        if args.zone is None:
            parser.error('Select the target sheet with --zone 2 or --zone 4')
        print(json.dumps(sample(args.run,args.sample,args.zone,args.frame),ensure_ascii=False,indent=2))
    else:
        if args.train_colors:
            r,images,centers,_=load_run(args.run)
            color_study(args.run,r,tensor_data(images,centers))
            del images
        validate(args.run)
