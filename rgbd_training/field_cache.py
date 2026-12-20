"""Offline RGB-D fine-tuning data. Never loads field-test photos into the training cache."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import field_data
import pose_targets as pose
import train_catalog as base
from color_pose_train import camera_features
from validate_catalog import load_run

RUN = base.BASE/'runs'
ROOT = RUN/'field_finetune'
PARENT = RUN/'color_pose_2h'
AUG = RUN/'field_augmentation'
OLD_COUNT, N = 102960, 102960+15936
PARTS = ('real','prior','new','old_dev','old_test','dev')
TRAIN = (0,1,2)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprints():
    return {p.name:base.sha(p) for p in [base.REF,RUN/'scene_hour'/'box_catalog.pt',
            *sorted((PARENT/'exports').glob('*.pt'))]}


def sources():
    old = read(PARENT/'quality.json')
    aug = read(AUG/'quality.json')
    sources = {PARENT/'settings.json':old['settings'], PARENT/'records.json':old['source'],
               RUN/'supply_scene/data/manifest.json':old['earlier_data'],
               base.OUT/'manifest.json':old['real_data'], AUG/'manifest.json':aug['manifest'],
               Path(field_data.__file__):aug['loader']}
    if not all(base.sha(k)==v for k,v in sources.items()):
        raise ValueError('Source hashes changed')
    weights=fingerprints()
    if not all(weights[k]==v for k,v in read(PARENT/'complete.json')['models'].items()):
        raise ValueError('Source weights changed')
    return dict(inputs={str(p):s for p,s in sources.items()},weights=weights,keys=base.KEYS)


def load(cache):
    cache=Path(cache)
    spec=read(cache/'info.json')
    if spec['source']!=sources() or spec['code']!=base.sha(Path(__file__)):
        raise ValueError('Stale RGB-D cache')
    with np.load(cache/'targets.npz',allow_pickle=False) as a:
        arrays={k:a[k] for k in a.files}
    return SimpleNamespace(**arrays,pixels=np.load(cache/'input.npy',mmap_mode='r'),
                           info=spec,n=N)


def compile_cache(cache):
    cv2.setNumThreads(1)
    t=time.monotonic()
    cache.mkdir(parents=True,exist_ok=True)
    if any(cache.iterdir()):
        raise FileExistsError('A clean temporary cache directory is required.')
    signature=sources()
    features=np.lib.format.open_memmap(cache/'input.npy',mode='w+',shape=(N,148,224,5),dtype='u1')
    centers=np.empty((N,2),'f')
    target=np.empty((N,3),'i8')
    white=np.zeros(N,bool)
    zones=np.zeros(N,'i2')
    present=np.zeros(N,bool)
    part=np.full(N,-1,'i1')
    aux=np.zeros((N,10),'f')
    marked=np.zeros(N,bool)
    sample_hash=np.empty(N,dtype='V16')
    start=0

    def put(x,xy,found,items,split):
        nonlocal start
        n=len(items)
        sl=slice(start,start+n)
        assert x.shape==(n,148,224,5) and x.dtype==np.uint8
        assert np.isfinite(xy).all() and xy.shape==(n,2)
        features[sl]=x
        centers[sl]=xy
        present[sl]=found
        white[sl]=[r['color']=='white' for r in items]
        zones[sl]=[r['zone'] for r in items]
        target[sl]=[[base.KEYS.index(r['key']),'BCH'.index(base.FAMILIES[r['key']]),
                    int(r['pose']!='upright')] for r in items]
        part[sl]=split
        sample_hash[sl]=[hashlib.sha256(v).digest()[:16] for v in x]
        start+=n
        return sl

    def status(tag):
        print(tag,start,'elapsed',round(time.monotonic()-t,1),flush=True)

    # The original labelled single-object bursts are different from the two-sheet test.
    rows,x,xy,ok=load_run(base.OUT)
    real=[r for r in rows for _ in range(30)]
    put(x,xy,ok,real,0)
    assert start==3120 and ok.all()
    for j,r in enumerate(real):
        dims=pose.size[r['key']]
        side=r['pose']!='upright'
        if not (side and r['key'].startswith('box') and dims[0]!=dims[1]):
            aux[j,2]=((dims[0] if side else dims[-1])-pose.HEIGHT_OFFSET)/pose.HEIGHT_SCALE
            aux[j,8]=1
        aux[j,6:8]=xy[j]+base.SHEETS[r['zone']][:2]
    del x,xy,ok
    status('original capture')
    prior=RUN/'supply_scene/data'
    past=read(prior/'manifest.json')
    random=RUN/'scene_hour'
    cfg=read(PARENT/'settings.json')
    labels=cfg['labels']
    specs=[]
    for r in past['rows']:
        specs.append((prior/r['file'],r['sha256'],[r]*r['n'],1,None))
    for i,rec in enumerate(read(PARENT/'records.json')):
        assert i==rec['idx']
        split=(3+(i//30)%2) if i%30==29 else 1
        specs.append((random/'batches'/f'{i:04d}.npz',rec['sha256'],labels,split,i))

    def earlier(spec):
        p,h,items,split,cycle=spec
        assert base.sha(p)==h
        with np.load(p,allow_pickle=False) as a:
            if cycle is not None:
                assert int(a['cycle'])==cycle and a['names'].tolist()==[r['name'] for r in labels]
            frames=a['frames']
            feet=a['center_px']
            yaw=a['yaw']
        x,xy,good=base.preprocess(frames,[r['zone'] for r in items])
        return x,xy,good,pose.simulated(xy,items,feet,yaw,good)

    with ThreadPoolExecutor(max_workers=4) as pool:
        # Bounded submission keeps frames for at most eight batches in transit.
        for k in range(0,len(specs),8):
            group=specs[k:k+8]
            for spec,record in zip(group,pool.map(earlier,group),strict=True):
                x,xy,found,coord=record
                sl=put(x,xy,found,spec[2],spec[3])
                aux[sl]=coord
            if k%120==0:
                status('prior')
    assert start==OLD_COUNT and present[:start].all()
    status('prior complete')
    field_cfg,meta=field_data.index(AUG)
    train_groups=set()
    for which,split in [('train',2),('dev',5)]:
        specs=[r for r in meta['batches'] if r['split']==which]
        for rec,b in zip(specs,field_data.batches(which),strict=True):
            with np.load(AUG/rec['file'],allow_pickle=False) as f:
                items=[field_cfg['labels'][n] for n in f['names']]
            sl=put(b['pixels'],b['centers'],b['present'],items,split)
            assert np.array_equal(b['target'],target[sl]) and np.array_equal(b['white'],white[sl])
            aux[sl]=b['pose_target']
            marked[sl]=b['style']!='none'
            if which=='train':
                train_groups.update(b['group'].tolist())
            else:
                assert train_groups.isdisjoint(b['group'])
        status(which)
    assert start==N and np.all(part>=0)
    train=np.isin(part,TRAIN) & present
    assert train.sum()==114447 and (part==5).sum()==1328
    assert not np.any(np.isin(sample_hash[part>=3],sample_hash[train]))
    assert np.isfinite(aux).all() and (aux[:3120,9]==0).all()
    assert np.array_equal(np.flatnonzero(part==3)[:104],np.arange(9360+29*104,9360+30*104))
    spec=dict(source=signature,code=base.sha(Path(__file__)),count=N,
              groups={name:dict(total=int((part==j).sum()),used=int(((part==j)&present).sum()))
                      for j,name in enumerate(PARTS)},train_total=int(train.sum()),
              train_hash=hashlib.sha256(sample_hash[train]).hexdigest(),
              overlap=0,direct_real_frames=3120,
              oldest_capture_ns=int(min(r['t0'] for r in rows)),latest_capture_ns=int(max(r['t1'] for r in rows)))
    features.flush()
    np.savez(cache/'targets.npz',centers=centers,zone=zones,white=white,part=part,
             present=present,marked=marked,target=target,aux=aux,
             camera_uv=camera_features(centers,zones),image_hash=sample_hash)
    base.write_json(cache/'info.json',spec)
    status('verified')
    print(spec['groups'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    compile_cache(p.parse_args().cache)
