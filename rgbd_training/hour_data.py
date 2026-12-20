"""Load the one-hour run. Training sees only measured-like RGB-D and derived foreground."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import numpy as np

import collect_scenes as scenes
import train_catalog as base
from validate_catalog import load_run

REAL = 3120
PRIOR = 6240
PREVIOUS = scenes.ROOT / 'training'


def read(path):
    return json.loads(Path(path).read_text())


def block_ids(placements):
    return (np.asarray(placements, dtype=np.int64)[:, None]*30 + np.arange(30)).ravel()


def zone_split(rows, zone):
    # Opposite physical region is never part of the inner early-stopping set.
    train = [i for i,r in enumerate(rows) if r['zone'] == zone]
    test = [i for i,r in enumerate(rows) if r['zone'] != zone]
    assert len(train) == len(test) == 52 and zone in (2,4)
    assert {rows[i]['sha256'] for i in train}.isdisjoint(rows[i]['sha256'] for i in test)
    return train, test


def inner_split(rows, zone, side):
    # One of each pose in each subset, alternating colour across the 26 poses.
    # Both halves contain all 13 sizes and both colours. Never split a burst.
    train, outer = zone_split(rows, zone)
    pairs = defaultdict(dict)
    for i in train:
        row=rows[i]
        pairs[(row['key'],row['pose'])][row['color']]=i
    a,b=[],[]
    for j,pair in enumerate(sorted(pairs)):
        assert set(pairs[pair]) == {'black','white'}
        q = (side+j) % 2
        a.append(pairs[pair][('black','white')[q]])
        b.append(pairs[pair][('white','black')[q]])
    assert len(a)==len(b)==26 and not set(a)&set(b)
    assert set(a+b)==set(train) and set(a+b).isdisjoint(outer)
    for x in [a,b]:
        assert {rows[i]['key'] for i in x}==set(base.KEYS)
        assert Counter(rows[i]['color'] for i in x)=={'black':13,'white':13}
    return sorted(a),sorted(b)


def check_shard(root,cfg,rec,token,full=True):
    """Audit labels, eligibility and pairing without giving truth to preprocess()."""
    i=rec['idx']
    p=root/'batches'/f'{i:04d}.npz'
    if rec['size'] != p.stat().st_size or rec['sha256'] != scenes.sha(p):
        raise ValueError(f'Changed batch {p.name}')
    labels, pairs, schedule = scenes.plan(1,cfg['first_seed']+i)
    assert list(labels.values())==cfg['labels']
    jobs=[schedule[n][0] for n in labels]
    with np.load(p,allow_pickle=False) as f:
        assert int(f['cycle'])==i and str(f['token'])==token
        assert f['names'].tolist()==list(labels)
        assert json.loads(str(f['lights']))==[p['light'] for p in pairs]
        assert np.array_equal(f['pair_id'],[i*52+j[0] for j in jobs])
        assert np.array_equal(f['seed'],[j[3] for j in jobs])
        angles=f['yaw']
        assert np.array_equal(angles,[j[1] for j in jobs])
        xy=f['center_px']
        assert np.isfinite(xy).all() and (xy>=0).all() and (xy<[224,148]).all()
        image=f['frames']
        assert image.shape==(104,148,224,4) and image.dtype==np.uint8
        quality=f['quality']
        assert np.isfinite(quality).all() and (quality[:,0]>210).all()
        assert int((quality[:,1]>0).sum())==rec['found']
        assert np.isclose(quality[:,2].mean(),rec['iou'])
        if full:
            mask,height=f['masks'],f['true_mm']
            assert mask.shape==height.shape==image.shape[:3] and mask.dtype==bool
            assert np.array_equal(mask.sum((1,2)),quality[:,0])
            assert np.array_equal(height.max((1,2)),[r['height_mm'] for r in labels.values()])
            assert not np.any(height[~mask])
            for zone in [2,4]:
                pick=[j for j,r in enumerate(labels.values()) if r['zone']==zone]
                roi=scenes.region(scenes.MASKS[zone],zone)
                assert not np.any(mask[pick] & (roi==0))
            # Reproduce one rotating example per shard, cycling through all cases.
            j=i%104
            r=cfg['labels'][j]
            _,angle,light,seed=jobs[j]
            again,bits,true,meta=scenes.scene.render(r['zone'],r['key'],r['pose'],r['color'],
                                                     angle,np.random.default_rng(seed),light)
            assert np.array_equal(again,image[j]) and np.array_equal(bits,mask[j])
            assert np.array_equal(np.rint(true).astype('u1'),height[j])
            assert np.allclose(meta['center_px'],xy[j])
    return image,angles,xy


def audit(root,cfg,records,progress=lambda i,n: None):
    assert cfg==read(root/'settings.json') and cfg['count']==len(records)
    assert cfg['reference']==scenes.sha(scenes.REF) and cfg['serial']==scenes.SERIAL
    assert cfg['renderer']==scenes.sha(scenes.scene.__file__)
    assert len(list((root/'batches').glob('*.npz')))==len(records)
    token=scenes.sha(root/'settings.json')
    bins=np.zeros((104,24),'i')
    centers=[]
    hashes=set()
    for i,rec in enumerate(records):
        assert rec['idx']==i
        images,yaw,xy=check_shard(root,cfg,rec,token)
        hashes.update(hashlib.sha256(im).digest() for im in images)
        assert (yaw>=0).all() and (yaw<360).all()
        bins[np.arange(104),(yaw//15).astype(int)] += 1
        centers.append(xy)
        if (i+1)%50==0 or i+1==len(records): progress(i+1,len(records))
    n=104*len(records)
    assert n==len(hashes)
    pos=np.stack(centers)
    if len(records)>=900:
        assert bins.min()>0 and np.all(np.ptp(pos,axis=0)>10)
    counts=dict(Counter(r['key'] for r in cfg['labels'] for _ in records))
    assert set(counts)==set(base.KEYS)
    totals=dict(new=n,pairs=n//2,unique=len(hashes),detected=sum(r['found'] for r in records),
                iou=float(np.mean([r['iou'] for r in records])),counts=counts,
                per_family=dict(Counter(base.FAMILIES[r['key']] for r in cfg['labels'] for _ in records)),
                per_condition=len(records),yaw_totals=bins.sum(axis=0).tolist(),
                min_per_condition_angle=int(bins.min()),yaw_by_condition=bins.tolist(),
                smallest_xy_span_px=np.ptp(pos,axis=0).min(axis=0).tolist(),
                recorded_seeds_replayed=len(records),source=scenes.sha(root/'records.json'),
                settings=token)
    return totals,hashes


class Dataset:
    """Only one host copy of pixels. Mini-batches are copied to the GPU on demand."""
    def __init__(self,root,cfg,records,progress=lambda i,n:None):
        self.root=root
        self.n=REAL+PRIOR+104*len(records)
        report,hashes=audit(root,cfg,records,progress)
        print('new data audit ok',len(hashes),report['detected'],flush=True)
        # Reading the immutable earlier experiment rather than its models keeps
        # all new networks independent of the earlier training/selection loop.
        previous=read(scenes.ROOT/'data/manifest.json')
        old_qa=read(scenes.ROOT/'quality.json')
        assert old_qa['verified_source']==scenes.sha(scenes.ROOT/'data/manifest.json')
        assert previous['token']==scenes.sha(scenes.ROOT/'data/settings.json')
        assert old_qa['unique']==old_qa['frames']==previous['frames']==PRIOR
        old_cfg=read(scenes.ROOT/'data/settings.json')
        assert old_cfg['ref']==cfg['reference'] and old_cfg['renderer']==cfg['renderer']
        rows,x,centers,ok=load_run(base.OUT)
        self.rows=rows
        assert len(rows)==104 and len(x)==REAL and ok.all()
        self.pixels=np.empty((self.n,148,224,5),'u1')
        self.centers=np.empty((self.n,2),'f')
        self.pixels[:REAL]=x
        self.centers[:REAL]=centers
        del x,centers
        self.real=np.arange(self.n)<REAL
        self.val_sim=np.zeros(self.n,bool)
        self.present=np.ones(self.n,bool)
        labels=[r for r in rows for _ in range(30)]
        old_labels={r['name']:r for r in cfg['labels']}
        def append(pixels,items):
            start=len(labels)
            assert len(pixels)==len(items)
            sel=slice(start,start+len(items))
            # Neither the synthetic centre, depth truth, mask nor pose guide is used.
            a,c,present=base.preprocess(pixels,[r['zone'] for r in items])
            self.pixels[sel]=a
            self.centers[sel]=c
            self.present[sel]=present
            labels.extend(items)
            return sel
        for row in previous['rows']:
            path=scenes.ROOT/'data'/row['file']
            assert scenes.sha(path)==row['sha256']
            assert all(row[k]==v for k,v in old_labels[row['name']].items())
            with np.load(path,allow_pickle=False) as f:
                assert str(f['token'])==previous['token']
                image=f['frames']
            assert image.shape==(60,148,224,4)
            hashes.update(hashlib.sha256(im).digest() for im in image)
            append(image,[row]*60)
        assert len(hashes)==self.n-REAL and len(labels)==REAL+PRIOR
        assert not any(hashlib.sha256(np.ascontiguousarray(im[...,:4])).digest() in hashes for im in self.pixels[:REAL])
        sim_angles=[]
        for i,rec in enumerate(records):
            path=root/'batches'/f'{i:04d}.npz'
            assert rec['sha256']==scenes.sha(path)
            with np.load(path,allow_pickle=False) as f:
                sel=append(f['frames'],cfg['labels'])
            assert self.present[sel].sum()==rec['found']
            # Entire pairs in one partition. This validation subset is used
            # for diagnostics only, and returns to the final all-data fit.
            if i%30==29 or (len(records)<30 and i==len(records)-1):
                self.val_sim[sel]=True
                with np.load(path,allow_pickle=False) as f:
                    sim_angles.append(f['yaw'])
            if (i+1)%100==0 or i+1==len(records):
                progress(i+1,-len(records))
        assert len(labels)==self.n and self.val_sim.any() and np.isfinite(self.centers).all()
        self.target=np.array([[base.KEYS.index(r['key']), 'BCH'.index(base.FAMILIES[r['key']]),
                               int(r['pose']!='upright')] for r in labels],dtype=np.int64)
        self.keys=np.array(base.KEYS)
        self.truth=self.keys[self.target[:REAL,0]]
        self.zone=np.repeat([r['zone'] for r in rows],30)
        self.family=np.array([base.FAMILIES[k] for k in self.truth])
        self.sim_idx=np.flatnonzero(self.val_sim)
        self.sim_angles=np.concatenate(sim_angles)
        self.sim_zones=np.array([labels[i]['zone'] for i in self.sim_idx])
        assert len(self.sim_angles)==len(self.sim_idx)==sum(self.sim_zones==2)*2
        report.update(prior=PRIOR,real=REAL,placements=len(rows),all=self.n,
                      unique_synthetic=len(hashes),validation_synthetic=len(self.sim_idx),
                      training_features=['RGB','noisy height','foreground extracted from RGB'],
                      earlier_data=old_qa['verified_source'],real_data=scenes.sha(base.OUT/'manifest.json'))
        scenes.write(root/'quality.json',report)
        self.quality=report
        print('data ready',self.n, 'CPU MiB',self.pixels.nbytes//2**20, flush=True)

    def pools(self,train_ids,validate):
        use=~self.real
        if validate: use &= ~self.val_sim
        train_idx=block_ids(train_ids)
        assert np.unique(train_idx).size==len(train_idx) and train_idx.min()>=0 and train_idx.max()<REAL
        use[train_idx]=True
        real,sim=[],[]
        for n in range(len(base.KEYS)):
            label=use & (self.target[:,0]==n)
            sim.append(np.flatnonzero(label & ~self.real))
            real.append(np.flatnonzero(label & self.real))
        assert min(map(len,sim))>0 and min(map(len,real))>0
        return real,sim,np.flatnonzero(use)


def schedule(pools,real_fraction,seed):
    """Balance sizes while guaranteeing all unique eligible images every epoch."""
    real,sim,eligible=pools
    assert 0<real_fraction<1 and len(real)==len(sim)==13
    per=base.BATCH//len(base.KEYS)
    need=max(max(map(len,sim))/(1-real_fraction),max(map(len,real))/real_fraction)
    steps=math.ceil(need/per)
    n=steps*per
    nr=min(n-max(map(len,sim)),max(max(map(len,real)),round(n*real_fraction)))
    rng=np.random.default_rng(seed)
    def cycle(pool,m):
        return np.concatenate([rng.permutation(pool) for _ in range(math.ceil(m/len(pool)))])[:m]
    batches=[]
    for r,s in zip(real,sim):
        block=np.concatenate((cycle(r,nr),cycle(s,n-nr)))
        rng.shuffle(block)
        batches.append(block.reshape(steps,per))
    order=np.concatenate(batches,axis=1)
    assert order.shape==(steps,base.BATCH) and np.array_equal(np.unique(order),eligible)
    return order
