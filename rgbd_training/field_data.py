"""Read and verify the separate field augmentation corpus. No camera, training or model writes."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np

import field_augment as gen
import scene_sticker
import train_catalog as base
import pose_targets
from check_box_sizes import lighting
from color_pose_train import camera_features
from recording import ZONES, REF, MASKS
from prepare import region


def read(path):
    return json.loads(path.read_text())


def index(root):
    manifest=read(root/'manifest.json')
    cfg=read(root/'settings.json')
    env=read(root/'environment.json')
    check={root/'settings.json':manifest['settings'], root/'environment.json':cfg['environment'],
           root/'background.npz':env['background'], REF:cfg['reference']}
    if any(gen.scenes.sha(p)!=sha for p,sha in check.items()):
        raise ValueError('Configuration, background or calibration mismatch')
    return cfg,manifest


def processed(frames,labels,feet,angles):
    """Use the same exposure adjustment and foreground extraction as the comparison window."""
    zones=[r['zone'] for r in labels]
    inputs=[lighting(f,z)[0] for f,z in zip(frames,zones,strict=True)]
    pixels,xy,found=base.preprocess(inputs,zones)
    target=np.array([[base.KEYS.index(r['key']),'BCH'.index(base.FAMILIES[r['key']]),
                      int(r['pose']!='upright')] for r in labels],dtype=np.int64)
    return dict(pixels=pixels,centers=xy,present=found,camera_uv=camera_features(xy,zones),
                target=target,pose_target=pose_targets.simulated(xy,labels,feet,angles,found),
                zone=np.asarray(zones),white=np.asarray([r['color']=='white' for r in labels]))


def batches(split, root=gen.ROOT):
    """Yield separate RGB-D inputs and class/geometry targets. Use present to filter detector misses."""
    if split not in ('train','dev'):
        raise ValueError('split must be train or dev')
    root=Path(root)
    cfg,m=index(root)
    for rec in m['batches']:
        if rec['split']!=split:
            continue
        path=root/rec['file']
        if gen.scenes.sha(path)!=rec['sha256']:
            raise ValueError(f'Changed file {path.name}')
        with np.load(path,allow_pickle=False) as a:
            labels=[cfg['labels'][n] for n in a['names']]
            out=processed(a['frames'],labels,a['center_px'],a['yaw'])
            out.update(group=a['group_id'],pair=a['pair_id'],style=a['style'])
        yield out


def audit(root):
    cfg,manifest=index(root)
    assert cfg['source']==gen.scenes.sha(gen.__file__)
    assert cfg['stickers']==gen.scenes.sha(scene_sticker.__file__)
    assert cfg['renderer']==gen.scenes.sha(gen.scene.__file__)
    assert cfg['sampler']==gen.scenes.sha(gen.scenes.__file__)
    gen.init_render(root)
    labels=cfg['labels']
    assert len(labels)==104
    assert len(manifest['batches'])==cfg['full']+cfg['focus']
    counts=Counter()
    styles=Counter()
    items=Counter()
    by_color=Counter()
    by_zone=Counter()
    digests=set()
    groups={'train':set(),'dev':set()}
    backgrounds={'train':set(),'dev':set()}
    bins={n:np.zeros(24,int) for n in labels}
    ious=[]
    twins=0
    for i,entry in enumerate(manifest['batches']):
        path=root/entry['file']
        split=entry['split']
        assert entry['idx']==i and split==('dev' if gen.is_dev(i) else 'train')
        assert gen.scenes.sha(path)==entry['sha256'] and path.stat().st_size==entry['bytes']
        with np.load(path,allow_pickle=False) as a:
            assert str(a['token'])==manifest['settings'] and int(a['cycle'])==i
            data={k:a[k] for k in a.files if k not in ('token','cycle')}
        x,mask,clean,sticker=data['frames'],data['masks'],data['true_mm'],data['sticker']
        n=len(x)
        assert n==entry['count'] and x.shape==(n,148,224,4) and x.dtype==np.uint8
        assert mask.dtype==bool and mask.shape==clean.shape==sticker.shape==x.shape[:3]
        assert np.all(~sticker | mask)
        assert np.array_equal(sticker.any((1,2)), data['style']!='none')
        assert not np.any(clean[~mask]) and np.all(mask.sum((1,2))>210)
        rows=[labels[name] for name in data['names']]
        h=np.array([r['height_mm'] for r in rows])
        assert np.array_equal(clean.max((1,2)),h)
        assert np.all(~sticker | (clean==h[:,None,None]))
        zones=np.array([r['zone'] for r in rows])
        assert all(set(zones[data['pair_id']==q])==set(ZONES) for q in set(data['pair_id']))
        assert len(set(data['pair_id']))*2==n
        for z in ZONES:
            assert not np.any(mask[zones==z] & (region(MASKS[z],z)==0))
        if i>=cfg['full']:
            twins+=n//2
            for field in ('names','seed','yaw','true_mm','masks','group_id','center_px','background'):
                assert np.array_equal(data[field][::2],data[field][1::2])
            assert np.array_equal(x[::2,:,:,3],x[1::2,:,:,3])
            diff=np.any(x[::2,:,:,:3]!=x[1::2,:,:,:3],axis=3)
            assert np.all(diff.sum((1,2))>30) and np.all(~diff | sticker[1::2])
        obs=processed(x,rows,data['center_px'],data['yaw'])
        assert np.isfinite(obs['pose_target']).all() and np.isfinite(obs['centers']).all()
        assert np.all(obs['pose_target'][:,-1]==obs['present'])
        counts[split]+=n
        counts['found_'+split]+=int(obs['present'].sum())
        groups[split].update(map(int,data['group_id']))
        backgrounds[split].update(map(int,data['background']))
        styles.update(data['style'].tolist())
        for j,r in enumerate(rows):
            digests.add(hashlib.sha256(x[j]).digest())
            items[r['key']]+=1
            by_color[r['color']]+=1
            by_zone[r['zone']]+=1
            assert 0<=data['yaw'][j]<360
            if split=='train':
                bins[r['name']][int(data['yaw'][j]//15)]+=1
        ious.extend(data['quality'][:,2])
        if i in (0,11,cfg['full'],len(manifest['batches'])-1):
            repeated=gen.batch(i,manifest['settings'])
            assert all(np.array_equal(repeated[k],v) for k,v in data.items())
        if (i+1)%24==0:
            print('audited',i+1,flush=True)
    assert len(digests)==manifest['frames']==counts['train']+counts['dev']
    assert all(min(v)>=2 for v in bins.values())
    assert len(items)==13 and groups['train'].isdisjoint(groups['dev'])
    assert backgrounds['train'].isdisjoint(backgrounds['dev'])
    report=dict(frames=len(digests),splits=dict(counts),styles=dict(styles),keys=dict(items),
                by_color=dict(by_color),by_zone=dict(by_zone),sticker_twins=twins,
                distinct_placements=len(digests)-twins,mean_raw_mask_iou=float(np.mean(ious)),
                training_bins_min=min(np.count_nonzero(x) for x in bins.values()),
                training_conditions=len(bins),bins_per_turn=24,disjoint_groups=True,
                disjoint_background_timestamps=True,identical_replays=4,
                manifest=gen.scenes.sha(root/'manifest.json'),loader=gen.scenes.sha(__file__))
    report['training_bins_min']=int(report['training_bins_min'])
    gen.scenes.write(root/'quality.json',report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=gen.ROOT)
    audit(p.parse_args().root)
