"""Add opposite-brightness training views of measured objects over the same paper.

The additional views are generated only for training. Validation and deployment
always read the original RGB-D pair. No annotated outline or target dimension
enters the input. This runs separately from the original training and replay.
"""
import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from annotate import detect
from train_catalog import (BATCH, CAT, CODES, KEYS, OUT, REF, SCHEDULE, SEEDS, SIDE,
                           VIEW, restore, sha, tensor_data, train_one, write_json)
from validate_catalog import load_run, validate


def recolor(frame, zone, rng):
    # Use only the colour of the automatically segmented patch. Preserve the
    # observed relief, printed background, depth holes and RGB-D registration.
    rgb = frame[:,:,:3]
    core = frame[:,:,4]>0
    out = frame.copy()
    if core.sum()<210:
        return out
    white = np.median(rgb[core])>135
    try:
        contour = detect(np.ascontiguousarray(rgb[:,:,::-1]),
                         dict(zone=zone,color='white' if white else 'black'))
    except ValueError:
        return out
    mask = cv2.fillConvexPoly(np.zeros(core.shape,'u1'),contour.astype('i'),1)
    if (core & (mask>0)).sum() < .75*core.sum():
        return out
    alpha=cv2.GaussianBlur(mask.astype('f'),(5,5),.65)*mask
    median=np.median(rgb[core],axis=0).astype('f')
    level=rng.uniform(20,48) if white else rng.uniform(231,252)
    value=rgb.astype('f')
    altered=(value-median)*rng.uniform(.48,1.05)+level
    out[:,:,:3]=np.rint(value+alpha[:,:,None]*(altered.clip(0,255)-value)).astype('u1')
    return out


def run(base, folder):
    rows,x,xy,present=load_run(base)
    assert present.all()
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'color_check').mkdir(exist_ok=True)
    for name in ['manifest.json','projection.npz']:
        path=folder/name
        if not path.exists():
            shutil.copyfile(base/name,path)
        assert sha(base/name)==sha(path)
    rng=np.random.default_rng(1217)
    extra=np.stack([recolor(frame,rows[i//30]['zone'],rng) for i,frame in enumerate(x)])
    assert np.array_equal(extra[:,:,:,3:],x[:,:,:,3:])
    changed=int(np.count_nonzero(np.any(extra!=x,axis=(1,2,3))))
    info=dict(manifest=sha(folder/'manifest.json'),code=sha(Path(__file__)),change_count=changed,
              note='Extra brightness variants only in training. Each group includes originals and variants '
                   'of its training frames. No brightness edits are applied to evaluation inputs.',
              seed=1217,exposures=len(x),train_steps={'z2':3600,'z4':3600,'black':3600,'white':3600,'both':5400})
    meta_file=folder/'augmentation.json'
    if meta_file.exists():
        assert json.loads(meta_file.read_text())==info
    else:
        write_json(meta_file,info)
    print('Re-coloured in memory',changed,'of',len(x),flush=True)
    inputs=tensor_data(np.concatenate([x,extra]),np.concatenate([xy,xy]))
    del x,extra
    for group,steps in info['train_steps'].items():
        if group in ('black','white'):
            sub=folder/'color_check'
            ids=[i for i,r in enumerate(rows) if r['color']==group]
        else:
            sub=folder
            target=SCHEDULE[group][0]
            ids=[i for i,r in enumerate(rows) if not target or r['zone']==target]
        path=sub/('catalog_13.pt' if group=='both' else 'train_'+group+'.pt')
        if path.exists():
            _,meta=restore(path)
            assert meta['train_ids']==ids and meta['augmentation']==sha(meta_file)
            continue
        actual=ids+[i+len(rows) for i in ids]
        assert len(actual)==(208 if group=='both' else 104)
        states=[train_one(rows*2,inputs,actual,steps,seed,group,sub) for seed in SEEDS]
        tmp=path.with_suffix('.part')
        torch.save(dict(states=states, keys=KEYS, codes=CODES, dimensions_mm=CAT, view=VIEW,side=SIDE,
                        reference=sha(REF),train_ids=ids,seeds=SEEDS,steps=steps,batch=BATCH,
                        manifest=info['manifest'],augmentation=sha(meta_file),version=2),tmp)
        loaded,_=restore(tmp)
        for state,net in zip(states,loaded):
            assert all(torch.equal(v,net.state_dict()[k].cpu()) for k,v in state.items())
        os.replace(tmp,path)
        print('Saved',path,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=OUT)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    path=args.base/'tone_aug'
    run(args.base,path)
    torch.cuda.empty_cache()
    validate(path)
