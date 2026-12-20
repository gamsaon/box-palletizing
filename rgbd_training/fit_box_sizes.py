"""Fit the six-way box classifier on measured data and simulated features.

The validation folds and all-data weights are separate. This file never writes
camera parameters or changes the active field pipeline.
"""
import argparse
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from train_catalog import OUT, load_data, sha, write_json
from train_box_sizes import (KEYS, DIMS, REF, RUN, SEEDS, Simulator, load, measure,
                             normalized, train)

STEPS=2400
REAL=1024
SPLITS=('z2','z4','black','white','all')


def extract(rows,x):
    feats=np.stack([measure(img[:,:,:4],rows[i//30]['zone']) for i,img in enumerate(x)])
    assert feats.shape==(3120,7) and np.isfinite(feats).all()
    return feats


def selected(r,split):
    if split=='all':
        return True
    if split.startswith('z'):
        return r['zone']==int(split[-1])
    return r['color']==split


def refine(model,sim,profile,seed,features,target,indices,folder,split):
    rng=torch.Generator(device='cuda').manual_seed(seed+600)
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    counts=torch.zeros(3,device='cuda')
    selected_frames=torch.tensor(indices,device='cuda')
    # Use full passes in random order. One measured input is paired with one
    # fresh projected input to retain the full space of poses.
    needed=REAL*STEPS
    order=torch.rand((int(np.ceil(needed/len(indices))),len(indices)),device='cuda',generator=rng)
    stream=selected_frames[order.argsort(1).flatten()[:needed]].reshape(STEPS,REAL)
    assert stream.unique().numel()==len(indices)
    start=time.monotonic()
    for step,idx in enumerate(stream,1):
        f=features[idx]
        error=torch.randn((REAL,6),device='cuda',generator=rng).clamp_(-3,3)
        # Sub-pixel differences from contour extraction and the sheet reference.
        e=f[:,:2]+error[:,:2]*(.28+.08*profile)+error[:,2:3]*.22
        slope=(f[:,2:4]+error[:,3:5]*.006).abs()
        e,perm=e.sort(1)
        slope=slope.gather(1,perm)
        valid=(f[:,4:5]>0)&(torch.rand((REAL,1),device='cuda',generator=rng)>.08)
        z=(f[:,4:5]+error[:,5:6]*(1.6+.3*profile))*valid
        real=normalized(e,slope,z,f[:,5:6])
        fake,labels=sim.generate(REAL,rng,profile)
        batch=torch.cat([real,fake])
        truth=torch.cat([target[idx],labels])
        opt.zero_grad(set_to_none=True)
        pred=model(batch)
        loss=F.cross_entropy(pred,truth,label_smoothing=.01)
        loss.backward()
        opt.step()
        sched.step()
        counts[0]+=loss.detach()
        correct=pred.detach().argmax(1)==truth
        counts[1]+=correct[:REAL].float().mean()
        counts[2]+=correct[REAL:].float().mean()
        if step%300==0:
            ce,train_acc,sim_acc=(counts/300).tolist()
            counts.zero_()
            assert np.isfinite(ce)
            with (folder/'history.jsonl').open('a') as f:
                f.write(json.dumps(dict(split=split,seed=seed,step=step,loss=ce,
                                   train_accuracy=train_acc,simulation_accuracy=sim_acc,
                                   elapsed=round(time.monotonic()-start,2)))+'\n')
    return {k:v.detach().cpu() for k,v in model.state_dict().items()}


def run(folder):
    if not (folder/'box_sizes.pt').exists():
        train(folder)
    rows,x,_,_=load_data()
    assert rows==json.loads((OUT/'manifest.json').read_text())['rows']
    folder=folder/'mixed'
    folder.mkdir(exist_ok=True)
    source=folder.parent/'box_sizes.pt'
    feats=extract(rows,x)
    del x
    target=np.repeat([KEYS.index(r['key']) if r['key'] in KEYS else -1 for r in rows],30)
    assert np.count_nonzero(target>=0)==1920
    data=folder/'measurements.npz'
    if not data.exists():
        np.savez_compressed(data,features=feats)
    else:
        with np.load(data,allow_pickle=False) as file:
            assert np.array_equal(file['features'],feats)
    meta=dict(camera=sha(REF),simulated_weights=sha(source),base=sha(OUT/'manifest.json'),
              training=sha(Path(__file__)),measurements=sha(data),seeds=SEEDS,steps=STEPS,real_per_step=REAL,
              generated_per_step=REAL,keys=KEYS,splits=list(SPLITS))
    manifest=folder/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==json.loads(json.dumps(meta))
    else:
        write_json(manifest,meta)
    features=torch.as_tensor(feats,device='cuda')
    target=torch.as_tensor(target,device='cuda')
    sim=Simulator('cuda')
    for split in SPLITS:
        ids=[i for i,row in enumerate(rows) if row['key'] in KEYS and selected(row,split)]
        assert len(ids)==(64 if split=='all' else 32)
        samples=[i*30+t for i in ids for t in range(30)]
        final=folder/(f'train_{split}.pt' if split!='all' else 'box_sizes.pt')
        if final.exists():
            assert torch.load(final,weights_only=True,map_location='cpu')['manifest']==sha(manifest)
            load(final)
            continue
        states=[]
        for j,model in enumerate(load(source,'cuda')):
            state=refine(model,sim,j,SEEDS[j],features,target,samples,folder,split)
            states.append(state)
            print(time.strftime('%T'),split,j+1,'of',len(SEEDS),'seeds',len(samples),'frames',flush=True)
        tmp=final.with_suffix('.part')
        torch.save(dict(states=states,dimensions=DIMS,keys=KEYS,ref=sha(REF),ids=ids,
                        manifest=sha(manifest),seeds=SEEDS),tmp)
        for m,state in zip(load(tmp),states):
            assert all(torch.equal(w,m.state_dict()[k]) for k,w in state.items())
        os.replace(tmp,final)
        print('Saved',final,sha(final),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=RUN)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(parser.parse_args().out)
