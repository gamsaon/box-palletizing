"""GPU training of black, white and joint 13-size models with geometric heads.
All real frames of a placement stay together. No production links, ROS, or camera.
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch import nn

import train_catalog as base
from hour_data import REAL, PRIOR, block_ids, schedule, read, scenes
from hour_fit import Buffer, objective, sensor_view, snapshot, atomic_save, score
import pose_targets as pose

TASKS=('black','white','joint')
FOLDS=(2,4,0)


class PoseCatalog(base.Catalog):
    def __init__(self):
        super().__init__()
        self.pose=nn.Sequential(nn.Linear(self.head.in_features+2,160), nn.SiLU(), nn.Linear(160,pose.WIDTH))

    def forward(self,view,uv):
        f=self.body(view)
        return torch.cat([self.head(f),self.pose(torch.cat([f,uv.to(f.dtype)],1))],1)


def network(device='cuda'):
    return PoseCatalog().to(device=device,memory_format=torch.channels_last)


def camera_features(centers,zones):
    # Observed centroid relative to the optical centre. No simulated target coordinates.
    offsets=np.asarray([base.SHEETS[int(z)][:2] for z in zones],dtype='f')
    return ((centers+offsets-base.K[:2,2])/125.).astype('f')


def partitions(d):
    labels=read(d.root/'settings.json')['labels']
    old=read(scenes.ROOT/'data/manifest.json')['rows']
    entries=[r for r in d.rows for _ in range(30)]+[r for r in old for _ in range(60)]
    assert len(entries)==REAL+PRIOR
    entries+=labels*((d.n-len(entries))//104)
    assert len(entries)==d.n
    assert all(r['key']==d.keys[i] for r,i in zip(entries,d.target[:,0]))
    d.color=np.array([r['color']=='white' for r in entries])
    d.zone_all=np.array([r['zone'] for r in entries])
    d.inner=np.zeros(d.n,bool)
    d.outer=np.zeros(d.n,bool)
    groups=d.sim_idx.reshape(-1,104)
    d.inner[groups[::2].ravel()]=True
    d.outer[groups[1::2].ravel()]=True
    d.camera_uv=camera_features(d.centers,d.zone_all)
    assert ((d.inner | d.outer) == d.val_sim).all() and not (d.inner & d.outer).any()
    assert d.inner.sum()==d.outer.sum()==1560
    assert np.all(d.zone_all[:REAL]==d.zone)
    return entries


def pools(d,task,zone):
    own=np.ones(d.n,bool) if task=='joint' else d.color==(task=='white')
    allowed=own & ~d.val_sim
    if zone:
        allowed &= (~d.real | (d.zone_all==zone))
    assert not (allowed & (d.inner|d.outer)).any()
    a,b=[],[]
    for label in range(13):
        use=allowed & (d.target[:,0]==label)
        a.append(np.flatnonzero(use & d.real))
        b.append(np.flatnonzero(use & ~d.real))
    assert min(map(len,a))>0 and min(map(len,b))>0
    tr=np.flatnonzero(allowed & d.real)
    assert len(tr)==3120//(1 if task=='joint' else 2)//(2 if zone else 1)
    assert all(len(set((allowed[:REAL]).reshape(-1,30)[i]))==1 for i in range(104))
    return (a,b,np.flatnonzero(allowed)),tr,np.flatnonzero(own & d.inner)


def unrotated(x,xy,synthetic,task,profile):
    v=base.view(x,xy)
    rgb,z,core=v.split([3,1,1],1)
    n=len(x)
    r=torch.rand((n,9,1,1),device=x.device)
    white=rgb[:,:,42:54,42:54].mean((1,2,3),keepdim=True)>0
    if task!='joint':
        white=torch.full_like(white,task=='white')
    rgb=(rgb+1.30)*(.90+.20*r[:,:1])+(.12*r[:,1:2]-.06)-1.30
    rgb=rgb-.19*core*(synthetic[:,None,None,None] & ~white)*r[:,2:3]
    rgb=rgb+torch.randn_like(rgb)*.021
    # More severe depth perturbations for white parts, without supplying the guide height.
    z=torch.where(white & synthetic[:,None,None,None] & (r[:,3:4]<.85),
                  (z*(.16+.88*r[:,4:5])-.065*r[:,5:6]).clamp_min(0),z)
    lose=.04 if profile%2 else .085
    keep=(z>0) & (r[:,6:7]>lose+white*(.24 if task=='white' else .09))
    keep &= (torch.rand_like(z)>.05*r[:,7:8])
    z=(z+torch.randn_like(z)*.011).clamp(0,1)*keep
    core=core*(r[:,8:9]>.09)
    return torch.cat([rgb.clamp(-1.30,.70),z,core],1).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def infer(model,d,ids,device='cuda'):
    assert len(ids)
    out=[]
    for start in range(0,len(ids),104):
        idx=ids[start:start+104]
        inp=base.tensor_data(d.pixels[idx],d.centers[idx],device)
        uv=torch.as_tensor(d.camera_uv[idx],device=device)
        out.append(model(base.view(*inp),uv).float().cpu())
    return torch.cat(out)


def classify(logits,d,ids):
    return score(logits[:,:13].softmax(1).numpy(), d.target[ids,0])


def train_one(d,buf,aux,targets,cfg,root,round_id,task,zone,update,history):
    name=f'r{round_id:02d}_{task}_z{zone}'
    dest=root/'models'/(name+'.pt')
    if dest.exists():
        return
    group,tr,val=pools(d,task,zone)
    seed=912173+round_id*2137+zone*17+TASKS.index(task)*127
    torch.manual_seed(seed)
    model=network()
    avg=copy.deepcopy(model).eval().requires_grad_(False)
    live=[x for x in model.state_dict().values() if x.is_floating_point()]
    smooth=[x for x in avg.state_dict().values() if x.is_floating_point()]
    profile=(1,2,4,3)[round_id%4]
    epochs=(7,8,9,8)[round_id%4]
    recipe=dict(sensor=profile,smoothing=.022,real=(.18,.24,.13,.20)[round_id%4])
    lr0=(.0018,.0015,.00155,.00165)[round_id%4]
    opt=torch.optim.AdamW(model.parameters(),lr=lr0,weight_decay=.004,fused=True)
    best=math.inf
    best_epoch=0
    resume=dest.with_suffix('.resume')
    begin=0
    if resume.exists():
        chk=torch.load(resume,weights_only=True,map_location='cpu')
        assert chk['seed']==seed
        model.load_state_dict(chk['state'])
        avg.load_state_dict(chk['avg'])
        opt.load_state_dict(chk['opt'])
        best,best_epoch,begin=chk['best'],chk['best_epoch'],chk['epoch']
        del chk
    track=[row for row in history if row['model']==name]
    for epoch in range(begin+1,epochs+1):
        if time.time()>cfg['end']-65:
            return
        tick=time.monotonic()
        torch.manual_seed(seed+epoch*11003)
        order=schedule(group,recipe['real'],seed+epoch*31)
        gpu=torch.as_tensor(order,device='cuda')
        steps=len(order)
        model.train()
        total=torch.zeros(3,device='cuda')
        update('GPU 학습 중',model=name,epoch=epoch,epochs=len(history),step=0,steps=steps,
               summary=f'{task} · {epoch}/{epochs} 회차, 평가에 쓸 배치는 학습에서 제외')
        for j,ids in enumerate(order):
            frac=(epoch-1+(j+1)/steps)/epochs
            lr=.000035+.5*(lr0-.000035)*(1+math.cos(math.pi*frac))
            if epoch==1 and j<180:
                lr*=.12+.88*(j+1)/180
            opt.param_groups[0]['lr']=lr
            idx=gpu[j]
            x=buf.fetch(ids)
            xy=buf.xy[idx]
            syn=idx>=REAL
            y=buf.y[idx]
            # Keep calibration intact for regression. Rotated examples train classification only.
            rotate=(j%3==2) if task!='joint' else (j%5==4)
            if rotate:
                view=sensor_view(x,xy,syn,profile)
            else:
                view=unrotated(x,xy,syn,task,profile)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=model(view,buf.camera_uv[idx])
                loss=objective(result[:,:18],y,recipe)
            extra=pose.loss(result[:,18:].float(),aux[idx]) if not rotate else loss.detach()*0.
            loss=loss+(0.40 if task=='joint' else .28)*extra
            loss.backward()
            opt.step()
            with torch.no_grad():
                decay=min(.996,1.-1./(j+1+(epoch-1)*steps))
                torch._foreach_lerp_(smooth,live,1-decay)
                total[0]+=loss.detach()
                total[1]+=extra.detach()
                total[2]+=(result[:,:13].argmax(1)==y[:,0]).float().mean()
            if j%80==0 and time.time()>cfg['end']-55:
                return
        l,extra,accuracy=(total/steps).tolist()
        assert math.isfinite(l) and math.isfinite(extra)
        pred=infer(avg,d,val)
        met=classify(pred,d,val)
        fit=classify(infer(avg,d,tr),d,tr)
        geometry=pose.metrics(pred[:,18:],targets[val])
        # Comparable validation loss on a fixed, pair-held-out synthetic set only.
        coord=float(geometry['center_mm']['median'])
        angle=float(geometry['yaw_deg']['median'])
        value=met['nll']+.03*coord+.003*angle
        assert math.isfinite(value)
        is_best=value<best
        if is_best:
            best,best_epoch=float(value),epoch
        warning=bool(track and fit['nll']<track[-1]['train']['nll'] and met['nll']>track[-1]['validation']['nll']+.01)
        record=dict(model=name,round=round_id,task=task,zone=zone,seed=seed,epoch=epoch,
                    train=fit,validation=met,geometry=geometry,objective=float(value),
                    train_loss=l,regression_loss=extra,augmented_accuracy=accuracy,warning=warning,
                    seconds=round(time.monotonic()-tick,3),coverage=len(group[2]),steps=steps,
                    best_epoch=best_epoch,updated=time.time())
        if is_best:
            atomic_save(dest.with_suffix('.best'),dict(state=snapshot(avg),score=record,keys=base.KEYS,
                        serial=base.SERIAL,reference=base.sha(base.REF),version=1))
        track.append(record)
        history.append(record)
        atomic_save(resume,dict(epoch=epoch,state=snapshot(model),avg=snapshot(avg),opt=opt.state_dict(),
                                seed=seed,best=best,best_epoch=best_epoch))
        scenes.write(root/'history.json',history)
        update('회차 검증 완료',model=name,epochs=len(history),step=steps,
               summary=f"{task} · 합성 검증 규격 {100*met['acc']:.1f}% · 중심 중앙값 {coord:.2f} mm")
        if epoch-best_epoch>=3:
            break
    if best_epoch:
        os.replace(dest.with_suffix('.best'),dest)
        loaded=torch.load(dest,map_location='cpu',weights_only=True)
        assert loaded['score']['epoch']==best_epoch
        resume.unlink(missing_ok=True)


def run(d,cfg,root,report,update):
    partitions(d)
    targets=pose.build(d)
    assert len(targets)==d.n
    aux=torch.as_tensor(targets,device='cuda',dtype=torch.float32)
    buf=Buffer(d)
    buf.camera_uv=torch.as_tensor(d.camera_uv,device="cuda")
    (root/'models').mkdir(exist_ok=True)
    history=read(root/'history.json') if (root/'history.json').is_file() else []
    round_id=0
    while time.time()<cfg['end']-65:
        for zone in FOLDS:
            for task in TASKS:
                train_one(d,buf,aux,targets,cfg,root,round_id,task,zone,update,history)
                if time.time()>=cfg['end']-65:
                    break
            if time.time()>=cfg['end']-65:
                break
        if time.time()>=cfg['end']-65:
            break
        from color_pose_results import evaluate
        evaluate(d,targets,root,report,cfg,history,round_id,update,False)
        round_id+=1
    from color_pose_results import evaluate
    return evaluate(d,targets,root,report,cfg,history,round_id,update,True)
