"""Fine-tune existing 13-size classifiers offline. Only synthetic development labels select weights."""
import argparse
import copy
import fcntl
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import field_cache as data
import train_catalog as base
import pose_targets as pose
from color_pose_train import network, infer, TASKS
from color_pose_results import parts
from hour_fit import atomic_save, Buffer, snapshot

MAX_EPOCHS=10
PATIENCE=3
SEED=2026121709
ROOT=data.ROOT
MEMBERS=8


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def open_parent(task):
    path=data.PARENT/'exports'/(task+'.pt')
    d=torch.load(path,weights_only=True,map_location='cpu')
    assert d['keys']==base.KEYS and d['task']==task and d['camera']==base.SERIAL
    assert d['reference']==base.sha(base.REF) and len(d['states'])==MEMBERS
    return d


def policy(member):
    # Independent restarts from genuinely different parent states, never chained.
    return dict(lr=(.00024,.00030,.00020,.00032)[member%4],
                real=(.14,.115,.16,.135)[member%4],
                new=(.31,.37,.30,.345)[member%4],
                rotate=(7,9,6,8)[member%4],smoothing=.012,
                aux=(.32,.35,.28,.38)[member%4])


def masks(d,task):
    own=(np.ones(d.n,bool) if task=='joint' else d.white==(task=='white')) & d.present
    train=np.flatnonzero(own & (d.part<=2))
    dev=np.flatnonzero(own & (d.part==5))
    old=np.flatnonzero(own & (d.part==3))
    assert (d.part[train]<3).all() and len(dev) and len(old)
    return train,dev,old


def take(pool,n,rng):
    assert len(pool)>0 and n>=len(pool)
    return np.concatenate([rng.permutation(pool) for _ in range(math.ceil(n/len(pool)))])[:n]


def order_for(d,ids,recipe,seed):
    # Each eligible frame appears at least once. Replay old sizes equally and
    # retain additional weight on rare field conditions including printed stickers.
    rng=np.random.default_rng(seed)
    y,source=d.target[ids,0],d.part[ids]
    reals=[ids[(y==k)&(source==0)] for k in range(13)]
    prior=[ids[(y==k)&(source==1)] for k in range(13)]
    extra=ids[source==2]
    nold=max(map(len,prior))
    total=math.ceil(nold*13/(1-recipe['real']-recipe['new'])/base.BATCH)*base.BATCH
    nr=round(total*recipe['real']/13)
    nextra=total-13*(nr+nold)
    seq=[take(pool,nr,rng) for pool in reals]+[take(pool,nold,rng) for pool in prior]
    # Cover both twins, and oversample marked cases in the additional draws.
    prob=np.where(d.marked[extra],1.8,1.)
    seq.extend([extra,rng.choice(extra,nextra-len(extra),p=prob/prob.sum())])
    flat=rng.permutation(np.concatenate(seq))
    assert np.array_equal(np.unique(flat),ids)
    return flat.reshape(-1,base.BATCH)


def train_view(x,xy,white,strong):
    # Rotation changes yaw and centre labels. Those losses are disabled on
    # rotated batches. On normal views perturb the sensors but keep geometry.
    if strong:
        return base.view(x,xy,aug=True)
    rgb,z,fg=base.view(x,xy).split([3,1,1],1)
    r=torch.rand(len(x),10,1,1,device=x.device)
    w=white[:,None,None,None]
    rgb=(rgb+1.30)*(.93+.14*r[:,0:1])+(.12*r[:,1:2]-.06)-1.30
    rgb=(rgb+torch.randn_like(rgb)*.016).clamp_(-1.30,.70)
    drop=(.025+.045*w)
    keep=(z>0) & (r[:,2:3]>drop) & (torch.rand_like(z)>.038*r[:,3:4])
    z=torch.where(w & (r[:,4:5]<.42),z*(.32+.70*r[:,5:6]),z)
    z=(z+torch.randn_like(z)*.009+(r[:,6:7]-.5)*.018).clamp(0,1)*keep
    fg=fg*(r[:,7:8]>.105)
    return torch.cat([rgb,z,fg],1).contiguous(memory_format=torch.channels_last)


def score(raw,d,ids):
    q=parts(raw)
    y=d.target[ids]
    key=q[:,:13].argmax(1)==y[:,0]
    side=q[:,16:18].argmax(1)==y[:,2]
    def nll(head,labels):
        return float(-np.log(head[np.arange(len(labels)),labels].clip(1.e-9)).mean())
    return dict(n=len(ids),direct=int(key.sum()),pose=int(side.sum()),
                both=int((key & side).sum()),direct_nll=nll(q[:,:13],y[:,0]),
                pose_nll=nll(q[:,16:18],y[:,2]))


def check(model,d,ids):
    raw=infer(model,d,ids).numpy()
    s=score(raw,d,ids)
    geom=pose.metrics(raw[:,18:],d.aux[ids])
    s.update(center_mae=geom['center_mm']['mean'],height_mae=geom['height_mm']['mean'],
             angle_mae=geom['yaw_deg']['mean'],center_p95=geom['center_mm']['p95'])
    # A proper scoring loss plus simultaneous correctness and geometric errors.
    value=(s['direct_nll']+.45*s['pose_nll']+.35*(1-s['both']/s['n'])+
           .013*s['center_mae']+.008*s['height_mae']+.002*s['angle_mae'])
    assert math.isfinite(value)
    return s,value


def batches_report(d):
    clients={}
    for task in TASKS:
        ids,dev,old=masks(d,task)
        clients[task]=dict(train=len(ids),development=len(dev),prior_development=len(old),
                           first_epoch_steps=len(order_for(d,ids,policy(0),SEED)))
    return clients


def train(d,root,finish):
    folder=root/'models'
    folder.mkdir(exist_ok=True)
    buf=Buffer(d)
    uv=torch.as_tensor(d.camera_uv,device='cuda')
    aux=torch.as_tensor(d.aux,device='cuda')
    white=torch.as_tensor(d.white,device='cuda')
    log=root/'epochs.jsonl'
    originals={k:open_parent(k) for k in TASKS}
    status=root/'progress.json'
    plan=data.read(root/'plan.json')
    completed={}

    def update(state,**details):
        base.write_json(status,dict(state=state,updated=now(),deadline=finish,completed=len(completed),
                                     total=MEMBERS*len(TASKS),**details))

    def train_one(task,member):
        name=f'{task}_{member+1:02d}'
        dest=folder/(name+'.pt')
        if dest.exists():
            s=torch.load(dest,map_location='cpu',weights_only=True)
            assert s['task']==task and s['member']==member and s['parent']==plan['source']['weights'][task+'.pt']
            completed[name]=s['best']
            return
        cfg=policy(member)
        seed=SEED+member*5091+TASKS.index(task)*61
        torch.manual_seed(seed)
        live=network()
        live.load_state_dict(originals[task]['states'][member],strict=True)
        avg=copy.deepcopy(live).eval().requires_grad_(False)
        src=[x for x in live.state_dict().values() if x.is_floating_point()]
        ema=[x for x in avg.state_dict().values() if x.is_floating_point()]
        opt=torch.optim.AdamW(live.parameters(),lr=cfg['lr'],weight_decay=.003,fused=True)
        ids,dev,old=masks(d,task)
        # A reproducible, mixed, in-training probe. It never influences the choice.
        probe=np.sort(np.random.default_rng(seed).choice(ids,min(1248,len(ids)),replace=False))
        best=math.inf
        be=-1
        row_best=None
        previous=None
        temp=dest.with_suffix('.best')
        reload=dest.with_suffix('.resume')
        start=0
        if reload.exists():
            checkpt=torch.load(reload,weights_only=True,map_location='cpu')
            live.load_state_dict(checkpt['live'])
            avg.load_state_dict(checkpt['avg'])
            opt.load_state_dict(checkpt['opt'])
            start=checkpt['epoch']+1
            previous=checkpt['row']
            row_best=checkpt['best']
            best=row_best['objective']
            be=row_best['epoch']
            del checkpt
        for ep in range(start,MAX_EPOCHS+1):
            if time.time()>=finish-35:
                raise TimeoutError('GPU budget')
            tick=time.monotonic()
            torch.manual_seed(seed+ep*7901)
            total=torch.zeros(4,device='cuda')
            steps=0
            if ep:
                order=order_for(d,ids,cfg,seed+ep)
                steps=len(order)
                gpu=torch.as_tensor(order,device='cuda')
                live.train()
                for j,sel in enumerate(order):
                    if j%200==0:
                        if time.time()>=finish-12:
                            raise TimeoutError('GPU budget')
                        if j%800==0:
                            update('training',task=task,member=member+1,epoch=ep,step=j,steps=steps,best_epoch=be)
                    u=(ep-1+(j+1)/steps)/MAX_EPOCHS
                    lr=cfg['lr']*(.09+.91*.5*(1+math.cos(math.pi*u)))
                    if ep==1:
                        lr*=min(1.,.10+.90*(j+1)/110)
                    opt.param_groups[0]['lr']=lr
                    idx=gpu[j]
                    x=buf.fetch(sel)
                    strong=(j+1)%cfg['rotate']==0
                    view=train_view(x,buf.xy[idx],white[idx],strong)
                    target=buf.y[idx]
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred=live(view,uv[idx])
                        label=F.cross_entropy(pred[:,:13],target[:,0],label_smoothing=cfg['smoothing'])
                        family=F.cross_entropy(pred[:,13:16],target[:,1])
                        posture=F.cross_entropy(pred[:,16:18],target[:,2])
                        cost=label+.16*family+.32*posture
                    geo=pose.loss(pred[:,18:],aux[idx]) if not strong else cost.detach()*0.
                    loss=cost+cfg['aux']*geo
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(ema,src,.006)
                        total[0]+=loss.detach()
                        total[1]+=geo.detach()
                        total[2]+=(pred[:,:13].argmax(1)==target[:,0]).float().mean()
                        total[3]+=(pred[:,16:18].argmax(1)==target[:,2]).float().mean()
            loss,reg,fit_cls,fit_pose=(total/max(1,steps)).tolist()
            assert math.isfinite(loss) and math.isfinite(reg)
            s,v=check(avg,d,dev)
            prior,pv=check(avg,d,old)
            sample=score(infer(avg,d,probe).numpy(),d,probe)
            value=.85*v+.15*pv
            improved=value<best-1.e-5
            if improved:
                best,be=value,ep
            warning=bool(previous and previous['probe']['direct_nll']>sample['direct_nll'] and
                         s['direct_nll']>previous['dev']['direct_nll']+.005)
            row=dict(name=name,task=task,member=member,epoch=ep,dev=s,old_dev=prior,probe=sample,
                     objective=value,best_epoch=be,improved=improved,warning=warning,loss=loss,
                     regression=reg,aug_hit=fit_cls,aug_pose=fit_pose,steps=steps,exposures=steps*base.BATCH,
                     seconds=round(time.monotonic()-tick,3),time=now())
            if improved:
                row_best=row
                atomic_save(temp,dict(state=snapshot(avg),best=row,seed=seed,recipe=cfg,
                         parent=plan['source']['weights'][task+'.pt'],task=task,member=member))
            atomic_save(reload,dict(live=snapshot(live),avg=snapshot(avg),opt=opt.state_dict(),
                                    epoch=ep,row=row,best=row_best))
            with log.open('a') as f:
                f.write(json_line(row))
            previous=row
            print(now(),name,ep,'dev',s['direct'],s['pose'],s['both'],'/',s['n'],
                  'old',prior['both'],'/',prior['n'],'obj',round(value,5),'best',be,
                  'time',row['seconds'],'warn' if warning else '',flush=True)
            update('validated',task=task,member=member+1,epoch=ep,best_epoch=be,validation=s)
            if ep-be>=PATIENCE:
                break
        saved=torch.load(temp,map_location='cpu',weights_only=True)
        assert saved['best']==row_best
        os.replace(temp,dest)
        completed[name]=row_best
        reload.unlink(missing_ok=True)

    try:
        for member in range(MEMBERS):
            for task in TASKS:
                train_one(task,member)
            export(folder,root/'exports',member+1,originals)
            print('Verified export',member+1,now(),flush=True)
    except TimeoutError:
        update('budget',last_export=(root/'exports'/'joint.pt').is_file())
        raise
    assert data.fingerprints()==plan['source']['weights']
    weights={p.name:base.sha(p) for p in (root/'exports').glob('*.pt')}
    base.write_json(root/'complete.json',dict(completed=now(),members=completed,weights=weights,
                         duration_s=round(time.time()-plan['start'],1),parents_unchanged=True))
    update('complete',weights=weights)


def export(folder,dest,count,originals):
    dest.mkdir(exist_ok=True)
    for task in TASKS:
        original=originals[task]
        rows=[torch.load(folder/f'{task}_{i+1:02d}.pt',map_location='cpu',weights_only=True)
              for i in range(count)]
        pack={**original,'states':[r['state'] for r in rows],'rounds':list(range(count)),
              'selected_epochs':[r['best']['epoch'] for r in rows],'parent':rows[0]['parent']}
        path=dest/(task+'.pt')
        atomic_save(path,pack)
        restored=torch.load(path,map_location='cpu',weights_only=True)
        assert len(restored['states'])==count
        net=network('cpu')
        for state in restored['states']:
            net.load_state_dict(state,strict=True)


def json_line(row):
    import json
    return json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--deadline',type=int)
    args=ap.parse_args()
    root=args.root
    root.mkdir(exist_ok=True,parents=True)
    with (root/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'complete.json').exists():
            print('Already complete.')
            return
        d=data.load(args.cache)
        spec=root/'plan.json'
        if not spec.exists():
            begin=time.time()
            end=min(float(args.deadline or begin+7200),begin+7200)
            base.write_json(spec,dict(start=begin,end=end,created=now(),max_epochs=MAX_EPOCHS,
                  patience=PATIENCE,members=MEMBERS,selection='0.85 new dev and 0.15 prior inner',
                  clients=batches_report(d),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  training_sha=base.sha(Path(__file__)),**d.info))
        p=data.read(spec)
        assert p['training_sha']==base.sha(Path(__file__)) and d.info['source']==p['source']
        print('Start',now(),p['clients'],p['gpu'],flush=True)
        train(d,root,p['end'])


if __name__=='__main__':
    main()
