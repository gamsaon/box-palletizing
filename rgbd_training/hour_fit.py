"""Resumable RGB-D fitting with grouped checkpoints and clean, comparable losses."""
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import train_catalog as base
from hour_data import REAL, block_ids, schedule, scenes, read

# A frozen recipe fixes the sample ratio, sensor approximation and LR curve.
# Colour, noise and dropout transformations are training only.
RECIPES={
    'balanced':dict(real=.25, sensor=0, smoothing=.025, wd=.002, lr=.002, epochs=6),
    'sensor':dict(real=.16, sensor=1, smoothing=.022, wd=.004, lr=.0018, epochs=7),
    'detail':dict(real=.10, sensor=2, smoothing=.015, wd=.005, lr=.0016, epochs=7),
    'regular':dict(real=.32, sensor=3, smoothing=.045, wd=.009, lr=.0016, epochs=6),
    'contrast':dict(real=.20, sensor=4, smoothing=.018, wd=.005, lr=.0013, epochs=8),
}
PATIENCE=2


class BudgetReached(RuntimeError):
    pass


def atomic_save(path, obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def atomic_npz(path, **arrays):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def load_net(state):
    net=base.new_net('cuda')
    net.load_state_dict(state,strict=True)
    return net.eval()


def snapshot(model):
    params={k:v.detach().cpu() for k,v in model.state_dict().items()}
    assert all(t.isfinite().all().item() for t in params.values())
    assert params['body.0.weight'][:,3].abs().sum()>0
    return params


def score(prob,truth):
    pred=prob.argmax(1)
    assert len(prob)==len(truth)>0 and np.isfinite(prob).all()
    assert np.allclose(prob.sum(1),1,atol=2e-5)
    hit=pred==truth
    nll=-np.log(np.maximum(prob[np.arange(len(prob)),truth].astype(float),1.e-9))
    return dict(n=len(truth),correct=int(hit.sum()),acc=float(hit.mean()),nll=float(nll.mean()))


def diagnose(history,cur):
    """Diagnostic flags never use an outer test zone for model selection."""
    h=history+[cur]
    best=min(h,key=lambda x:(-x['val']['correct'],x['val']['nll']))
    gap=cur['train']['acc']-cur['val']['acc']
    stale=cur['epoch']-best['epoch']
    # Samples from one placement are correlated. Record a warning, not a
    # statistical claim, when an improving fit ceases to transfer.
    evidence=False
    if len(h)>=2:
        prior=min(h[:-1],key=lambda x:x['val']['nll'])
        evidence=(cur['train']['nll']<prior['train']['nll'] and
                  cur['val']['nll']>prior['val']['nll']+.01)
    gap_flag=gap>.05
    consecutive=evidence and bool(history and history[-1]['reversal'])
    return dict(gap_pp=round(100*gap,3),gap_flag=bool(gap_flag),reversal=bool(evidence),
                warning=bool(consecutive or (evidence and gap_flag)),stale=stale,
                best=best['epoch'],stop=bool(stale>=PATIENCE or (consecutive and stale>0)))


class Buffer:
    """Small pinned ring. The 17 GB catalogue stays on the CPU, never all on the GPU."""
    def __init__(self,d):
        self.d=d
        self.arrays=[torch.empty((base.BATCH,*d.pixels.shape[1:]),dtype=torch.uint8,pin_memory=True)
                     for _ in range(3)]
        self.views=[a.numpy() for a in self.arrays]
        self.events=[torch.cuda.Event() for _ in self.arrays]
        self.head=0
        self.xy=torch.as_tensor(d.centers,device='cuda')
        self.y=torch.as_tensor(d.target,device='cuda')

    def fetch(self,ids):
        slot=self.head%len(self.arrays)
        if self.head>=len(self.arrays): self.events[slot].synchronize()
        self.head+=1
        np.take(self.d.pixels,ids,axis=0,out=self.views[slot],mode='clip')
        x=self.arrays[slot].to('cuda',non_blocking=True)
        self.events[slot].record()
        return x.permute(0,3,1,2)


def sensor_view(frames,centers,synthetic,profile):
    """Domain randomisation inferred from image brightness, never from the answer key."""
    if profile==0:
        return base.view(frames,centers,aug=True)
    # Keep a wide range of return quality on white parts. For black plastic
    # the depth channel is more useful, especially for visually similar boxes.
    n,_,h,w=frames.shape
    dev=frames.device
    r=torch.rand(n,20,1,1,device=dev)
    precision=profile in (2,4)
    axis=(torch.arange(base.SIDE,device=dev)+.5-base.SIDE/2)*(base.VIEW/base.SIDE)
    j,i=torch.meshgrid(axis,axis,indexing='ij')
    angle=r[:,0]*(2*math.pi)
    c,s=angle.cos(),angle.sin()
    i=i*torch.where(r[:,1]<.5,1.,-1.)
    scale=1+(r[:,2]-.5)*(.015 if precision else .03)
    u=centers[:,0,None,None]+scale*(i*c-j*s)+7*(r[:,3]-.5)
    v=centers[:,1,None,None]+scale*(i*s+j*c)+7*(r[:,4]-.5)
    grid=torch.stack(((u+.5)*(2/w)-1,(v+.5)*(2/h)-1),-1)
    values=frames.float()/255.
    rgb=F.grid_sample(values[:,:3],grid,padding_mode='reflection',align_corners=False)
    z,core=F.grid_sample(values[:,3:],grid,mode='nearest',align_corners=False).split(1,1)
    center=base.SIDE//2
    white=rgb[:,:,center-5:center+5,center-5:center+5].mean((1,2,3),keepdim=True)>.65
    synth=synthetic[:,None,None,None]
    tint=torch.rand_like(r[:,:3])*.05-.025
    illumination=((i*(r[:,5]-.5)+j*(r[:,6]-.5))*.15/base.VIEW)[:,None]
    # Keep the printed texture in both colour variants.
    rgb=rgb*(.90+.20*r[:,7:8]+tint)+.085*(r[:,8:9]-.5)+illumination
    if profile in (1,3,4):
        # Simulated dark faces tend to be lighter than the recordings.
        rgb=rgb-.115*r[:,9:10]*core*(synth & ~white)
    rgb=torch.lerp(rgb,F.avg_pool2d(rgb,3,1,1,count_include_pad=False),
                   (r[:,10:11]-.65).clamp_min(0))
    rgb=(rgb+torch.randn_like(rgb)*.011).clamp_(0,1)
    # Use a continuum including near-perfect returns. A recorded white
    # surface is not assigned its nominal catalogue height.
    compression=.19+.86*r[:,11:12]
    white_z=(z*compression-.065*r[:,12:13]).clamp_min(0)
    z=torch.where(synth & white & (r[:,13:14]>.14),white_z,z)
    noise_mm=1.1 if precision else 1.8
    shift_mm=1.8 if precision else 3.3
    holes=F.interpolate(torch.rand(n,1,12,12,device=dev),scale_factor=8,mode='nearest')
    missing=.018 if precision else .047
    keep=(z>0) & (torch.rand_like(z)>missing*r[:,14:15]) & (holes>missing*r[:,15:16])
    drop=.025 if precision else .065
    keep=keep & (r[:,16:17]>drop+white*.06)
    z=(z+(torch.randn_like(z)*noise_mm+shift_mm*(2*r[:,17:18]-1))/120.).clamp_(0,1)*keep
    if profile==3:
        # Additional sensor failures teach the classifier not to rely on a single channel.
        z=z*(r[:,19:20]>.08)
    core=core*(r[:,18:19]>(.05 if precision else .12))
    return torch.cat([(rgb-.65)*2,z,core],1).contiguous(memory_format=torch.channels_last)


def objective(pred,t,cfg):
    out=F.cross_entropy(pred[:,:13],t[:,0],label_smoothing=cfg['smoothing'])
    if cfg['sensor']==4:
        # Penalize small margins to the strongest false size without any geometry at inference.
        a=pred[:,:13].float()
        truth=t[:,0,None]
        other=a.scatter(1,truth,-1.e4).amax(1)
        out=out+.09*F.relu(.7+other-a.gather(1,truth).squeeze(1)).mean()
    return (out+.20*F.cross_entropy(pred[:,13:16],t[:,1])
               +.10*F.cross_entropy(pred[:,16:],t[:,2]))


class Trainer:
    def __init__(self,d,folder,plan_hash,deadline,notify,smoke=False):
        self.d=d
        self.folder=folder
        folder.mkdir(exist_ok=True,parents=True)
        self.plan_hash=plan_hash
        self.deadline=deadline
        self.notify=notify
        self.smoke=smoke
        self.buf=Buffer(d)
        self.real=base.tensor_data(d.pixels[:REAL],d.centers[:REAL])
        self.synthetic=base.tensor_data(d.pixels[d.sim_idx],d.centers[d.sim_idx])
        self.steps_seen=0
        self.start=time.monotonic()

    def remaining(self):
        return self.deadline-time.time()

    def check_time(self):
        if self.remaining()<=0:
            raise BudgetReached('학습 시간 상한 도달')

    def predict(self,net,indices=None):
        if indices is None:
            x,xy=self.synthetic
            labels=self.d.target[self.d.sim_idx,0]
        else:
            gpu_idx=torch.as_tensor(indices,device='cuda')
            x,xy=(t[gpu_idx] for t in self.real)
            labels=self.d.target[indices,0]
        p=base.probabilities([net],x,xy)
        return score(p,labels),p

    def saved(self,name):
        return self.folder/(name+'.pt')

    def state(self,name):
        obj=torch.load(self.saved(name),map_location='cpu',weights_only=True)
        assert obj['config']['plan']==self.plan_hash
        return obj

    def restore(self,name):
        return load_net(self.state(name)['state'])

    def fit(self,name,recipe,seed,train_ids,val_ids=None,epochs=None,hold_sim=False):
        assert (val_ids is None)!=(epochs is None)
        cfg=RECIPES[recipe]
        validating=val_ids is not None
        hold_sim=bool(hold_sim or validating)
        train_ids=sorted(train_ids)
        tr=block_ids(train_ids)
        if validating:
            assert set(train_ids).isdisjoint(val_ids) and len(val_ids)>0
            va=block_ids(sorted(val_ids))
            assert set(tr).isdisjoint(va)
            epochs=cfg['epochs'] if not self.smoke else 2
        assert 1<=epochs<=cfg['epochs']
        fit_cfg=dict(plan=self.plan_hash,name=name,recipe=recipe,seed=int(seed),train=train_ids,
                     validation=sorted(val_ids) if validating else [],epochs=epochs,hold_sim=hold_sim)
        dest=self.saved(name)
        if dest.exists():
            obj=self.state(name)
            assert obj['config']==fit_cfg
            return obj['summary']
        self.check_time()
        self.notify('start',name,fit_cfg)
        pools=self.d.pools(train_ids,hold_sim)
        assert len(pools[2])==self.d.n-REAL+len(tr)-(len(self.d.sim_idx) if hold_sim else 0)
        if hold_sim:
            assert not np.isin(pools[2],self.d.sim_idx).any()
        if validating:
            assert not np.isin(pools[2],va).any()
        torch.manual_seed(seed)
        model=base.new_net('cuda')
        avg=copy.deepcopy(model).eval().requires_grad_(False)
        online=[x for x in model.state_dict().values() if x.is_floating_point()]
        smooth=[x for x in avg.state_dict().values() if x.is_floating_point()]
        assert len(online)==len(smooth)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=True)
        tmp=dest.with_suffix('.resume')
        hist=[]
        best_state=None
        if tmp.exists():
            prev=torch.load(tmp,weights_only=True,map_location='cpu')
            assert prev['config']==fit_cfg
            hist=prev['history']
            model.load_state_dict(prev['net'])
            avg.load_state_dict(prev['avg'])
            opt.load_state_dict(prev['optimizer'])
            best_state=prev['best_state']
            del prev
        stopped='fixed' if not validating else 'limit'
        for epoch in range(len(hist)+1,epochs+1):
            if hist and hist[-1].get('stop'): break
            self.check_time()
            tick=time.monotonic()
            epoch_seed=seed+epoch*10007
            torch.manual_seed(epoch_seed)
            order=schedule(pools,cfg['real'],epoch_seed+5)
            indices=torch.as_tensor(order,device='cuda')
            steps=len(order)
            model.train()
            total=torch.zeros(2,device='cuda')
            for step,cpu_ids in enumerate(order):
                # Cosine function of epoch *in the recipe*. A validation-chosen
                # early end replays the same learning-rate prefix during refit.
                fraction=((epoch-1)+(step+1)/steps)/(2 if self.smoke else cfg['epochs'])
                lr=.000035+.5*(cfg['lr']-.000035)*(1+math.cos(math.pi*fraction))
                if epoch==1 and step<min(250,steps//5):
                    lr*=.12+.88*(step+1)/min(250,steps//5)
                opt.param_groups[0]['lr']=lr
                row=indices[step]
                inp=self.buf.fetch(cpu_ids)
                batch=sensor_view(inp,self.buf.xy[row],row>=REAL,cfg['sensor'])
                t=self.buf.y[row]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=model(batch)
                    loss=objective(pred,t,cfg)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    # EMA over weights and BN statistics. Do not average integer counters.
                    decay=min(.996,1-1/(step+1+(epoch-1)*steps))
                    torch._foreach_lerp_(smooth,online,1-decay)
                    total[0]+=loss.detach()
                    total[1]+=(pred[:,:13].argmax(1)==t[:,0]).float().mean()
                if (step+1)%100==0:
                    self.check_time()
                    if (step+1)%1000==0:
                        self.notify('step',name,dict(epoch=epoch,epochs=epochs,step=step+1,steps=steps))
            a,b=(total/steps).tolist()
            if not math.isfinite(a):
                raise ValueError('Non-finite training loss')
            self.steps_seen+=steps
            rec=dict(epoch=epoch,steps=steps,coverage=len(pools[2]),train_real=len(tr),
                     train_synthetic=len(pools[2])-len(tr),lr=lr,augmented_loss=a,augmented_accuracy=b)
            rec['train'],_=self.predict(avg,tr)
            if validating:
                rec['val'],p=self.predict(avg,va)
                rec['sim'],_=self.predict(avg)
                rec.update(diagnose(hist,rec))
                if rec['best']==epoch:
                    best_state=snapshot(avg)
                    atomic_npz(dest.with_suffix('.npz'),ids=va,prob=p,epoch=epoch)
            else:
                rec['best']=epoch
                best_state=snapshot(avg)
            rec['seconds']=round(time.monotonic()-tick,3)
            rec['finished']=time.time()
            hist.append(rec)
            atomic_save(tmp,dict(config=fit_cfg,net=snapshot(model),avg=snapshot(avg),
                                optimizer=opt.state_dict(),best_state=best_state,history=hist))
            scenes.write(dest.with_suffix('.json'),dict(config=fit_cfg,history=hist))
            self.notify('epoch',name,rec)
            if rec.get('stop'): break
        assert best_state is not None and hist
        if hist[-1].get('stop'):
            stopped='reversal' if hist[-1]['warning'] else 'plateau'
        best=hist[-1]['best']
        summary=dict(best=best,ran=len(hist),epochs=epochs,reason=stopped,score=hist[best-1],
                     warnings=sum(bool(e.get('warning')) for e in hist),
                     reversals=sum(bool(e.get('reversal')) for e in hist))
        if validating:
            with np.load(dest.with_suffix('.npz'),allow_pickle=False) as pred:
                assert int(pred['epoch'])==best and np.array_equal(pred['ids'],va)
                assert score(pred['prob'],self.d.target[va,0])==hist[best-1]['val']
        atomic_save(dest,dict(config=fit_cfg,summary=summary,history=hist,state=best_state))
        assert self.state(name)['summary']==summary
        tmp.unlink(missing_ok=True)
        self.notify('saved',name,summary)
        return summary
