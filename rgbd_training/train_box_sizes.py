"""Learn the inverse of the calibrated box projection. No live device access."""
import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from annotate import K, D, U, V, normal, size
from train_catalog import BASE, REF, SHEETS, sha, write_json, support
from recording import QUADS

RUN = BASE / "runs" / "box_sizes"
KEYS = [f"box{i}" for i in range(1, 7)]
DIMS = [size[k] for k in KEYS]
POSES = [(i, *[d for j,d in enumerate(dims) if j!=axis], h)
         for i,dims in enumerate(DIMS) for axis,h in enumerate(dims)
         if dims.index(h)==axis]
SEEDS = (1187, 1723, 2791, 3607, 4051)
STEPS = 6000
BATCH = 2048
# Held-out projection tests use fresh draws at each checkpoint.
def net(device):
    return nn.Sequential(nn.Linear(7,128), nn.SiLU(), nn.Linear(128,192), nn.SiLU(),
                         nn.Linear(192,128), nn.SiLU(), nn.Linear(128,6)).to(device)


def normalized(extent, slopes, z, bright):
    # A physical box can be supported by any of its distinct faces.
    return torch.cat([(extent-48)/15, (slopes-.09)*11, (z-60)/30,
                      (z>0).float(), bright.float()],1)


class Simulator:
    def __init__(self,device):
        self.device=device
        tensor=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)
        self.rays=tensor(np.linalg.inv(K)).T
        self.k=tensor(K).T
        self.n=tensor(normal)
        self.u=tensor(U)
        self.v=tensor(V)
        self.p=tensor(POSES)
        self.corners=tensor(list(itertools.product((-0.5,0.5),repeat=3)))
        self.centers=tensor(QUADS.mean(1))
        self.f=tensor([K[0,0],K[1,1]])
        self.principal=tensor(K[:2,2])
        self.xy=tensor([42,31])

    @torch.no_grad()
    def generate(self,n,gen,profile):
        # Fresh geometry each batch. All candidate sizes come from the source
        # catalogue, independent of the real evaluation files.
        a=torch.rand((n,10),device=self.device,generator=gen)
        e=torch.randn((n,13),device=self.device,generator=gen).clamp_(-3,3)
        pose = self.p[(a[:,0]*len(POSES)).long()]
        white=a[:,1:2]>.5
        uv=self.centers[(a[:,2]>.5).long()]+(a[:,3:5]*2-1)*self.xy
        ray=F.pad(uv,(0,1),value=1) @ self.rays
        dims=pose[:,1:]+e[:,:3]*(.30+.10*(profile%3))
        z=dims[:,2:3]
        # Place the box centre half its height above the calibrated paper.
        dist=(D+e[:,3:4]*1.35-.5*z)/(-(ray*self.n).sum(1,keepdim=True))
        angle=math.pi*a[:,5:6]
        c,s=angle.cos(),angle.sin()
        u=c*self.u+s*self.v
        v=c*self.v-s*self.u
        xyz=self.corners[None]*dims[:,None,:]
        pts=(dist*ray)[:,None,:]+xyz[:,:,:1]*u[:,None]+xyz[:,:,1:2]*v[:,None]+xyz[:,:,2:]*self.n
        pix=pts@self.k
        pix=pix[:,:,:2]/pix[:,:,2:]
        # A bright patch mostly covers the lit cap, a dark patch the whole body.
        # Simulate a minimum-area box orientation with edge noise.
        phi=angle+e[:,4:5]*.018
        dx,dy=phi.cos(),phi.sin()
        basis=torch.stack([torch.cat([dx,dy],1),torch.cat([-dy,dx],1)],2)
        rotated=torch.bmm(pix-uv[:,None,:],basis)
        full=rotated.amax(1)-rotated.amin(1)
        upper=rotated[:,1::2,:]
        cap=upper.amax(1)-upper.amin(1)
        width=torch.where(white,cap,full)
        # Pixel centre quantization, threshold erosion, shadow and edge loss.
        bias=torch.where(white,-.88,-.38)+(.18*(profile-2))
        noise=e[:,5:7]*(.46+.10*(profile%3))+e[:,7:8]*.32
        edge_err=(a[:,6:7]<.08)*e[:,8:10]*1.30
        extent=width+bias+noise+edge_err
        center=uv+torch.where(white,(pix[:,1::2].mean(1)-uv),0.)+e[:,8:10]*.65
        slope=(center-self.principal)/self.f+self.n[:2]
        slope=torch.bmm(slope[:,None,:],basis).squeeze(1).abs()
        extent,indices=extent.sort(1)
        slope=slope.gather(1,indices)
        # White depth was unreliable on the paper, including returns near zero.
        # Do not replace it with the nominal size at prediction time.
        measured=z+e[:,10:11]*(1.7+.42*profile)+e[:,11:12]*1.0
        measured+=torch.where(a[:,7:8]<.12,e[:,12:13]*8,0.)
        measured=torch.where(white | (a[:,8:9]<.07),0.,measured)
        return normalized(extent,slope,measured,white),pose[:,0].long()


def measure(frame,zone):
    """A seven-feature vector for one object, using no recorded answer."""
    binary,_,found=support(frame,zone)
    if not found:
        return None
    pixels=cv2.findNonZero(binary)
    (cx,cy),(w,h),theta=cv2.minAreaRect(pixels)
    if min(w,h)<1:
        return None
    mask=binary>0
    bright=np.median(frame[:,:,:3][mask])>135
    phi=np.radians(theta)
    angle=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    ray=(np.array([cx,cy])+SHEETS[zone][:2]-K[:2,2])/np.array([K[0,0],K[1,1]])
    slopes=np.abs((ray+normal[:2])@angle)
    ext=np.array([w,h])
    order=ext.argsort()
    # Inner region only, to avoid measuring the visible sides.
    yy,xx=np.ogrid[:mask.shape[0],:mask.shape[1]]
    inner=mask & ((xx-cx)**2+(yy-cy)**2 <= (.245*min(w,h))**2)
    values=frame[:,:,3][inner]*(120./255.)
    good=values[values>0]
    z=np.median(good) if not bright and len(good)>=max(16, .45*len(values)) else 0.
    return np.r_[ext[order],slopes[order],z,float(bright),mask.sum()/((w+1)*(h+1))].astype('f')


def probs(nets,features,device='cpu'):
    x=torch.as_tensor(features,dtype=torch.float32,device=device)
    with torch.inference_mode():
        scaled=normalized(x[:,:2],x[:,2:4],x[:,4:5],x[:,5:6])
        return torch.stack([n(scaled).softmax(1) for n in nets]).cpu().numpy()


def load(path=RUN/'box_sizes.pt',device='cpu'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['dimensions']!=DIMS or data['keys']!=KEYS or data['ref']!=sha(REF):
        raise ValueError('Size catalogue or camera reference changed')
    models=[]
    for params in data['states']:
        m=net(device)
        m.load_state_dict(params)
        models.append(m.eval())
    return models

def train(folder):
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    sim=Simulator('cuda')
    folder.mkdir(exist_ok=True,parents=True)
    params={'source':sha(Path(__file__)),'ref':sha(REF),'dimensions':DIMS,
            'keys':KEYS,'seeds':SEEDS,'batch':BATCH,'steps':STEPS,
            'gpu':torch.cuda.get_device_name(),'n_poses':len(POSES)}
    log=folder/'simulation.json'
    if log.exists():
        assert json.loads(log.read_text())==json.loads(json.dumps(params))
    else:
        write_json(log,params)
    states=[]
    start=time.monotonic()
    checkpoint=folder/'partial.pt'
    final=folder/'box_sizes.pt'
    if final.exists():
        load(final)
        print('Existing training verified',final)
        return
    if checkpoint.exists():
        states=torch.load(checkpoint,weights_only=True,map_location='cpu')
    for i,seed in enumerate(SEEDS):
        if i<len(states):
            continue
        torch.manual_seed(seed)
        gen=torch.Generator(device='cuda').manual_seed(seed)
        check=torch.Generator(device='cuda').manual_seed(seed+50000)
        model=net('cuda')
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002,fused=True)
        decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
        total=torch.zeros(2,device='cuda')
        for step in range(1,STEPS+1):
            x,y=sim.generate(BATCH,gen,i)
            opt.zero_grad(set_to_none=True)
            pred=model(x)
            loss=F.cross_entropy(pred,y,label_smoothing=.008)
            loss.backward()
            opt.step()
            decay.step()
            total[0]+=loss.detach()
            total[1]+=(pred.detach().argmax(1)==y).float().mean()
            if step%300==0:
                with torch.no_grad():
                    xx,yy=sim.generate(8192,check,i)
                    score=float((model(xx).argmax(1)==yy).float().mean())
                a,b=(total/300).tolist()
                assert np.isfinite(a)
                total.zero_()
                row=dict(seed=seed,step=step,loss=a,train_accuracy=b,draw_accuracy=score,
                         elapsed=round(time.monotonic()-start,2))
                with (folder/'history.jsonl').open('a') as out:
                    out.write(json.dumps(row)+'\n')
                if step%1500==0:
                    print(time.strftime('%T'),seed,step,'simulated accuracy',round(score,4),
                          'elapsed',row['elapsed'],flush=True)
        states.append({k:v.detach().cpu() for k,v in model.state_dict().items()})
        part=folder/'state.tmp'
        torch.save(states,part)
        os.replace(part,checkpoint)
    temp=folder/'model.tmp'
    torch.save(dict(params,states=states),temp)
    loaded=load(temp)
    assert len(loaded)==len(SEEDS)
    for state,m in zip(states,loaded):
        assert all(torch.equal(v,m.state_dict()[k]) for k,v in state.items())
    os.replace(temp,final)
    checkpoint.unlink()
    print('Complete',len(SEEDS)*BATCH*STEPS,sha(final),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=RUN)
    train(p.parse_args().out)
