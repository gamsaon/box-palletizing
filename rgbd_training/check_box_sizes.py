"""Automatic training, packaging and offline tests for the RGB-D box specialist."""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

import train_catalog as base
import train_box_sizes as boxes
from box_geometry import rank_boxes
from check_catalog import agreement_gate
from fit_box_sizes import run as fit, selected
from recording import MASKS, REF, SERIAL, K, T
from prepare import region, height, rgbd
from validate_catalog import geometric_key, summary, batches_archive, perturb, load_run

ROOT=boxes.RUN
KEYS=np.asarray(boxes.KEYS)
with np.load(REF,allow_pickle=False) as board:
    EMPTY=cv2.cvtColor(board['empty_bgr'],cv2.COLOR_BGR2GRAY)
RIM={}
for z in (2,4):
    mask=region(MASKS[z],z)
    rim=(mask>cv2.erode(mask,np.ones((23,23),'u1')))
    RIM[z]=rim,float(np.median(region(EMPTY,z)[rim]))


def lighting(frame,z):
    # Normalise unusual exposure changes against a narrow printed border.
    # The original image and the depth data remain unmodified.
    rim,ref=RIM[z]
    value=float(np.median(cv2.cvtColor(frame[:,:,:3],cv2.COLOR_RGB2GRAY)[rim]))
    gain=value/ref
    if gain<.97 or gain>1.08:
        frame=frame.copy()
        scale=np.clip(1.02/max(.1,gain),.8,1.25)
        frame[:,:,:3]=np.rint(frame[:,:,:3]*scale).clip(0,255).astype('u1')
    return frame,gain


def features(frames,zones,normalize=True):
    data=[]; stats=[]; rect=[]; costs=[]; gain=[]
    for f,z in zip(frames,zones):
        a,ratio=lighting(f[:,:,:4],z) if normalize else (f[:,:,:4],1.)
        info=rank_boxes(a,z)
        v=boxes.measure(a,z)
        gain.append(ratio)
        rect.append(info['rectangularity'] if info else 0.)
        costs.append([info['costs'][k] for k in KEYS] if info else [np.nan]*6)
        stats.append(np.zeros(7,'f') if v is None else v)
        data.append(a)
    pixels,xy,ok=base.preprocess(data,zones)
    return pixels,xy,ok,np.asarray(stats),np.array(rect),np.array(costs),np.array(gain)


def merge(direct,geo,prob,rect,cost):
    # Keep the previous non-box predictions. A projected round shape with
    # an image classifier voting box may be a nearly square box seen above.
    first=np.array([agreement_gate(d,g) if d!='-' else '-' for d,g in zip(direct,geo)])
    choose=np.isin(first,KEYS) | (np.isin(direct,KEYS) & np.char.startswith(geo,'cyl') & (rect>.87))
    by_net=KEYS[prob.argmax(1)]
    known=np.isfinite(cost).all(1)
    by_geo=np.where(known,KEYS[cost.argmin(1)],by_net)
    # 1 mm characteristic residual. Bound the impact of an overconfident net.
    score=cost**2-2*np.log(np.maximum(prob,.01))
    by_joint=np.where(known,KEYS[score.argmin(1)],by_net)
    return dict(previous=first,network=np.where(choose,by_net,first),
                geometry=np.where(choose,by_geo,first),combined=np.where(choose,by_joint,first))


def package(folder):
    broad=base.OUT/'catalog_13.pt'
    expert=folder/'mixed/box_sizes.pt'
    model=folder/'box_catalog.pt'
    recipe=dict(schema=1,base=base.sha(broad),specialist=base.sha(expert),
                ref=base.sha(REF),keys=base.KEYS,dims=base.CAT,box_keys=boxes.KEYS)
    if model.exists():
        assert torch.load(model,map_location='cpu',weights_only=True)['recipe']==recipe
        return model
    tmp=model.with_suffix('.tmp')
    b=torch.load(broad,map_location='cpu',weights_only=True)
    q=torch.load(expert,map_location='cpu',weights_only=True)
    assert b['keys']==base.KEYS and q['keys']==boxes.KEYS and b['reference']==q['ref']==recipe['ref']
    torch.save(dict(recipe=recipe,broad=b['states'],specialist=q['states']),tmp)
    load_model(tmp,'cpu')
    os.replace(tmp,model)
    return model


def load_model(path,device):
    obj=torch.load(path,weights_only=True,map_location='cpu')
    info=obj['recipe']
    if info['ref']!=base.sha(REF) or info['dims']!=base.CAT or info['keys']!=base.KEYS or info['box_keys']!=boxes.KEYS:
        raise ValueError('Camera reference or size list has changed')
    def unpack(build,states):
        result=[]
        for params in states:
            model=build(device)
            model.load_state_dict(params,strict=True)
            result.append(model.eval())
        return result
    return unpack(base.new_net,obj['broad']),unpack(boxes.net,obj['specialist'])


def predict(nets,frames,zones,device,normalize=True):
    x,xy,ok,f,rect,cost,gain=features(frames,zones,normalize)
    p=base.probabilities(nets[0],*base.tensor_data(x,xy,device))
    q=boxes.probs(nets[1],f,device).mean(0)
    direct=np.where(ok,np.asarray(base.KEYS)[p.argmax(1)],'-')
    geo=np.asarray([geometric_key(a,z) if good else '-' for a,z,good in zip(x,zones,ok)])
    result=merge(direct,geo,q,rect,cost)
    result.update(direct=direct,projection=geo,expert=q,rect=rect,cost=cost,gain=gain)
    return result


def sample(model,file,zone,index,device):
    nets=load_model(model,device)
    with np.load(file,allow_pickle=False) as a:
        assert str(a['serial'])==SERIAL and np.allclose(a['k'],K) and np.allclose(a['T_depth'],T)
        if not 0<=index<len(a['ts']):
            raise IndexError(index)
        frame=rgbd(region(a['bgr'][index],zone),region(height(a['depth'][index]),zone))
    results=predict(nets,[frame],[zone],device)
    key=results['combined'][0]
    return dict(zone=zone,frame=index,present=bool(key!='-'),code=base.CODES.get(key),
                catalogue_mm=base.CAT.get(key),previous=base.CODES.get(results['previous'][0]),
                kind='catalogue prediction from a stored exposure only')


def metrics(rows,pred):
    res=summary(rows,pred)
    box=np.array([r['key'] in KEYS for r in rows])
    hit=np.array(res['per_placement'])
    values=pred.reshape(-1,30)
    res['box']=dict(n=int(30*box.sum()),correct=int(hit[box].sum()),majority=int((hit[box]>15).sum()),
                    perfect=int((hit[box]==30).sum()),changed_others=int(np.isin(values[~box],KEYS).sum()),
                    by_color={c:int(hit[box&np.array([r['color']==c for r in rows])].sum()) for c in ('black','white')},
                    by_zone={z:int(hit[box&np.array([r['zone']==z for r in rows])].sum()) for z in (2,4)})
    return res

def load_pair(folder,split):
    path=f'train_{split}.pt'
    broad=base.OUT/('color_check' if split in ['black','white'] else '')/path
    box=folder/'mixed'/path
    nets,meta=base.restore(broad)
    detail=torch.load(box,map_location='cpu',weights_only=True)
    assert detail['manifest']==base.sha(folder/'mixed'/'manifest.json')
    return (nets,boxes.load(box,'cuda')),set(meta['train_ids']),set(detail['ids'])


def evaluate(folder):
    path=package(folder)
    rows,x,_,present=load_run(base.OUT)
    assert present.all()
    out=dict(start=time.strftime('%F %T'),labels=base.CODES,expected=[r['key'] for r in rows],
             placements=[r['name'] for r in rows],model_sha256=base.sha(path),geometry_sha256=base.sha(Path(__file__).with_name('box_geometry.py')),
             program=base.sha(Path(__file__)), tests={},archive={},
             scope='Offline development set. Grouped by zone or color. Geometry adjusted on existing captures. Not independent field evidence.')
    previous=np.load(base.OUT/'predictions.npz',allow_pickle=False)
    tape={}
    def save(name,values):
        tape[name]=values
        o=metrics(rows,values)
        out['tests'][name]=o
        print(name,'box',o['box']['correct'],'/ 1920','majority',o['box']['majority'],
              'overall',o['correct'],'/ 3120', 'missing',o['missing'],flush=True)
    realnets=load_model(path,'cuda')
    zones=np.array([r['zone'] for r in rows]).repeat(30)
    final=predict(realnets,x,zones,'cuda')
    for method in ('previous','network','geometry','combined'):
        save('all_'+method,final[method])
    assert np.array_equal(final['previous'],previous['all_combined'])
    assert np.array_equal(final['projection'],previous['projection'])
    for k in ('rect','cost','gain'):
        tape[k]=final[k]
    f=np.load(folder/'mixed/measurements.npz',allow_pickle=False)['features']
    sim=boxes.probs(boxes.load(folder/'box_sizes.pt'),f).mean(0)
    tape['simulated_prob']=sim
    bank={}
    for study,splits in [('zone',('z2','z4')),('color',('black','white'))]:
        covered=np.zeros(len(x),'i')
        prob=np.zeros((len(x),6),'f')
        d=np.full(len(x),'-',dtype='<U5')
        for split in splits:
            nets,train,trainbox=load_pair(folder,split)
            ids=[i for i,r in enumerate(rows) if not selected(r,split)]
            assert len(ids)==52 and train==set(range(len(rows)))-set(ids)
            assert trainbox=={i for i in train if rows[i]['key'] in KEYS}
            idx=(np.array(ids)[:,None]*30+np.arange(30)).ravel()
            covered[idx]+=1
            xx,c,ok=base.preprocess(x[idx,:,:,:4],zones[idx])
            probs=base.probabilities(nets[0],*base.tensor_data(xx,c))
            d[idx]=np.asarray(base.KEYS)[probs.argmax(1)]
            prob[idx]=boxes.probs(nets[1],f[idx],'cuda').mean(0)
            if study=='zone':
                bank[split]=(nets,idx)
        assert (covered==1).all() and np.isfinite(prob).all()
        assert np.array_equal(d,previous[study+'_direct'])
        tape[study+'_prob']=prob
        a=merge(d,final['projection'],prob,final['rect'],final['cost'])
        assert np.array_equal(a['previous'],previous[study+'_combined'])
        q=merge(d,final['projection'],sim,final['rect'],final['cost'])
        save(study+'_simulated',q['network'])
        for k,values in a.items():
            save(study+'_'+k,values)
    for name,family,frames in batches_archive():
        z=int(name[-1])
        res=predict(realnets,frames,[z]*len(frames),'cuda')
        out['archive'][name]=dict(family=family,n=len(frames),
            counts=dict(Counter(res['combined'].tolist())),
            correct=sum(base.FAMILIES.get(key,'-')==family for key in res['combined']))
    print('Archive',out['archive'],flush=True)
    base.write_json(folder/'clean.json',out)
    # Validation perturbations are applied only to in-memory copies. For
    # brightness tests run both pipelines on exactly the same sensor pixels.
    for i,case in enumerate(['dim','bright','depth_noise','depth_patch','depth_missing']):
        all_values={k:np.full(len(x),'-',dtype='<U5') for k in ('previous','geometry','combined')}
        for nets,idx in bank.values():
            xx,_,_=perturb(x[idx],zones[idx],case,seed=20261217+i)
            info=predict(nets,xx,zones[idx],'cuda')
            if case in ('dim','bright'):
                ref=predict(nets,xx,zones[idx],'cuda',normalize=False)
                all_values['previous'][idx]=ref['previous']
            else:
                all_values['previous'][idx]=info['previous']
            for k in ('geometry','combined'):
                all_values[k][idx]=info[k]
        for k,values in all_values.items():
            save(case+'_'+k,values)
    np.savez_compressed(folder/'replay.npz',**tape)
    out['predictions_sha256']=base.sha(folder/'replay.npz')
    out['end']=time.strftime('%F %T')
    base.write_json(folder/'results.json',out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--sample',type=Path)
    parser.add_argument('--zone',type=int,choices=(2,4))
    parser.add_argument('--frame',type=int,default=16)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu',choices=('cpu','cuda'))
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.sample:
        if not args.zone:
            parser.error('--zone 2 or 4 is required with --sample')
        print(json.dumps(sample(args.out/'box_catalog.pt',args.sample,args.zone,args.frame,args.device),
                         indent=2,ensure_ascii=False))
    else:
        if not args.evaluate_only:
            boxes.train(args.out)
            fit(args.out)
        evaluate(args.out)


if __name__=='__main__':
    main()
