"""Re-fit the image classifier AND box specialist excluding one real angle band.
Only recorded boxes are scored. All non-box images stay as training distractors.
Rules remain at the prior development settings. Nothing is deployed.
"""
import json, time, argparse, os
from pathlib import Path
import cv2, numpy as np, torch
import box_geometry as geom
import train_catalog as base
import train_box_sizes as boxes
import fit_box_sizes as fit
import check_box_sizes as check
from validate_catalog import summary,load_run
from collections import Counter

OUT=base.BASE/'runs'/'angle_audit'
RANGES=[(0,15),(15,30),(30,45)]
def read(f):
    return json.loads(f.read_text())

def edge_angle(frame,zone):
    # Visible outline on the board, independent of catalogue dimensions and labels.
    gray=cv2.cvtColor(frame[:,:,:3],cv2.COLOR_RGB2GRAY)
    h,_=geom._contour(gray,zone)
    rays=np.column_stack((h+np.array(base.SHEETS[zone][:2]),np.ones(len(h))))@geom.M.T
    points=(rays@np.column_stack((geom.U,geom.V)))*(-geom.D/(rays@geom.normal))[:,None]
    angle=cv2.minAreaRect(points.astype('f'))[-1] % 90
    return angle

def angles(seq,zone):
    vals=np.asarray([edge_angle(im,zone) for im in seq])
    a=np.angle(np.exp(4j*np.deg2rad(vals)).mean(),deg=True)/4
    return (float(a%90),float(abs(a)),float(np.max(np.abs((vals-a+45)%90-45))))

def split_plan(rows,x):
    plan={}
    for i,r in enumerate(rows):
        if r['key'] in boxes.KEYS:
            a,d,m=angles(x[30*i:30*i+30],r['zone'])
            plan[i]=dict(yaw=a,tilt=d,max_spread=m)
    folds=[]
    for lo,hi in RANGES:
        test=[i for i in plan if lo<=plan[i]['tilt'] and (plan[i]['tilt']<hi or hi==45)]
        # Exclude an extra 5 deg of real data from training on either side.
        fit_ids=[i for i in plan if plan[i]['tilt']<lo-5 or plan[i]['tilt']>=hi+5]
        train=sorted(fit_ids+[i for i in range(len(rows)) if i not in plan])
        gap=min(abs(plan[i]['tilt']-plan[j]['tilt']) for i in fit_ids for j in test)
        assert gap>=5 and set(train).isdisjoint(test) and set(rows[i]['key'] for i in train)==set(base.KEYS)
        assert {rows[i]['sha256'] for i in train}.isdisjoint(rows[i]['sha256'] for i in test)
        folds.append(dict(name=f'yaw_{lo}_{hi}',train=train,specialist=fit_ids,test=test,
                          omitted=sorted(set(plan)-set(test)-set(fit_ids)),gap=gap,
                          test_zones=dict(Counter(str(rows[i]['zone']) for i in test))))
    assert sorted(sum([f['test'] for f in folds],[]))==list(plan) and len(plan)==64
    return {str(k):v for k,v in plan.items()},folds

def samples(ids):
    return (np.array(ids)[:,None]*30+np.arange(30)).flatten()
def cached(folder,name,train,metadata):
    file=folder/(name+'.pt')
    if not file.exists():
        temp=file.with_suffix('.part')
        torch.save(dict(meta=metadata,params=train()),temp)
        os.replace(temp,file)
    saved=torch.load(file,map_location='cpu',weights_only=True)
    assert saved['meta']==metadata
    return saved['params']

def score(rows,values):
    return {key:summary(rows,values[key]) for key in ('direct','previous','network','geometry','combined')}

def run(folder):
    folder.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1); torch.set_num_threads(2)
    rows,x,xy,ok=load_run(base.OUT)
    assert ok.all()
    angles_by_id,folds=split_plan(rows,x)
    source=boxes.RUN/'box_sizes.pt'
    manifest=dict(folds=folds,angles=angles_by_id,rows=rows,cnn_seeds=base.SEEDS,box_seeds=list(boxes.SEEDS),
         cnn_steps=3000,box_steps=fit.STEPS,reference=base.sha(base.REF),sim=base.sha(source),sources={
         f.name:base.sha(f) for f in [Path(__file__)]+[Path(m.__file__) for m in (base,boxes,fit,check,geom)]})
    mf=folder/'plan.json'
    if mf.exists():assert read(mf)==manifest
    else:base.write_json(mf,manifest)
    print('Angle plan',[(f['name'],len(f['specialist']),len(f['test']),f['test_zones']) for f in folds],flush=True)
    tensors=base.tensor_data(x,xy)
    sim=boxes.Simulator('cuda')
    meas=boxes.RUN/'mixed'/'measurements.npz'
    assert base.sha(meas)==read(meas.parent/'manifest.json')['measurements']
    assert base.sha(source)==read(meas.parent/'manifest.json')['simulated_weights']
    features=torch.as_tensor(np.load(meas,allow_pickle=False)['features'],device='cuda')
    target=torch.as_tensor(np.repeat([boxes.KEYS.index(r['key']) if r['key'] in boxes.KEYS else -1 for r in rows],30),device='cuda')
    results=dict(scope='Existing development captures only. Pose rules and camera fixed. Angle labels derived from RGB edges. Standard synthetic angles retained.',folds=[])
    preds={}
    for f in folds:
        name=f['name']
        print(time.strftime('%T'),name,'starting',flush=True)
        broad=[]
        expert=boxes.load(source,'cuda')
        for seed in base.SEEDS:
            state=cached(folder,f'{name}_cnn_{seed}',lambda:base.train_one(rows,tensors,f['train'],3000,seed,name,folder),
                         dict(sha=base.sha(mf),ids=f['train'],seed=seed))
            model=base.new_net('cuda');model.load_state_dict(state);broad.append(model.eval())
        idx=samples(f['specialist']).tolist()
        for j,(seed,model) in enumerate(zip(boxes.SEEDS,expert)):
            state=cached(folder,f'{name}_expert_{seed}',lambda:fit.refine(model,sim,j,seed,features,target,idx,folder,name),
                         dict(sha=base.sha(mf),ids=f['specialist'],seed=seed))
            model.load_state_dict(state);model.eval()
            print(time.strftime('%T'),name,'box',seed,flush=True)
        part={'name':name,'test_zones':f['test_zones'],'gap':f['gap']}
        for kind,ids in [('held',f['test']),('seen',f['specialist'])]:
            at=samples(ids);records=[rows[i] for i in ids]
            z=np.repeat([r['zone'] for r in records],30)
            result=check.predict((broad,expert),x[at],z,'cuda')
            part[kind]=score(records,result)
            for k in part[kind]:
                if kind=='held':
                    if k not in preds: preds[k]=np.full(len(x),'',dtype='<U5')
                    assert not np.any(preds[k][at]!='')
                    preds[k][at]=result[k]
            print(name,kind,[(k,v['correct'],v['n'],v['majority'],v['groups']) for k,v in part[kind].items()],flush=True)
        results['folds'].append(part)
        base.write_json(folder/'summary.json',results)
    ids=sorted(sum([f['test'] for f in folds],[])); ix=samples(ids)
    assert all((p[ix]!='').all() for p in preds.values())
    vals={k:p[ix] for k,p in preds.items()}
    results['combined_folds']=score([rows[i] for i in ids],vals)
    results['names']=[rows[i]['name'] for i in ids]
    np.savez_compressed(folder/'predictions.npz',**vals,indices=ix,truth=np.repeat([rows[i]['key'] for i in ids],30))
    results['predictions_sha256']=base.sha(folder/'predictions.npz')
    base.write_json(folder/'summary.json',results)
    print('Complete',[(k,v['correct'],v['majority']) for k,v in results['combined_folds'].items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    run(p.parse_args().out)
