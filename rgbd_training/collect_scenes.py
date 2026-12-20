"""Collect matched random two-zone D435i scenes. No camera or robot access."""
from pathlib import Path
import json,os,itertools,argparse,hashlib,time
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from recording import BASE,REF,QUADS,MASKS,JOBS,SERIAL
from prepare import region
import supply_scene as scene
from annotate import size

ROOT=BASE/'runs'/'supply_scene'
KEYS={**{f'box{i}':f'B{i}' for i in range(1,7)},**{f'cyl{i}':f'C{i}' for i in range(1,5)},'hex1':'H1','hex':'H2','hex3':'H3'}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,content):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)
def plan(n,seed):
    assert len(scene.catalogue())==26 and set(KEYS)==set(size)
    labels={}
    for key,pose,dims in scene.catalogue():
        for z,c in itertools.product([2,4],['black','white']):
            name=f'{c}_{key}_{z:02d}'+('' if pose=='upright' else pose)
            h=dims[0] if key.startswith('hex') and pose=='_side' else dims[-1]
            labels[name]=dict(name=name,file=name+'.npz',key=key,code=KEYS[key],pose=pose,zone=z,color=c,
                               dims_mm=list(dims),height_mm=h)
    assert len(labels)==104 and set(labels)=={j['name'] for j in JOBS if '_extra' not in j['name']}
    rng=np.random.default_rng(seed)
    pairs=[]; schedule={k:[] for k in labels}
    for i in range(n):
        # A random matching without replacement inside each cycle prevents
        # the large and rare poses from getting starved by pure random draws.
        left,right=[rng.permutation([name for name,r in labels.items() if r['zone']==z]).tolist() for z in (2,4)]
        for l,r in zip(left,right):
            light={k:float(rng.uniform(a,b)) for k,a,b in [
                ('azimuth',0,360),('elevation',38,80),('shadow',.10,.32),
                ('exposure',.94,1.06),('blur',.30,.85)]}
            p={'id':len(pairs),'light':light}
            for name,tag in ((l,'two'),(r,'four')):
                yaw=float(rng.uniform(0,360))
                rs=int(rng.integers(0,2**62))
                p[tag]=[name,i];p['yaw_'+tag]=yaw
                schedule[name].append((p['id'],yaw,light,rs))
            pairs.append(p)
    return labels,pairs,schedule

def detector(im,z):
    gray=cv2.cvtColor(im[:,:,:3],cv2.COLOR_RGB2GRAY)
    bits=((gray<93)|(gray>214)).astype('u1')&region(MASKS[z],z)
    clean=cv2.morphologyEx(bits,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    n,lab,stats,_=cv2.connectedComponentsWithStats(clean)
    if n<2:return np.zeros_like(bits,dtype=bool)
    i=1+stats[1:,cv2.CC_STAT_AREA].argmax()
    return (lab==i) & (stats[i,cv2.CC_STAT_AREA]>=210)
def collect(task):
    cv2.setNumThreads(1)
    folder,r,jobs,token=task
    z=r['zone'];frames=[];masks=[];ideal=[];centers=[];extra=[];measure=[]
    for pair,yaw,light,rs in jobs:
        im,mask,clean,m=scene.render(z,r['key'],r['pose'],r['color'],yaw,np.random.default_rng(rs),light)
        assert im.shape==(148,224,4) and im.dtype==np.uint8 and mask.dtype==bool
        assert mask.sum()>210 and not (mask & (region(MASKS[z],z)==0)).any()
        assert np.isfinite(clean).all() and (clean[~mask]==0).all() and abs(clean.max()-r['height_mm'])<.01
        assert 0<=clean.min() and clean.max()<=110
        assert np.isclose(m['height_mm'],r['height_mm'])
        om=detector(im,z)
        iou=float((om&mask).sum()/(om|mask).sum())
        measure.append([int(mask.sum()),int(om.sum()),iou,float(np.mean(im[:,:,3][mask]>0))])
        frames.append(im);masks.append(mask);ideal.append(np.rint(clean).astype('u1'))
        centers.append(m['center_px']);extra.append([m['depth_bias_mm'],m['dropout_probability']])
    dest=folder/r['file'];tmp=dest.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,frames=frames,masks=masks,true_mm=ideal,center_px=centers,
             pair_id=[j[0] for j in jobs],yaw=[j[1] for j in jobs],seed=[j[3] for j in jobs],
             depth_params=extra,quality=measure,token=token)
    os.replace(tmp,dest)
    return {**r,'sha256':sha(dest),'detected':sum(x[1]>0 for x in measure),
            'iou_avg':float(np.mean([x[2] for x in measure])),'n':len(jobs)}

def build(folder,n,seed,workers):
    assert n>=1
    labels,pairs,schedules=plan(n,seed)
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(count=n,seed=seed,ref=sha(REF),serial=SERIAL,source=sha(__file__),renderer=sha(scene.__file__),
         height_units='frames channel 4 is noisy board-relative height mapped from 0..120 mm to 0..255. true_mm is ideal uint8 mm, masks are boolean.',
         note='Training-only synthetic local images. Each pair has shared lighting. No true masks or ideal heights provided to classifiers.')
    fp=folder/'settings.json'
    if fp.is_file():assert json.loads(fp.read_text())==config
    else:write(fp,config)
    token=sha(fp);path=folder/'manifest.json'
    if path.is_file():
        prev=json.loads(path.read_text())
        assert prev['token']==token and len(prev['rows'])==104 and all(sha(folder/r['file'])==r['sha256'] for r in prev['rows'])
        return prev
    tasks=[(folder,r,schedules[k],token) for k,r in labels.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for i,r in enumerate(pool.map(collect,tasks),1):
            rows.append(r)
            write(folder/'progress.json',dict(groups=i,total=len(tasks),frames=i*n,goal=104*n,updated=time.strftime('%F %T')))
            if i%13==0:print(time.strftime('%T'),i,'/104 groups rendered',flush=True)
    manifest=dict(token=token,rows=rows,pairs=pairs,groups=len(rows),frames=len(rows)*n,
         detected=sum(int(r['detected']) for r in rows),iou_avg=float(np.mean([r['iou_avg'] for r in rows])))
    write(path,manifest)
    print('Rendered',len(pairs),'pairs,',manifest['detected'],'/',manifest['frames'],'regions detected. Average IoU',round(manifest['iou_avg'],3))
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'data')
    p.add_argument('--count',type=int,default=60)
    p.add_argument('--seed',type=int,default=20261217)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();build(a.out,a.count,a.seed,a.workers)
