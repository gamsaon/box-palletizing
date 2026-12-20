"""Calibrated offline RGB-D augmentation. Only 'background' subscribes to the two camera sheets."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

import collect_scenes as scenes
import supply_scene as scene
from recording import BASE, REF, MASKS, SERIAL, ZONES, height
from prepare import region

ROOT = BASE / 'runs' / 'field_augmentation'
SEED = 1847331277
BASE_CYCLES = 72
FOCUS_CYCLES = 96
FOCUS = {
    ('box2','_other'), ('box1','_other'), ('box4','upright'), ('box4','_side'),
    ('box3','upright'), ('box3','_other'), ('box5','upright'), ('box5','_side'),
    ('box5','_other'), ('hex1','_side'), ('hex','_side')
}


def save_arrays(path, **arrays):
    tmp = path.with_suffix('.npz.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def blank(root, count=45):
    """Require consecutive clear frames; only masked RGB and height crops can be persisted."""
    from capture import Stream, rclpy
    from sequence_sensor import Sensor
    if (root/'background.npz').exists() or (root/'manifest.json').exists():
        raise FileExistsError('Use a new output folder to measure another environment.')
    rclpy.init(args=['--ros-args','-r','__node:=d435i_augmentation_background'])
    stream = Stream()
    sensor = Sensor()
    buf = []
    try:
        until=time.monotonic()+11
        while len(buf)<count and time.monotonic()<until:
            if not stream.latest:
                time.sleep(.01)
                continue
            stamp,b,d=stream.latest.popleft()
            if sensor.observe(b,d)!='empty' or abs(stamp-time.time_ns())>1_500_000_000:
                buf.clear()
                continue
            if buf and (stamp<=buf[-1][0] or stamp-buf[-1][0]>350_000_000):
                buf.clear()
            buf.append((stamp,b,d))
        if len(buf)<count or not stream.info or not stream.geometry:
            raise ValueError('두 무늬판 모두 비어 있는 연속 영상이 필요합니다.')
    finally:
        rclpy.try_shutdown()
        stream.thread.join(2)
        stream.node.destroy_node()
    ts,bgr,depth=zip(*buf)
    with np.load(REF) as a:
        ref=cv2.cvtColor(a['empty_bgr'],cv2.COLOR_BGR2GRAY)
    stats=dict(serial=SERIAL,frames=count,first_ns=int(ts[0]),last_ns=int(ts[-1]),
               fps=round((count-1)*1.e9/(ts[-1]-ts[0]),3),ref_sha256=scenes.sha(REF),zones={})
    arrays={'ts':np.array(ts)}
    def quantile(x):
        return np.percentile(x,[10,50,90]).round(4).tolist()
    for zone in ZONES:
        mask=region(MASKS[zone],zone).astype(bool)
        rgb=np.stack([region(b,zone)[:,:,::-1] for b in bgr])
        gray=np.stack([cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb])
        dep=np.stack([region(d,zone) for d in depth])
        z=np.stack([region(height(d),zone) for d in depth])
        valid=(dep>0)&mask
        now=np.median(gray,axis=0).astype('f')
        orig=region(ref,zone).astype('f')
        def texture(im):
            return (im-cv2.GaussianBlur(im,(9,9),0))*mask
        shift,quality=cv2.phaseCorrelate(texture(orig),texture(now))
        rim=region(MASKS[zone]>cv2.erode(MASKS[zone],np.ones((23,23),'u1')),zone)
        if (max(map(abs,shift))>3 or quality<.35 or valid[:,mask].mean()<.9 or
                (np.abs(z[valid])>14).mean()>.025):
            raise ValueError(f'Unreliable or occupied sheet {zone} {shift} {quality}')
        stats['zones'][str(zone)]=dict(rim_gray=quantile(gray[:,rim]),reference_gray=quantile(orig[rim]),
            rim_gain=round(float(np.median(gray[:,rim])/np.median(orig[rim])),4),
            depth_valid=round(float(valid[:,mask].mean()),5),height_mm=quantile(z[valid]),
            shift_px=np.round(shift,3).tolist(),correlation=round(quality,4))
        rgb[:,~mask]=0
        z[~valid]=0
        arrays[f'rgb_{zone}']=rgb
        arrays[f'height_{zone}']=np.round(z*10).clip(-32768,32767).astype('i2')
        arrays[f'valid_{zone}']=valid
    root.mkdir(parents=True,exist_ok=True)
    save_arrays(root/'background.npz',**arrays)
    stats['background']=scenes.sha(root/'background.npz')
    scenes.write(root/'environment.json',stats)
    print(json.dumps(stats,ensure_ascii=False))


def schedule(i):
    """One zone pair per light. Alternate white/background styles independently of class."""
    focus = i >= BASE_CYCLES
    n = i-BASE_CYCLES if focus else i
    labels = [r for r in scenes.plan(1,SEED)[0].values()
              if not focus or (r['key'],r['pose']) in FOCUS]
    order = np.random.default_rng(SEED+i)
    halves = [order.permutation([j for j,r in enumerate(labels) if r['zone']==z]) for z in ZONES]
    work = {}
    for pair,(left,right) in enumerate(zip(*halves,strict=True)):
        light = dict(azimuth=order.uniform(0,360),elevation=order.uniform(44,80),
                     shadow=order.uniform(.09,.27),exposure=order.uniform(.974,1.035),
                     blur=order.uniform(.32,.84))
        # Draw backgrounds from disjoint groups of empty-board timestamps.
        frame_no = int(order.integers(39,45)) if is_dev(i) else int(order.integers(0,39))
        for j in (left,right):
            j=int(j)
            seed=int(order.integers(0,2**62))
            rng=np.random.default_rng(seed)
            # Every base condition covers all 24 angular bins, even after holding
            # out development cycles. Extra diagonal views include both directions.
            if focus and n>=72:
                yaw=(45+90*int(rng.integers(4))+rng.uniform(-14,14))%360
            else:
                # In the 72 full-coverage cycles, rotate the two held-out bins
                # per pass so every training condition still sees every bin.
                phase=n//24 if focus else 0
                angles=np.random.default_rng(SEED+200000+j*100+phase).permutation(24)
                slot=n%24 if focus else (n+n//24)%24
                yaw=float(angles[slot]*15+rng.uniform(0,15))
            style=str(rng.choice(['white','outline','yellow','blue'],p=[.35,.35,.15,.15]))
            if not focus and rng.random()<.55:
                style='none'
            work[j]=dict(yaw=yaw,seed=seed,style=style,light=light,background=frame_no,
                         pair=i*200+pair,requested_mm=rng.uniform(22.,32.))
    return labels,work


def is_dev(i):
    # Whole cycles, with all twins, stay on one side. 6 base and 8 focus cycles.
    return i%12==11


def init_render(root):
    global _paper
    cv2.setNumThreads(1)
    _paper = {}
    with np.load(root/'background.npz', allow_pickle=False) as a:
        for z in ZONES:
            _paper[z] = (a[f'rgb_{z}'], a[f'height_{z}'].astype('f')*.1,
                         scene._sheet(z)[2].copy(), region(MASKS[z],z)>0)


def draw(label, job, focus):
    from scene_sticker import apply_sticker
    z=label['zone']
    white=label['color']=='white'
    rng=np.random.default_rng(job['seed'])
    rgb,zfloor,ref,valid=_paper[z]
    k=job['background']
    paper=scene._sheet(z)[2]
    paper[:]=ref
    paper[valid]=rgb[k][valid]
    frame,mask,clean,meta=scene.render(z,label['key'],label['pose'],label['color'],
                                      job['yaw'],rng,job['light'])
    # Match real training-set grey levels. Retain the original simulated edge
    # and side shading, and apply the same colour adjustment to both twins.
    gray=cv2.cvtColor(frame[:,:,:3],cv2.COLOR_RGB2GRAY)
    top=mask & (clean>label['height_mm']-.05)
    inner=cv2.erode(top.astype('u1'),np.ones((5,5),'u1'))>0
    if not inner.any():
        inner=top
    target = (rng.normal(240 if z==2 else 251,5.5) if white else
              rng.normal(38 if z==2 else 47,7.))
    adjustment=np.clip(target,218 if white else 18,255 if white else 73)-np.median(gray[inner])
    frame[:,:,:3][mask]=np.clip(frame[:,:,:3][mask].astype('f')+adjustment,0,255).round()
    # The paper height is relative to the original measured calibration. Keep
    # sensor mixing at the edges. Do not use ideal height as a fourth channel.
    border=cv2.dilate(mask.astype('u1'),np.ones((5,5),'u1'))>0
    floor=valid & ~border
    frame[:,:,3][floor]=np.rint(np.clip(zfloor[k][floor],0,120)*(255/120)).astype('u1')
    strength=1.
    if white and rng.random()<.16:
        strength=rng.uniform(.06,.58)
        frame[:,:,3][mask]=np.rint(frame[:,:,3][mask]*strength).astype('u1')
    # The shared array returned by _sheet is local to this render worker.
    paper[:]=ref
    original=frame.copy() if focus else None
    sticker=np.zeros_like(mask)
    if job['style']!='none':
        sticker=apply_sticker(frame,mask,clean,meta,label,job['yaw'],rng,
                              job['style'],job['requested_mm'])
        if not np.any(sticker) or np.any(sticker & ~mask):
            raise ValueError('Sticker projection escaped solid')
    variants=[(frame,sticker,job['style'])]
    if focus:
        variants.insert(0,(original,np.zeros_like(mask),'none'))
    return variants,mask,clean,meta,strength


def batch(i,token):
    focus=i>=BASE_CYCLES
    labels,jobs=schedule(i)
    arrays={}
    def add(**args):
        for key,value in args.items():
            arrays.setdefault(key,[]).append(value)
    for j,label in enumerate(labels):
        job=jobs[j]
        variants,mask,clean,meta,strength=draw(label,job,focus)
        for twin,(im,sticker,style) in enumerate(variants):
            observed=scenes.detector(im,label['zone'])
            iou=np.count_nonzero(observed&mask)/np.count_nonzero(observed|mask)
            add(frames=im,masks=mask,true_mm=clean.round().astype('u1'),center_px=meta['center_px'],
                names=label['name'],yaw=job['yaw'],seed=job['seed'],pair_id=job['pair']+100*twin,
                group_id=job['pair'],background=job['background'],style=style,sticker=sticker,
                depth_params=[meta['depth_bias_mm'],meta['dropout_probability'],strength],
                quality=[mask.sum(),observed.sum(),iou,float((im[:,:,3][mask]>0).mean())])
    return {**{k:np.asarray(v) for k,v in arrays.items()},'token':np.array(token),'cycle':np.array(i)}


def make_batch(arg):
    root,i,token=arg
    name=f'batches/{i:04d}.npz'
    path=root/name
    if not path.exists():
        data=batch(i,token)
        save_arrays(path,**data)
    with np.load(path,allow_pickle=False) as data:
        if str(data['token'])!=token or int(data['cycle'])!=i:
            raise ValueError(f'Incompatible prior batch {i}')
        return dict(idx=i,file=name,sha256=scenes.sha(path),bytes=path.stat().st_size,
                    split='dev' if is_dev(i) else 'train',count=len(data['names']),
                    stickers=int((data['style']!='none').sum()))


def build(root,workers):
    from concurrent.futures import ProcessPoolExecutor
    import scene_sticker
    env=json.loads((root/'environment.json').read_text())
    if (env['serial']!=SERIAL or env['frames']!=45 or env['ref_sha256']!=scenes.sha(REF)
        or env['background']!=scenes.sha(root/'background.npz')):
        raise ValueError('Mismatched background')
    config=dict(seed=SEED,environment=scenes.sha(root/'environment.json'),reference=scenes.sha(REF),
            source=scenes.sha(__file__),renderer=scenes.sha(scene.__file__),
            stickers=scenes.sha(scene_sticker.__file__),sampler=scenes.sha(scenes.__file__),
            full=BASE_CYCLES,focus=FOCUS_CYCLES,labels=scenes.plan(1,SEED)[0],
            depth='Channel 4 is noisy 0..120 mm scaled to 0..255. true_mm, sticker and masks are annotations only.',
            purpose='Synthetic training and development. Field test and object captures not read.')
    path=root/'settings.json'
    if path.exists() and config!=json.loads(path.read_text()):
        raise FileExistsError('Existing settings differ. Use another folder.')
    scenes.write(path,config)
    token=scenes.sha(path)
    (root/'batches').mkdir(exist_ok=True)
    jobs=[(root,i,token) for i in range(BASE_CYCLES+FOCUS_CYCLES)]
    rows=[]
    start=time.monotonic()
    with ProcessPoolExecutor(workers,initializer=init_render,initargs=(root,)) as pool:
        for row in pool.map(make_batch,jobs):
            rows.append(row)
            if len(rows)%12==0:
                print('batches',len(rows),'of',len(jobs), 'images',sum(r['count'] for r in rows),
                      'seconds',round(time.monotonic()-start,1),flush=True)
    scenes.write(root/'manifest.json',dict(settings=token,batches=rows,
                   frames=sum(r['count'] for r in rows),bytes=sum(r['bytes'] for r in rows)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('background','generate'))
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    if args.action=='background':
        blank(args.root)
    else:
        build(args.root,args.workers)
