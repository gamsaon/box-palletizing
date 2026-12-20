"""Fit visible convex solids on a stationary printed sheet. No RGB pixels are replaced."""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from recording import JOBS, K, REF, MASKS, RAW, SAMPLES, T, SERIAL, session
from prepare import SHEETS, region

cv2.setNumThreads(1)
with np.load(REF, allow_pickle=False) as ref:
    normal = ref['normal']
    rays_y, rays_x = np.indices(ref['depth_mm'].shape)
    rays = np.stack([rays_x,rays_y,np.ones_like(rays_x)],axis=-1) @ np.linalg.inv(K).T
    axis = T[:3,2]
    distance = -(ref['depth_mm'] + 1000*(axis @ T[:3,3])) * (rays @ normal) / (rays @ axis)
    D = np.nanmedian(distance[(MASKS[2] | MASKS[4])>0])
    assert 780 < D < 860
U = np.array([1,0,0]) - normal[0]*normal
U /= np.linalg.norm(U)
V = np.cross(U,normal)
M = np.linalg.inv(K)
size = {key:tuple(map(int,re.findall(r'[0-9]+',desc))) for key, family, desc in SAMPLES
        if not key.endswith('_extra')}
def detect(im,j):
    m=region(MASKS[j['zone']], j['zone'])
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
    white=j['color']=='white'
    core = ((g>214) if white else (g<93)).astype('u1')&m
    core = cv2.morphologyEx(core,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    c=max(cv2.findContours(core,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    if white:
        avg=lambda arr: cv2.blur(arr,(5,5))
        var=avg(g*g)-avg(g)**2
        smooth=((var<10**2)&(g>115)).astype('u1')&m
        smooth=cv2.morphologyEx(smooth,cv2.MORPH_OPEN,np.ones((4,4),'u1'),anchor=(1,1))
        smooth=cv2.dilate(smooth,np.ones((3,3),'u1'))
        combined=cv2.morphologyEx(core|smooth,cv2.MORPH_CLOSE,np.ones((7,7),'u1'))
        c=max(cv2.findContours(combined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    return cv2.convexHull(c)[:,0].astype('f')
phi=np.arange(72)*2*np.pi/72.
dirs=np.stack([np.cos(phi),np.sin(phi)])
def prototypes(j):
    dims=size[j['group'].split('_',1)[1]]
    fam=j['family']
    if fam=='B':
        for h_idx in ((0,1) if j['pose'] else (2,)):
            h=dims[h_idx]
            a,b=[d for di,d in enumerate(dims) if di!=h_idx]
            rect=np.array([[1,1],[-1,1],[-1,-1],[1,-1]])*[a/2,b/2]
            yield np.vstack([np.c_[rect,np.ones(4)*v] for v in [0,h]]),180
    elif fam=='C' or not j['pose']:
        flats,h=dims
        n=32 if fam=='C' else 6
        ang=np.arange(n)*np.pi*2/n
        r=flats/2 if n==32 else flats/np.sqrt(3)
        contour=np.stack([np.cos(ang),np.sin(ang)],axis=1)*r
        yield np.vstack([np.c_[contour,np.full(n,v)] for v in [0,h]]), (1 if n==32 else 60)
    else:
        flats,length=dims
        ang=np.arange(6)*np.pi/3
        r=flats/np.sqrt(3)
        yield np.vstack([np.stack([np.cos(ang)*r,np.full(6,v),flats/2+np.sin(ang)*r],axis=1) for v in [-length/2,length/2]]),180

def fit(im,j):
    # Align outer support lines with the observed silhouette. For bright objects,
    # also fit the illuminated upper face while allowing shadow on the side.
    offset=np.array([*SHEETS[j['zone']][:2]])
    observed=detect(im,j)
    center=observed.min(0)*.5+observed.max(0)*.5
    support=np.max(observed@dirs,axis=0)+.45
    top_support=None
    if j['color']=='white':
        bit=(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)>222).astype('u1')&region(MASKS[j['zone']],j['zone'])
        c=max(cv2.findContours(cv2.morphologyEx(bit,cv2.MORPH_OPEN,np.ones((5,5),'u1')),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
        if cv2.contourArea(c)>220:
            top_support=np.max(c[:,0]@dirs,axis=0)+.45
    def coords(x):
        u,v,theta,scale=x
        ray=M@np.r_[u+offset[0],v+offset[1],1.]
        origin=(-D+0.5*maxh)/(normal@ray)*ray
        r=U*np.cos(theta)+V*np.sin(theta)
        s=-U*np.sin(theta)+V*np.cos(theta)
        xyz=origin+np.outer(points[:,0],r)*scale+np.outer(points[:,1],s)*scale+np.outer(points[:,2]-maxh/2,normal)
        ps=xyz@K.T
        return ps[:,:2]/ps[:,2:]-offset
    def error(x):
        ps=coords(x)
        residual=np.max(ps@dirs,axis=0)-support
        if top_support is not None:
            diff=np.max(ps[top]@dirs,axis=0)-top_support
            residual=np.r_[.80*residual,np.clip(diff,-3.,3.)*.95]
        return np.r_[residual,(x[3]-1.)*160.]
    choices=[]
    for points,limit in prototypes(j):
        maxh=points[:,2].max()
        top=points[:,2]>(maxh-.1)
        init=[np.array([*center,np.radians(t),1.]) for t in range(0,limit,6)]
        best=min(init,key=lambda x:np.mean(error(x)**2))
        opt=least_squares(error,best,max_nfev=27,loss='soft_l1',f_scale=1.7)
        ps=coords(opt.x)
        hull=cv2.convexHull(ps.astype('f'))[:,0]
        cap=cv2.convexHull(ps[top].astype('f'))[:,0]
        score=np.mean(np.abs(error(opt.x)))
        choices.append((score,hull,cap,opt.x,maxh))
    return min(choices,key=lambda v:v[0])

def label_one(item):
    j,filename = item
    x,y,r,b=SHEETS[j['zone']]
    path=RAW/filename
    with np.load(path, allow_pickle=False) as data:
        assert str(data['serial'])==SERIAL and np.allclose(data['k'],K) and np.allclose(data['T_depth'],T)
        ts=data['ts']
        assert len(ts)==30 and (np.diff(ts)>0).all()
        frames=data['bgr'][:,y:b,x:r]
    im=np.median(frames[::3], axis=0).astype('u1')
    score,outline,top,pose,nominal_h=fit(im,j)
    if score > 2.5:
        raise ValueError(f'Inspect fit before use: {filename}')
    # The burst is stationary. Check every exposure before sharing its label.
    reference=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    box=cv2.boundingRect(outline.astype('f'))
    xx,yy,w,h=box
    area=np.s_[max(0,yy-6):yy+h+6,max(0,xx-6):xx+w+6]
    shifts=[]
    for frame in frames:
        other=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        diff=cv2.absdiff(reference[area],other[area])
        shifts.append(float(np.mean(diff>30)))
    if max(shifts)>.08:
        raise ValueError(f'Possible motion: {filename}')
    label=dict(file=filename,name=j['name'],family=j['family'],color=j['color'],pose=j['pose'] or 'upright',
               zone=j['zone'],guide=j['guide'],timestamps_ns=ts.tolist(),
               outline=outline.round(3).tolist(),upper=top.round(3).tolist(),
               fit_error_px=round(float(score),3),max_changed_fraction=round(max(shifts),5),
               nominal_height_mm=int(nominal_h))
    tile=im.copy()
    cv2.polylines(tile,[np.rint(outline).astype('i')],True,(0,126,255),1,cv2.LINE_AA)
    cv2.polylines(tile,[np.rint(top).astype('i')],True,(70,240,65),1,cv2.LINE_AA)
    cv2.rectangle(tile,(0,0),(223,15),(46,31,21),-1)
    cv2.putText(tile,j['name'],(5,11),0,.40,(250,250,250),1,cv2.LINE_AA)
    return label,tile


def main(root):
    root.mkdir(parents=True,exist_ok=False)
    saved=session()['saved']
    items=[(j,saved[j['name']]) for j in JOBS if j['name'] in saved and not j['group'].endswith('_extra')]
    with ThreadPoolExecutor(4) as pool:
        records,tiles=zip(*pool.map(label_one,items))
    assert len({r['file'] for r in records})==len(records)
    manifest=dict(schema=1,reference_sha256=hashlib.sha256(REF.read_bytes()).hexdigest(),
                  coordinates='Pixels relative to sheet crop, same polygon for each verified stationary burst.',
                  method='Camera projection fitted to RGB outline and nominal guide. Estimated surfaces, not measured dimensions.',
                  classes={'B':'box','C':'cylinder','H':'hexagonal_prism'},
                  side='visible outline minus upper, ignore uncertain boundaries',
                  sheets=SHEETS,excluded=[f for key,f in saved.items() if '_extra_' in key],records=records)
    (root/'labels.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    for start in range(0,len(tiles),52):
        views=list(tiles[start:start+52])
        while len(views)%4:
            views.append(np.zeros_like(views[0]))
        sheet=np.vstack([np.hstack(views[row:row+4]) for row in range(0,len(views),4)])
        assert cv2.imwrite(str(root/f'labels_{1+start//52}.png'),sheet)
    print('placements',len(records),'frames',sum(len(r['timestamps_ns']) for r in records),
          'max fit error',max(r['fit_error_px'] for r in records),'max changed',max(r['max_changed_fraction'] for r in records))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output.resolve())
