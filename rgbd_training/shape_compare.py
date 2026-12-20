"""Compare a detected footprint with the 13 known solids. No class/pose labels as input."""
from functools import lru_cache
import cv2
import numpy as np

from annotate import K, D, M, U, V, normal, prototypes, detect, SAMPLES, SHEETS


@lru_cache(maxsize=1)
def candidates():
    # Searching yaw is sufficient for a prism supported by a flat face.
    bank = {}
    for key, family, _ in SAMPLES:
        if key.endswith('_extra'):
            continue
        for pose in ([''] if family=='C' else ['', '_side']):
            shape = dict(group='template_'+key, family=family, pose=pose)
            for pts, period in prototypes(shape):
                h=pts[:,2].max()
                yaw=np.radians(np.arange(0,period,3.))
                a=np.outer(np.cos(yaw),U)+np.outer(np.sin(yaw),V)
                b=np.outer(-np.sin(yaw),U)+np.outer(np.cos(yaw),V)
                xyz=(pts[None,:,0:1]*a[:,None] + pts[None,:,1:2]*b[:,None]
                     + (pts[None,:,2:3]-.5*h)*normal)
                # Put the upper face first to reuse its extrema.
                xyz=xyz[:,np.argsort(-pts[:,2]),:]
                n_top=int(np.sum(pts[:,2]>(h-.1)))
                bank.setdefault((len(pts),n_top),[]).append((
                    (xyz@K.T).astype('f'), (D-.5*h)*np.ones(len(yaw),'f'),
                    [(key,family,pose,int(h))]*len(yaw)))
    groups=[]
    for (_,nt), items in bank.items():
        xyz, distance, tags=zip(*items)
        groups.append((nt,np.concatenate(xyz),np.concatenate(distance),sum(tags,[])))
    return groups


angle = np.arange(36)*np.pi/18.
DIRECTIONS = np.stack([np.cos(angle),np.sin(angle)]).astype('f')


def compare(frame, zone, mask):
    """Use raw local geometry, with no access to identity, filenames or expected answers."""
    if not mask.any():
        return None
    g=cv2.cvtColor(frame[:,:,:3],cv2.COLOR_RGB2GRAY)
    center_mask=cv2.erode(mask.astype('u1'),np.ones((5,5),'u1'))>0
    if not center_mask.any():
        return None
    white=np.median(g[center_mask])>135
    im=np.ascontiguousarray(frame[:,:,:3][:,:,::-1])
    try:
        observed=detect(im,{'zone':zone, 'color':'white' if white else 'black'})
    except ValueError:
        return None
    if len(observed)<4:
        return None
    body=cv2.fillConvexPoly(np.zeros(g.shape,'u1'),observed.astype('i'),1)
    if (body&mask).sum()<.5*(body|mask).sum():
        return None
    center=observed.min(0)*.5+observed.max(0)*.5
    support=((observed-center)@DIRECTIONS).max(0)+.45
    bright=None
    if white:
        core=cv2.morphologyEx((g>222).astype('u1')&body,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
        cs=cv2.findContours(core,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if cs and max(map(cv2.contourArea,cs))>220:
            cap=max(cs,key=cv2.contourArea)[:,0]
            bright=((cap-center)@DIRECTIONS).max(0)+.45
    height_mm=frame[:,:,3].astype('f')*(120./255.)
    z=height_mm[center_mask & (height_mm>0)]
    measured=float(np.percentile(z,85)) if z.size>50 else None
    uv=center+np.asarray(SHEETS[zone][:2],'f')
    correction=-1./(normal @ (M@np.r_[uv,1.]))
    scores=[]
    for nt,xyz,dist,tags in candidates():
        # Project at the observed image location, fitting only a common 2D translation.
        pts=(xyz[:,:,:2]-uv*xyz[:,:,2:3])/(xyz[:,:,2:3]+(dist*correction)[:,None,None])
        proj=pts@DIRECTIONS
        diff=support-proj.max(axis=1)
        delta=(diff@DIRECTIONS.T)*(2/len(angle))
        delta_dir=delta@DIRECTIONS
        costs=np.mean(np.abs(diff-delta_dir),axis=1)
        if bright is not None:
            # Darkened sides on white material can merge with the paper. Estimate
            # translation from the bright top separately so its contour still counts.
            cap_err=bright-proj[:,:nt].max(axis=1)
            cap_shift=(cap_err@DIRECTIONS.T)*(2/len(angle))
            cap_err-=cap_shift@DIRECTIONS
            costs=.4*costs+.6*np.mean(np.abs(cap_err),axis=1)
            delta=.4*delta+.6*cap_shift
        if measured is not None:
            expected=np.array([t[3] for t in tags])
            costs=costs+np.minimum(np.abs(expected-measured),30.)*(.012 if white else .045)
        i=int(np.argmin(costs))
        uv2=pts[i]+center+delta[i]
        whole=cv2.convexHull(uv2.astype('f'))[:,0]
        top=cv2.convexHull(uv2[:nt].astype('f'))[:,0]
        key,kind,pose,h=tags[i]
        scores.append(dict(cost=float(costs[i]),family=kind, key=key,pose=pose,top=top,outline=whole))
    best=min(scores,key=lambda item:item['cost'])
    if best['cost']>3.5:
        return None
    return best
