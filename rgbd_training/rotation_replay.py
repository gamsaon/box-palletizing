"""Rigidly resample local RGB/height patches of withheld-zone photographs.
Only a 2-D sensitivity test. Does not produce any new views of the sides.
"""
import cv2,numpy as np,torch
from pathlib import Path
from angle_audit import samples,base,boxes,check,load_run,summary,read
from recording import MASKS
from validate_catalog import geometric_key
import argparse

OFFSETS=(0,-5,5,-15,15,-30,30,-45,45,90)
DEFAULT=base.BASE/'runs'/'rotation_replay'

def patch(f,z):
    core=f[:,:,4]
    pts=cv2.findNonZero(core)
    (cx,cy),r=cv2.minEnclosingCircle(pts)
    y,x=np.ogrid[:core.shape[0],:core.shape[1]]
    disk=(x-cx)**2+(y-cy)**2<(r+6)**2
    assert not np.any((core>0)&~disk)
    return (cx,cy),disk,pts[:,0].astype('f'),base.region(MASKS[z],z)
def turn(frame,params,degrees):
    xy,disk,pts,area=params
    mat=cv2.getRotationMatrix2D(xy,degrees,1.)
    value=frame[:,:,:4].copy()
    hw=value.shape[1::-1]
    value[disk,:3]=cv2.warpAffine(value[:,:,:3],mat,hw,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)[disk]
    value[disk,3]=cv2.warpAffine(value[:,:,3],mat,hw,flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT)[disk]
    col,row=np.rint(pts@mat[:,:2].T+mat[:,2]).astype(int).T
    valid=(col>=0)&(col<hw[0])&(row>=0)&(row<hw[1])
    clipped=not valid.all() or not area[row,col].all()
    if degrees==0:assert np.array_equal(frame[:,:,:4],value)
    return value,clipped

def run(folder):
    folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    rows,images,_,ok=load_run(base.OUT)
    assert ok.all()
    ix=[i for i,r in enumerate(rows) if r['key'] in boxes.KEYS]
    x=images[samples(ix)]; del images
    chosen=[rows[i] for i in ix]
    zones=np.repeat([r['zone'] for r in chosen],30)
    info=[patch(frame,z) for frame,z in zip(x,zones)]
    nets={}
    for z in (2,4):
        net,broad,expert=check.load_pair(boxes.RUN,'z'+str(6-z))
        assert all(i not in broad|expert for i in ix if rows[i]['zone']==z)
        nets[z]=net
    archive=boxes.RUN/'replay.npz'
    assert base.sha(archive)==read(boxes.RUN/'results.json')['predictions_sha256']
    prior=np.load(archive,allow_pickle=False)
    records=dict(scope='Held-out zone models. In-plane rotation of a local patch including some paper. Fixed sides. Sensitivity only.',
                 source=base.sha(Path(__file__)),baseline=base.sha(archive),rows=[r['name'] for r in chosen],tests={})
    output={'truth':np.repeat([r['key'] for r in chosen],30),'offsets':np.asarray(OFFSETS)}
    for angle in OFFSETS:
        results={k:np.full(len(x),'',dtype='<U5') for k in ['direct','previous','network','geometry','combined']}
        lost=np.zeros(len(x),bool)
        for z in (2,4):
            at=np.flatnonzero(zones==z)
            vals,clipped=zip(*(turn(x[i],info[i],angle) for i in at))
            pred=check.predict(nets[z],vals,zones[at],'cuda')
            lost[at]=clipped
            for k in results:results[k][at]=pred[k]
        if angle==0:
            for k in ('previous','network','geometry','combined'):
                assert np.array_equal(results[k],prior['zone_'+k][samples(ix)]),k
        stats={k:summary(chosen,pred) for k,pred in results.items()}
        stats['clipped']=int(lost.sum())
        for k in results:
            assert (results[k]!='').all()
            output[f'{k}_{angle}']=results[k]
        output[f'clipped_{angle}']=lost
        records['tests'][str(angle)]=stats
        base.write_json(folder/'results.json',records)
        a=stats['combined']
        print(angle,a['correct'],a['majority'],a['missing'],stats['clipped'],a['subsets']['color'],flush=True)
    np.savez_compressed(folder/'predictions.npz',**output)
    records['predictions_sha256']=base.sha(folder/'predictions.npz')
    base.write_json(folder/'results.json',records)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    run(parser.parse_args().out)
