"""Offline object checks on whole held-out placements and previously recorded sheets."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from prepare import region, rgbd, BASE, RAW, SHEETS, height

def batches(dataset):
    records = json.loads((dataset/'placements.json').read_text())['sources']
    for row in records:
        if row['split'] != 'val':
            continue
        n = row['zone']
        with np.load(RAW/row['file']) as a:
            imgs = [rgbd(region(b, n), region(height(z), n)) for b,z in zip(a['bgr'], a['depth'])]
        yield row['name'], row['family'], imgs
    with np.load(BASE.parent/'log/paper_zones_20261216.npz', allow_pickle=False) as a:
        x,y,r,b=a['crop_xyxy']
        for key, targets in [('pair',('H','B')),('long',('H','H')),('blank',('-','-'))]:
            first = 80 if key=='blank' else 0
            bgr, dep = a[key+'_bgr'][first:], a[key+'_depth'][first:]
            for n, target in zip((2,4),targets):
                u,v,w,h = SHEETS[n]
                assert x<=u<w<=r and y<=v<h<=b
                imgs = []
                for image,d in zip(bgr,dep):
                    z = np.zeros((480,640),'u2')
                    z[y:b,x:r] = d
                    imgs.append(rgbd(image[v-y:h-y,u-x:w-x], region(height(z),n)))
                yield f'archive_{key}_{n}', target, imgs


def predict(model, images, mode):
    results=[]
    transform=LetterBox(new_shape=(640,640), auto=False)
    for k in range(0,len(images),8):
        inp = []
        for item in images[k:k+8]:
            img = item.copy()
            if mode == 'zero_height':
                img[:,:,3] = 0
            if mode == 'rgb_source':
                img = np.ascontiguousarray(img[:,:,:3])
            inp.append(transform(image=img))
        x = torch.from_numpy(np.array(inp).transpose(0,3,1,2).copy()).float() / 255
        pred = model.predict(x, device=0, verbose=False, conf=.25, imgsz=640, max_det=10)
        for r in pred:
            items = [(model.names[int(c)],float(p)) for c,p in zip(r.boxes.cls,r.boxes.conf)]
            results.append((''.join(c for c,_ in items) or '-', max((p for _,p in items), default=0.)))
    return results


def check(dataset, weights):
    from train import load_model
    from ultralytics.cfg import get_cfg
    src = YOLO('yolo26n-seg.yaml')
    src.model = load_model()
    src.model.names = {0:'B',1:'C',2:'H'}
    src.model.args = vars(get_cfg(overrides={'task':'segment','end2end':src.model.end2end}))
    net = YOLO(weights)
    w = net.model.model[0].conv.weight
    assert w.shape[1]==4 and w[:,3].abs().sum()>0
    summary = dict(weights=str(weights),dataset=str(dataset),depth_weight_l1=float(w.detach()[:,3].abs().sum()),
                   scope='Offline single-sheet class count, conf=0.25, repeated exposures. No pose or side scoring.',
                   results={})
    for name, truth, images in batches(dataset):
        row = dict(expected=truth, frames=len(images))
        for mode,model in [('rgb_source',src),('rgbd',net),('zero_height',net)]:
            items=predict(model,images,mode)
            row[mode] = dict(counts=dict(Counter(v for v,p in items)),exact=sum(v==truth for v,p in items),
                             mean_top_score=round(float(np.mean([p for _,p in items])),4))
        print(name, truth,len(images), *(row[m]['counts'] for m in ('rgb_source','rgbd','zero_height')),flush=True)
        summary['results'][name] = row
    (weights.parent.parent/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')


def check_preview(dataset,weights):
    """Replay without label hints. Only the camera sheet index is supplied at inference."""
    from surfaces import silhouette
    from shape_compare import compare
    net=YOLO(weights)
    report={'scope':'Stored frames on zone 4 used for development, plus archive. '
            'First YOLO class at 0.25 vs geometry match with YOLO fallback. No physical accuracy claim.',
            'results':{}}
    for name,truth,images in batches(dataset):
        zone=int(name[-1]) if name.startswith('archive_') else 4
        first,shown,fit_only=Counter(),Counter(),Counter()
        for i in range(0,len(images),8):
            group=images[i:i+8]
            masks,pred=silhouette(net,group,return_predictions=True)
            for frame,m,r in zip(group,masks,pred):
                label=net.names[int(r.boxes.cls[0])] if m.any() and len(r.boxes) else '-'
                fit=compare(frame,zone,m)
                first[label]+=1
                fit_only[fit['family'] if fit else '-']+=1
                shown[fit['family'] if fit else label]+=1
        report['results'][name]=dict(expected=truth,frames=len(images),yolo=first,
                                     geometry=fit_only,shown=shown)
        print(name,truth,dict(first),dict(shown),flush=True)
    summary={}
    for mode in ('yolo','geometry','shown'):
        for key in ('B','C','H','all'):
            rows=[v for k,v in report['results'].items() if not k.startswith('archive_')
                  and (key=='all' or v['expected']==key)]
            correct=[v[mode][v['expected']] for v in rows]
            summary[mode+'_'+key]=dict(placements=len(rows),
                   majority=sum(2*n>r['frames'] for n,r in zip(correct,rows)),
                   all_frames_correct=sum(n==r['frames'] for n,r in zip(correct,rows)),
                   correct=sum(correct),frames=sum(r['frames'] for r in rows))
    report['summary']=summary
    (weights.parent.parent/'preview_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(summary,flush=True)


if __name__ == '__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('dataset',type=Path)
    args.add_argument('weights',type=Path)
    args.add_argument('--preview',action='store_true')
    a=args.parse_args()
    evaluate=check_preview if a.preview else check
    evaluate(a.dataset.resolve(),a.weights.resolve())
