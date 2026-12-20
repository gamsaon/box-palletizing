"""Build disjoint per-placement splits from original printed sheets, with RGB + height."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np
import yaml

from recording import BASE, RAW, REF, JOBS, K, T, SERIAL, session, height, inspect

SHEETS = {2: (286, 138, 510, 286), 4: (292, 287, 516, 435)}
CLASS_NAMES = ['B', 'C', 'H']
PLANES = ['red', 'green', 'blue', 'height_mm_clipped_0_120']
INDICES = [0, 4, 8, 12, 16, 20, 24, 29]


def rgbd(bgr, z):
    """Pack uint8 channels in model order. Never paint pixels or remove the printed pattern."""
    x = np.empty((*bgr.shape[:2], 4), np.uint8)
    x[:, :, :3] = bgr[:, :, ::-1]
    x[:, :, 3] = np.rint(np.clip(z, 0, 120)*(255/120)).astype('u1')
    return x


def region(array, zone):
    x,y,r,b = SHEETS[zone]
    return array[y:b,x:r]


def write_pair(root, split, name, image, polygon, family):
    path = root/'images'/split/(name+'.tiff')
    label = root/'labels'/split/(name+'.txt')
    if not cv2.imwritemulti(str(path), list(image.transpose(2,0,1))):
        raise IOError(str(path))
    ok, planes = cv2.imreadmulti(str(path),flags=cv2.IMREAD_UNCHANGED)
    if not ok or not np.array_equal(np.stack(planes,axis=-1), image):
        raise ValueError('Lossy RGB-D conversion')
    line = ''
    if family:
        uv = (polygon + .5) / np.array(image.shape[1::-1])
        if len(uv) < 3 or np.any(uv <= 0) or np.any(uv >= 1):
            raise ValueError(f'Label outside sheet {name}')
        line = f'{CLASS_NAMES.index(family)} ' + ' '.join(f'{v:.7f}' for v in uv.flat) + '\n'
    label.write_text(line)


def build(root, annotations=None):
    if root.exists():
        raise FileExistsError(f'Use a new dataset name: {root}')
    for d in ('images','labels'):
        for part in ('train','val'):
            (root/d/part).mkdir(parents=True)
    snapshot = session()['saved']
    fitted = {}
    if annotations:
        info = json.loads(annotations.read_text())
        if info['reference_sha256'] != hashlib.sha256(REF.read_bytes()).hexdigest():
            raise ValueError('Sheet reference changed since annotation')
        assert info['sheets']=={str(n):list(v) for n,v in SHEETS.items()}
        fitted = {row['name']:row for row in info['records']}
        if not fitted or any(snapshot.get(k)!=row['file'] for k,row in fitted.items()):
            raise ValueError('Missing or replaced recording, review new burst before use')
        snapshot = {k:row['file'] for k,row in fitted.items()}
    else:
        # The optional cylinder-like sample was saved under a prism prompt.
        snapshot = {k:v for k,v in snapshot.items() if v!='black_hex_extra_02.npz'}
    records = []
    reject = {}
    review = []
    for job in JOBS:
        name = job['name']
        if name not in snapshot:
            continue
        file = RAW/snapshot[name]
        zone = job['zone']
        split = 'train' if zone == 2 else 'val'
        with np.load(file, allow_pickle=False) as a:
            assert str(a['serial']) == SERIAL and np.allclose(a['k'],K) and np.allclose(a['T_depth'],T)
            bgr, dep, ts = a['bgr'], a['depth'], a['ts']
        assert len(ts)==30 and (np.diff(ts)>0).all()
        checked = []
        for i in INDICES:
            ob, reason = inspect(bgr[i], dep[i], job)
            if ob is None:
                reject[name] = reason
                break
            checked.append(ob)
        if name in reject:
            continue
        if np.ptp([o['center'] for o in checked],axis=0).max() > 5:
            reject[name] = 'motion'
            continue
        record = dict(**job, file=file.name, split=split, indices=INDICES,
                      stamps=ts[INDICES].tolist(), polygons=[])
        if name in fitted:
            guide = fitted[name]
            assert guide['timestamps_ns']==ts.tolist()
            assert guide['family']==job['family'] and guide['zone']==zone
            record['upper_px']=guide['upper']
            record['outline_px']=guide['outline']
            record['annotation']='projected'
        for i, ob in zip(INDICES, checked):
            image = rgbd(region(bgr[i],zone), region(height(dep[i]),zone))
            poly = cv2.approxPolyDP(ob['hull'], .85, True)[:,0] - np.array(SHEETS[zone][:2],'i')
            if name in fitted:
                poly=np.rint(np.asarray(guide['outline'])).astype('i')
            record['polygons'].append(poly.tolist())
            if not np.array_equal(image[:,:,:3][:,:,::-1], region(bgr[i],zone)):
                raise ValueError('RGB changed')
            write_pair(root, split, f'{name}_{i:02d}', image, poly, job['family'])
            if i == 16:
                tile = region(bgr[i],zone).copy()
                cv2.polylines(tile,[poly],True,(79,242,53),1,cv2.LINE_AA)
                text = job['family']+' '+name
                cv2.rectangle(tile,(0,0),(223,16),(44,31,23),-1)
                cv2.putText(tile,text,(6,12),0,.39,(242,242,242),1,cv2.LINE_AA)
                review.append(tile)
        records.append(record)
    if not all(any(r['split']==s for r in records) for s in ('train','val')):
        raise RuntimeError('Collect at least one valid placement in each zone')
    # Previously recorded empty upper sheet, outside the independent 40-frame blank check.
    with np.load(BASE.parent/'log/paper_zones_20261216.npz',allow_pickle=False) as f:
        assert np.allclose(f['k'],K) and str(f['serial'])==SERIAL
        x,y,r,b=f['crop_xyxy']
        col, dep=f['blank_bgr'],f['blank_depth']
        for k in (0,20,40,60):
            bgr=np.zeros((480,640,3),'u1')
            depth=np.zeros((480,640),'u2')
            bgr[y:b,x:r], depth[y:b,x:r] = col[k],dep[k]
            assert x<=SHEETS[2][0] and r>=SHEETS[2][2] and y<=SHEETS[2][1] and b>=SHEETS[2][3]
            write_pair(root,'train',f'empty_{k:02d}',rgbd(region(bgr,2),region(height(depth),2)),None,None)
    while len(review)%4:
        review.append(np.zeros_like(review[0]))
    grid=np.vstack([np.hstack(review[i:i+4]) for i in range(0,len(review),4)])
    assert cv2.imwrite(str(root/'review.png'),grid)
    cfg = dict(path=str(root.resolve()), train='images/train', val='images/val', channels=4, names=CLASS_NAMES)
    (root/'data.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (root/'placements.json').write_text(json.dumps(dict(planes=PLANES, regions=SHEETS, sources=records,
        reference_sha256=hashlib.sha256(REF.read_bytes()).hexdigest(), rejected=reject),
        ensure_ascii=False, indent=2)+'\n')
    print('Real patterned placements',len(records), 'selected pairs',len(records)*len(INDICES),'+ 4 empty')
    print('Skipped',reject)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('--annotations',type=Path)
    args=p.parse_args()
    build(args.dataset.resolve(),args.annotations)
