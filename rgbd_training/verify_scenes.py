"""Verify the two camera crops, their labels, coverage, associations and replay."""
from pathlib import Path
import cv2, numpy as np, json
import collect_scenes as data
from train_catalog import support, KEYS, CODES
from recording import MASKS
from prepare import region
from collections import Counter
def verify(root):
    m=json.loads((root/'data/manifest.json').read_text())
    s=json.loads((root/'data/settings.json').read_text())
    assert m['token']==data.sha(root/'data/settings.json')
    assert s['serial']==data.SERIAL and s['ref']==data.sha(data.REF)
    assert s['renderer']==data.sha(data.scene.__file__) and s['source']==data.sha(data.__file__)
    labels,pairs,schedule=data.plan(s['count'],s['seed'])
    assert m['pairs']==pairs and len(pairs)==52*s['count']
    rows=m['rows']
    assert len(rows)==len({r['name'] for r in rows})==104 and {r['key'] for r in rows}==set(KEYS)
    checked=Counter(); angles=[]; centres=[]; ious=[]; n=0; misses=[]; hashes=set()
    for r in rows:
        file=root/'data'/r['file']
        assert r['sha256']==data.sha(file) and r['code']==CODES[r['key']]
        assert all(r[k]==v for k,v in labels[r['name']].items())
        z=r['zone']
        with np.load(file,allow_pickle=False) as a:
            rgbd=a['frames']; mask=a['masks']; height=a['true_mm']
            assert str(a['token'])==m['token'] and rgbd.shape==(s['count'],148,224,4)
            assert mask.dtype==bool and not np.any(mask[:,region(MASKS[z],z)==0])
            assert (height[~mask]==0).all() and (height.max((1,2))==r['height_mm']).all()
            assert len(np.unique(a['center_px'],axis=0))==len(mask)
            assert (a['yaw']>=0).all() and (a['yaw']<360).all()
            angles.extend(a['yaw']);centres.extend(a['center_px'])
            jobs=schedule[r['name']]
            assert np.array_equal(a['pair_id'],[j[0] for j in jobs])
            assert np.array_equal(a['yaw'],[j[1] for j in jobs])
            for i in [0,len(mask)-1]:
                _,yaw,light,rs=jobs[i]
                frame,bits,true,meta=data.scene.render(z,r['key'],r['pose'],r['color'],yaw,np.random.default_rng(rs),light)
                assert np.array_equal(frame,rgbd[i]) and np.array_equal(bits,mask[i])
                assert np.array_equal(np.rint(true).astype('u1'),height[i])
            for i,f in enumerate(rgbd):
                hashes.add(data.hashlib.sha256(f).hexdigest())
                detected,_,ok=support(f,z)
                if not ok:misses.append([r['name'],i])
                cover=detected>0
                ious.append(float((cover&mask[i]).sum()/(cover|mask[i]).sum()))
                checked[r['key']]+=1; n+=1
    assert len(hashes)==n==m['frames'] and set(checked)==set(KEYS)
    assert np.isclose(np.mean(ious),m['iou_avg'])
    stats=dict(frames=n,pairs=len(pairs),poses=len(data.scene.catalogue()),conditions=len(rows),
               unique=len(hashes),regions=n-len(misses),missing=misses,counts=dict(checked),
               angle_range=[float(min(angles)),float(max(angles))],
               yaw_bins_15=np.histogram(angles,np.arange(0,361,15))[0].tolist(),
               position_min=np.min(centres,0).tolist(),position_max=np.max(centres,0).tolist(),
               mask_iou=float(np.mean(ious)),verified_source=data.sha(root/'data/manifest.json'))
    print(json.dumps(stats,ensure_ascii=False)[:1050])
    data.write(root/'quality.json',stats)
    return stats
if __name__=='__main__':
    verify(data.ROOT)
