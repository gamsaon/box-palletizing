"""Offline D435i coordinate audit. No ROS, camera, TF publication or control interfaces.

Usage: python -B audit_coordinates.py --csv /path/coordinate_frames.csv
       python -B audit_coordinates.py --csv /path/coordinate_frames.csv --render /path/coordinate_audit.html --sim /path/metrics.json
"""
import argparse
import base64
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import check_box_sizes as box
import train_catalog as base
from annotate import D, M, normal, size, detect
from prepare import region, rgbd, SHEETS
from recording import BASE, RAW, SERIAL, EMPTY, K, T, FACTOR, REF, session
from shape_compare import compare
from validate_catalog import ARCHIVE
from check_green_board import ARCHIVE as GREEN

RUN = BASE / 'runs/scene_hour'
MODEL = RUN / 'box_catalog.pt'
FIELDS = ('source file frame ts_ns zone color key posture guide_mm reference '
          'predicted geometry_key geometry_posture cross_zone cross_zone_direct '
          'u_px v_px raw_n mask_n usable_n x_mm y_mm z_mm rise_mm raw_rise_mm '
          'hull_median_mm hull_p85_mm inside_guide_top manual_top manual_rise_mm '
          'jitter_px jitter_mm fit_key fit_pose fit_h_mm fit_x_mm fit_y_mm fit_z_mm '
          'fit_yaw_deg fit_residual direct_fit_pose direct_fit_h_mm').split()
KEYS = [f'box{i}' for i in range(1, 7)] + [f'cyl{i}' for i in range(1, 5)] + ['hex1','hex','hex3']


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def stamp(a):
    assert str(a['serial']) == SERIAL and np.allclose(a['k'], K) and np.allclose(a['T_depth'], T)


def point(uv, z):
    # Aligned Z16 samples are in mm along the depth optical axis. Convert to colour Z.
    ray = M @ np.r_[uv, 1.]
    axis = T[:3, 2]
    xyz = ray * ((z + 1000 * (axis @ T[:3, 3])) / (ray @ axis))
    np.testing.assert_allclose((K @ xyz)[:2] / xyz[2], uv, atol=1e-6)
    assert abs(axis @ (xyz - 1000*T[:3,3]) - z) < 1e-5
    return xyz


# A separate offline comparison. Only detected pixels and a predicted size
# are used here. The depth value at the centre need not be present.
from functools import lru_cache
from annotate import U, V, prototypes
from box_geometry import _contour

angles = np.radians(np.arange(0,360,6))
directions = np.stack([np.cos(angles),np.sin(angles)]).astype('f')

@lru_cache(maxsize=13)
def templates(key):
    family=base.FAMILIES[key]
    for_pose = [''] if family=='C' else ['', '_side']
    bank=[]
    for pose in for_pose:
        info=dict(group='fit_'+key,family=family,pose=pose)
        seen=set()
        for pts, period in prototypes(info):
            h=round(pts[:,2].max())
            if h in seen:
                continue
            seen.add(h)
            yaw=np.arange(0,period,2)
            theta=np.deg2rad(yaw)
            ix=np.outer(np.cos(theta),U)+np.outer(np.sin(theta),V)
            iy=np.outer(-np.sin(theta),U)+np.outer(np.cos(theta),V)
            rel=(pts[None,:,0:1]*ix[:,None,:]+pts[None,:,1:2]*iy[:,None,:]
                 +(pts[None,:,2:3]-h/2)*normal)
            cap=pts[:,2]>(h-.01)
            bank.append(('side' if pose else 'upright',h,yaw,(rel@K.T).astype('f'),cap))
    return bank


def fit_catalogue(frame,z,key):
    if key not in size:
        return {}
    view,_=box.lighting(frame,z)
    gray=cv2.cvtColor(view[:,:,:3],cv2.COLOR_RGB2GRAY)
    result=_contour(gray,z)
    if result is None:
        return {}
    hull,bright=result
    # Bright tops stand out. A horizontal hexagon also shows adjacent facets.
    top_only=bright and not key.startswith('hex')
    if bright and not top_only:
        try:
            hull=detect(np.ascontiguousarray(view[:,:,2::-1]),dict(zone=z,color='white'))
        except ValueError:
            return {}
    offset=np.array(SHEETS[z][:2])
    center=(hull.min(0)+hull.max(0))/2
    target=((hull-center)@directions).max(0)+.45
    uv=center+offset
    ray=M@np.r_[uv,1.]
    interior=cv2.fillConvexPoly(np.zeros_like(gray,'u1'),np.rint(hull).astype('i'),1)
    keep=cv2.erode(interior,np.ones((11,11),'u1'))>0
    valid=view[:,:,3][keep & (view[:,:,3]>0)]
    measured=np.median(valid)*(120./255.) if len(valid)>=20 else None
    best=float('inf')
    out={}
    for pose,h,yaws,xyz,cap in templates(key):
        if top_only:
            xyz=xyz[:,cap]
        # Translate projected silhouettes by the least squares fit of their support lines.
        depth=(h/2-D)/(ray@normal)
        proj=(xyz[:,:,:2]-uv*xyz[:,:,2:3])/(depth+xyz[:,:,2:3])
        diff=target-(proj@directions).max(1)
        shift=(diff@directions.T)*(2./directions.shape[1])
        err=np.mean(np.abs(diff-shift@directions),axis=1)
        if measured is not None:
            err+=min(abs(h-measured),30)*(.012 if bright else .045)
        i=int(err.argmin())
        if err[i]<best:
            best=err[i]
            r=M@np.r_[uv+shift[i],1.]
            cx,cy,cz=r*((h/2-D)/(r@normal))
            out=dict(fit_pose=pose,fit_h_mm=h,fit_x_mm=cx,fit_y_mm=cy,fit_z_mm=cz,
                     fit_yaw_deg=int(yaws[i]) if not key.startswith('cyl') else '',
                     fit_residual=best)
    return out


def observe(frame, depth, z):
    # No truth, catalogue key, training label, or image filename enters this computation.
    a, _ = box.lighting(frame, z)
    core, xy, ok = base.support(a, z)
    if not ok:
        return {}
    uv = xy + SHEETS[z][:2]
    x, y = np.rint(xy).astype(int)
    assert 2 <= x < core.shape[1]-2 and 2 <= y < core.shape[0]-2
    window = np.s_[y-2:y+3, x-2:x+3]
    d = depth[window]
    mask = core[window] > 0
    valid = d > 0
    use = mask & valid
    out = dict(u_px=uv[0], v_px=uv[1], raw_n=valid.sum(), mask_n=mask.sum(), usable_n=use.sum())
    # Use the local paper reference at the same ray as the reported point.
    ref, factor = region(EMPTY,z)[y,x], region(FACTOR,z)[y,x]
    if valid.any() and np.isfinite(ref) and ref > 0:
        out['raw_rise_mm'] = float((ref - np.median(d[valid])) * factor)
    if use.any():
        m = float(np.median(d[use]))
        X,Y,Z = point(uv, m)
        out.update(x_mm=X, y_mm=Y, z_mm=Z)
        if np.isfinite(ref) and ref > 0:
            out['rise_mm'] = (ref - m)*factor
    # Auxiliary depth tests do not change inference. Fill interior gaps, trim the rim.
    hull = cv2.convexHull(cv2.findNonZero(core))
    inner = cv2.fillConvexPoly(np.zeros_like(core),hull,1)
    inner = cv2.erode(inner, np.ones((11,11),'u1'))
    heights = local_height(depth,z)
    values = heights[(inner > 0) & np.isfinite(heights)]
    if len(values):
        out['hull_median_mm'],out['hull_p85_mm'] = np.percentile(values,[50,85])
    # Reproduce validate_catalog.geometric_key and keep its existing coarse pose too.
    color = 'white' if np.median(a[:,:,:3][core>0])>135 else 'black'
    try:
        contour = detect(np.ascontiguousarray(a[:,:,2::-1]),dict(zone=z,color=color))
    except ValueError:
        return out
    mask2 = cv2.fillConvexPoly(np.zeros_like(core), contour.astype('i'), 1)
    hit = compare(a,z,mask2)
    if hit:
        out['geometry_key'] = hit['key']
        out['geometry_posture'] = 'side' if hit['pose'] else 'upright'
    return out


def local_height(d,z):
    floor = region(EMPTY,z)
    return np.where((d>0) & np.isfinite(floor) & (floor>0),
                    (floor.astype('f')-d.astype('f'))*region(FACTOR,z), np.nan)


def assess(nets, device, jobs):
    frames = [rgbd(c, np.nan_to_num(local_height(d,z))) for c,d,z,_ in jobs]
    pred = box.predict(nets,frames,[j[2] for j in jobs],device)
    output = []
    for i, (f, (_,d,z,meta)) in enumerate(zip(frames,jobs)):
        obs = observe(f,d,z)
        assert obs.get('geometry_key','-') == pred['projection'][i]
        assert ('u_px' in obs) == (pred['combined'][i]!='-')
        row = dict(meta, predicted=pred['combined'][i], zone=z, **obs)
        # Use separately held-out zone predictions on development images, otherwise replay the model.
        row['fit_key']=row.get('cross_zone',row['predicted'])
        row.update(fit_catalogue(f,z,row['fit_key']))
        if 'cross_zone_direct' in row:
            alt = row if row['fit_key']==row['cross_zone_direct'] else fit_catalogue(f,z,row['cross_zone_direct'])
            row['direct_fit_pose'] = alt.get('fit_pose','')
            row['direct_fit_h_mm'] = alt.get('fit_h_mm','')
        output.append(row)
    return output


def score_burst(rows, ann, manual, depths):
    # Labels used only after the measurements and predictions have been fixed.
    z = ann['zone']
    upper = np.array(ann['upper'],'f')
    if manual:
        m = np.zeros_like(EMPTY,'u1')
        cv2.fillPoly(m, [np.array(poly,'i') for poly in manual['top']], 1)
        m = region(m,z).astype(bool)
    for r,depth in zip(rows, depths):
        if 'u_px' not in r:
            continue
        uv = np.array([r['u_px'],r['v_px']])
        xy = uv - SHEETS[z][:2]
        r['inside_guide_top'] = int(cv2.pointPolygonTest(upper,tuple(xy),False) >= 0)
        if manual:
            r['manual_top'] = int(any(cv2.pointPolygonTest(np.array(poly,'f'),tuple(uv),False)>=0
                                       for poly in manual['top']))
            heights = local_height(region(depth,z),z)[m]
            if np.isfinite(heights).any():
                r['manual_rise_mm'] = np.nanmedian(heights)
    for fields,result in [(('u_px','v_px'),'jitter_px'),(('x_mm','y_mm','z_mm'),'jitter_mm')]:
        good = [r for r in rows if all(k in r for k in fields)]
        if good:
            pts = np.array([[r[k] for k in fields] for r in good])
            for r,j in zip(good,np.linalg.norm(pts-np.median(pts,axis=0),axis=1)):
                r[result] = j


def audit(nets,device):
    manifest = read(base.OUT/'manifest.json')
    annotations = read(base.LABELS)
    assert manifest['reference']==annotations['reference_sha256']==base.sha(REF)
    assert manifest['labels']==base.sha(base.LABELS)
    ann = {x['name']:x for x in annotations['records']}
    saved = session()['saved']
    faces = read(BASE/'face_labels.json')['frames']
    campaign = read(RUN/'campaign.json')
    assert campaign['result']==base.sha(MODEL)
    choice = campaign['choice']['name']
    path = RUN/'evaluation'/(choice+'.npz')
    assert base.sha(path)==read(path.with_suffix('.json'))['predictions_sha256']
    with np.load(path,allow_pickle=False) as r:
        cross, direct, truth = (r[k] for k in ('combined','direct','truth'))
    stamps = set()
    results = []
    def unique(ts):
        assert (np.diff(ts)>0).all() and stamps.isdisjoint(ts.tolist())
        stamps.update(ts.tolist())
    for i,item in enumerate(manifest['rows']):
        z,key,name = (item[k] for k in ('zone','key','name'))
        label = ann[name]
        filename = item['file']
        assert saved[name]==filename==label['file'] and label['zone']==z and label['pose']==item['pose']
        assert base.sha(RAW/filename)==item['sha256']
        with np.load(RAW/filename,allow_pickle=False) as a:
            stamp(a)
            colors,depths,ts = a['bgr'],a['depth'],a['ts']
            unique(ts)
            assert len(ts)==30 and ts.tolist()==label['timestamps_ns']
        pose = 'upright' if item['pose']=='upright' else 'side'
        ambiguous = key.startswith('box') and pose=='side' and size[key][0]!=size[key][1]
        jobs = []
        for j,(c,d,t) in enumerate(zip(colors,depths,ts)):
            idx = 30*i+j
            assert truth[idx]==key
            ctx = dict(source='real',file=filename,frame=j,ts_ns=t,color=item['color'],
                       key=key,posture=pose,guide_mm=label['nominal_height_mm'],
                       reference='fitted_side' if ambiguous else 'nominal',
                       cross_zone=cross[idx],cross_zone_direct=direct[idx])
            jobs.append((region(c,z),region(d,z),z,ctx))
        rows = assess(nets,device,jobs)
        score_burst(rows,label,faces.get(filename),depths)
        results.extend(rows)
        if (i+1)%13==0:
            print('placements',i+1,'/104',flush=True)
    assert len(results)==3120 and len(stamps)==3120 and len(ann)==104
    assert {r['key'] for r in results}==set(KEYS)
    # Separate exposures where both objects were physically present. No size truth assumed.
    with np.load(ARCHIVE,allow_pickle=False) as a:
        stamp(a)
        x,y,b,t=a['crop_xyxy']
        for name,start in [('pair',0),('long',0),('blank',80)]:
            colors, depths, ts = [a[name+'_'+k][start:] for k in ('bgr','depth','ts')]
            unique(ts)
            jobs=[]
            for j,(c,d,tm) in enumerate(zip(colors,depths,ts)):
                for z in (2,4):
                    left,top,right,bottom=SHEETS[z]
                    assert x<=left<right<=b and y<=top<bottom<=t
                    roi=np.s_[top-y:bottom-y,left-x:right-x]
                    jobs.append((c[roi],d[roi],z,dict(source=name,file=ARCHIVE.name,
                                frame=j+start,ts_ns=tm,reference='family_only' if name!='blank' else 'empty')))
            results.extend(assess(nets,device,jobs))
    # Extra control in an earlier environment. Keep the reference and method unchanged.
    with np.load(GREEN,allow_pickle=False) as a:
        assert str(a['reference_serial'])==SERIAL
        for name,z in [('two',2),('last',4)]:
            assert np.allclose(a[name+'_k'],K) and np.allclose(a[name+'_T_depth'],T)
            ts=a[name+'_ts']
            unique(ts)
            jobs=[]
            for j,(c,d,tm) in enumerate(zip(a[name+'_bgr'],a[name+'_depth'],ts)):
                ctx=dict(source='green',file=GREEN.name,frame=j,ts_ns=tm,key='box1',
                         posture='upright',guide_mm=70,reference='earlier_background')
                jobs.append((region(c,z),region(d,z),z,ctx))
            results.extend(assess(nets,device,jobs))
    assert len(results)==3650
    return results


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),6) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})


def render(csv_path, dest, sim_path):
    """Generate a standalone Korean inspection table, including the actual first exposure per placement."""
    from inspect import getsource
    import hashlib
    with csv_path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    sim=read(sim_path)
    assert sim['model_sha256']==base.sha(MODEL)
    assert sim['audit_sha256']==base.sha(BASE/'audit_scene_centers.py')
    assert sim['fit_sha256']==hashlib.sha256((getsource(templates)+getsource(fit_catalogue)).encode()).hexdigest()
    assert Counter(a['source'] for a in rows)==dict(real=3120,green=180,long=120,pair=150,blank=80)
    data=[a for a in rows if a['source']=='real']
    def select(g, **criteria):
        return [a for a in g if all(a[k]==v for k,v in criteria.items())]
    def vals(g,k):
        return np.array([float(a[k]) for a in g if a[k]])
    def corr(g, k='cross_zone',truth='key'):
        return sum(a[k]==a[truth] for a in g)
    def mae(g, k='rise_mm'):
        values=[abs(float(a[k])-float(a['guide_mm'])) for a in g if a[k]]
        return f'{np.mean(values):.2f}' if values else '—'
    def pct(hit,n):
        return f'{hit/n*100:.2f}%'
    def median(g,k):
        vs=vals(g,k)
        return f'{np.median(vs):.1f}' if len(vs) else '없음'
    def cover(g,k='x_mm'):
        return len(vals(g,k))
    def quant(g,k):
        return f'{np.percentile(vals(g,k),95):.2f}'
    def code(key):
        if key.startswith('hex'):
            return '육각기둥 '+str(size[key][0])+'×'+str(size[key][1])
        return ('원기둥 Ø' if key.startswith('cyl') else '상자 ')+'×'.join(map(str,size[key]))
    def posture(p):
        return {'side':'누움','upright':'세움','':'미검출'}[p]
    def image_data(im):
        ok,jpg=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,92])
        assert ok
        return 'data:image/jpeg;base64,'+base64.b64encode(jpg).decode()
    groups=defaultdict(list)
    for a in data:
        groups[a['file']].append(a)
    assert len(groups)==104 and all(len(g)==30 for g in groups.values())
    examples=[]
    for name,g in groups.items():
        a=g[0]
        k,z=a['key'],int(a['zone'])
        with np.load(RAW/name,allow_pickle=False) as f:
            assert f['ts'][0]==int(a['ts_ns'])
            image=image_data(region(f['bgr'][0],z))
        x,y=SHEETS[z][:2]
        c='검정' if a['color']=='black' else '흰색'
        caption=f"{code(k)} mm · {c} · {posture(a['posture'])} · {['②','④'][z==4]}"
        caption+= ' · '+('두 번째 옆면' if '_other' in name else '첫 번째 옆면') if a['reference']=='fitted_side' else ''
        fkey=Counter(v['fit_key'] for v in g).most_common(1)[0][0]
        estimates=Counter(posture(v['fit_pose']) for v in g)
        xyz=lambda prefix: ', '.join(median(g,prefix+field+'_mm') for field in 'xyz')
        examples.append(dict(label=caption, file=name, key=k, image=image, frame=int(a['frame']),
            u=float(a['u_px'])-x, v=float(a['v_px'])-y, uv=f"{float(a['u_px']):.1f}, {float(a['v_px']):.1f}",
            guide=a['guide_mm']+(' mm · 옆면 추정' if a['reference']=='fitted_side' else ' mm · 공칭'),
            detected=code(fkey), hits=corr(g), copied=cover(g), depth=median(g,'rise_mm'),
            pose=' · '.join(f'{p} {count}장' for p,count in estimates.items()),
            raw=xyz('') if cover(g) else '좌표 없음', fitted=xyz('fit_'), fitHeight=median(g,'fit_h_mm'),
            failures=sum(v['mask_n']=='0' for v in g), holes=sum(v['raw_n']=='0' for v in g),
            flags=['miss' if not v['z_mm'] else 'good' for v in g],
            perFrame=[f"{v['frame']}번 · "+(f"바닥 대비 {float(v['rise_mm']):.1f} mm" if v['rise_mm'] else '중심부 미산출') for v in g]))
    n=len(data)
    nominal=select(data,reference='nominal')
    manual=[a for a in data if a['manual_top']]
    assert len(nominal)==2160 and len(manual)==150
    both=sum(a['key']==a['fit_key'] and a['posture']==a['fit_pose'] for a in data)
    direct_both=sum(a['key']==a['cross_zone_direct'] and a['posture']==a['direct_fit_pose'] for a in data)
    assert len(vals(data,'u_px'))==n
    assert not any(r['u_px'] for r in select(rows,source='blank'))
    assert sum(a['mask_n']=='0' for a in data)+sum(a['raw_n']=='0' for a in data)==n-cover(data)
    assert all(a['inside_guide_top']=='1' for a in data)
    s=sim['overall']
    item_rows=''
    for key in KEYS:
        g=select(data,key=key)
        fixed=select(g,reference='nominal')
        v=sim['by_key'][key]
        def cell(v,n):
            return f'<td class="{"miss" if v!=n else "ok"}">{v} / {n}</td>'
        def heightcell(clr):
            items=select(fixed,color=clr)
            err=mae(items)
            return f'<td>{err}<small>{cover(items)} / {len(items)}장</small></td>'
        item_rows+=f"""<tr><th scope="row"><a href="#review" data-key="{key}">{code(key)}</a></th>
          {cell(corr(g),len(g))}{cell(cover(g),len(g))}{cell(corr(g,'fit_pose','posture'),len(g))}
          {heightcell('black')}{heightcell('white')}<td>{v['fit_center_mm']['p95']:.2f}</td></tr>"""
    metric_rows=''
    for cl,label in [('black','검정'),('white','흰색')]:
        g=select(nominal,color=cl)
        for title,feature in [('중심 5×5 · 마스크 안','rise_mm'),('중심 5×5 · 마스크 무시','raw_rise_mm'),
                              ('윤곽 안쪽 · 중앙값','hull_median_mm'),('윤곽 안쪽 · 85백분위','hull_p85_mm')]:
            metric_rows+=f'<tr><th>{label}</th><td>{title}</td><td>{cover(g,feature):,} / {len(g):,}</td><td>{mae(g,feature)}</td></tr>'
    ex=select(manual,color='white')
    simrows=''
    for label,key in [('5×5 표면점 → 같은 광선의 실제 표면','surface_mm'),('5×5 표면점 → 윗면 중앙','top_center_mm'),
                      ('결합 규격과 윤곽 → 윗면 중앙 · 같은 표본','fit_top_common_mm'),
                      ('결합 규격과 윤곽 → 물체 중심','fit_center_mm'),('영상 단독 규격과 윤곽 → 물체 중심','direct_center_mm')]:
        a=s[key]
        simrows+=f"<tr><th>{label}</th><td>{a['n']:,}</td><td>{a['median']:.2f}</td><td>{a['p95']:.2f}</td><td>{a['max']:.2f}</td></tr>"
    def card(title,value,desc):
        return f'<div class="card"><span>{title}</span><strong>{value}</strong><small>{desc}</small></div>'
    cards=''.join([card('규격 일치',pct(corr(data),n),f'{corr(data):,} / {n:,}장 · 위치 교차'),
                   card('기존 표면 좌표 산출',pct(cover(data),n),f'{cover(data):,} / {n:,}장 · 중심 5×5'),
                   card('규격과 세움·누움 동시 일치',pct(both,n),f'{both:,} / {n:,}장 · 윤곽 추정'),
                   card('가상 물체 중심 오차',f"{s['fit_center_mm']['p95']:.2f} mm",'결합 규격과 윤곽 · 95백분위')])
    a_side=select(data,reference='fitted_side')
    exact_side=sum(a['fit_h_mm']==a['guide_mm'] and a['fit_key']==a['key'] for a in a_side)
    pair_w=select(rows,source='pair',zone='2')
    green=select(rows,source='green')
    assert len(ex)==30
    bundles=dict(rows=examples)
    body=f"""
<header><div class="kicker">D435i　 /　 ② · ④　 /　 2026. 12. 17.</div>
<h1>13종 물체의 위치와 자세 검증</h1>
<p>규격은 대부분 맞았다. 흰색 물체의 높이와 66×66×70 mm 상자의 자세에서 큰 차이가 났다.
실물에서 물체 중심과 로봇 기준 좌표는 아직 실측 검증이 필요하다.</p>
<nav><a href="#data">13종 결과</a><a href="#review">실촬영 104개 배치</a><a href="#height">높이</a>
<a href="#sim">가상 좌표</a><a href="#method">검증 범위</a></nav></header>
<main>
<div class="cards">{cards}</div>
<p class="note">실촬영 104개 배치를 각 30회 연속 관찰했다. 3,120장은 서로 다른 위치 3,120개를 뜻하지 않는다.
좌표 산출은 유효한 숫자를 얻은 횟수다. 실물의 절대 위치 오차는 이 자료에서 구할 수 없다.</p>
<section id="data"><div class="kicker">01　/　실촬영과 가상 장면</div><h2>규격별로 어디에서 틀렸나</h2>
<p>규격을 누르면 해당 배치의 원본 화면과 좌표가 열린다. 모든 치수와 오차는 mm 단위다.
원기둥은 지름×높이, 육각기둥은 대면 거리×높이로 적었다.</p>
<div class="scroll"><table><thead><tr><th>규격</th><th>규격 일치<br>실촬영</th><th>5×5 좌표 산출<br>실촬영</th><th>세움·누움 일치<br>윤곽 추정</th>
<th>검정 높이 차이<br>평균 절대값</th><th>흰색 높이 차이<br>평균 절대값</th><th>가상 중심 오차<br>95백분위</th></tr></thead>
<tbody>{item_rows}</tbody></table></div>
<p class="note">높이 차이는 공칭 높이를 정할 수 있는 72개 배치 중 중심 5×5에서 측정된 값만 비교했다. 작은 숫자는 사용한 장수와 해당 장수다.
공칭치는 규격표와 촬영 지시에서 가져왔다. 각 물체를 다시 실측한 값은 없다. 가상 중심 오차는 결합 규격과 윤곽으로 계산했다.</p>
<div class="callout"><b>66×66×70 mm 상자</b>는 규격이 240장 모두 맞았다. 윤곽을 규격에 맞추는 실험에서는 누운 자세 지시 120장을 모두 세움으로 분류했다.
두 변의 차이가 4 mm뿐이라서 실제로 어떤 면이 바닥에 닿았는지 다시 확인해야 한다. 기존의 전체 형상 비교도 같은 규격에서 120장이 촬영 지시와 달랐다.</div></section>
<section id="review"><div class="kicker">02　/　장면 확인</div><h2>배치별로 원본과 측정값 비교</h2>
<div class="pick"><button id="prev" aria-label="이전 배치">←</button><select id="choose" aria-label="촬영 배치"></select><button id="next" aria-label="다음 배치">→</button></div>
<div class="viewer"><div><div class="photo"><img id="photo" alt="선택한 칸의 실촬영 첫 프레임"><i id="target"></i></div>
<div id="file"></div><small>주황색 원은 첫 프레임의 검출 중심이다. 픽셀 번호는 원본 640×480 화면 기준이다.</small></div>
<div><div id="numbers"></div><div id="bars"></div><small id="counts"></small></div></div>
<p class="note">표면점은 중심부 깊이로 계산했다. 물체 중심은 결합 모델이 예측한 규격과 화면 윤곽을 빈 판 기준으로 맞춘 별도 추정치다.
좌표 순서는 카메라에서 오른쪽 X, 아래쪽 Y, 전방 Z이며 각 성분의 30장 중앙값이다. 원기둥은 세움만 촬영했다.</p>
</section>
<section id="height"><div class="kicker">03　/　실물의 깊이</div><h2>중심 픽셀은 안정적이어도 깊이가 틀릴 수 있다</h2>
<p>검출 중심은 3,120장 모두 기존 추정 윗면 안에 있었다. 사람이 윗면을 표시한 육각기둥 5개 배치에서도 {int(vals(manual,'manual_top').sum())}/150장이 해당 영역 안에 있었다.
그중 흰색 육각기둥의 윗면 전체를 써도 바닥에서 잰 높이는 <b>{median(ex,'manual_rise_mm')} mm</b>였다. 촬영 지시는 대면 61 mm, 높이 50 mm였다.</p>
<div class="duo"><div><h3>332장에서 좌표가 빠진 이유</h3>
<div class="strip"><b style="width:72.29%">240장</b><em>92장</em></div>
<p>240장은 중심 5×5의 모든 픽셀이 검출 영역 밖으로 처리됐다. 나머지 92장은 이 구역의 원본 깊이가 모두 0이었다.
두 경우가 동시에 발생한 장면은 없었다.</p></div>
<div><h3>정지 물체의 반복 측정</h3><p>배치별 중앙값과의 거리로 흔들림을 측정했다. 95백분위는 화면 중심이 <b>{quant(data,'jitter_px')} px</b>, 카메라 표면점이 <b>{quant(data,'jitter_mm')} mm</b>였다.
104개 중 {sum(cover(g)==30 for g in groups.values())}개 배치는 매번 좌표가 나왔고 {sum(not cover(g) for g in groups.values())}개 배치는 한 번도 나오지 않았다.</p></div></div>
<div class="scroll"><table><thead><tr><th>색상</th><th>깊이 추출 방법</th><th>유효 장수</th><th>공칭 높이와의 평균 절대 차이 (mm)</th></tr></thead><tbody>{metric_rows}</tbody></table></div>
<p class="note">측정 방법마다 사용할 수 있는 장수가 다르다. 윤곽 안쪽은 검출 영역의 볼록 껍질에서 경계 5픽셀을 제거했다.
85백분위는 큰 값에 치우칠 수 있다. 실제 제어 설정에는 적용하지 않았다. ②와 ④의 표면점 산출은 각각 {cover(select(data,zone='2')):,}/1,560장, {cover(select(data,zone='4')):,}/1,560장이다.</p>
<h3>같은 프레임에 두 물체가 있을 때</h3>
<p>검정 육각기둥 두 개를 눕힌 장면은 60장 모두 두 표면점을 얻었다. 흰색 육각기둥과 검정 상자를 세운 장면은 75장 중 {cover(pair_w)}장에서만 두 표면점을 얻었다.
흰색 중심은 {sum(x['mask_n']=='0' for x in pair_w)}장에서 마스크가 비었고, 나머지 19장도 25픽셀 중 한 픽셀만 남았다. 빈 인쇄물 40장의 80칸에서는 물체가 검출되지 않았다.</p>
<p>인쇄물 없이 초록판에 올린 과거 40×44×70 mm 상자를 같은 설정으로 재생하면 규격 일치는 {corr(green,'predicted')}/180장이다. 배경, 바닥 기준과 노출 차이가 있는 두 배치로 현재 인쇄물 조건과 분리했다.</p></section>
<section id="sim"><div class="kicker">04　/　가상 장면</div><h2>정답을 아는 4,992개 물체로 3차원 위치 비교</h2>
<p>13종·26자세를 두 색, 두 위치에 배치하고 각 조건에 48개의 새 위치와 각도를 부여했다. 이전 가상 학습 자료 {sim['training_seeds_checked']:,}건과 난수 시드 중복이 없었다.
같은 생성기와 빈 판을 사용했고 흰색에 더 큰 깊이 편차를 넣었다. 결과는 이 모의 조건에 한정된다.</p>
<div class="scroll"><table><thead><tr><th>방법과 비교 대상</th><th>개수</th><th>중앙값 (mm)</th><th>95백분위 (mm)</th><th>최대 (mm)</th></tr></thead><tbody>{simrows}</tbody></table></div>
<p class="note">95백분위는 오차가 작은 순서로 95% 지점의 값이다. 같은 광선이 닿는 표면과 윗면 중앙은 다를 수 있다. 두 번째와 세 번째 행은 동일한 4,964개를 비교했다.
물체 중심 오차에는 잘못 분류한 경우도 포함했다. 결합 방식은 영상 모델에 형상과 치수 비교를 더한 결과다. 영상 단독 모델도 RGB와 높이 채널을 함께 받는다.</p>
<h3>두 물체를 한 번에 처리한 결과</h3>
<p>2,496쌍 중 두 표면점을 모두 얻은 경우는 {sim['both_available']:,}쌍이었다. 두 규격도 함께 맞은 경우는 {sim['both_correct_and_available']:,}쌍이었다.
윤곽으로 두 물체의 규격·세움과 누움·수직 방향 치수까지 전부 맞춘 결과는 결합 모델에서 {sim['both_size_pose_correct']:,}쌍, 영상 단독에서 {sim['both_direct_exact']:,}쌍이었다.</p>
<p>결합 모델은 가상 60×60×110 mm 상자를 66×66×70 mm로 44회 혼동했다. 이 60×60×110 mm 상자의 중심 오차 95백분위가 <b>{sim['by_key']['box6']['fit_center_mm']['p95']:.2f} mm</b>로 가장 컸다.
규격·자세·수직 치수를 맞춘 원기둥 외 {s['fit_yaw_deg']['n']:,}개에서 대칭을 고려한 평면 회전각 오차 95백분위는 {s['fit_yaw_deg']['p95']:.2f}°였다. 실물 회전각 정답은 없다.</p>
<div class="callout"><b>방식 선택</b>　실촬영 위치 교차 검증에서는 규격과 세움·누움이 동시에 맞은 장수가 결합 {both:,}장, 영상 단독 {direct_both:,}장이다.
가상 장면에서는 순서가 바뀌었다. 기존 현장 설정을 유지하고, 실제로 새로 배치한 물체를 기준으로 다음 방식을 선택한다.</div></section>
<section id="method"><div class="kicker">05　/　재현과 한계</div><h2>무엇을 검증했고 무엇이 남았나</h2>
<ul><li>촬영 위치를 바꿔 검증했다. ②를 학습한 분류기로 ④를 평가하고 반대 방향도 검사한 저장 예측을 사용했다. 실촬영 104개 배치 모두 30장 중 과반이 규격에 일치했다.
기존 자료로 모델과 규칙을 선택했으므로 개발 검증으로 해석한다. 전체 자료를 학습한 최종 후보를 같은 자료에 다시 실행한 결과는 {corr(data,'predicted'):,}/3,120장이다.</li>
<li>기존 형상 비교에서 세움·누움과 촬영 지시의 일치는 {corr(data,'geometry_posture','posture'):,}장이다. 별도 실험에서는 예측한 규격에 맞는 입체 모형을 회전시킨 뒤 관측한 실루엣과 빈 판을 이용해 물체 중심을 추정했다.
비교 표의 자세는 이 추정 결과다. 각도가 필요 없는 원기둥은 세움으로 가정했다.</li>
<li>누운 직육면체 중 단면의 두 변이 다른 32배치는 바닥에 닿은 면을 실측하지 않았다. 기존 영상 주석과 추정한 규격·높이가 일치한 경우는 {exact_side}/960장이다. 이 수치는 실측 정확도로 사용하지 않는다.
윗면 윤곽 주석은 규격과 화면으로 계산했으므로 같은 도구로 만든 예측을 검증하는 독립 기준이 될 수 없다.</li>
<li>실촬영은 정렬된 색상 영상과 원본 깊이를 사용했다. 좌표는 검출 중심의 5×5 영역에서 마스크에 포함된 양수 깊이의 중앙값을 구한 뒤 색상 카메라 좌표로 변환했다.
가상 장면은 원본 깊이 대신 0~120 mm로 양자화된 모의 높이를 사용했다. 한 픽셀이라도 있으면 산출로 집계했다. 이는 구동 허용 조건과 무관하다.</li>
<li><b>다음 실측</b>　②·④에 흰색 지름 63×높이 60 mm 원기둥과 66×66×70 mm, 60×60×110 mm 상자를 번갈아 놓는다. 바닥에 닿은 면과 중심 위치를 실측하고 각도를 기록한다. D435i와 NERO의 좌표 변환을 다시 보정한 후 별도 기준점을 비교한다. 이번 검증에서는 카메라와 로봇을 가동하지 않았다.</li></ul>
<details><summary>원본 자료와 열 이름 확인</summary><p><a href="{html.escape(csv_path.name)}" download>coordinate_frames.csv</a>　실촬영 및 비교 자료 3,650행. 한 행은 한 시각의 한 칸이다. 비어 있는 필드는 미산출 또는 해당 없음이다.</p>
<p><code>predicted</code>는 전체 자료 학습 후보의 재생 결과, <code>cross_zone</code>은 위치를 바꿔 평가한 결합 규격, <code>geometry_posture</code>는 기존 형상 비교의 자세다. <code>x_mm, y_mm, z_mm</code>는 카메라에서 본 표면점, <code>rise_mm</code>는 빈 판 대비 높이다.
<code>fit_</code> 항목은 윤곽으로 추정한 물체 중심·자세에 해당한다. <code>fit_yaw_deg</code>는 판의 가로축을 기준으로 도형 윗면 축이 돌아간 각도다. 로봇 손목 명령으로 쓸 수 없다.</p>
<p>원본 프레임은 파일명과 프레임 번호로 찾는다. 실제 두 물체 장면은 pair 또는 long, 빈 칸은 blank, 이전 바닥은 green에 해당한다.
<code>guide_mm</code>는 공칭 높이 또는 기존 옆면 추정치다. 보정에 사용한 빈 판 80장은 빈 칸 평가에서 제외했다.</p>
{''.join('<p><code>'+html.escape(str(x))+'</code></p>' for x in [MODEL,REF,RAW,base.LABELS,BASE/'face_labels.json',RUN/'evaluation/blend.npz',ARCHIVE,GREEN,csv_path,sim_path,BASE/'audit_coordinates.py',BASE/'audit_scene_centers.py'])}
<p>카메라 일련번호 {SERIAL}　·　가상 시드 {sim['seed']}　·　모델 SHA-256 <code>{sim['model_sha256']}</code></p></details>
</section></main>"""
    doc="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>13종 물체의 위치와 자세 검증</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;font:16px/1.64 "Noto Sans CJK KR","Malgun Gothic",sans-serif;background:#f3f6f8;color:#182e3f;word-break:keep-all;font-variant-numeric:tabular-nums}
header{background:#112d40;color:white;padding:38px max(5%,(100% - 1110px)/2) 65px}header p{max-width:770px;color:#d8e8ee}h1{font-size:clamp(27px,4vw,42px);margin:6px 0;letter-spacing:-.04em}h2{margin:3px 0 12px;letter-spacing:-.04em;font-size:26px}h3{font-size:18px;margin:18px 0 6px}p{margin:8px 0 15px}
a,summary{color:#066858;text-underline-offset:3px}nav{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}nav a,header .kicker{color:#81e1ce}
main{width:min(1110px,92%);margin:-36px auto 48px}.cards,.duo,.viewer{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.duo,.viewer{grid-template-columns:1fr 1fr;gap:26px}
section,.card{padding:26px;background:white;border:1px solid #d5e0e6;border-radius:14px;margin:18px 0}.card{padding:18px 16px;margin:0;color:#405865;font-size:14px}.card strong{display:block;color:#086754;font-size:29px;line-height:1.5}
small,.note,#file{display:block;font-size:13px;color:#526675}.kicker{font-size:13px;color:#087360;font-weight:bold;letter-spacing:.06em}
.scroll{overflow-x:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px;text-align:right;margin:8px 0}
th,td{border-bottom:1px solid #e2e7ed;padding:8px 10px}th{text-align:inherit;color:#385164}th:first-child{text-align:left}
thead{background:#ebf1f5}tbody tr:hover{background:#f4faf9}td small{font-size:11px}.miss{color:#a54213}.ok{color:#126a5a}
.callout{padding:14px 18px;border-left:4px solid #d87938;background:#fff5e8;color:#6a391e;margin:14px 0 0}
.pick{display:flex;gap:8px;margin-bottom:14px}button,select{font:inherit;background:white;color:#13483c;border:1px solid #89a1ad;border-radius:6px;padding:6px 12px;cursor:pointer}
button:hover{background:#eff7f6}select{min-width:0;flex:1}.photo{position:relative}img{display:block;width:100%;border-radius:10px}
#target{position:absolute;width:19px;height:19px;border:3px solid #ff6c00;border-radius:50%;box-shadow:0 0 0 2px white,0 0 4px 2px #113;transform:translate(-50%,-50%)}
#numbers div{display:flex;justify-content:space-between;gap:10px;border-bottom:1px solid #e0e8e8;padding:5px 0;font-size:14px}#numbers b{text-align:right}#bars,.strip{display:flex;gap:2px;margin:12px 0}
#bars span{height:16px;flex:1;background:#108273;border-radius:2px}#bars .miss{background:#d87335}.strip>*{color:white;text-align:center;padding:4px;font-style:normal}.strip b{background:#136d6c}.strip em{background:#a6441c;flex:1}ul{padding-left:20px}li{margin:10px 0}code,#file{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:bold}details{padding:14px;background:#f1f5f7}
@media(max-width:820px){.cards{grid-template-columns:1fr 1fr}.viewer,.duo{grid-template-columns:1fr;gap:12px}section{padding:16px}.card{padding:11px}.card strong{font-size:22px}body{font-size:15px}.kicker{letter-spacing:0}h2{font-size:22px}.scroll{font-size:12px}}
@media print{body{background:white;font-size:10pt}header{padding:16px;background:white;color:#112d40}header p,header .kicker{color:#112d40}main{width:100%;margin:0}section{padding:10px}nav,.pick button{display:none}.scroll{overflow:visible}td,th{padding:4px;font-size:8pt}tr,.viewer,.callout,.cards{break-inside:avoid}.cards{grid-template-columns:repeat(4,1fr)}.viewer,.duo{grid-template-columns:1fr 1fr}.card strong{font-size:17px}.card{font-size:10px;padding:6px}}
</style><body>"""+body+'<script>const cases='+json.dumps(bundles['rows'],ensure_ascii=False).replace('</','<\\/')+""";
const el=id=>document.getElementById(id), sel=el('choose');
cases.forEach((c,i)=>sel.add(new Option((i+1)+' / '+cases.length+'　'+c.label,i)));
function show(i){
 i=(i+cases.length)%cases.length;sel.selectedIndex=i;const c=cases[i];
 el('photo').src=c.image;el('file').textContent=c.file;
 const dot=el('target');dot.style.left=(c.u+.5)/224*100+'%';dot.style.top=(c.v+.5)/148*100+'%';
 const labels=[['규격 최다 판정',c.detected+' mm'],['규격 일치',c.hits+' / 30장'],['윤곽 추정 자세',c.pose],
 ['첫 중심 (px)',c.uv],['비교 높이',c.guide],['5×5 높이',c.depth==='없음'?c.depth:c.depth+' mm'],
 ['표면점 XYZ (mm)',c.raw],['추정한 중심 XYZ (mm)',c.fitted],['규격에서 추정한 높이',c.fitHeight+' mm']];
 el('numbers').replaceChildren(...labels.map(([label,val])=>{const row=document.createElement('div');const b=document.createElement('b');b.textContent=val;row.append(label,b);return row}));
 el('bars').replaceChildren(...c.flags.map((v,j)=>{const t=document.createElement('span');t.className=v;t.title=c.perFrame[j];return t}));
 el('counts').textContent='초록색은 표면점 산출 '+c.copied+'장, 주황색은 미산출 '+(30-c.copied)+'장이다. 검출 영역에서 제외된 경우 '+c.failures+'장, 깊이가 모두 빠진 경우 '+c.holes+'장이다.';
}
sel.onchange=()=>show(sel.selectedIndex);
el('next').onclick=()=>show(sel.selectedIndex+1);
el('prev').onclick=()=>show(sel.selectedIndex-1);
document.querySelectorAll('[data-key]').forEach(a=>a.onclick=()=>show(cases.findIndex(c=>c.key===a.dataset.key)));
show(cases.findIndex(c=>c.file==='white_hex_02.npz'));
</script></body></html>"""
    dest.write_text(doc,encoding='utf-8')
    print('rendered',dest,len(examples),'placements',len(rows),'rows')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--render',type=Path)
    p.add_argument('--sim',type=Path)
    args=p.parse_args()
    if args.render:
        if args.sim is None:
            p.error('--render needs --sim')
        render(args.csv,args.render,args.sim)
    else:
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        device='cuda' if torch.cuda.is_available() else 'cpu'
        nets=box.load_model(MODEL,device)
        print('offline',device,base.sha(MODEL),flush=True)
        rows=audit(nets,device)
        print(Counter(r['source'] for r in rows))
        write_csv(args.csv,rows)


if __name__=='__main__':
    main()
