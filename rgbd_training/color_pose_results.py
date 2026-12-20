"""Out-of-zone validation and packaging. The comparison never changes the training schedule."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os
import time
import hashlib

import numpy as np
import torch

import train_catalog as base
import check_box_sizes as boxes
import pose_targets as pose
from hour_fit import atomic_save, atomic_npz
from hour_data import REAL, read, scenes
from color_pose_train import TASKS, FOLDS, network, infer, camera_features

KST=timezone(timedelta(hours=9))
LABEL={'black':'검정 전용','white':'흰색 전용','joint':'공통 다중 작업','routed':'색상별 전용','baseline':'기존 공통'}

def when(stamp):
    return datetime.fromtimestamp(stamp,KST).strftime('%Y-%m-%d %H:%M:%S')


def routing(pixels):
    # Route by observed foreground brightness before evaluating against the recorded colour.
    return np.array([np.median(f[:,:,:3][f[:,:,4]>0])>135 if f[:,:,4].any() else False for f in pixels])


def data_for_test(d):
    if hasattr(d,'audit_indices'):
        return d.audit_indices
    test=np.r_[np.arange(REAL),np.flatnonzero(d.outer)]
    white=routing(d.pixels[test])
    assert not (d.inner[test]).any() and len(test)==4680
    d.audit_indices=(test,white)
    return d.audit_indices


def soft(logits):
    a=logits-logits.max(1,keepdims=True)
    p=np.exp(a)
    return p/p.sum(1,keepdims=True)


def parts(raw):
    return np.c_[soft(raw[:,:13]),soft(raw[:,13:16]),soft(raw[:,16:18]),raw[:,18:]]


def model_outputs(d,root,task,zone,rounds,folder):
    test,white=data_for_test(d)
    # Each zone-specific model is evaluated on the opposite real zone.
    take=d.zone_all[test]!=zone if zone else test>=REAL
    take &= test<REAL if zone else test>=REAL
    if task!='joint':
        take &= white==(task=='white')
    ids=test[take]
    if zone:
        assert (d.zone_all[ids]!=zone).all() and d.real[ids].all()
    else:
        assert d.outer[ids].all()
    outputs=[]
    states=[]
    model=network().eval()
    for r in rounds:
        name=f'r{r:02d}_{task}_z{zone}'
        path=root/'models'/(name+'.pt')
        cache=folder/(name+'.npz')
        ck=torch.load(path,weights_only=True,map_location='cpu')
        assert ck['reference']==base.sha(base.REF) and ck['keys']==base.KEYS and ck['score']['model']==name
        if not zone:
            states.append(ck['state'])
        key=base.sha(path)
        if cache.exists():
            with np.load(cache,allow_pickle=False) as p:
                assert np.array_equal(p['ids'],ids) and str(p['key'])==key
                values=p['values']
        else:
            model.load_state_dict(ck['state'],strict=True)
            values=parts(infer(model,d,ids).numpy())
            assert np.isfinite(values).all()
            atomic_npz(cache,values=values,ids=ids,key=key)
        outputs.append(values)
    return take,np.mean(outputs,axis=0),states


def pack(root,task,states,rounds,export):
    if not states:
        return
    path=export/(task+'.pt')
    payload=dict(task=task,version=1,states=states,keys=base.KEYS,rounds=list(rounds),
                 camera=base.SERIAL,reference=base.sha(base.REF),catalogue=base.CAT,
                 color_rule='median RGB on the detected component > 135 for white',
                 output='13 catalogue, 3 shape, 2 pose, 5 geometry. Use pose_targets.decode on final 5.')
    atomic_save(path,payload)
    test=torch.load(path,weights_only=True,map_location='cpu')
    assert len(test['states'])==len(states)
    network('cpu').load_state_dict(test['states'][-1],strict=True)


class OfflineModels:
    """Load exported weights for RGB-D crops prepared with the printed sheet calibration."""
    def __init__(self,folder,device='cpu'):
        self.device=device
        self.models={}
        for name in TASKS:
            obj=torch.load(Path(folder)/(name+'.pt'),weights_only=True,map_location='cpu')
            if (obj['keys']!=base.KEYS or obj['reference']!=base.sha(base.REF)
                    or obj['camera']!=base.SERIAL or obj['task']!=name or not obj['states']):
                raise ValueError('Model, catalogue or camera reference mismatch')
            self.models[name]=[]
            for weights in obj['states']:
                net=network(device)
                net.load_state_dict(weights,strict=True)
                self.models[name].append(net.eval())

    @torch.inference_mode()
    def predict(self,frames,zones):
        """Return both classifiers, including 3D centre estimates. Empty zones yield None."""
        if not frames or len(frames)!=len(zones) or any(z not in (2,4) for z in zones):
            raise ValueError('Supply a nonempty RGB-D crop list with one zone (2 or 4) per crop.')
        x,xy,ok=base.preprocess([boxes.lighting(f[:,:,:4],z)[0] for f,z in zip(frames,zones)],zones)
        chosen=routing(x)
        rays=camera_features(xy,zones)
        fused={key:[None]*len(x) for key in ('routed','joint')}
        for task,nets in self.models.items():
            ids=np.flatnonzero(ok if task=='joint' else ok & (chosen==(task=='white')))
            for i in range(0,len(ids),104):
                sel=ids[i:i+104]
                batch=base.view(*base.tensor_data(x[sel],xy[sel],self.device))
                uv=torch.as_tensor(rays[sel],device=self.device)
                pred=np.mean([parts(net(batch,uv).float().cpu().numpy()) for net in nets],axis=0)
                keys=np.array(base.KEYS)[pred[:,:13].argmax(1)]
                sides=pred[:,16:18].argmax(1).astype(bool)
                result=pose.decode(pred[:,18:],xy[sel],np.asarray(zones)[sel],keys,sides)
                for j,k in enumerate(sel):
                    angle=result['yaw_deg'][j]
                    fused['joint' if task=='joint' else 'routed'][k]=dict(zone=int(zones[k]),
                        color='white' if chosen[k] else 'black', key=str(keys[j]),
                        dimensions=base.CAT[keys[j]], side=bool(sides[j]),
                        center_mm=result['center_mm'][j].tolist(),height_mm=float(result['height_mm'][j]),
                        yaw_deg=float(angle) if np.isfinite(angle) else None)
        return fused


def archive_test(export):
    from validate_catalog import batches_archive
    models=OfflineModels(export,'cuda')
    archives={name:frames for name,_,frames in batches_archive()}
    report={}
    for name in ['blank','pair','long']:
        count=len(archives[name+'_2'])
        frames=[archives[name+'_'+str(z)][i] for i in range(count) for z in (2,4)]
        result=models.predict(frames,[2,4]*count)
        for branch,rows in result.items():
            for r in rows:
                if r:
                    assert np.isfinite(r['center_mm']).all() and np.isfinite(r['height_mm'])
            expected=['H','B'] if name=='pair' else ['H','H']
            report.setdefault(branch,{})[name]=dict(pairs=count,detected=sum(v is not None for v in rows),
                family_hits=sum(int(row is not None and base.FAMILIES[row['key']]==expected[i%2])
                                for i,row in enumerate(rows)) if name!='blank' else None,
                first=rows[:2])
    return report

def distributions(d,root,rounds,export):
    folder=root/'predictions'
    folder.mkdir(exist_ok=True)
    test,white=data_for_test(d)
    raw={b:np.zeros((len(test),18+pose.WIDTH),'f') for b in ['joint','routed']}
    counts={b:np.zeros(len(test),'i') for b in raw}
    for task in TASKS:
        label='joint' if task=='joint' else 'routed'
        for z in FOLDS:
            take,avg,states=model_outputs(d,root,task,z,rounds,folder)
            raw[label][take]=avg
            counts[label][take]+=1
            if not z:
                pack(root,task,states,rounds,export)
    for c in counts.values():
        assert np.all(c==1)
    return raw


def real_controls(d):
    source=base.BASE/'runs/scene_hour/evaluation/blend.npz'
    assert base.sha(source)==read(source.with_suffix('.json'))['predictions_sha256']
    with np.load(source,allow_pickle=False) as f:
        assert np.array_equal(f['truth'],d.truth)
        direct,combined=f['direct'],f['combined']
    with np.load(boxes.ROOT/'replay.npz',allow_pickle=False) as a, np.load(
            base.OUT/'predictions.npz',allow_pickle=False) as b:
        evidence=(b['projection'],a['zone_prob'],a['rect'],a['cost'])
    assert np.array_equal(boxes.merge(direct,*evidence)['combined'],combined)
    return direct,combined,evidence


def report_card(d,truth,pred,combined,side,raw,ids,targets):
    matches=truth==pred
    ok=truth==combined
    real=len(ids)==REAL and np.array_equal(ids,np.arange(REAL))
    out=dict(n=len(ids),direct=int(matches.sum()),combined=int(ok.sum()) if real else None)
    if real:
        out['majority']=int((matches.reshape(-1,30).sum(1)>=16).sum())
        out['combined_majority']=int((ok.reshape(-1,30).sum(1)>=16).sum())
    if raw is not None:
        out['pose']=int((side==d.target[ids,2]).sum())
        out['direct_pose']=int(((side==d.target[ids,2]) & matches).sum())
        out['geometry']=pose.metrics(raw[:,18:],targets[ids])
    out['breakdown']={}
    for field,groups in [('color',{'black':~d.color[ids],'white':d.color[ids]}),
                         ('zone',{str(j):d.zone_all[ids]==j for j in [2,4]}),
                         ('key',{k:truth==k for k in base.KEYS})]:
        out['breakdown'][field]={}
        for k,sel in groups.items():
            stat=dict(n=int(sel.sum()),direct=int(matches[sel].sum()),combined=int(ok[sel].sum()) if real else None)
            if raw is not None:
                stat['pose']=int((side[sel]==d.target[ids[sel],2]).sum())
                if field=='color':
                    stat['geometry']=pose.metrics(raw[sel,18:],targets[ids[sel]])
            out['breakdown'][field][k]=stat
    return out


def compare(d,targets,root,outputs):
    indices,white=data_for_test(d)
    real=indices[:REAL]
    sim=indices[REAL:]
    old,merge,evidence=real_controls(d)
    result=dict(real={},sim={},routing_real=int((white[:REAL]==d.color[real]).sum()),
                routing_sim=int((white[REAL:]==d.color[sim]).sum()))
    result['real']['baseline']=report_card(d,d.truth,old,merge,None,None,real,targets)
    for branch,values in outputs.items():
        assert values.shape==(len(indices),18+pose.WIDTH)
        direct=d.keys[values[:,:13].argmax(1)]
        side=values[:,16:18].argmax(1)
        combined=boxes.merge(direct[:REAL],*evidence)['combined']
        result['real'][branch]=report_card(d,d.truth,direct[:REAL],combined,side[:REAL],
                                             values[:REAL],real,targets)
        result['sim'][branch]=report_card(d,d.keys[d.target[sim,0]],direct[REAL:],direct[REAL:],
                                            side[REAL:],values[REAL:],sim,targets)
    return result


def percent(num,total):
    return f'{num:,}/{total:,} ({100*num/total:.2f}%)'


def render_report(report,root,cfg,result,done):
    real,sim=result['real'],result['sim']
    lines=['# 13종 물체의 색상별·다중 작업 학습 비교','',
           ('학습 종료' if done else '학습 중간 결과')+' · 한국시간 '+result['updated']+'  ',
           '실행 구간 '+when(cfg['start'])+' ~ '+when(cfg['end'])+' · 총 2시간 이내  ',
           f"비교를 마친 묶음 {result['rounds']}개 · 총 {result['epochs']}회차 · 과적합 의심 신호 {result['warnings']}회",'',
           '검정·흰색 전용 모델은 검출 영역의 밝기로 선택한다. 공통 다중 작업 모델은 두 색을 함께 학습했다. 세 모델은 규격 13종, 도형 계열, 세움과 누움, 중심, 높이, 회전각을 출력한다.',
           '기존 모델과 현장 프로그램은 유지했다. 평가 기록에는 자동으로 로봇을 움직일 수 있는 명령이 없다.','',
           '## 실촬영 104개 배치 · 3,120장','',
           '②로 학습한 별도 모델을 ④에서 검증하고 반대로도 비교했다. 같은 자리에 놓인 연속 30장은 한 묶음이다. 이전에도 사용한 개발 자료이므로 새 실물에 대한 최종 정확도는 미확정이다.',
           '영상 단독은 RGB와 깊이 기반 높이, 검출 마스크를 사용한다. 결합은 동일한 기존 형상 규칙과 상자 판정기를 더한 결과다. 규격·자세는 영상 단독 기준이다.','',
           '| 방식 | 영상 단독 | 결합 | 결합 과반 일치 배치 | 규격·자세 동시 일치 |',
           '|---|---:|---:|---:|---:|']
    for key in ['baseline','routed','joint']:
        a=real[key]
        sides=percent(a['direct_pose'],a['n']) if key!='baseline' else '비교 제외'
        lines.append(f"| {LABEL[key]} | {percent(a['direct'],a['n'])} | {percent(a['combined'],a['n'])} | {a['combined_majority']}/104 | {sides} |")
    lines+=['',f"밝기 기준 색상 일치 {result['routing_real']:,}/3,120장. 전용 모델 선택에 정답 색상은 사용하지 않았다.",'',
            '| 색상 | 방식 | 영상 단독 | 결합 | 공칭 높이 평균 절대 차이 |',
            '|---|---|---:|---:|---:|']
    for color in ['black','white']:
        for key in ['routed','joint']:
            a=real[key]['breakdown']['color'][color]
            h=a['geometry']['real_nominal_height_mm']
            lines.append(f"| {LABEL[color].split()[0]} | {LABEL[key]} | {percent(a['direct'],a['n'])} | {percent(a['combined'],a['n'])} | {h['mean']:.2f} mm ({h['n']:,}장) |")
    lines+=['','실물 높이는 촬영 지시에서 수직 치수가 명확한 72개 배치에서 공칭값과 비교했다. 실측 XYZ와 회전각 정답은 없어서 실물 정확도에 포함하지 않았다.','',
            '## 가상 검증 · 학습과 회차 선택에서 제외한 1,560장','',
            '| 방식 | 규격 | 세움·누움 | 중심 오차 중앙값 | 중심 오차 95백분위 | 높이 평균 절대 오차 | 회전각 중앙값 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for key in ['routed','joint']:
        a=sim[key]
        g=a['geometry']
        lines.append(f"| {LABEL[key]} | {percent(a['direct'],a['n'])} | {percent(a['pose'],a['n'])} | {g['center_mm']['median']:.2f} mm | {g['center_mm']['p95']:.2f} mm | {g['height_mm']['mean']:.2f} mm | {g['yaw_deg']['median']:.2f}° |")
    lines+=['','중심은 색상 카메라 기준 3차원 물체 중심이다. 회전각은 원기둥을 제외하고 실제 도형의 대칭 차수를 적용한 회귀 오차다. 가상 자료와 실제 파지 성능은 별도로 확인한다.','',
            '## 규격별 실촬영 결과','',
            '| 규격 (mm) | 기존 영상 단독 | 색상별 영상 단독 | 공통 영상 단독 | 색상별 결합 | 공통 결합 |',
            '|---|---:|---:|---:|---:|---:|']
    for k in base.KEYS:
        fields=[real[b]['breakdown']['key'][k] for b in ['baseline','routed','joint']]
        cells=[f"{a['direct']}/{a['n']}" for a in fields]+[f"{a['combined']}/{a['n']}" for a in fields[1:]]
        lines.append('| '+base.CAT[k]+' | '+' | '.join(cells)+' |')
    lines+=['','## 학습 조건과 한계','',
            '- 실촬영 3,120장, 가상 99,840장을 확인했다. 가상 1,560장은 회차 선택, 별도의 1,560장은 결과 확인용으로 고정했다. 각 가상 물체 쌍이 다른 구간으로 나뉘지 않는다.',
            '- 각 모델의 가중치는 검증용 규격 손실과 가상 중심·각도 오차를 함께 계산해서 골랐다. 연속 세 회차 개선이 없으면 해당 모델을 멈추고 다음 학습으로 넘어간다.',
            '- 과적합 의심은 실촬영 학습 손실이 낮아질 때 가상 검증 손실이 직전보다 0.01 넘게 커진 횟수다. 자료 차이의 영향도 있어 단독으로 과적합을 확정할 수 없다.',
            '- 같은 구성을 모두 마친 묶음에 같은 비중을 줬다. 시간 제한 때 남은 일부 모델은 중간 기록에만 포함했다. 실촬영 교차 비교 성적은 다음 학습 방식이나 회차 선택에 쓰지 않았다.',
            '- 원본 카메라와 검출 중심을 유지한 화면에만 회귀 정답을 적용했다. 회전과 좌우 반전이 들어간 증강 화면은 분류 학습에만 사용했다.',
            '- 다음은 새 실물 배치에서 색상별 깊이와 자세를 검증하고, NERO와 D435i의 좌표계를 독립 실측점으로 대조하는 일이다.','',
            '## 결과 파일','']
    for filename,why in [('exports/black.pt','검정 전용'),('exports/white.pt','흰색 전용'),('exports/joint.pt','공통 다중 작업'),
                         ('results.json','세부 지표'),('history.json','회차별 과적합 검사'),('training.log','실행 경과')]:
        path=root/filename
        lines.append(f'- [{path.name}](<{path}>) · `{path}` · {why}')
    lines+=['','기존 모델 SHA-256　`'+cfg['baseline']+'`','']
    tmp=report.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines))
    os.replace(tmp,report)


def evaluate(d,targets,root,report,cfg,history,round_id,update,done):
    complete=[]
    for step in range(round_id+1):
        if all((root/'models'/f'r{step:02d}_{task}_z{zone}.pt').is_file()
               for task in TASKS for zone in FOLDS):
            complete.append(step)
    assert complete
    update('최종 결과 검증' if done else '위치 교차 검증',epochs=len(history),
           summary=f'검정·흰색·공통 {len(complete)}개 묶음 대조')
    export=root/'exports'
    export.mkdir(exist_ok=True)
    outputs=distributions(d,root,complete,export)
    result=compare(d,targets,root,outputs)
    result["archive"]=archive_test(export)
    result.update(rounds=len(complete),epochs=len(history),warnings=sum(int(r['warning']) for r in history),
                  updated=when(time.time()),final=done,sha256={p.name:base.sha(p) for p in export.glob('*.pt')})
    indices,route=data_for_test(d)
    atomic_npz(root/'validation.npz',ids=indices,white=route,labels=d.target[indices],**outputs)
    a,b=result['real']['routed'],result['real']['joint']
    result['summary']=f"실촬영 규격 3,120장 중 색상별 {a['direct']:,}장, 공통 {b['direct']:,}장 일치"
    scenes.write(root/'results.json',result)
    render_report(report,root,cfg,result,done)
    update('결과 저장 완료',epochs=len(history),summary=result['summary'])
    return dict(summary=result['summary'],rounds=len(complete),epochs=len(history),models=result['sha256'])
