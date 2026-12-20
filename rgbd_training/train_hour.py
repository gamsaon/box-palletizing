"""Train 13 sizes after the 1-hour capture. Keep field parameters and models untouched."""
import math
from pathlib import Path
import time

import cv2
import torch
import numpy as np

from auto_box_training import pack
import check_box_sizes as check
import train_catalog as base
import hour_data, hour_fit, hour_eval
from hour_data import Dataset, scenes, read, PREVIOUS, REAL, zone_split, inner_split
from hour_fit import RECIPES, Trainer, BudgetReached
from hour_eval import Comparison, archive
from hour_report import Monitor, stamp, NAMES

LIMIT=8*3600
OUTER_SEEDS=list(base.SEEDS)
# Fit both inner halves before scoring a recipe. Never let the opposite zone
# determine the recipe or training length for the nested comparison.
TRIALS=['balanced','sensor','detail','regular','contrast']


def plan(root,records,cfg,smoke):
    sources=[Path(x.__file__) for x in [hour_data,hour_fit,hour_eval,check,base]]
    sources += [Path(__file__),base.OUT/'manifest.json',scenes.ROOT/'data/manifest.json',
                PREVIOUS/'long_3.npz',PREVIOUS/'box_catalog.pt',check.ROOT/'replay.npz',
                base.OUT/'predictions.npz',base.BASE/'runs/angle_audit/plan.json',
                root/'settings.json',root/'records.json']
    config=dict(sources={str(p.resolve()):scenes.sha(p) for p in sources},
        seeds=OUTER_SEEDS if not smoke else OUTER_SEEDS[:1],smoke=smoke,
        goal=dict(min_direct=2917,min_combined=3114),limit_seconds=LIMIT,
        recipes=RECIPES,order=TRIALS,patience=hour_fit.PATIENCE,classes=base.KEYS,
        input_count=REAL+hour_data.PRIOR+104*len(records),reference=cfg['reference'],
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        scope='Offline development. Only the inner searches choose epochs. No field model changes.')
    path=root/'plan.json'
    if path.exists(): assert read(path)==config, 'Training plan or inputs changed'
    else: scenes.write(path,config)
    return scenes.sha(path),config


def inner_experiment(t,m,z,name):
    reports=[]
    for side in (0,1):
        ids,held=inner_split(t.d.rows,z,side)
        a=t.fit(f'inner_{z}_{name}_{side}',name,8317+side,ids,held)
        reports.append(a)
    records=[r['score']['val'] for r in reports]
    assert sum(v['n'] for v in records)==1560
    result=dict(zone=z,name=name,correct=sum(v['correct'] for v in records),
                nll=sum(v['nll'] for v in records)/2,epochs=[r['best'] for r in reports],
                warnings=sum(r['warnings'] for r in reports))
    m.s['inner'].append(result)
    m.refresh(f'내부 검증 · 위치 {z} · {NAMES[name]} · {result["correct"]}/1,560')
    return result


def tune(t,m):
    # The decision for zone 2 uses zone 2 alone, and vice versa. Aggregate
    # scores are consulted only in the subsequent, explicitly labelled comparison.
    result={2:{},4:{}}
    reasons={}
    for z in (2,4):
        best=-1
        stale=0
        for recipe in (TRIALS[:2] if t.smoke else TRIALS):
            if result[z] and t.remaining()<7200 and not t.smoke:
                reasons[str(z)]='time_reserve'
                break
            item=inner_experiment(t,m,z,recipe)
            result[z][recipe]=item
            if item['correct']>best:
                best=item['correct']
                stale=0
            else:
                stale+=1
            if stale>=2 or best==1560:
                reasons[str(z)]='plateau' if best<1560 else 'perfect'
                break
        reasons.setdefault(str(z),'profiles_evaluated')
    m.s['tuning_stop']=reasons
    return result


def duration(item):
    return int(math.ceil(float(np.median(item['epochs']))))


def rank_choices(zones):
    nested={}
    for z in (2,4):
        selected=max(zones[z].values(),key=lambda x:(x['correct'],-x['nll']))
        nested[z]=(selected['name'],duration(selected))
    common=[k for k in TRIALS if k in zones[2] and k in zones[4]]
    configs={}
    for k in common:
        a,b=zones[2][k],zones[4][k]
        configs[k]=dict(correct=a['correct']+b['correct'],nll=(a['nll']+b['nll'])/2,
                        epochs=duration(dict(epochs=a['epochs']+b['epochs'])),
                        zones={z:(k,duration(zones[z][k])) for z in (2,4)})
    order=sorted(common,key=lambda k:(-configs[k]['correct'],configs[k]['nll']))
    assert order
    # Predeclare one equal-weight ensemble using only the two highest-ranked
    # internal profiles. No sweep over fusion weights or test labels.
    if len(order)>=2:
        pair=order[:2]
        configs['blend']=dict(epochs={k:configs[k]['epochs'] for k in pair},
             zones={z:('blend',{k:configs[k]['zones'][z][1] for k in pair}) for z in (2,4)})
        order.insert(2,'blend')
    return nested,configs,order


def select(t,m,compare,zones,seeds):
    nested,plans,order=rank_choices(zones)
    m.s['choice_plan']=dict(nested=nested,common=plans,order=order)
    m.refresh('평가 순서 고정 · 반대 위치 실촬영 검증 준비')
    scores=m.s['comparisons']
    scores['nested'],_=compare.zones('nested',nested,seeds)
    m.refresh('위치별 내부 선택 · 반대 위치 평가 완료')
    best=best_members=None
    stale=0
    stop='고정한 공통 조건을 모두 비교했다.'
    for recipe in order:
        if best and t.remaining()<5400 and not t.smoke:
            stop='전체 학습과 저장 검증을 위한 시간을 남겼다.'
            break
        v,members=compare.zones(recipe,plans[recipe]['zones'],seeds)
        scores[recipe]=v
        m.refresh(f'실촬영 위치 교차 · {NAMES[recipe]} · 영상 {v["direct"]}/3,120 · 결합 {v["combined"]}/3,120')
        def rank(r):
            # Respect the combined accuracy floor. Failed proposals never
            # replace the old candidate even when their direct score is higher.
            return (r['qualified'],r['combined']>=3114,r['direct'],r['combined'],r['majority'])
        if best is None or rank(v)>rank(best):
            best,best_members=v,members
            stale=0
        else:
            stale+=1
        if stale>=2 or (best['direct']==REAL and best['combined']>=3114):
            stop='공통 조건 두 개가 연속으로 개선되지 않았다.' if stale>=2 else '영상 단독 전부 정답과 결합 유지 조건에 도달했다.'
            break
    m.s.update(choice=best,members=best_members,selection_stop=stop)
    m.refresh('공통 조건 선택 · '+NAMES[best['name']])
    return best['name'],plans[best['name']]['epochs'],best_members


def full_fit(t,m,compare,profile,epochs,seeds):
    root=t.d.root
    all_rows=list(range(104))
    names=compare.fit_models('all',profile,epochs,seeds,all_rows)
    broad=compare.models(names,all_rows,[])
    assert all(t.state(n)['summary']['score']['coverage']==t.d.n for n in names)
    previous=PREVIOUS/'box_catalog.pt'
    expert=check.load_model(previous,'cuda')[1]
    meta=dict(plan=t.plan_hash,recipe=profile,epochs=epochs,seeds=seeds,inputs=t.d.n,
              training_only=True,expert_source=scenes.sha(previous))
    path=pack(root,broad,expert,meta)
    reload=check.load_model(path,'cuda')
    samples=t.d.pixels[:REAL:30]
    zones=[r['zone'] for r in t.d.rows]
    orig=check.predict((broad,expert),samples,zones,'cuda')
    replay=check.predict(reload,samples,zones,'cuda')
    assert all(np.array_equal(orig[k],replay[k]) for k in ('direct','combined'))
    previous_hash=read(PREVIOUS/'progress.json')['result']
    assert scenes.sha(previous)==previous_hash
    m.s.update(result=scenes.sha(path),final_models=names,full_epochs=epochs,restored=len(samples))
    m.refresh('전체 학습과 후보 복원 · 104개 배치 일치')
    checks=archive(reload)
    scenes.write(compare.eval_dir/'archive.json',checks)
    m.s['diagnostics']['archive']=dict(blank=sum(v['combined']['correct'] for v in checks.values() if v['truth_family']=='-'),
                                     family=sum(v['combined']['correct'] for v in checks.values() if v['truth_family']!='-'))
    m.refresh('별도 인쇄물 영상 350장 확인 완료')


def experiments(root,cfg,records,monitor,smoke):
    m=monitor
    marker,config=plan(root,records,cfg,smoke)
    def progress(i,n):
        stage='파일·라벨·중복 검증' if n>0 else 'RGB와 깊이 입력 준비'
        m.refresh(f'{stage} · {i}/{abs(n)}묶음')
    d=Dataset(root,cfg,records,progress)
    assert d.n==config['input_count']
    m.s['quality']=d.quality
    m.refresh(f'입력 {d.n:,}개 검사 완료')
    t=Trainer(d,root/'models',marker,m.s['deadline'],m.notify,smoke)
    comparison=Comparison(t)
    m.s['comparisons']['baseline']=comparison.baseline
    m.s['fusion_bound']=comparison.bound
    m.refresh('이전 후보의 실촬영 3,120장 판정 재집계 완료')
    seeds=config['seeds']
    zones=tune(t,m)
    recipe,epochs,members=select(t,m,comparison,zones,seeds)
    synth,gaps=comparison.synthetic_check(members)
    assert gaps['new']['held']['correct']==m.s['choice']['direct']
    m.s['diagnostics'].update(synthetic=synth,gap=gaps)
    m.refresh('학습에서 제외한 무작위 합성 배치에서 이전 모델과 비교 완료')
    full_fit(t,m,comparison,recipe,epochs,seeds)
    m.s['diagnostics']['perturb']=comparison.perturbations(members)
    m.refresh('같은 실촬영에 회전·깊이·밝기 변화 7조건 확인')
    # Fixed protocol. These diagnostics never choose a model or an epoch.
    # Respect the same maximum budget, including the diagnostic fits.
    extra=[]
    cost=2 if recipe=='blend' else 1
    if t.remaining()>1800*cost or smoke:
        m.s['diagnostics']['color']=comparison.colour_test(recipe,epochs,seeds)
        m.refresh('실촬영 검정·흰색 분리 검증 완료')
    else:extra.append('색상')
    if t.remaining()>2700*cost or smoke:
        m.s['diagnostics']['angle']=comparison.angle_test(recipe,epochs,seeds)
        m.refresh('실촬영 상자 3개 각도 구간 분리 검증 완료')
    else:extra.append('각도')
    m.s['stop']=m.s['selection_stop']+(' 시간 상한에 따라 '+', '.join(extra)+' 검증은 생략했다.' if extra else ' 추가 검증은 후보 선택에 사용하지 않았다.')


def train(root,cfg,records,train_start,update,smoke=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    deadline=train_start+LIMIT
    m=Monitor(root,deadline,update,smoke)
    m.s.update(started=stamp(train_start),started_ts=train_start)
    if time.time()>=deadline:
        update('학습 시간 상한 도달',['추가 학습을 실행하지 않았다. 저장한 자료와 마지막 중간 결과는 유지했다.'])
        return
    m.refresh('데이터 검사 시작')
    try:
        experiments(root,cfg,records,m,smoke)
    except BudgetReached:
        m.s['stop']='수집 이후 8시간 상한에 도달해 추가 학습을 종료했다.'
        if 'result' not in m.s:
            m.refresh('학습 시간 상한 도달 · 마지막 중간 모델 유지')
            return
    m.s.update(elapsed=round(time.time()-train_start,2),gpu_peak_mib=torch.cuda.max_memory_allocated()//2**20)
    assert m.s['result']==scenes.sha(root/'box_catalog.pt')
    m.refresh('학습·검증 종료 · 현장 모델 유지')
    scenes.write(root/'complete.json',dict(sha256=m.s['result'],time=stamp(),accepted=m.s['choice']['qualified'],
                                          elapsed=m.s['elapsed'],source=scenes.sha(root/'plan.json'),
                                          campaign=scenes.sha(root/'campaign.json')))
