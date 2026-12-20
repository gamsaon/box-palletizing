"""Generate, check and train the printed-sheet RGB-D classifier offline.

No deployment. Fixed zone splits for real data. Shuffled renderings can use
both blank sheets but never read an object image from a real test zone.
"""
import argparse, os, time, sys, json, fcntl, subprocess
from pathlib import Path
import cv2, torch, numpy as np
import collect_scenes as data
import verify_scenes as verify
import train_catalog as base
import check_box_sizes as check
from angle_audit import samples, cached, load_run, read
from auto_box_training import pack,atomic_text
from validate_catalog import summary

ROOT=data.ROOT
OUT=ROOT/'training'
REPORT = OUT / 'supply_scene_training.md'
SERVICE='pallet-scene-training'
GROUPS=('simulation','mixed','equal','long')
LABELS=dict(real='실촬영 기본',simulation='가상 전용',mixed='전체 합성 혼합',equal='같은 수 혼합',long='전체 합성 장기 혼합')
SEEDS=base.SEEDS
TOTAL=(1+2*(len(GROUPS)-1)+1)*len(SEEDS)

def report(info,stage):
    info.update(updated=time.strftime('%Y-%m-%d %H:%M:%S'),stage=stage)
    data.write(OUT/'progress.json',info)
    lines=['# 가상 투입구 데이터와 13종 GPU 학습','',f'**{stage}**　·　{info["updated"]} KST','',
        f'저장 모델 {len(info["saved"])} / {TOTAL}개. 기본 비교용 이전 모델은 개수에서 제외했다.','',
        '## 자동 수집 조건','',
        '카메라가 바라보는 두 칸을 한 장면으로 묶었다. 실제 D435i의 보정값과 빈 무늬 바닥을 쓰고 ②·④에 각각 한 물체를 배치했다. 물체가 칸에 들어오는 범위에서 접촉 중심과 0~360° 회전각을 무작위로 정했다. 두 칸은 같은 광원 조건을 쓴다. 재질, 그림자, 밝기와 깊이 오차는 모사한 값이다.','',
        '직육면체 6종은 16자세, 원기둥 4종은 세움, 육각기둥 3종은 세움과 누움이다. 26자세 × 2색 × 2칸 × 60번으로 총 6,240개다. 세부 형상과 인쇄물, 배경 주변부는 실물과 차이가 있다. 태그·그리퍼·다른 물체의 가림은 포함하지 않았다.','',
        '## 실촬영 규격 판정','',
        '실촬영분을 섞을 때는 ②로 학습해 ④를 시험하고 반대 방향으로도 진행한다. 같은 배치의 연속 30장은 함께 처리했다. 양쪽의 빈 인쇄물 사진과 카메라 보정은 모든 가상 장면에 사용했다. 가상 전용 모델의 영상 단독 열은 실촬영 물체를 학습에 넣지 않았다.','',
        '표의 영상 단독은 13종 영상 모델만 쓴 결과다. 결합은 기존 위치별 상자 전용 모델과 원근 규칙을 더한 참고치다. 보정 규칙과 모델 선택에 이 자료를 살펴봤으므로 독립 실물 정확도라고 해석하지 않는다.','',
        '| 방법 | 초기값 수 | 영상 단독 13종 | 영상 단독 상자 | 원기둥 | 육각기둥 | 결합 13종 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in ('real',)+GROUPS:
        if method not in info['eval']:continue
        rec=info['eval'][method];s=rec['stats']
        lines.append(f'| {LABELS[method]} | {rec["n"]} | {s["direct"]}/3120 | {s["B"]}/1920 | {s["C"]}/480 | {s["H"]}/720 | {s["combined"]}/3120 |')
    if not info['eval']:lines.append('| 평가 준비 중 | — | — | — | — | — | — |')
    lines+=['','초기값이 1개인 행은 중간 비교다. 학습 길이는 기본·가상 전용·전체 합성 혼합·같은 수 혼합이 3,000단계, 장기 혼합이 6,000단계다. 규격별로 같은 수를 추출했다. 전체 합성 혼합은 각 위치의 실촬영 1,560개와 합성 6,240개를 쓰고 같은 수 혼합은 실촬영과 합성을 각 1,560개씩 쓴다. 정답 마스크나 이상적인 높이는 입력하지 않는다.','',
          '최종 후보는 혼합 방식 중 영상 단독으로 13종 실촬영 배치를 과반으로 가장 많이 맞힌 방식을 우선한다. 동률이면 전체 정답 수와 상자 정답 수를 비교한다. 최종 후보는 전체 실촬영 자료를 포함해 별도로 학습한다. 현장 설정을 바꾸지 않는다.']
    if 'winner' in info:lines+=['',f'선택한 혼합 방식은 **{LABELS[info["winner"]]}**이다.']
    if 'result' in info:lines+=['',f'box_catalog.pt · `{OUT}/box_catalog.pt` · 전체 학습 후보. 불러오기와 104개 예측 복원 확인 완료.']
    lines+=['','## 재현과 진행 확인','',
        f'train_scenes.py · `{Path(__file__).resolve()}` · 자동 생성과 품질 확인, 학습 및 평가.','',
        f'training.log · `{OUT}/training.log` · 세부 학습 이력.','',
        '```bash',f'cd "{base.BASE.parent}"','# 학습에 사용한 Python 환경을 활성화하세요.',
        f'systemctl --user status {SERVICE}.service',f'tail -f "{OUT}/training.log"','```',
        '',f'꼭 중단해야 할 때는 `systemctl --user stop {SERVICE}.service`를 사용한다. 중단한 뒤 `python -B rgbd_training/train_scenes.py --start`로 다시 시작하면 저장된 모델을 확인하고 빠진 항목을 실행한다.','']
    atomic_text(REPORT,'\n'.join(lines))
    print(info['updated'],len(info['saved']),stage,flush=True)

def tensors_for_sim(manifest):
    blocks=[];x=[];xy=[]
    for r in manifest['rows']:
        path=ROOT/'data'/r['file']
        with np.load(path,allow_pickle=False) as f:
            # Do not load ground-truth masks, angles, centroids or heights.
            a=f['frames']
        assert a.shape==(60,148,224,4)
        pixels,centers,ok=base.preprocess(a,[r['zone']]*len(a))
        assert ok.all()
        for j in range(2):
            blocks.append(dict(r,half=j))
            x.append(pixels[30*j:30*j+30]);xy.append(centers[30*j:30*j+30])
    return blocks,np.concatenate(x),np.concatenate(xy)

def training_ids(rows,extra,method,z):
    ids=[i for i,r in enumerate(rows) if not z or r['zone']==z]
    if method=='simulation':ids=[]
    for i,r in enumerate(extra):
        if method=='equal' and (r['half']!=0 or (z and r['zone']!=z)):continue
        ids.append(i+len(rows))
    return ids

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    lock=(OUT/'training.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    manifest=data.build(ROOT/'data',60,20261217,3)
    quality=ROOT/'quality.json'
    qa=read(quality) if quality.exists() else verify.verify(ROOT)
    assert qa['verified_source']==base.sha(ROOT/'data/manifest.json')
    assert qa['frames']==qa['unique']==qa['regions']==6240 and qa['poses']==26
    assert set(qa['counts'])==set(base.KEYS)
    ck=OUT/'models';ck.mkdir(exist_ok=True)
    config=OUT/'plan.json'
    settings=dict(seeds=SEEDS,groups=list(GROUPS),total=TOTAL,camera=base.sha(base.REF),
          files={str(f):base.sha(f) for f in [Path(__file__),Path(base.__file__),Path(check.__file__),
          Path(verify.__file__),base.OUT/'manifest.json',ROOT/'data/manifest.json',quality,
          check.ROOT/'replay.npz',check.ROOT/'box_catalog.pt']})
    if config.exists():assert read(config)==settings
    else:data.write(config,settings)
    state=read(OUT/'progress.json') if (OUT/'progress.json').exists() else dict(saved=[],eval={})
    if 'result' in state:
        assert base.sha(OUT/'box_catalog.pt')==state['result']
        return
    report(state,'실촬영 배치와 합성 영상 확인 중')
    extra,sx,sc=tensors_for_sim(manifest)
    rows,x,xy,ok=load_run(base.OUT)
    assert ok.all() and len(extra)==208 and len(rows)==104
    tensors=base.tensor_data(np.concatenate((x,sx)),np.concatenate((xy,sc)))
    del sx,sc
    # Use the existing frozen geometry and position-held-out expert for a
    # secondary, paired comparison. It never supplies CNN features or targets.
    aux=np.load(check.ROOT/'replay.npz',allow_pickle=False)
    cached_geo=np.load(base.OUT/'predictions.npz',allow_pickle=False)
    score_data=[cached_geo['projection'],aux['zone_prob'],aux['rect'],aux['cost']]
    expected=np.repeat([r['key'] for r in rows],30)
    kind=np.array([base.FAMILIES[k] for k in expected])
    all_rows=rows+extra
    objects={}
    def get(method,z,seed):
        name=f'{method}_{z}_{seed}'
        if name in objects:return objects[name]
        ids=training_ids(rows,extra,method,z)
        assert all(i>=len(rows) or not z or rows[i]['zone']==z for i in ids)
        assert method!='simulation' or min(ids)>=len(rows)
        if method=='equal':assert len(ids)==(104 if z else 208)
        if z:assert set(ids).isdisjoint(i for i,r in enumerate(rows) if r['zone']!=z)
        steps=6000 if method=='long' else 3000
        if not z and method!='simulation':steps=int(steps*1.5)
        if name not in state['saved']:report(state,'GPU 학습 중　'+name)
        st=cached(ck,name,lambda:base.train_one(all_rows,tensors,ids,steps,seed,name,ck),
                  dict(plan=base.sha(config),ids=ids,seed=seed,steps=steps))
        net=base.new_net('cuda');net.load_state_dict(st);objects[name]=net.eval()
        if name not in state['saved']:
            state['saved'].append(name)
            report(state,'모델 저장 완료　'+name)
        return objects[name]
    def evaluate(method,n):
        if method in state['eval'] and state['eval'][method]['n']>=n:return
        prob=np.zeros((len(x),13),'f')
        seen=np.zeros(len(x),'i')
        for z in (2,4):
            if method=='real':
                models,meta=base.restore(base.OUT/f'train_z{z}.pt')
                assert meta['seeds']==SEEDS and meta['steps']==3000
                assert all(rows[i]['zone']==z for i in meta['train_ids'])
                models=models[:n]
            else:
                models=[get(method,0 if method=='simulation' else z,seed) for seed in SEEDS[:n]]
            held=samples([i for i,r in enumerate(rows) if r['zone']!=z])
            prob[held]=base.probabilities(models,*(v[held] for v in tensors))
            seen[held]+=1
        assert np.all(seen==1)
        direct=np.array(base.KEYS)[prob.argmax(1)]
        if method=='real' and n==3:assert np.array_equal(direct,cached_geo['zone_direct'])
        out=check.merge(direct,*score_data)
        combined=out['combined']
        simple=summary(rows,direct);merged=summary(rows,combined)
        stats={k:int(np.sum((direct==expected)&(kind==k))) for k in 'BCH'}
        stats.update(direct=simple['correct'],combined=merged['correct'],majority=simple['majority'])
        stem=f'{method}_{n}'
        np.savez_compressed(OUT/(stem+'.npz'),direct=direct,combined=combined,prob=prob,truth=expected)
        data.write(OUT/(stem+'.json'),dict(direct=simple,combined=merged,stats=stats))
        state['eval'][method]=dict(n=n,stats=stats)
        report(state,LABELS[method]+f' 위치 교차 검증 완료　{n}개 초기값')
    for n in (1,3):
        for method in ('real',)+GROUPS:
            evaluate(method,n)
    def rank(k):
        stats=state['eval'][k]['stats']
        return (stats['majority'],stats['direct'],stats['B'])
    chosen=max(('mixed','equal','long'),key=rank)
    state['winner']=chosen
    broad=[get(chosen,0,seed) for seed in SEEDS]
    assert len(state['saved'])==TOTAL
    expert=check.load_model(check.ROOT/'box_catalog.pt','cuda')[1]
    path=pack(OUT,broad,expert,dict(plan=base.sha(config),variant=chosen))
    restored=check.load_model(path,'cuda')
    zones=[r['zone'] for r in rows]
    s=check.predict((broad,expert),x[::30],zones,'cuda')
    q=check.predict(restored,x[::30],zones,'cuda')
    assert all(np.array_equal(s[k],q[k]) for k in ('combined','direct'))
    state['result']=base.sha(path)
    report(state,'학습과 저장 검증 완료')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',action='store_true')
    args=p.parse_args()
    if args.start:
        OUT.mkdir(exist_ok=True,parents=True)
        subprocess.run(['systemd-run','--user','--collect','--unit='+SERVICE,
            '--working-directory='+str(base.BASE.parent),'--property=Nice=8',
            '--property=StandardOutput=append:'+str(OUT/'training.log'),'--property=StandardError=inherit',
            '--property=Restart=on-failure','--property=RestartSec=45s','--property=StartLimitIntervalSec=1800s',
            '--property=StartLimitBurst=3','--property=RuntimeMaxSec=24h',
            '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=YOLO_OFFLINE=true',
            '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=2','--setenv=OMP_NUM_THREADS=2',
            sys.executable,'-B','-u',str(Path(__file__).resolve())],check=True)
    else:run()
