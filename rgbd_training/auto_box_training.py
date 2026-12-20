"""Offline nested cross-validation and resumable GPU training for printed sheets.

Run with --start for a detached user service or --run for a foreground run.
Each split is a set of complete (zone, colour) cells. Model selection within
one outer fold can only access scores on its three development cells.
"""
import argparse
from pathlib import Path
import fcntl, hashlib, itertools, json, os, subprocess, sys, time, traceback
import cv2
import numpy as np
import torch
import angle_audit as audit
from angle_audit import base, boxes, fit, check, read, load_run, samples
import test_box_projection as proj
import augment_catalog as tone

ROOT=base.BASE/'runs'/'box_campaign'
REPORT = ROOT / 'box_training_status.md'
SERVICE='pallet-box-training'
CELLS=('2black','2white','4black','4white')
PAIRS=list(itertools.combinations(CELLS,2))
POLICIES=('original','tone','render','both')
STEPS=(1500,3600,7200)
SEEDS=(4021,5737,7823,8893,9413)
LABEL={'original':'기본','tone':'색 변환','render':'3D 투영','both':'색 변환과 3D 투영'}
CLOCK=lambda:time.strftime('%Y-%m-%d %H:%M:%S')
DATE=lambda t:time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(t))

def synthetic():
    # Render training examples at distinct yaw values between the 15-degree
    # validation grid points. No archived test frame or prediction is used.
    rng=np.random.default_rng(871203)
    with np.load(base.REF,allow_pickle=False) as f:
        paper=f['empty_bgr'][:,:,::-1].copy()
    rows=[]; frames=[]; zones=[]
    for key,mm in proj.supports():
        for zone in (2,4):
            bg=base.region(paper,zone)
            for color in ('white','black'):
                rows.append(dict(key=key,zone=zone,color=color,
                    pose='upright' if mm[2]==boxes.DIMS[boxes.KEYS.index(key)][2] else '_side'))
                for k in range(30):
                    angle=(k%12)*15+rng.uniform(2.5,12.5)
                    bounds,cov,depth=proj.trace(zone,mm,angle)
                    scene=np.zeros((*bg.shape[:2],4),'u1')
                    scene[:,:,:3]=bg
                    tile=scene[bounds]
                    alpha=cov.sum(-1,keepdims=True)
                    if color=='white':
                        vals=np.array([rng.uniform(231,255),rng.uniform(145,210),rng.uniform(130,204)])
                    else:
                        vals=rng.uniform(23,78,3)
                    tint=rng.normal(0,3,(3,3))+vals[:,None]
                    pixels=cov@tint+(1-alpha)*tile[:,:,:3]+alpha*rng.normal(0,2,alpha.shape)
                    tile[:,:,:3]=np.rint(pixels).clip(0,255).astype('u1')
                    bias=rng.uniform(-13,4) if color=='white' else rng.uniform(-8,4)
                    keep=(depth>0)&(rng.random(depth.shape)>rng.uniform(0,.17))
                    rise=np.where(keep,depth+bias+rng.normal(0,2.3,depth.shape),0)
                    tile[:,:,3]=np.rint(rise.clip(0,120)*255/120).astype('u1')
                    frames.append(scene);zones.append(zone)
    x,xy,ok=base.preprocess(frames,zones)
    assert len(rows)==64 and len(x)==1920 and ok.all()
    return rows,x,xy

def ids_for(rows,cells):
    return [i for i,r in enumerate(rows) if str(r['zone'])+r['color'] in cells]

def option_name(policy,steps):
    return f'{policy}_{steps}'

def pack(folder,cnn,expert,meta):
    path=folder/'box_catalog.pt'
    data=dict(recipe=dict(schema=1,keys=base.KEYS,box_keys=boxes.KEYS,ref=base.sha(base.REF),
                          dims=base.CAT,training=meta),
              broad=[{k:v.cpu() for k,v in n.state_dict().items()} for n in cnn],
              specialist=[{k:v.cpu() for k,v in n.state_dict().items()} for n in expert])
    tmp=path.with_suffix('.part')
    torch.save(data,tmp)
    loaded=check.load_model(tmp,'cpu')
    assert all(torch.equal(v.cpu(),saved.state_dict()[key]) for group,original in zip(loaded,(cnn,expert))
               for saved,model in zip(group,original) for key,v in model.state_dict().items())
    os.replace(tmp,path)
    return path

def count(rows,preds):
    target=np.repeat([row['key'] for row in rows],30)
    boxes_only=np.isin(target,boxes.KEYS)
    assert len(preds['combined'])==len(target)
    joint=(preds['combined']==target)
    raw=(preds['direct']==target)
    return dict(n=int(len(target)),box_n=int(boxes_only.sum()),correct=int(joint.sum()),raw=int(raw.sum()),
                box=int(joint[boxes_only].sum()),raw_box=int(raw[boxes_only].sum()),
                majority=int((joint.reshape(-1,30).sum(1)>15).sum()),
                box_majority=int((joint[boxes_only].reshape(-1,30).sum(1)>15).sum()))

def select_choice(scores,options,allowed):
    # The left-out cell never supplies a score or a fitted model for selection.
    ranks=[]
    for opt in options:
        entries=[]
        for pair in PAIRS:
            if set(pair)<=set(allowed):
                for val in set(allowed)-set(pair):
                    entries.append(scores['+'.join(pair)][opt][val])
        assert len(entries)==(3 if len(allowed)==3 else 12)
        s={k:sum(d[k] for d in entries) for k in entries[0]}
        # Rank by majority across all 13 labels, then box majority, total
        # correct and the unassisted classifier. Prefer the shorter tied run.
        s['score']=[s[k] for k in ('majority','box_majority','correct','box','raw')]+[-int(opt.split('_')[1])]
        ranks.append((opt,s))
    return sorted(ranks,key=lambda v:v[1]['score'],reverse=True)

def atomic_text(path,body):
    part=path.with_suffix('.part')
    part.write_text(body)
    os.replace(part,path)

def status(root,report,plan,progress,stage):
    now=CLOCK()
    progress.update(stage=stage,updated=now)
    base.write_json(root/'progress.json',progress)
    n=len(progress['done'])
    total=plan['jobs']
    txt=['# 직육면체 규격 분류 자동 학습', '',
         f'**{stage}**　·　{now} KST','',
         f'완료한 학습 모델 **{n} / {total}**　·　시작 {DATE(plan["start"])}　·　종료 시한 {DATE(plan["deadline"])}','',
         '실촬영 104배치를 위치와 색으로 네 묶음으로 나눴다. 같은 배치의 연속 30장은 함께 처리한다. 기존 보정 규칙은 그대로 둔다. 이 자료에서 보정 규칙을 이미 선택한 점을 고려해 새 실물 성능과 구별한다.','',
         '각 검증 묶음을 완전히 뺀 나머지 세 묶음에서 두 묶음으로 학습하고 한 묶음으로 비교한다. 이 비교를 세 번 반복해 학습 방법을 고른다. 한 번도 선택에 쓰지 않은 묶음에서 마지막으로 검증한다. 이전 촬영분을 다시 나누는 검증이다.','',
         f'학습 조건 {len(plan["options"])}가지, 영상 분류기 초기값 {len(plan["seeds"])}개, 상자 전용 모델 초기값 {plan["experts"]}개. 기준은 13종 배치 과반 수, 상자 배치 과반 수, 전체 정답 수, 상자 정답 수, 영상 분류기 정답 수 순이다. 동률이면 짧은 학습을 우선한다.','',
         '입력은 인쇄물 위 원본과 물체 밝기 변환, 가상 3D 회전 합성, 두 방법을 섞은 학습으로 나눈다. 각도 시험과 같은 가상 장면이 반복되지 않도록 15° 간격의 시험 각도를 피해 생성한다.','',
         '## 검증 결과','', '각 묶음은 26배치 780장이고 이 중 상자는 16배치 480장이다. 네 묶음의 시험이 끝나기 전에는 중간 집계다.','',
         '| 학습과 선택에서 뺀 묶음 | 선택한 설정 | 13종 정답 | 상자 정답 | 상자 과반 |','|---|---|---:|---:|---:|']
    for c,info in progress['outer'].items():
        s=info['stats'];pol,steps=info['option'].split('_')
        label=c[0]+'번 '+('검정' if c.endswith('black') else '흰색')
        txt.append(f'| {label} | {LABEL[pol]} {steps}단계 | {s["correct"]}/780 | {s["box"]}/480 | {s["box_majority"]}/16 |')
    if not progress['outer']:txt.append('| 대기 중 | 검증 전 | — | — | — |')
    if len(progress['outer'])==4:
        sums={k:sum(d['stats'][k] for d in progress['outer'].values()) for k in ('correct','box','box_majority','raw')}
        txt.extend([f'| 합계 | 104배치 | {sums["correct"]}/3120 | {sums["box"]}/1920 | {sums["box_majority"]}/64 |','',
            f'영상 분류기 단독은 3,120장 중 {sums["raw"]:,}장을 맞혔다. 표는 원근 보정과 상자 전용 모델까지 사용한 결과다.'])
    if 'candidate' in progress:
        m=progress['candidate']
        txt.extend(['','## 전체 자료로 학습한 후보','',
                 f'선택한 설정은 {m["option"]}이다. box_catalog.pt · `{root}/box_catalog.pt` · 오프라인 후보. 기존 현장 모델과 로봇 제어는 변경하지 않았다.',
                 '',f'파일 검증용 SHA-256은 `{m["sha256"]}`이다.'])
    txt.extend(['','## 진행 확인과 재개','',f'auto_box_training.py · `{Path(__file__).resolve()}` · 학습, 검증, 결과 저장을 자동으로 실행한다.',
            '',f'{root.name} · `{root}` · 실행 이력과 학습 모델, 분리 정보 및 검증 결과를 보관한다.',
            '',f'아래 명령은 {SERVICE}.service 사용자 서비스 상태 확인, 중단, 같은 작업 재개 순이다. 재개하면 저장이 끝난 모델부터 확인하고 빠진 부분을 실행한다.','',
            '```bash',f'systemctl --user status {SERVICE}.service',f'systemctl --user stop {SERVICE}.service',
            f'cd "{base.BASE.parent}"','# 학습에 사용한 Python 환경을 활성화하세요.','python -B rgbd_training/auto_box_training.py --start','```',''])
    atomic_text(report,'\n'.join(txt))
class Expired(Exception):
    pass

def run(root,smoke):
    root.mkdir(exist_ok=True,parents=True)
    report=(root/'status.md') if smoke else REPORT
    lock=(root/'session.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    stamp=time.time()
    config=root/'plan.json'
    if config.exists():
        stamp=read(config)['start']
    policies=('original','both') if smoke else POLICIES
    steps=(300,) if smoke else STEPS
    if smoke:fit.STEPS=300
    seeds=SEEDS[:1] if smoke else SEEDS
    experts=boxes.SEEDS[:1] if smoke else boxes.SEEDS
    opts={option_name(p,n):(p,n) for n in steps for p in policies}
    total=(len(PAIRS)*len(opts)+5)*len(seeds)+(len(PAIRS)+5)*len(experts)
    sources=[Path(__file__),base.OUT/'manifest.json',base.REF,boxes.RUN/'box_sizes.pt']
    sources.extend(Path(m.__file__) for m in [audit,base,fit,check,boxes,audit.geom,proj,tone])
    sources.extend(base.BASE/f for f in ['validate_catalog.py','annotate.py','recording.py','prepare.py','shape_compare.py','check_catalog.py'])
    plan=dict(start=stamp,deadline=stamp+24*3600,smoke=smoke,seeds=list(seeds),experts=len(experts),
              expert_steps=fit.STEPS,options=list(opts),jobs=total,gpu=torch.cuda.get_device_name(),
              code={str(p):base.sha(p) for p in sources},cells=list(CELLS))
    if config.exists():
        if read(config)!=plan:raise RuntimeError('Existing inputs or training settings changed. Preserve the old campaign.')
    else:
        if not smoke and report.exists():raise FileExistsError(report)
        base.write_json(config,plan)
    ck=root/'checkpoints';ck.mkdir(exist_ok=True)
    progress_file=root/'progress.json'
    current=read(progress_file) if progress_file.exists() else dict(done=[],outer={})
    if current.get('stage')=='학습과 검증 완료':
        assert current['candidate']['sha256']==base.sha(root/'box_catalog.pt')
        return
    def update(stage):
        print(CLOCK(),len(current['done']), '/',total,stage,flush=True)
        status(root,report,plan,current,stage)
    def train_state(name,ids,create):
        if time.time()>=plan['deadline']:raise Expired
        meta=dict(plan=base.sha(config),ids=ids,tag=name)
        exists=(ck/(name+'.pt')).is_file()
        if not exists:update('학습 중　'+name)
        st=audit.cached(ck,name,create,meta)
        if name not in current['done']:
            current['done'].append(name)
            update('가중치 저장 완료　'+name)
        return st

    try:
        if time.time()>=plan['deadline']:raise Expired
        update('원본과 학습 설정 확인 중')
        rows,x,xy,ok=load_run(base.OUT)
        assert ok.all() and len(rows)==104
        zones=np.repeat([r['zone'] for r in rows],30)
        assert all(len(ids_for(rows,[c]))==26 for c in CELLS)
        update('무늬 바닥에서 가상 상자와 밝기 증강 준비 중')
        rng=np.random.default_rng(9173)
        alt=np.stack([tone.recolor(a,z,rng) for a,z in zip(x,zones)])
        assert np.array_equal(alt[:,:,:,3:],x[:,:,:,3:])
        synth,sx,sc=synthetic()
        train_rows=rows+rows+synth
        tensors=base.tensor_data(np.concatenate((x,alt,sx)),np.concatenate((xy,xy,sc)))
        del sx,alt
        # These caches contain image-derived features only. They do not carry
        # any predictions, labels or class probabilities from full-data fits.
        pixels,centers,ok,measurements,rect,cost,gain=check.features(x,zones)
        assert ok.all() and np.isfinite(measurements).all()
        eval_inputs=base.tensor_data(pixels,centers)
        shape=np.array([check.geometric_key(a,z) for a,z in zip(pixels,zones)])
        feat=torch.as_tensor(measurements,device='cuda')
        labels=torch.as_tensor(np.repeat([boxes.KEYS.index(r['key']) if r['key'] in boxes.KEYS else -1 for r in rows],30),device='cuda')
        sim=boxes.Simulator('cuda')
        def make_experts(tag,ids):
            real=[i for i in ids if rows[i]['key'] in boxes.KEYS]
            selected=samples(real).tolist()
            nets=boxes.load(boxes.RUN/'box_sizes.pt','cuda')[:len(experts)]
            for j,(seed,model) in enumerate(zip(experts,nets)):
                key=f'{tag}_box_{seed}'
                state=train_state(key,real,lambda:fit.refine(model,sim,j,seed,feat,labels,selected,ck,tag))
                model.load_state_dict(state); model.eval()
            return nets
        def make_cnn(tag,ids,opt):
            policy,n=opts[opt]
            actual=ids.copy()
            if policy in ('tone','both'):actual += [i+len(rows) for i in ids]
            if policy in ('render','both'):actual += list(range(2*len(rows),len(train_rows)))
            assert {i%len(rows) for i in actual if i<2*len(rows)}==set(ids)
            nets=[]
            for seed in seeds:
                key=f'{tag}_{opt}_{seed}'
                st=train_state(key,actual,lambda:base.train_one(train_rows,tensors,actual,n,seed,key,ck))
                net=base.new_net('cuda')
                net.load_state_dict(st); nets.append(net.eval())
            return nets
        def predict(nets,expert,ids):
            at=samples(ids)
            b=base.probabilities(nets,*(v[at] for v in eval_inputs))
            q=boxes.probs(expert,measurements[at],'cuda').mean(0)
            direct=np.asarray(base.KEYS)[b.argmax(1)]
            result=check.merge(direct,shape[at],q,rect[at],cost[at])
            result['direct']=direct
            return result

        scores={}
        for pair in PAIRS:
            tag='+'.join(pair)
            scores[tag]={}
            ids=ids_for(rows,pair)
            specialist=make_experts(tag,ids)
            for opt in opts:
                net=make_cnn(tag,ids,opt)
                val={}
                for cell in CELLS:
                    if cell in pair:continue
                    held=ids_for(rows,[cell])
                    assert set(held).isdisjoint(ids)
                    pred=predict(net,specialist,held)
                    val[cell]=count([rows[i] for i in held],pred)
                scores[tag][opt]=val
                base.write_json(root/'inner_scores.json',scores)
                update(f'내부 검증 완료　{tag} · {opt}')
        choices={c:select_choice(scores,opts,[x for x in CELLS if x!=c]) for c in CELLS}
        choices['all']=select_choice(scores,opts,CELLS)
        base.write_json(root/'selection.json',choices)
        covered=np.zeros(len(rows),'i')
        predictions=np.full(len(x),'',dtype='<U5')
        raw=predictions.copy()
        for cell in CELLS:
            opt=choices[cell][0][0]
            train=ids_for(rows,set(CELLS)-{cell}); test=ids_for(rows,[cell])
            assert not set(train)&set(test) and len(train)==78 and len(test)==26
            tag='outer_'+cell
            specialist=make_experts(tag,train)
            net=make_cnn(tag,train,opt)
            pred=predict(net,specialist,test)
            at=samples(test)
            actual=check.predict((net,specialist),x[at],zones[at],'cuda')
            for k in ('direct','combined'):assert np.array_equal(actual[k],pred[k])
            predictions[at]=pred['combined']
            raw[at]=pred['direct']
            covered[test]+=1
            current['outer'][cell]=dict(option=opt,train=train,test=test,stats=count([rows[i] for i in test],pred))
            update(f'외부 묶음 검증 완료　{cell}')
        assert (covered==1).all() and (predictions!='').all()
        np.savez_compressed(root/'held_out.npz',combined=predictions,direct=raw,truth=np.repeat([r['key'] for r in rows],30))
        base.write_json(root/'held_out.json',dict(combined=audit.summary(rows,predictions),direct=audit.summary(rows,raw)))
        ids=list(range(len(rows)))
        opt=choices['all'][0][0]
        specialist=make_experts('all',ids)
        net=make_cnn('all',ids,opt)
        assert len(current['done'])==total
        path=pack(root,net,specialist,dict(option=opt,plan=base.sha(config),ids=ids))
        rt=check.load_model(path,'cuda')
        at=samples(ids)[::30]
        reference=check.predict((net,specialist),x[at],zones[at],'cuda')
        restored=check.predict(rt,x[at],zones[at],'cuda')
        assert np.array_equal(reference['combined'],restored['combined'])
        current['candidate']=dict(path=str(path),sha256=base.sha(path),option=opt)
        update('학습과 검증 완료')
    except Expired:
        update('24시간 시한 도달 · 완료된 가중치 보존')
    except Exception as exc:
        update('오류 발생 · '+type(exc).__name__+' · '+str(exc)[:140])
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--smoke',type=Path,help='Short end-to-end run in a separate directory')
    a=p.parse_args()
    if a.smoke:
        if a.smoke.resolve()==ROOT.resolve():p.error('Use a separate path for the smoke test')
        run(a.smoke.resolve(),True)
    elif a.run:
        run(ROOT,False)
    else:
        ROOT.mkdir(parents=True,exist_ok=True)
        subprocess.run(['systemd-run','--user','--collect','--unit='+SERVICE,
            '--working-directory='+str(base.BASE.parent),'--property=Nice=8',
            '--property=StandardOutput=append:'+str(ROOT/'training.log'),'--property=StandardError=inherit',
            '--property=Restart=on-failure','--property=RestartSec=40s','--property=StartLimitIntervalSec=1800s',
            '--property=StartLimitBurst=3','--property=RuntimeMaxSec=25h',
            '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=YOLO_OFFLINE=true',
            '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=2','--setenv=OMP_NUM_THREADS=2',
            sys.executable,'-B','-u',str(Path(__file__).resolve()),'--run'],check=True)
if __name__=='__main__':
    main()
