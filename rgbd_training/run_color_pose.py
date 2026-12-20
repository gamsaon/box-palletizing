"""Two-hour offline training command and one-shot GNOME status notification."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

BASE=Path(__file__).resolve().parent
ORIGIN=BASE/'runs'/'scene_hour'
ROOT=BASE/'runs'/'color_pose_2h'
STATUS=ROOT/'progress.json'
REPORT = ROOT / 'color_pose_status.md'

def kst(t=None):
    return datetime.datetime.fromtimestamp(t or time.time(),datetime.timezone(datetime.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S')

def read(path):
    return json.loads(path.read_text())

def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)

def status_text():
    info=read(STATUS) if STATUS.is_file() else {}
    stage=info.get('stage','실행 상태를 확인해 주세요')
    text=f"{stage} · 총 {info.get('epochs',0)}회차 저장"
    if info.get('summary'):
        text+='\n'+info['summary']
    if (ROOT/'results.json').is_file():
        result=read(ROOT/'results.json')
        a,b=result['real']['routed'],result['real']['joint']
        text+=f"\n실촬영 교차 검증 · 색상별 {a['direct']/31.2:.2f}% · 공통 {b['direct']/31.2:.2f}%"
    if info.get('deadline') and not (ROOT/'complete.json').exists():
        text+='\n실행 기한 '+info['deadline']+' KST'
    return text


def alarm():
    # Each run owns one guarded local notification. Never start model training from the timer.
    with (ROOT/'alarm.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if (ROOT/'alarm.json').exists():
            return
        message=status_text()+'\n'+str(REPORT)
        result=subprocess.run(['/usr/bin/notify-send','--print-id','--urgency=critical',
            '--app-name=상자 적재','13종 물체 인식 · 2시간 경과',message],
            text=True,capture_output=True,timeout=20,check=True)
        write(ROOT/'alarm.json',dict(time=kst(),id=result.stdout.strip(),body=message))
        print('notification',result.stdout.strip())

def main(seconds):
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'runner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'complete.json').exists():
        raise FileExistsError('Finished experiment exists. Preserve this result.')
    plan=ROOT/'plan.json'
    if not plan.exists():
        start=time.time()
        write(plan,dict(start=start,end=start+seconds,budget=seconds,
                        baseline=read(ORIGIN/'complete.json')['sha256']))
    cfg=read(plan)
    assert cfg['budget']==seconds and cfg['end']>time.time()
    info=read(STATUS) if STATUS.exists() else dict(epochs=0)
    def update(stage,**values):
        info.update(values,stage=stage,updated=kst(),pid=os.getpid(),started=kst(cfg['start']),
                    deadline=kst(cfg['end']),seconds_left=max(0,round(cfg['end']-time.time())))
        write(STATUS,info)
        print(kst(),stage,info.get('model',''),info.get('epochs',0),info.get('seconds_left'),flush=True)
    try:
        update('기존 데이터 무결성 확인',summary='기존 모델은 보존합니다.')
        import cv2
        import torch
        from hour_data import Dataset
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        torch.backends.cudnn.allow_tf32=True
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark=True
        def baseline():
            return hashlib.sha256((ORIGIN/'box_catalog.pt').read_bytes()).hexdigest()
        assert baseline()==cfg['baseline']
        for name in ['settings.json','records.json']:
            if not (ROOT/name).exists():
                shutil.copyfile(ORIGIN/name,ROOT/name)
            assert (ROOT/name).read_bytes()==(ORIGIN/name).read_bytes()
        if not (ROOT/'batches').exists():
            (ROOT/'batches').symlink_to(ORIGIN/'batches',target_is_directory=True)
        assert (ROOT/'batches').resolve()==(ORIGIN/'batches').resolve()
        def progress(i,n):
            update('자료 검증' if n>0 else '학습 자료 준비',summary=f'{i} / {abs(n)} 묶음')
        data=Dataset(ROOT,read(ROOT/'settings.json'),read(ROOT/'records.json'),progress)
        update('검증용 데이터 분리',summary=f'RGB-D {data.n:,}장 · {torch.cuda.get_device_name()}')
        from color_pose_train import run
        result=run(data,cfg,ROOT,REPORT,update)
        assert baseline()==cfg['baseline']
        write(ROOT/'complete.json',dict(**result,baseline_unchanged=True,finished=kst()))
        update('학습과 검증 완료',summary=result['summary'])
    except BaseException as exc:
        traceback.print_exc()
        update('학습 오류 확인 필요',summary=str(exc)[:200] or type(exc).__name__)
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--alarm',action='store_true')
    action.add_argument('--status',action='store_true')
    parser.add_argument('--seconds',type=int,default=7200)
    args=parser.parse_args()
    if args.status:
        print(status_text())
    elif args.alarm:
        alarm()
    else:
        main(args.seconds)
