"""One hour of random, paired synthetic RGB-D, then offline training only.

A shard is a balanced cycle of the two supply zones. Atomic records and hashes
allow a stopped service to continue without replacing a previous experiment.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import collect_scenes as data

ROOT = data.BASE / 'runs' / 'scene_hour'
DOC = ROOT / 'scene_hour_status.md'
UNIT = 'pallet-scene-hour'
START_SEED = 710120261217
KST = ZoneInfo('Asia/Seoul')


def stamp(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts, KST).strftime('%Y-%m-%d %H:%M:%S')


def read(path):
    return json.loads(path.read_text())


def text_file(path, text):
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(text)
    os.replace(tmp, path)


def status(root, state, stage, **changes):
    state.update(stage=stage, updated=stamp(), **changes)
    data.write(root/'progress.json', state)
    n, total = state['done'], state['total']
    size = state['bytes']/1e9
    lines = ['# 13종 물체 인식 · 가상 수집과 GPU 학습', '',
             f'**{stage}** · {state["updated"]} KST',
             f'- 수집 {n:,}/{total:,}묶음 · {n*52:,}장면 · 물체 영상 {n*104:,}개 · {size:.3f} GB',
             f'- 수집 시작 {state["start"]} · 수집 종료 {"실제" if "end" in state else "예정"} {state.get("end",state["eta"])} KST',
             f'- 전경 검출 {state["found"]:,}/{n*104:,}개 · 규격 분류 정확도는 아래에서 따로 비교한다.',
             '- 이전 위치 교차 결과는 영상 단독 2,916/3,120장(93.46%), 결합 3,114/3,120장(99.81%)이다.']
    if 'training' in state:
        lines += ['', *state['training']]
    else:
        lines += ['', '수집이 끝나면 파일과 배치 분리를 검사하고 학습한다. 진행 중 학습용과 검증용 자료의 손실·정답률을 따로 비교한다.']
    lines += ['', '## 수집 조건', '',
              'D435i의 보정값과 두 칸의 빈 인쇄물 사진으로 만든 가상 투입구다. 실물 카메라나 로봇에는 연결하지 않는다. 조명과 깊이 오차는 모사값이다.',
              '', '한 묶음에 ②·④가 함께 있는 52장면이 들어간다. 직육면체 6종의 16자세, 원기둥 4종의 세움, 육각기둥 3종의 세움·누움을 검정·흰색과 두 위치에 골고루 배치한다. 0~360° 회전과 칸 안의 위치, 조명, 쌍을 매번 바꾼다.',
              '', '실촬영 3,120장은 104번 배치한 연속 영상이다. 같은 배치 30장은 함께 분할한다. 양쪽 빈 배경은 합성에 사용했다. 이 결과만으로 새 실물 배치의 인식률이나 파지 성공률을 판단할 수 없다.',
              '', '## 실행 기록', '',
              f'- scene_hour.py · `{Path(__file__).resolve()}` · 수집, 검사와 학습 연결',
              f'- train_hour.py · `{data.BASE}/train_hour.py` · 오프라인 GPU 학습과 평가',
              f'- batches · `{root}/batches` · 52장면 단위 압축 원본',
              f'- progress.json · `{root}/progress.json` · 수집·학습 상태',
              f'- training.log · `{root}/training.log` · 출력과 오류',
              '', '진행 중에는 아래 명령으로 단계를 확인한다. 수집을 마친 뒤 다시 시작해도 이미 저장한 데이터는 다시 만들지 않는다.',
              '', '```bash', f'cd "{data.BASE.parent}"', f'systemctl --user status {UNIT}.service',
              f'tail -n 10 "{root}/training.log"', '```', '']
    text_file(DOC if root == ROOT else root/'scene_hour_status.md', '\n'.join(lines))
    if stage != '가상 데이터 수집 중' or n % 15 == 0 or n == 1:
        print(stamp(), stage, n, '/', total, f'{size:.3f} GB', flush=True)


def render(root, idx, cfg):
    labels, pairs, schedule = data.plan(1, cfg['first_seed']+idx)
    assert list(labels.values()) == cfg['labels']
    frames, masks, heights, centers, randoms, idxs, angles, params, quality = ([] for _ in range(9))
    for name, item in labels.items():
        pid, angle, light, seed = schedule[name][0]
        z = item['zone']
        image, mask, ideal, meta = data.scene.render(z, item['key'], item['pose'], item['color'],
                                                      angle, np.random.default_rng(seed), light)
        assert image.shape == (148,224,4) and image.dtype == np.uint8
        assert mask.dtype == bool and mask.sum() > 210
        assert not np.any(mask & (data.region(data.MASKS[z], z) == 0))
        assert np.isfinite(ideal).all() and np.all(ideal[~mask] == 0)
        assert 0 <= ideal.min() and abs(ideal.max()-item['height_mm']) < .01 and ideal.max() <= 110.01
        assert np.isclose(meta['height_mm'], item['height_mm'])
        found = data.detector(image, z)
        quality.append((int(mask.sum()), int(found.sum()), (found & mask).sum()/(found | mask).sum(),
                        float(np.mean(image[...,3][mask] > 0))))
        frames.append(image)
        masks.append(mask)
        heights.append(np.rint(ideal).astype('u1'))
        centers.append(meta['center_px'])
        randoms.append(seed)
        idxs.append(idx*52+pid)
        angles.append(angle)
        params.append([meta['depth_bias_mm'], meta['dropout_probability']])
    assert len(set(randoms)) == 104 and len(pairs) == 52
    path = root/'batches'/f'{idx:04d}.npz'
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, frames=frames, masks=masks, true_mm=heights, center_px=centers,
                            yaw=angles, pair_id=idxs, seed=randoms, quality=quality, depth_params=params,
                            names=list(labels), lights=json.dumps([p['light'] for p in pairs]),
                            token=data.sha(root/'settings.json'), cycle=idx)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    return dict(idx=idx, sha256=data.sha(path), size=path.stat().st_size, time=stamp(),
                found=sum(x[1]>0 for x in quality), iou=float(np.mean(np.asarray(quality)[:,2])))


def collect(root, smoke=False):
    cv2.setNumThreads(1)
    total, interval = (2, .05) if smoke else (900, 4.)
    (root/'batches').mkdir(exist_ok=True)
    cfg_path, records_path = root/'settings.json', root/'records.json'
    labels = list(data.plan(1, START_SEED)[0].values())
    cfg = dict(first_seed=START_SEED, count=total, seconds_per_cycle=interval, serial=data.SERIAL,
               reference=data.sha(data.REF), renderer=data.sha(data.scene.__file__),
               generator=data.sha(data.__file__), collector=data.sha(__file__), labels=labels,
               channels='RGB uint8 + noisy relative height 0..120 mm as uint8, true_mm and masks are audit-only')
    if cfg_path.exists():
        assert cfg == read(cfg_path), 'Collector, reference or label set changed'
    else:
        data.write(cfg_path,cfg)
    records = read(records_path) if records_path.exists() else []
    assert len(records) <= total
    for i, rec in enumerate(records):
        path = root/'batches'/f'{i:04d}.npz'
        assert rec['idx'] == i and path.stat().st_size == rec['size'] and data.sha(path) == rec['sha256']
    start = time.time()
    st = dict(start=stamp(start), done=0, total=total, bytes=0, found=0, eta=stamp(start+interval*total))
    if (root/'progress.json').exists():
        st = read(root/'progress.json')
    base = time.monotonic()
    offset = len(records)
    st.update(done=offset, found=sum(r['found'] for r in records), bytes=sum(r['size'] for r in records))
    if offset < total:
        st.update(eta=stamp(start+interval*(total-offset)))
        status(root, st, '가상 데이터 수집 중')
    for i in range(offset,total):
        if shutil.disk_usage(root).free < 4*2**30:
            raise RuntimeError('수집 중 여유 공간 4 GiB 미만')
        rec = render(root, i, cfg)
        records.append(rec)
        data.write(records_path,records)
        status(root,st,'가상 데이터 수집 중',done=i+1,bytes=st['bytes']+rec['size'],found=st['found']+rec['found'])
        delay = base+(i+1-offset)*interval-time.monotonic()
        if delay > 0:
            time.sleep(delay)
    st.setdefault('end',stamp())
    st.setdefault('train_start',time.time())
    status(root,st,'파일·규격·중복 확인 중')
    return cfg, records, st


def run(root,smoke=False,collect_only=False):
    root.mkdir(exist_ok=True,parents=True)
    with (root/'runner.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if (root/'complete.json').exists():
                result = read(root/'complete.json')
                assert result['sha256'] == data.sha(root/'box_catalog.pt')
                print('Already verified',result['sha256'])
                return
            cfg, records, state = collect(root,smoke)
            if not collect_only:
                from train_hour import train
                def update(stage,lines):
                    status(root,state,stage,training=lines)
                train(root,cfg,records,state['train_start'],update,smoke)
        except Exception as exc:
            traceback.print_exc()
            path=root/'progress.json'
            if path.exists():
                st=read(path)
                status(root,st,'중단 · 실행 기록 확인 필요',error=repr(exc))
            raise


def start_service():
    ROOT.mkdir(parents=True,exist_ok=True)
    subprocess.run(['systemd-run','--user','--collect','--unit='+UNIT,
        '--working-directory='+str(data.BASE.parent),'--property=Nice=8',
        '--property=StandardOutput=append:'+str(ROOT/'training.log'),'--property=StandardError=inherit',
        '--property=Restart=on-failure','--property=RestartSec=40s',
        '--property=StartLimitIntervalSec=1800s','--property=StartLimitBurst=3',
        '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=YOLO_OFFLINE=true',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=2','--setenv=OMP_NUM_THREADS=2',
        sys.executable,'-B','-u',str(Path(__file__).resolve()),'--run'],check=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--start',action='store_true')
    choice.add_argument('--run',action='store_true')
    choice.add_argument('--smoke',type=Path)
    p.add_argument('--collect-only',action='store_true')
    args=p.parse_args()
    if args.collect_only and not args.smoke:
        p.error('collect-only requires --smoke DIR')
    if args.start:
        start_service()
    elif args.smoke:
        if Path('/tmp') not in args.smoke.resolve().parents:
            p.error('Use a dedicated test directory under /tmp')
        run(args.smoke.resolve(),True,args.collect_only)
    else:
        run(ROOT)
