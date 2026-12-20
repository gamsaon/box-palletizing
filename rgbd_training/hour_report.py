"""Human-readable status for the one-hour experiment, generated from the training records."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import time
from hour_data import read, scenes, PREVIOUS

NAMES=dict(blend='상위 두 영상 모델 평균',balanced='기본 혼합',sensor='흰색 깊이 변화',detail='세부 치수',regular='실촬영 비중 확대',
           contrast='유사 규격 분리',baseline='이전 모델',nested='위치별 내부 선택')
STATUS=dict(plateau='정체',reversal='검증 손실 증가',fixed='길이 고정',limit='조건별 한도')


def stamp(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts,ZoneInfo('Asia/Seoul')).strftime('%F %T')


def pct(v):
    return f'{v*100:.2f}%'


def history(root):
    rows=[]
    for p in sorted((root/'models').glob('inner_*.json')):
        obj=read(p)
        for r in obj['history']:
            rows.append(dict(model=p.stem,**r))
    return rows


def alert(r):
    if r['warning']:return '과적합 의심'
    if r['reversal']:return '손실 역전'
    if r['gap_flag']:return '격차 관찰'
    return '관찰 중'


def lines(root,s,hist):
    out=[f'수집 후 최대 8시간({stamp(s["deadline"])} KST)까지 학습하고 개선이 멈추면 일찍 종료한다. 저장된 모델은 {s["saved"]}개다.']
    if 'elapsed' in s:
        seconds=int(s['elapsed'])
        out=[f'자료 검사부터 종료까지 {seconds//3600}시간 {seconds%3600//60}분 {seconds%60}초가 걸렸다. 학습 모델 {s["saved"]}개를 저장했다. GPU 최대 텐서 할당량은 {s["gpu_peak_mib"]:,} MiB였다.']
    if s.get('smoke'):out.insert(0,'**축소 시험 전용**')
    if 'quality' in s:
        q=s['quality']
        out+=['',f'새 합성 {q["new"]:,}개와 이전 합성 {q["prior"]:,}개의 중복 검사 통과. 실촬영 {q["real"]:,}장을 합쳐 전체 {q["all"]:,}개다. 한 조건당 15° 각도 구간별 최소 {q["min_per_condition_angle"]}개다.']
    if s.get('choice'):
        win=s['choice']
        if win['qualified']:
            out+=['',f'**개선 조건 충족** · 영상 단독 {win["direct"]:,}장, 결합 {win["combined"]:,}장. 아래 수치는 위치를 나눈 개발 검증 결과다.']
        else:
            out+=['','**두 개선 조건을 함께 충족하지 못했다.** 이전 사용 후보를 유지한다. 새 가중치는 비교용이다.']
    out+=['','## 위치 교차 검증','',
          '영상 단독은 RGB·깊이와 RGB에서 찾은 영역으로 13종 규격을 판정한다. 결합은 기존 상자 전용 모델과 기하 보정을 더한다. 기존보다 영상 단독 정답이 늘고 결합 3,114장 이상일 때만 개선으로 인정한다.','',
          '| 조건 | 영상 단독 / 3,120 | 정답률 | 과반 / 104배치 | 직육면체 / 1,920 | 원기둥 / 480 | 육각기둥 / 720 | 결합 / 3,120 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for tag,v in s['comparisons'].items():
        fam=v['families']
        out.append(f'| {NAMES.get(tag,tag)} | {v["direct"]:,} | {pct(v["direct"]/3120)} | {v["majority"]} | {fam["B"]:,} | {fam["C"]} | {fam["H"]} | {v["combined"]:,} |')
    if not s['comparisons']:out.append('| 자료 확인 중 | — | — | — | — | — | — | — |')
    out+=['','한 위치에서만 학습 길이와 조건을 고르고 다른 위치의 실촬영으로 평가한 행이 ‘위치별 내부 선택’이다. 고정 조건 비교는 개발 후보를 고르는 데 사용하므로 별도의 실물 시험이 필요하다.']
    if 'blend' in s['comparisons']:
        pair=s['choice_plan']['common']['blend']['epochs']
        out+=['',f'내부 검증에서 정한 상위 두 조건({", ".join(NAMES[k] for k in pair)})은 영상 모델의 분류 확률을 같은 비율로 평균했다. 규격·기하 정보는 결합 열에서만 사용했다.']
    if 'fusion_bound' in s:
        bound=s['fusion_bound']
        out+=['',f'기존 결합 규칙은 이 자료에서 각 장면에 가능한 13개 영상 판정값을 모두 대입해도 최대 {bound["max_correct"]:,}/3,120장이다. 상자 전용 모델과 기하 입력이 고정된 경우의 계산 상한이다. 이 상한과 실제 모델 점수를 구분한다.']
    if 'choice' in s:
        w=s['choice']
        u=w['delta']
        lo,hi=u['ci95_pp']
        out+=['',f'전체 학습용으로 정한 조건은 {NAMES[w["name"]]}이다. 위치 교차에서 이전 모델 대비 영상 단독 {u["delta"]:+d}장({u["pp"]:+.2f}%p), 결합 {w["combined_delta"]["delta"]:+d}장이다. 배치별로 {u["improved"]}개 개선, {u["tied"]}개 동일, {u["worse"]}개 하락이다.',
              '',f'배치 104개를 단위로 짝지어 10,000회 재표집한 영상 단독 차이의 95% 구간은 {lo:+.2f}~{hi:+.2f}%p다. 동일 실물과 후보 선택의 영향은 남는다.']
    out+=['','## 중간 과적합 확인','',
          '각 칸에서 52배치를 색이 번갈아 들어가게 26배치씩 나눠 두 방향으로 검사한다. 합성 검증도 한 장면의 두 물체를 함께 제외한다. 아래 손실은 같은 입력 조건에서 비교한 정답 확률의 음의 로그 평균이다. 낮을수록 좋다.']
    if hist:
        out+=['',f'검사 {len(hist)}회 · 5%p 초과 격차 {sum(r["gap_flag"] for r in hist)}회 · 손실 역전 {sum(r["reversal"] for r in hist)}회 · 과적합 의심 {sum(r["warning"] for r in hist)}회.',
              '', '| 최근 검사 | 회차 | 학습 | 실촬영 검증 | 합성 검증 | 학습 손실 | 검증 손실 | 관찰 |',
              '|---|---:|---:|---:|---:|---:|---:|---|']
        for row in sorted(hist,key=lambda r:r['finished'])[-8:]:
            a,v=row['train'],row['val']
            out.append(f'| {row["model"]} | {row["epoch"]} | {pct(a["acc"])} | {pct(v["acc"])} | {pct(row["sim"]["acc"])} | {a["nll"]:.3f} | {v["nll"]:.3f} | {alert(row)} |')
    out+=['','학습 손실이 줄면서 검증 손실이 이전 최소치보다 0.01 넘게 오르면 역전으로 기록한다. 역전이 연속되거나 이때 학습·검증 격차가 5%p를 넘으면 과적합 의심으로 표시한다. 실촬영 정답 수가 많고 동률일 때 검증 손실이 낮은 시점을 보관한다. 두 회 연속 개선이 없거나 손실 역전이 반복되며 정체되면 해당 학습을 종료한다.',
          '', '마지막 전체 학습은 앞에서 고른 길이를 고정한다. 학습에 다시 넣은 검증 사진의 점수는 최종 성능으로 쓰지 않는다.']
    if s['inner']:
        out+=['','| 학습에 사용한 위치 | 조건 | 두 방향 검증 합계 / 1,560 | 두 방향 최적 회차 |',
              '|---|---|---:|---:|']
        for item in s['inner']:
            out.append(f'| {item["zone"]} | {NAMES[item["name"]]} | {item["correct"]} | {item["epochs"][0]}, {item["epochs"][1]} |')
    d=s['diagnostics']
    if d:
        out+=['','## 추가 확인','']
        if 'gap' in d:
            out+=['| 영상 단독 | 학습 위치 | 반대 위치 | 격차 | 학습 손실 | 검증 손실 |',
                  '|---|---:|---:|---:|---:|---:|']
            for key,title in [('old','이전 모델'),('new','선택 후보')]:
                item=d['gap'][key]
                out.append(f'| {title} | {pct(item["train"]["acc"])} | {pct(item["held"]["acc"])} | {item["gap_pp"]:.2f}%p | {item["train"]["nll"]:.4f} | {item["held"]["nll"]:.4f} |')
            out+=['','위치를 바꾸면 빛과 원근도 달라진다. 이 격차에는 과적합과 촬영 조건 변화의 영향이 함께 들어간다.','']
        if 'synthetic' in d:
            v=d['synthetic']
            out.append(f'- 실제 영상과 별개로 학습에서 뺀 무작위 합성 {v["n"]:,}개에서 이전 모델 {v["before"]:,}개, 새 모델 {v["after"]:,}개가 정답이다. 이 묶음은 전체 자료 학습 때 다시 포함한다.')
        if 'color' in d:
            v=d['color']
            out.append(f'- 실촬영에서 한 색만 학습한 뒤 다른 색을 판정해 {v["correct"]:,}/{v["n"]:,}장, 과반 {v["majority"]}/104배치였다. 합성은 양쪽 색을 포함했다.')
        if 'angle' in d:
            v=d['angle']
            out.append(f'- 상자 실촬영 각도를 세 구간으로 나누고 인접 5°까지 빼서 검증했다. {v["correct"]:,}/{v["n"]:,}장, 과반 {v["majority"]}/64배치였다. 합성은 회전 전 범위를 포함했다.')
        if 'archive' in d:
            v=d['archive']
            out.append(f'- 학습에 쓰지 않은 예전 인쇄물 영상에서 빈 칸 {v["blank"]}/80장과 모양 계열 {v["family"]}/270장을 결합으로 맞혔다. 이 영상에서는 규격을 채점하지 않았다.')
        if 'perturb' in d:
            out+=['','실촬영 영상에 변형을 가한 모의 시험이다. 위치 교차 모델의 영상 단독 결과이며 카메라를 움직이지 않았다.','',
                  '| 변형 | 정답 / 3,120 | 과반 / 104배치 | 검출 누락 |','|---|---:|---:|---:|']
            names=dict(rotate45='입력 45° 회전',rotate90='입력 90° 회전',depth_patch='일부 깊이 누락',
                       depth_noise='깊이 잡음',depth_missing='깊이 전체 누락',dim='밝기 −10%',bright='밝기 +10%')
            for k,(hit,n,maj,miss) in d['perturb'].items():
                out.append(f'| {names[k]} | {hit:,} | {maj} | {miss} |')
    if 'stop' in s:out+=['',f'종료 근거 · {s["stop"]}']
    if 'result' in s:out+=['',f'box_catalog.pt · `{root}/box_catalog.pt` · 전체 자료 학습 후 다시 불러와 104개 배치의 예측을 대조한 후보. 현장 설정은 유지했다.']
    if s.get('report_path'):
        out+=['',f'scene_hour_review.html · `{s["report_path"]}` · 중간 학습 곡선과 비교 결과.']
    out+=['',f'campaign.json · `{root}/campaign.json` · 후보 순위, 학습 시각과 검증 결과.',
          '',f'models · `{root}/models` · 학습별 기록과 가중치.',
          '',f'evaluation · `{root}/evaluation` · 배치별 정답과 오답, 별도 검증 자료.']
    return out


class Monitor:
    def __init__(self,root,deadline,update,smoke):
        self.root=root
        self.update=update
        (root/'models').mkdir(exist_ok=True)
        self.s=dict(deadline=deadline,smoke=smoke,inner=[],comparisons={},diagnostics={},saved=0)

    def refresh(self,stage):
        s=self.s
        events=history(self.root)
        s.update(updated=stamp(),stage=stage,saved=len(list((self.root/'models').glob('*.pt'))),
                 checks=len(events),warnings=sum(r['warning'] for r in events))
        # A chart failure must not interrupt a GPU run. The text report and
        # raw scores remain available for reproducing the chart afterwards.
        try:
            from hour_charts import write
            s['report_path']=str(write(self.root,s,events))
        except Exception as exc:
            s.pop('report_path',None)
            print('chart not updated',repr(exc),flush=True)
        scenes.write(self.root/'campaign.json',s)
        self.update(stage,lines(self.root,s,events))

    def notify(self,event,name,item):
        if event=='start':
            self.refresh(f'GPU 학습 · {name}')
        if event=='step':
            self.refresh(f'GPU 학습 · {name} · {item["epoch"]}/{item["epochs"]}회 · {item["step"]}/{item["steps"]}단계')
        if event=='epoch':
            msg=f'{name} · {item["epoch"]}회 · 학습 {pct(item["train"]["acc"])}'
            if 'val' in item: msg+=f' · 검증 {pct(item["val"]["acc"])} · {alert(item)}'
            self.refresh(msg)
        if event=='saved':
            self.refresh(f'저장 확인 · {name} · {item["best"]}회 선택 · {STATUS[item["reason"]]}')
