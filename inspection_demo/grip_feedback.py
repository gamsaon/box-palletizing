"""Read-only G2 comparison during operator-controlled grasp and MoveIt travel."""
from collections import deque
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

import can
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                             QComboBox, QPushButton)
from action_msgs.msg import GoalStatusArray
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
import yaml

from g2_effort import GripStop, GRIP_TRIAL, GRIP_STATE
from object_identity import MODELS

ZERO = float(yaml.safe_load(Path(__file__).with_name('field_setup.yaml').read_text())['jaw_zero_gap_mm'])
FAMILIES = {'C': '원기둥', 'B': '직육면체', 'H': '육각기둥'}
SERIAL = 'SET_G2_CAN_USB_SERIAL'


def summary(rows):
    if not rows:
        return None
    info = {'n': len(rows), 'span_ms': (rows[-1]['t']-rows[0]['t'])/1e6}
    for key in ('gap_mm', 'effort'):
        values = [r[key] for r in rows]
        info[key] = median(values)
        info[key+'_range'] = [min(values), max(values)]
    return info


def stamp(msg):
    return Time.from_msg(msg.header.stamp).nanoseconds


def effort_stop(row):
    """Replay by source time so an early sample can precede the final SDK ack."""
    stop=GripStop()
    prior=row['initial_target_mm']
    if prior is None:
        prior=row['before']['gap_mm']-row['zero_mm']
    events=iter(sorted((e for e in row['events'] if e.get('event')=='request'),
                       key=lambda e:e['t']))
    request=next(events,None)
    closing=False
    driver=row.get('driver_stop')
    for sample in row['samples']:
        t=sample['t']
        if ((row['mark_ns'] and t>=row['mark_ns']) or
                (driver and t>=driver['received_ns'])):
            break
        while request and request['t']<t:
            target=request['target_mm']
            if target!=prior:
                closing=target<prior
            prior=target
            request=next(events,None)
        if 'trial_ns' in row:
            closing=t>row['trial_ns']
        if closing and t>row['start_ns']:
            valid=sample['control'] and sample['can']==1 and not sample['trajectory']
            stop.observe(t,sample['gap_mm'],sample['effort'],closing=True,valid=valid)
    result=stop.result(row['mark_ns'] is not None,row['faults'])
    if 'trial_ns' in row and not driver and not row['faults']:
        result['decision']='awaiting_driver'
    if driver and not row['faults']:
        # A GUI may skip a CAN sample. A matching controller result takes
        # precedence; keep measured gap and held command width distinct.
        result['decision']=driver['state'] if driver['state'] in ('grip','miss') else 'invalid'
        result['driver']=driver
    result['open_target_mm']=stop.OPEN_MM
    result['initial_max_command']=row['initial_target_mm']==stop.OPEN_MM
    return result


def stop_text(result):
    prefix=f'최초 접촉 +{GripStop.THRESHOLD:g} 초과 1회   /   '
    if result['decision']=='invalid':
        return prefix+'판정 제외 · 신호와 기록 구간 확인'
    if result['decision']=='awaiting_driver':
        return prefix+'드라이버 정지 결과 대기'
    if result.get('driver'):
        d=result['driver']
        if d['state']=='grip':
            return prefix+f'파지 신호 {d["effort"]:+.3f} · 개도 목표 {d["setpoint_mm"]:.2f} mm 고정'
        return prefix+'초과 없음 · 닫기 종료'
    if result['hit']:
        hit=result['hit']
        return prefix+f'파지 신호 {hit["effort"]:+.3f} · 간격 {hit["gap_mm"]:.2f} mm  (표시만)'
    if result['peak'] is None:
        return prefix+'닫기 표본 대기'
    return prefix+f'초과 없음 · 닫기 중 최대 {result["peak"]:+.3f}'


class GripFeedback(QWidget):
    def __init__(self, node, bus, path):
        super().__init__()
        self.node, self.bus, self.path = node, bus, Path(path)
        self.rows = deque(maxlen=250)
        self.trial = self.target = self.active = self.can_status = None
        self.request_ns = self.sent_ns = 0
        self.request_mm = self.sent_mm = None
        self.can_at = self.active_at = self.last_sample = self.segment = 0
        self.driver_at = 0
        self.driver = ''
        self.running = False
        self.refs = {}
        self.counts = {}
        self.last_result = '한 개씩 기록합니다. 물체를 놓기 전에 결과를 선택하세요.'
        for typ, topic, callback in ((Bool,'enabled',self.motor), (String,'status',self.health),
                                     (JointState,'joint_states',self.state)):
            node.create_subscription(typ,'/airbot/gripper/'+topic,callback,qos_profile_sensor_data)
        # A missed final target would associate a grasp with the wrong empty trial.
        node.create_subscription(JointState,'/airbot/gripper/command_sent',self.command,10)
        node.create_subscription(JointState,'/airbot/gripper/command',self.requested,10)
        node.create_subscription(JointState,GRIP_TRIAL,self.trial_request,10)
        node.create_subscription(JointState,GRIP_STATE,self.trial_state,10)
        node.create_subscription(GoalStatusArray,'/arm_controller/follow_joint_trajectory/_action/status',
                                 self.goal,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.setWindowTitle('G2 | 파지 기록 · 읽기 전용')
        self.setStyleSheet('QWidget {background:#142738;color:#f3f8fc;font:15px "Noto Sans CJK KR"}'
                           'QComboBox,QPushButton {padding:5px;background:#25445b;border-radius:4px}'
                           'QPushButton:enabled:hover {background:#176e71}'
                           'QPushButton:disabled {background:#1c3447;color:#8095a4}')
        self.setFixedWidth(570)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(15,12,15,12)
        layout.setSpacing(6)
        def line(text):
            item=QLabel(text)
            item.setWordWrap(True)
            layout.addWidget(item)
            return item
        def group(*widgets):
            bar=QHBoxLayout()
            for w in widgets:
                bar.addWidget(w,1)
            layout.addLayout(bar)
        title=line('G2   /   물체별 파지 기록      ·      읽기 전용')
        title.setStyleSheet('color:#8aefdf;font:bold 18px "Noto Sans CJK KR"')
        self.status=line('제어 및 CAN 수신 대기')
        self.warning=line('')
        self.warning.setStyleSheet('color:#ffb586;font-weight:bold')
        self.values=line('실측 대기')
        self.last_stop=f'최초 접촉 +{GripStop.THRESHOLD:g} 초과 1회   /   최대 개도 목표 {GripStop.OPEN_MM:g} mm · 자동 구동 없음'
        self.stop_status=line(self.last_stop)
        self.stop_status.setStyleSheet('color:#ffe29c;font-weight:bold')
        self.model, self.side = QComboBox(), QComboBox()
        for family, name in FAMILIES.items():
            for key,dims in MODELS[family].items():
                self.model.addItem(f'{name}  {key}   '+ '×'.join(map(str,dims)),key)
        self.model.currentIndexChanged.connect(self.faces)
        self.model.setCurrentIndex(self.model.findData('C2'))
        group(self.model,self.side)
        line('이 창은 기록 전용입니다. 팁 사이에 손을 넣지 마세요.')
        self.progress=line('')
        self.remaining=line('')
        self.capture = QPushButton('① 닫기 전 기록 시작')
        self.mark = QPushButton('② 정지 구간 시작')
        self.capture.clicked.connect(self.begin_closure)
        self.mark.clicked.connect(self.mark_hold)
        group(self.capture,self.mark)
        self.stage=line('')
        self.stage.setStyleSheet('color:#8aefdf;font-weight:bold')
        self.reference=line('')
        self.detail=line(self.last_result)
        line('③ 눈으로 확인한 결과를 눌러 저장   ·   부하는 SDK 원시값')
        self.buttons=[]
        for label in ('빈손','양쪽 접촉','한쪽 접촉','미접촉','유지','미끄러짐','놓침','미확인'):
            button=QPushButton(label)
            button.clicked.connect(lambda checked=False,s=label:self.finish(s))
            self.buttons.append(button)
        group(*self.buttons[:4])
        group(*self.buttons[4:])
        self.message=line('빈손은 물체 없이 측정한 기준입니다. 물체가 닿지 않으면 미접촉을 선택하세요.')
        self.message.setStyleSheet('color:#ffe29c')
        line('이미 정지해 있을 때만 사용   ·   최근 1초 이내 중앙값')
        self.empty, self.start = QPushButton('빈손 기준만 저장'), QPushButton('파지 후부터 기록')
        self.empty.clicked.connect(self.save_empty)
        self.start.clicked.connect(self.begin)
        group(self.empty,self.start)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.refresh()
        self.timer.start(40)

    def faces(self):
        model=self.model.currentData()
        dims=MODELS[model[0]][model]
        self.side.clear()
        if model.startswith('B'):
            self.side.addItems([f'맞은편 두 면 {n} mm' for n in sorted(set(dims))])
        else:
            self.side.addItems(['세움 · 지름' if model.startswith('C') else '세움 · 평행한 두 면',
                                '누움 · 옆면','누움 · 양 끝면'])
        self.side.addItem('기타 / 방향 미확인')

    def fault(self, reason):
        if self.trial and reason not in self.trial['faults']:
            self.trial['faults'].append(reason)

    def motor(self,msg):
        if msg.data != self.active:
            self.rows.clear()
            self.target = None
            self.request_mm = self.sent_mm = None
            self.request_ns = self.sent_ns = 0
            self.fault('G2 제어 상태 전환')
        self.active, self.active_at=msg.data,time.time()

    def health(self,msg):
        self.driver=msg.data
        self.driver_at=time.time()
        if '|' in msg.data:
            self.fault(msg.data.split('|')[-1].strip())

    def requested(self,msg):
        self.target_event(msg, sent=False)

    def trial_request(self,msg):
        row=self.trial
        t=stamp(msg)
        if not row or t<=row['start_ns'] or list(msg.name)!=['g2_joint']:
            return
        if (row['kind']!='closure' or row.get('mark_ns') or row.get('trial_ns')
                or list(msg.effort)!=[GripStop.THRESHOLD] or msg.position or msg.velocity):
            self.fault('파지 시험 취소 또는 중복 요청')
            return
        row['trial_ns']=t
        row['events'].append(dict(t=t,event='grip_trial',threshold=GripStop.THRESHOLD))
        self.target=None
        self.segment=t

    def trial_state(self,msg):
        row=self.trial
        if (not row or row.get('trial_ns')!=stamp(msg) or row.get('driver_stop')
                or len(msg.name)!=1 or msg.name[0]=='closing'):
            return
        t=time.time_ns()
        effort=msg.effort[0] if len(msg.effort)==1 and math.isfinite(msg.effort[0]) else None
        width=msg.position[0]*1000 if len(msg.position)==1 and GripStop.valid_target(msg.position[0]) else None
        state=msg.name[0]
        row['driver_stop']=dict(received_ns=t,state=state,setpoint_mm=width,effort=effort)
        if (state not in ('grip','miss') or width is None or
                (state=='grip' and not GripStop.contact(effort))):
            self.fault('파지 시험 결과 확인 불가 · '+state)
            return
        self.target=round(width,6)
        self.segment=t

    def command(self,msg):
        self.target_event(msg, sent=True)

    def target_event(self,msg,sent):
        # DDS may deliver the final SDK acknowledgement before its request.
        # A newer request supersedes an older setpoint during manual adjustment.
        t=stamp(msg)
        if list(msg.name)!=['g2_joint'] or t<=(self.sent_ns if sent else self.request_ns):
            return
        if len(msg.position)!=1 or not GripStop.valid_target(msg.position[0]):
            self.fault('유효하지 않은 G2 목표')
            return
        mm=round(msg.position[0]*1000,6)
        if sent:
            self.sent_ns,self.sent_mm=t,mm
        else:
            self.request_ns,self.request_mm=t,mm
        matches=(self.sent_ns>=self.request_ns and
                 (self.request_mm is None or self.request_mm==self.sent_mm))
        self.target=self.sent_mm if matches else None
        self.segment=max(self.segment,t)
        row=self.trial
        if not row or t<=row['start_ns']:
            return
        if 'trial_ns' in row:
            self.fault('파지 시험 중 별도 개도 명령')
        row['events'].append(dict(t=t,event='sent' if sent else 'request',target_mm=mm))
        if row['kind']!='closure' or (row['mark_ns'] and t>row['mark_ns']):
            self.fault('기록 중 G2 목표 전송' if sent else '기록 중 G2 명령 요청')

    def goal(self,msg):
        moving=any(s.status in (1,2,3) for s in msg.status_list)
        if self.running != moving:
            self.running=moving
            self.segment=time.time_ns()
            if self.trial:
                self.trial['events'].append(dict(t=self.segment,trajectory=moving))
                if moving and self.trial['kind']=='closure' and not self.trial['mark_ns']:
                    self.fault('정지 구간 표시 전 팔 궤적 시작')

    def state(self,msg):
        t=stamp(msg)
        if t<=self.last_sample or list(msg.name)!=['g2_joint']:
            return
        if (len(msg.position)!=1
                or not 0<=msg.position[0]<=.072 or len(msg.effort)!=1 or not math.isfinite(msg.effort[0])):
            self.fault('G2 개도 또는 부하 오류')
            return
        if self.active and self.last_sample and t-self.last_sample>100_000_000:
            self.fault('G2 수신 간격 100 ms 초과')
            self.rows.clear()
        self.last_sample=t
        speed=msg.velocity[0]*1000 if len(msg.velocity)==1 and math.isfinite(msg.velocity[0]) else None
        row=dict(t=t,gap_mm=ZERO+msg.position[0]*1000,effort=msg.effort[0],
                 speed_mm_s=speed,trajectory=self.running,control=self.active,can=self.can_status)
        self.rows.append(row)
        if self.trial:
            self.trial['samples'].append(row)

    def read_can(self):
        try:
            for _ in range(128):
                m=self.bus.recv(0)
                if m is None:
                    break
                d=m.data
                if (m.arbitration_id!=0x707 or m.is_extended_id or m.is_error_frame or m.is_remote_frame
                        or len(d)!=8 or d[0]&15!=7 or m.timestamp<=self.can_at
                        or (d[0]==7 and d[1]==0 and d[2] in (0x33,0x55,0xaa))):
                    continue
                self.can_at, self.can_status=m.timestamp,d[0]>>4
                if self.can_status!=1:
                    self.fault('G2 CAN 모터 활성 신호 없음')
        except (OSError,can.CanError):
            self.can_at=0

    def problem(self):
        now=time.time()
        age=.1 if self.active else .35
        error=self.driver.split('|',1)[1].strip() if '|' in self.driver else ''
        if now-self.active_at>.25 or now-self.driver_at>.25 or not 0<=now-self.can_at<=age:
            return '제어 또는 CAN 응답 대기'
        if self.can_status not in (0,1):
            return f'CAN 모터 오류 {self.can_status}'
        if self.active != bool(self.can_status):
            return '제어·모터 상태 불일치  /  파지·이송 보류'+('  /  '+error if error else '')
        if error:
            return error
        if not self.active:
            return 'G2 비활성'
        if self.driver!='G2 enabled':
            return 'G2 드라이버 정상 응답 대기'
        if not self.rows or not -.04<=now-self.last_sample/1e9<=age:
            return '새 G2 실측 대기'
        return ''

    def recent(self):
        cutoff=max(time.time_ns()-1_000_000_000,self.segment)
        return [r for r in self.rows if r['t']>=cutoff and not r['trajectory'] and r['control'] and r['can']==1]

    def key(self):
        return self.model.currentData(),self.side.currentText(),self.target

    def record(self,kind):
        batch=self.recent()
        if self.trial or self.running or self.problem() or not batch:
            return None
        model,face,goal=self.key()
        return dict(kind=kind,model=model,face=face,target_mm=goal,zero_mm=ZERO,
                    start_ns=time.time_ns(),before=summary(batch),samples=batch,events=[],faults=[])

    def write(self,row):
        try:
            with self.path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            return True
        except (OSError,ValueError) as exc:
            self.message.setText('저장 실패 · '+str(exc))
            return False

    def save_empty(self):
        record=self.record('empty')
        if record and self.write(record):
            if self.target is not None:
                self.refs[self.key()]=record
            self.last_result='같은 모델·방향·목표 개도에서 빈손과 비교합니다.'
            self.message.setText('빈손 기록 저장'+(' · 최종 목표 미수신, 자동 비교 제외' if self.target is None else ''))

    def begin_closure(self):
        row=self.record('closure')
        if not row:
            return
        row.update(initial_target_mm=row['target_mm'],target_mm=None,mark_ns=None,empty_ns=None)
        self.trial=row
        self.message.setText('기록만 시작했습니다. 이 창은 닫기·정지 명령을 보내지 않습니다.')

    def can_mark(self):
        row=self.trial
        if row and 'trial_ns' in row:
            return bool(row.get('driver_stop') and not row['mark_ns'] and not row['faults']
                        and not self.running and not self.problem() and self.recent())
        return bool(row and row['kind']=='closure' and not row['mark_ns'] and
                    not row['faults'] and not self.running and not self.problem() and
                    self.target is not None and self.request_ns>row['start_ns'] and
                    self.sent_ns>=self.request_ns and self.last_sample>self.sent_ns and
                    self.target+ZERO<row['before']['gap_mm'] and self.recent())

    def mark_hold(self):
        if not self.can_mark():
            return
        # Only the operator marks physical rest. The sent callback concerns the SDK.
        now=time.time_ns()
        self.trial.update(mark_ns=now,target_mm=self.target)
        self.trial['events'].append(dict(t=now,event='manual_hold'))
        self.segment=now
        self.message.setText('정지 구간 기록 중 · 이동 없이 접촉 상태만 저장할 수 있습니다.')

    def hold_rows(self):
        row=self.trial
        if not row['mark_ns'] or row['faults']:
            return []
        end=next((e['t'] for e in row['events'] if e.get('trajectory')),time.time_ns())
        start=max(row['mark_ns'],end-1_000_000_000)
        return [r for r in row['samples'] if start<r['t']<end and not r['trajectory']
                and r['control'] and r['can']==1]

    def available_labels(self):
        row=self.trial
        if not row:
            return set()
        labels={'미확인'}
        if self.running or self.problem() or row['faults']:
            return labels
        if row['kind']=='grip':
            return labels | {'유지','미끄러짐','놓침'}
        if not row['mark_ns'] or not self.recent() or not self.hold_rows():
            return labels
        labels.update(('양쪽 접촉','한쪽 접촉','미접촉','유지','미끄러짐','놓침'))
        if not any(e.get('trajectory') for e in row['events']):
            labels.add('빈손')
        return labels

    def begin(self):
        self.trial=self.record('grip') if self.trial is None else self.trial
        if self.trial:
            ref=self.refs.get(self.key())
            self.trial['empty_ns']=ref['start_ns'] if ref else None
            self.message.setText('기록 중  ·  놓기 전에 육안 결과를 선택하세요.')

    def finish(self,label):
        row=self.trial
        if row is None:
            return
        if self.problem():
            self.fault(self.problem())
        closure=row['kind']=='closure'
        mark=row.get('mark_ns')
        if closure:
            if label not in self.available_labels():
                return
            row['effort_stop']=effort_stop(row)
            row.pop('delta_vs_empty',None)
            row['empty_ns']=None
            first=next((e['t'] for e in row['events'] if e.get('event')=='request'),None)
            row['closing']=summary([r for r in row['samples'] if first and mark and first<=r['t']<mark])
            row['hold']=summary(self.hold_rows())
            ref=self.refs.get(self.key())
            if ref and label not in ('빈손','미확인') and row['hold']:
                row['empty_ns']=ref['start_ns']
                baseline=ref.get('hold') or ref['before']
                row['delta_vs_empty']={k:row['hold'][k]-baseline[k] for k in ('gap_mm','effort')}
        after=[r for r in self.recent() if r['t']>row['start_ns']]
        row.update(label=label,end_ns=time.time_ns(),motion=summary([r for r in row['samples'] if r['trajectory']]),
                   after=None if self.running or row['faults'] or (closure and not mark) else summary(after))
        if self.write(row):
            self.trial=None
            if closure:
                self.last_stop=row['model']+'   '+stop_text(row['effort_stop'])
            if closure and label=='빈손':
                self.refs[self.key()]=row
            elif label!='미확인' and not row['faults']:
                self.counts[row['model']]=self.counts.get(row['model'],0)+1
            text=' · 비교 제외' if row['faults'] or label=='미확인' else ''
            self.message.setText(f'{row["model"]}  {label} 저장{text}')
            if closure and row['hold'] and label!='미확인':
                v=row['hold']
                self.last_result=(f'{row["model"]}  {label}   ·   정지 간격 {v["gap_mm"]:.2f} mm'
                                  f'   /   부하 {v["effort"]:+.3f}   /   {v["n"]}개 표본')
            else:
                self.last_result=row['model']+'  '+self.compare(row['before'],row['after'])
            self.detail.setText(self.last_result)

    @staticmethod
    def compare(a,b,base='시작'):
        if not a or not b:
            return '비교할 정지 구간 없음'
        return (f'{base} 대비  간격 {b["gap_mm"]-a["gap_mm"]:+.2f} mm'
                f'   /   부하 {b["effort"]-a["effort"]:+.3f}')

    def refresh(self):
        if not rclpy.ok():
            self.close()
            return
        self.read_can()
        for _ in range(20):
            rclpy.spin_once(self.node,timeout_sec=0.)
        now=time.time()
        problem=self.problem()
        if problem:
            self.fault(problem)
        def switch(v):
            return {True:'ON',False:'OFF'}.get(v,'—')
        ctrl=switch(self.active) if now-self.active_at<=.25 else '—'
        hw=switch(self.can_status) if 0<=now-self.can_at<=(.1 if self.active else .35) else '—'
        self.status.setText(f'G2 제어   {ctrl}      CAN 모터   {hw}      MoveIt   '+('궤적 진행 중' if self.running else '궤적 대기'))
        self.warning.setText(problem or ('기록 중 신호 이상 · 비교 제외' if self.trial and self.trial['faults'] else '두 신호 일치 · 파지 여부는 육안 확인'))
        if self.rows and 0<=now-self.last_sample/1e9<=(.1 if self.active else .35):
            r=self.rows[-1]
            speed='—' if r['speed_mm_s'] is None else f'{r["speed_mm_s"]:+.2f}'
            self.values.setText(f'계산 팁 간격 {r["gap_mm"]:.2f} mm   /   속도 {speed} mm/s   /   부하 {r["effort"]:+.3f}')
        else:
            self.values.setText('최신 개도·부하 대기')
        batch=self.recent()
        allowed=bool(not problem and not self.trial and not self.running and batch)
        for button in (self.empty,self.start,self.capture):
            button.setEnabled(allowed)
        self.mark.setEnabled(self.can_mark())
        labels=self.available_labels()
        for button in self.buttons:
            button.setEnabled(button.text() in labels)
        for box in (self.model,self.side):
            box.setEnabled(not self.trial)
        model=self.model.currentData()
        self.progress.setText(f'이번 창에서 기록한 물체   {len(self.counts)} / {self.model.count()}종'
                              f'      ·      {model}   {self.counts.get(model,0)}회   (빈손·미확인 제외)')
        remaining=[self.model.itemData(i) for i in range(self.model.count())
                   if self.model.itemData(i) not in self.counts]
        self.remaining.setText('미기록   ' + ('  '.join(remaining) if remaining else '없음'))
        row=self.trial
        if row and row['faults']:
            stage='기록 이상 · 미확인으로 저장   /   '+row['faults'][0]
        elif problem:
            stage='시험 보류 · 장비 상태를 먼저 확인하세요.'
        elif not row:
            stage='모델·방향 선택 → ① 기록 시작 → 별도 제어판에서 파지'
        elif row['kind']=='grip':
            stage='파지 후 기록 중 · ③ 결과 선택'
        elif row['mark_ns']:
            stage='정지 표시 후 기록 중 · ③ 결과 선택' if len(labels)>1 else '새 표본 대기'
        elif 'trial_ns' in row:
            stage=('실제 정지 확인 후 ② 선택' if self.mark.isEnabled() else '시험 결과와 새 실측 대기')
        elif self.request_ns<=row['start_ns']:
            stage='기록 중 · 수동 닫기 요청 대기'
        elif self.target is None or self.last_sample<=self.sent_ns:
            stage='기록 중 · 최종 목표 전송과 새 실측 대기'
        elif not self.mark.isEnabled():
            stage='기록 중 · 시작할 때보다 좁은 목표 개도 대기'
        else:
            stage='목표 전송됨 · 실제로 멈춘 것을 확인한 뒤 ② 선택'
        self.stage.setText(stage)
        self.stop_status.setText(stop_text(effort_stop(row))
                                 if row and row['kind']=='closure' else self.last_stop)
        ref=self.refs.get(self.key())
        if (ref and batch and not problem and not self.running and not (row and row['faults'])
                and not (row and row['kind']=='closure' and not row['mark_ns'])):
            v=summary(batch)
            self.reference.setText(self.compare(ref.get('hold') or ref['before'],v,'빈손'))
        else:
            target='미수신' if self.target is None else f'{self.target+ZERO:.2f} mm'
            self.reference.setText(f'최종 목표 팁 간격 {target}   ·   빈손 비교 대기')
        if self.running:
            self.detail.setText('MoveIt 궤적 진행 중'+('   ·   간격과 부하 기록 중' if self.trial else ''))
        elif self.trial:
            after=[] if self.trial['faults'] else [r for r in batch if r['t']>self.trial['start_ns']]
            if row['kind']=='closure' and not row['mark_ns']:
                self.detail.setText(f'닫기 전 간격 {row["before"]["gap_mm"]:.2f} mm   ·   {len(row["samples"])}개 표본 기록 중')
            else:
                self.detail.setText('기록 중   ·   '+self.compare(self.trial['before'],summary(after)))
        else:
            self.detail.setText(self.last_result)

    def closeEvent(self,event):
        if self.trial:
            self.fault('기록 창 종료')
            self.finish('미확인')
            if self.trial:
                event.ignore()
                return
        self.timer.stop()
        event.accept()


def main():
    adapters=[p.name for p in Path('/sys/class/net').glob('can*')
              if (p/'device/../serial').is_file() and (p/'device/../serial').read_text().strip()==SERIAL]
    if len(adapters)!=1:
        raise SystemExit('G2 USB 일련번호 확인 필요')
    rclpy.init(args=[])
    node=rclpy.create_node('grip_feedback',enable_rosout=False,start_parameter_services=False)
    app=QApplication([sys.argv[0]])
    with can.Bus(interface='socketcan',channel=adapters[0],ignore_config=True,
                 can_filters=[dict(can_id=0x707,can_mask=0x7ff,extended=False)]) as bus:
        w=GripFeedback(node,bus,'/trial-results/g2_grips.jsonl')
        if os.environ.get('GRIP_POSITION'):
            w.move(*map(int,os.environ['GRIP_POSITION'].split(',')))
        w.show()
        try:
            app.exec_()
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__=='__main__':
    main()
