"""Preview RGB-D YOLO on live D435i sheets or stored samples. No motion publishers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np
import torch
from PyQt5 import QtCore as QtC, QtGui as QtG, QtWidgets as W
from ultralytics import YOLO
from ultralytics.utils.patches import imread

from prepare import BASE, REF, SHEETS, height, region, rgbd
from recording import KINDS, ZONES
from surfaces import SurfaceNet, silhouette
from shape_compare import compare

# OpenCV wheels bundle a second Qt plugin directory. Use the one for PyQt.
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH']=QtC.QLibraryInfo.location(QtC.QLibraryInfo.PluginsPath)
os.environ.pop('QT_QPA_FONTDIR',None)
TITLE = 'D435i | RGB-D Shape Test'
RUN=BASE/'runs'/'shapes_quick'
DATA=BASE/'paper_quick'
GRAY='#b2c4d5'


class Models:
    def __init__(self):
        self.net=YOLO(RUN/'weights'/'best.pt')
        assert self.net.model.model[0].conv.in_channels==4
        self.surface=SurfaceNet()
        self.surface.load_state_dict(torch.load(RUN/'weights'/'surfaces.pt',weights_only=True,map_location='cpu'))
        self.surface.eval().cuda()

    @torch.inference_mode()
    def detect(self, frames, zones=ZONES):
        masks,pred=silhouette(self.net,frames,return_predictions=True)
        data=np.concatenate((np.stack(frames).astype('f')/255., masks[...,None].astype('f')),axis=-1)
        x=torch.tensor(data.transpose(0,3,1,2).copy(),device='cuda')
        probs=self.surface(x).softmax(1)[:,1].cpu().numpy()
        rows=[]
        if len(zones)!=len(frames):
            raise ValueError("One zone per RGB-D frame is required")
        for frame,mask,r,prob,zone in zip(frames,masks,pred,probs,zones):
            raw=np.ascontiguousarray(frame[:,:,:3][:,:,::-1])
            row={'raw':raw,'mask':mask,'prob':prob,'class':'-','score':0.}
            if mask.any() and len(r.boxes):
                row.update({'class':self.net.names[int(r.boxes.cls[0])],
                            'score':float(r.boxes.conf[0])})
            row['fit']=compare(frame,zone,mask)
            rows.append(row)
        return rows


def draw(row, show_faces, geometry):
    image=row['raw']
    selected=row['mask']>0
    ink=image.copy()
    if show_faces:
        upper = selected & (row['prob']<.30)
        side = selected & (row['prob']>.70)
        if geometry and row['fit']:
            def raster(key):
                pts=cv2.convexHull(np.rint(row['fit'][key]).astype('i'))
                return cv2.fillConvexPoly(np.zeros_like(row['mask']),pts,1)>0
            silhouette_fit=raster('outline')
            cap=raster('top')
            # Limit the overlay to the detected object. Only fill ambiguous
            # surface pixels using the candidate geometry.
            uncertain=selected & ~(upper | side) & silhouette_fit
            upper |= uncertain & cap
            side |= uncertain & ~cap
        ink[upper]=(115,224,60)
        ink[side]=(40,139,255)
    out=cv2.addWeighted(image,.36,ink,.64,0)
    edges=cv2.findContours(row['mask'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    out=cv2.resize(out,(448,296),interpolation=cv2.INTER_LINEAR)
    cv2.polylines(out,[p*2 for p in edges],True,(255,236,130),2,cv2.LINE_AA)
    return out


def replay_pairs():
    manifest=json.loads((DATA/'placements.json').read_text())
    if manifest['reference_sha256']!=hashlib.sha256(REF.read_bytes()).hexdigest():
        raise ValueError('The printed sheet calibration changed')
    grouped={}
    for r in manifest['sources']:
        key=(r['group'],r['pose'])
        grouped.setdefault(key,{})[r['zone']]=r
    return [g for g in grouped.values() if len(g)==2]


def example(rows):
    frames=[]
    truths=[]
    for z in ZONES:
        r=rows[z]
        path=DATA/'images'/r['split']/(r['name']+'_16.tiff')
        image=imread(str(path),flags=cv2.IMREAD_UNCHANGED)
        assert image.shape==(148,224,4)
        frames.append(image)
        truths.append(r['family'])
    return frames,truths


class Preview(W.QWidget):
    def __init__(self, stream, models, pairs, replay, sample=None):
        super().__init__()
        self.stream,self.models,self.pairs=stream,models,pairs
        self.setWindowTitle(TITLE)
        self.setStyleSheet("""
          QWidget {background:#0e1925;color:#e9f1fa;font:16px 'Noto Sans CJK KR'}
          QPushButton {border:1px solid #3c5269;background:#1f3347;border-radius:8px;padding:10px 16px}
          QPushButton:hover {background:#314c65}
          QPushButton:disabled {color:#718499}
          QPushButton:checked {background:#146556;border:1px solid #3ec2ac}
        """)
        root=W.QVBoxLayout(self)
        root.setContentsMargins(24,20,24,22)
        root.setSpacing(12)
        def lab(text,size=16,color=GRAY,bold=False):
            label=W.QLabel(text)
            label.setStyleSheet(f'font-size:{size}px;font-weight:{700 if bold else 400};color:{color}')
            return label
        title=W.QHBoxLayout()
        title.addWidget(lab('물체 인식 시험',26,'#ffffff',True))
        title.addSpacing(15)
        title.addWidget(lab('D435i    /    RGB + 깊이    ·    로봇 구동 없음',16))
        title.addStretch()
        self.state=lab('',17,'#72e4c6',True)
        title.addWidget(self.state)
        root.addLayout(title)
        grid=W.QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(9)
        self.source=lab('카메라 원본',17,'#d7e8f6',True)
        grid.addWidget(self.source,0,0)
        grid.addWidget(lab('검출 윤곽과 면 추정',17,'#d7e8f6',True),0,1)
        grid.addWidget(lab('모양과 신뢰도',17,'#d7e8f6',True),0,2)
        self.images=[]
        self.readouts=[]
        for i,z in enumerate(ZONES):
            pair=[]
            for col in range(2):
                img=lab('영상 대기 중',18)
                img.setFixedSize(448,296)
                img.setAlignment(QtC.Qt.AlignCenter)
                img.setStyleSheet('background:#1b2c3d;color:#a7c0d3;border-radius:7px')
                grid.addWidget(img,i+1,col)
                pair.append(img)
            self.images.append(pair)
            info=W.QVBoxLayout()
            info.addStretch()
            slot=lab(f'{z}번',20,'#81d9fc',True)
            slot.setFixedWidth(249)
            info.addWidget(slot)
            kind=lab('대기',28,'#ffffff',True)
            score=lab('',16,'#78e4c1',True)
            note=lab('',15)
            for text in (kind,score,note):
                info.addWidget(text)
            self.readouts.append((kind,score,note))
            info.addStretch()
            grid.addLayout(info,i+1,2)
        root.addLayout(grid)
        hints=W.QHBoxLayout()
        hints.addWidget(lab('●  윗면',16,'#86e785'))
        hints.addSpacing(13)
        hints.addWidget(lab('●  옆면',16,'#ff9b52'))
        hints.addSpacing(13)
        hints.addWidget(lab('●  외곽선',16,'#91e6fb'))
        hints.addStretch()
        self.guide=lab('',15)
        hints.addWidget(self.guide)
        root.addLayout(hints)
        bar=W.QHBoxLayout()
        def button(text, callback,check=False):
            b=W.QPushButton(text)
            b.setCheckable(check)
            b.clicked.connect(callback)
            b.setFocusPolicy(QtC.Qt.NoFocus)
            bar.addWidget(b)
            return b
        self.live=button('실시간  L',lambda:self.mode(False),True)
        self.live.setEnabled(stream is not None)
        self.saved=button('저장 사진  R',lambda:self.mode(True),True)
        self.back=button('←  이전',lambda:self.move_sample(-1))
        self.forward=button('다음  →',lambda:self.move_sample(1))
        bar.addStretch()
        self.geometry=button('규격 대조  G',self.render,True)
        self.geometry.setChecked(True)
        self.faces=button('면 표시  F',self.render,True)
        self.faces.setChecked(True)
        button('종료  Q',self.close)
        root.addLayout(bar)
        self.index=0 if sample is None else sample%len(pairs)
        self.last_rows=None
        self.last_log=0.
        self.mode(replay or sample is not None)
        self.timer=QtC.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(55)
        self.move(165,225)

    def mode(self, replay):
        self.replay=replay or self.stream is None
        self.pending=True
        self.last_rows=None
        self.saved.setChecked(self.replay)
        self.live.setChecked(not self.replay)
        self.source.setText('저장 원본' if self.replay else '카메라 원본')
        self.guide.setText('두 사진은 따로 촬영했어요. ② 학습용  ·  ④ 검증용' if self.replay
                           else '무늬 안쪽에 한 칸당 한 개씩 놓으세요. 면이 불확실한 곳은 원본으로 표시해요.')
        self.clear('불러오는 중' if self.replay else '최신 영상 대기')

    def clear(self, message):
        self.state.setText(message)
        self.last_rows=None
        for i,imgs in enumerate(self.images):
            for w in imgs:
                w.setText('영상 대기 중')
            for w in self.readouts[i]:
                w.clear()

    def move_sample(self, by):
        self.index=(self.index+by)%len(self.pairs)
        self.mode(True)

    def tick(self):
        if self.replay:
            if not self.pending:
                return
            images,self.truths=example(self.pairs[self.index])
            self.pending=False
            self.state.setText(f'저장 사진    {self.index+1} / {len(self.pairs)}')
        else:
            if not self.stream.latest:
                if time.time_ns()-self.stream.last>1_500_000_000:
                    self.clear(self.stream.error)
                return
            ts,color,depth=self.stream.latest.popleft()
            if not 0 <= time.time_ns()-ts < 1_500_000_000:
                self.clear('최신 영상 대기')
                return
            zmap=height(depth)
            images=[rgbd(region(color,n),region(zmap,n)) for n in ZONES]
            self.truths=None
            self.state.setText('●   실시간     '+time.strftime('%H:%M:%S'))
        self.last_rows=self.models.detect(images)
        self.render()
        if self.replay or time.monotonic()-self.last_log>3:
            scores=[(r['class'],round(r['score'],3)) for r in self.last_rows]
            print('sample' if self.replay else 'live',self.index if self.replay else ts,
                  scores, self.truths or '',flush=True)
            self.last_log=time.monotonic()

    def render(self):
        if not self.last_rows:
            return
        for i,row in enumerate(self.last_rows):
            for w,im in zip(self.images[i],(cv2.resize(row['raw'],(448,296)),draw(row,self.faces.isChecked(),self.geometry.isChecked()))):
                qi=QtG.QImage(im.data,448,296,im.strides[0],QtG.QImage.Format_BGR888)
                w.setPixmap(QtG.QPixmap.fromImage(qi))
            kind,score,note=self.readouts[i]
            label=row['class']
            fit=row['fit'] if self.geometry.isChecked() else None
            displayed=fit['family'] if fit else label
            kind.setText(KINDS.get(displayed,'미검출'))
            match=fit and label!=displayed
            score.setStyleSheet('font-size:16px;font-weight:700;color:'+('#ffc279' if match else '#7be4c9'))
            score.setText(f"YOLO   {KINDS[label]}   {100*row['score']:.1f}%" if label!='-' else '—')
            if fit:
                context='규격 대조 결과' if match else '규격 대조 일치'
                if displayed=='H':
                    context+='  ·  '+('누움' if fit['pose'] else '세움')
            else:
                context='YOLO 단독' if label!='-' else '물체를 기다리는 중'
            if self.truths:
                context+='\n촬영 라벨    '+KINDS[self.truths[i]]
            note.setText(context)

    def keyPressEvent(self,event):
        k=QtC.Qt
        actions={k.Key_L:lambda:self.mode(False),k.Key_R:lambda:self.mode(True),
                 k.Key_Left:lambda:self.move_sample(-1),k.Key_Right:lambda:self.move_sample(1),
                 k.Key_F:self.faces.click,k.Key_G:self.geometry.click,k.Key_Q:self.close,k.Key_Escape:self.close}
        if event.key() in actions:
            actions[event.key()]()
        else:
            super().keyPressEvent(event)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',action='store_true',help='Start on stored sheet pairs without opening ROS')
    p.add_argument('--check',action='store_true',help='Run a two-sheet inference without a GUI')
    p.add_argument('--sample',type=int,help='Open on a stored pair, retaining live mode')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    pairs=replay_pairs()
    models=Models()
    samples, labels=example(pairs[0])
    initial=models.detect(samples)
    print('Sample check', [r['class'] for r in initial], 'expected', labels, flush=True)
    if args.check:
        return
    app=W.QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    stream=None
    if not args.replay:
        from capture import Stream, rclpy
        rclpy.init(args=[])
        stream=Stream()
    try:
        win=Preview(stream, models, pairs, args.replay, args.sample)
        signal.signal(signal.SIGINT, lambda *_: win.close())
        signal.signal(signal.SIGTERM,lambda *_:win.close())
        win.show()
        app.exec_()
    finally:
        if stream is not None:
            rclpy.try_shutdown()
            stream.thread.join(2.)
            stream.node.destroy_node()


if __name__=='__main__':
    main()
