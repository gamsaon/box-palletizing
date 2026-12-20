"""Experimental visible surface classification within YOLO masks. No robot output."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.patches import imread

from prepare import BASE, SHEETS


def layers():
    # Fifth channel is the predicted silhouette. Colour pixels remain unmodified.
    layers = []
    inputs = 7
    for width, dilation in ((16,1),(24,2),(24,4),(24,4),(16,2),(16,1)):
        layers.extend([nn.Conv2d(inputs,width,3,padding=dilation,dilation=dilation,bias=False),
                       nn.GroupNorm(4,width), nn.SiLU()])
        inputs = width
    return nn.Sequential(*layers, nn.Conv2d(inputs,2,1))


class SurfaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = layers()

    def forward(self, x):
        # The unmodified RGB + height are retained. Relative tone and height
        # provide illumination and object-size context for narrow sloping faces.
        inside = x[:,4:5]>.5
        light = x[:,:3].mean(dim=1, keepdim=True)
        cues = torch.cat([light, x[:,3:4]],dim=1)
        med = cues.masked_fill(~inside, torch.nan).flatten(2).nanmedian(dim=-1).values
        med = torch.nan_to_num(med,nan=.5)[:,:,None,None]
        relative = torch.log((cues+.05)/(med+.05)).clamp(-.5,.5)
        return self.model(torch.cat([x, relative],1))


def silhouette(model, frames, return_predictions=False):
    h, w = frames[0].shape[:2]
    box = LetterBox(new_shape=(640,640), auto=False)
    data = np.stack([box(image=f) for f in frames],0).transpose(0,3,1,2).copy()
    pred = model.predict(torch.from_numpy(data).float()/255.,device=0,verbose=False,conf=.25,
                         imgsz=640,retina_masks=True,max_det=1)
    gain = min(640/h,640/w)
    new_h,new_w=round(h*gain),round(w*gain)
    top,left=(640-new_h)//2,(640-new_w)//2
    masks=[]
    for p in pred:
        if p.masks is None:
            masks.append(np.zeros((h,w),'u1'))
            continue
        m = p.masks.data[0].cpu().numpy()[top:top+new_h,left:left+new_w]
        masks.append(cv2.resize(m.astype('u1'),(w,h),interpolation=cv2.INTER_NEAREST))
    masks = np.stack(masks)
    return (masks,pred) if return_predictions else masks


def surface_labels(rec, shape, labels):
    """A 255 means no supervision. Keep the uncertain edge of each face unlabelled."""
    target = np.full(shape, 255, 'u1')
    if 'upper_px' in rec:
        def raster(points):
            hull=cv2.convexHull(np.rint(points).astype('i'))
            return cv2.fillConvexPoly(np.zeros(shape,'u1'),hull,1)
        body, top = raster(rec['outline_px']), raster(rec['upper_px'])
        border = np.ones((3,3),'u1')
        inside = cv2.erode(body,border)>0
        target[inside & (cv2.erode(top,border)>0)] = 0
        side = inside & (cv2.dilate(top,border)==0)
        if side.sum() >= 12:
            target[side] = 1
        return target
    offset = np.array(SHEETS[rec['zone']][:2],'i')
    for index,kind in enumerate(('top','side')):
        for poly in labels[rec['file']][kind]:
            pts = np.array(poly,'i')-offset
            assert (pts>=0).all() and (pts<shape[::-1]).all()
            cv2.fillConvexPoly(target,pts,index)
    return target


def batch(dataset, net):
    labels = json.loads((BASE/'face_labels.json').read_text())['frames']
    records = json.loads((dataset/'placements.json').read_text())['sources']
    result = {}
    for rec in records:
        if 'upper_px' not in rec and rec['file'] not in labels:
            continue
        ids = rec['indices']
        frames = [imread(str(dataset/'images'/rec['split']/f"{rec['name']}_{i:02d}.tiff"),
                         flags=cv2.IMREAD_UNCHANGED) for i in ids]
        h,w=frames[0].shape[:2]
        target = surface_labels(rec, (h,w), labels)
        # Use the model's predictions in both splits, never ground truth at inference.
        mask = silhouette(net,frames)
        data = np.concatenate([np.stack(frames).astype('f')/255.,mask[:,:,:,None].astype('f')],axis=-1)
        inputs=torch.tensor(data.transpose(0,3,1,2).copy(),device='cuda')
        y=torch.tensor(target,dtype=torch.long,device='cuda').expand(len(frames),h,w)
        result[rec['name']] = (rec['split'], inputs, y)
    return result


def fit(model, records, steps):
    inputs = torch.cat([x for s,x,y in records.values() if s=='train'])
    labels = torch.cat([y for s,x,y in records.values() if s=='train'])
    if not (labels==1).any() or not (labels==0).any():
        raise ValueError('Reviewed upper and side labels required')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    weights = torch.tensor([1., 2.25],device='cuda')
    model.train()
    side_ids=torch.where((labels==1).any(dim=(1,2)))[0]
    for step in range(steps):
        idx = torch.randint(len(inputs),(8,),device='cuda')
        idx[0] = side_ids[step%len(side_ids)]
        x, y = inputs[idx], labels[idx]
        # Transform RGB, height, silhouette and partial labels together.
        if step%2:
            x,y=x.flip(3),y.flip(2)
        k=step%4
        x,y=torch.rot90(x,k,(2,3)),torch.rot90(y,k,(1,2))
        n,c,h,w=x.shape
        a=torch.rand((n,),device=x.device)*6.283185
        zoom=torch.rand((n,),device=x.device)*.32+.84
        sn,cs=torch.sin(a)*zoom,torch.cos(a)*zoom
        blank = torch.zeros_like(sn)
        transform=torch.stack([cs,-sn*h/w,blank,sn*w/h,cs,blank],1).reshape(n,2,3)
        grid=F.affine_grid(transform,x.size(),align_corners=False)
        x=F.grid_sample(x,grid,mode='bilinear',padding_mode='reflection',align_corners=False)
        y=F.grid_sample((y.float()-255)[:,None],grid,mode='nearest',align_corners=False)[:,0].long()+255
        gain = torch.rand((8,1,1,1),device='cuda')*.4+.8
        x[:,:3]=(x[:,:3]*gain).clamp(0,1)
        x[:,3:4]=(x[:,3:4]+torch.randn_like(x[:,3:4])*.015).clamp(0,1)
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y,weight=weights,ignore_index=255)
        if not torch.isfinite(loss):
            raise ArithmeticError('Non-finite surface loss')
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step%40==0 or step+1==steps:
            print('surface step', step+1, 'loss', round(loss.item(),4),flush=True)
    model.eval()


def metrics(probs,y,mask):
    pred = (probs>.5).long()
    scores = {}
    labelled = y!=255
    for k,category in enumerate(('top','side')):
        gt=y==k
        detected=(pred==k)&mask&labelled
        intersection=(detected & gt).sum().item()
        union=(detected|gt).sum().item()
        scores[category]=dict(labelled=int(gt.sum()),correct=intersection,detected=int(detected.sum()),
                              iou=round(intersection/union,4) if union else None)
    return scores


def draw(x,mask,y,probs,estimate):
    """Diagnostic overlays are separate from all recorded and training inputs."""
    bgr = np.rint(x[:3].transpose(1,2,0)[:,:,::-1]*255).astype('u1').copy()
    def panel(top,side):
        painted = bgr.copy()
        painted[top]=(123,215,49)
        painted[side]=(43,132,255)
        return cv2.addWeighted(bgr,.30,painted,.70,0)
    def classify(p):
        return panel((mask>0)&(p<.30),(mask>0)&(p>.70))
    return np.hstack([bgr,panel(y==0,y==1),classify(probs),classify(estimate)])


def review_sheet(panels,path):
    from PIL import Image, ImageFont, ImageDraw
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    f={n:ImageFont.truetype(font,n) for n in (16,18,21,26)}
    bg='#12202e'
    sheet=Image.new('RGB',(1440,206+len(panels)*269),bg)
    pen=ImageDraw.Draw(sheet)
    def text(x,y,s,n=18,col='#deedf8'):
        pen.text((x,y),s,font=f[n],fill=col,anchor='lt')
    text(32,24,'D435i   /   윗면과 옆면 구분 시험',26)
    text(868,30,'●  윗면',18,'#79e78d')
    text(977,30,'●  옆면',18,'#ff9842')
    text(1088,30,'확신이 낮은 부분은 원본 유지',16,'#abbed0')
    for i,label in enumerate(['촬영 원본','비교용 라벨','RGB + 깊이 학습','학습 + 깊이 투영']):
        text(32+i*344,83,label,21)
    for i,(desc,images) in enumerate(panels):
        y=123+i*269
        text(32,y,desc,18,'#87d9ed')
        for k,tile in enumerate(np.split(images,4,axis=1)):
            im=Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB))
            sheet.paste(im.resize((334,221),Image.Resampling.BILINEAR),(32+k*344,y+32))
    text(32,sheet.height-58,'④ 촬영분  ·  표시된 영역만 평가  ·  추정한 면 경계의 주변과 가려진 면은 평가에서 제외',18,'#bfcede')
    text(32,sheet.height-29,'같은 물체의 반복 사진을 사용한 개발 시험입니다. 실제 파지 위치나 동작을 지시하지 않습니다.',16,'#9dafbe')
    sheet.save(path)


def side_hint(rgbd, zone):
    """Conservative projection check for a top plane on a convex solid.

    A point on the upper plane must project down onto the imaged solid.
    If that projected point is clearly outside the silhouette it is instead
    on a visible side. This is an estimate, not a measured grasp surface.
    """
    from recording import EMPTY, FACTOR, K
    from prepare import region
    output = []
    u0,v0 = SHEETS[zone][:2]
    base_z = region(EMPTY, zone) * region(FACTOR, zone)
    v,u = np.indices(base_z.shape,dtype='f')
    for sample in rgbd.detach().cpu().numpy():
        z = sample[3]*120.
        mask = sample[4]>.5
        interior=cv2.erode(mask.astype('u1'),np.ones((5,5),'u1'))>0
        valid = interior & (z > 0)
        if not valid.any():
            output.append(np.zeros_like(mask))
            continue
        h = np.percentile(z[valid],80)
        # Project toward the camera principal point. Keep a one-pixel margin
        # for quantization and use only regions with valid depth support.
        f = np.divide(h,base_z,out=np.zeros_like(base_z),where=np.isfinite(base_z)&(base_z>h))
        qx = (u-(u+u0-K[0,2])*f).astype('f')
        qy = (v-(v+v0-K[1,2])*f).astype('f')
        padded = cv2.dilate(mask.astype('u1'),np.ones((3,3),'u1'))
        foot = cv2.remap(padded,qx,qy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        output.append(mask & (foot==0) & (z>0))
    return torch.tensor(np.stack(output),device=rgbd.device)


def audit(model,records,output):
    results={}
    panels=[]
    with torch.no_grad():
        for name,(s,x,y) in records.items():
            if s!='val':
                continue
            mask=x[:,4]>.5
            row={}
            for mode in ('rgbd','zero_height'):
                feat=x.clone()
                if mode=='zero_height':
                    feat[:,3].zero_()
                probs=model(feat).softmax(1)[:,1]
                row[mode]=metrics(probs,y,mask)
                if mode=='rgbd':
                    model_out=probs
            geometric = side_hint(x,4)
            combined=torch.where(geometric,torch.ones_like(model_out),model_out)
            row['rgbd_with_projection']=metrics(combined,y,mask)
            row['projection_only']=metrics(geometric.float(),y,mask)
            desc = {'black_hex_04':'세운 검은 육각기둥', 'black_hex_04_side':'누운 검은 육각기둥'}.get(name,name)
            panels.append((desc,draw(x[4].cpu().numpy(),mask[4].cpu().numpy(),y[4].cpu().numpy(),
                                    model_out[4].cpu().numpy(),combined[4].cpu().numpy())))
            results[name]=row
            print(name,{mode:[it["top"]["iou"],it["side"]["iou"]] for mode,it in row.items()},flush=True)
    if not panels:
        raise ValueError('No separate annotated validation placements')
    if len(panels)>8:
        selected=['black_hex_04','white_hex1_04_side','black_hex3_04_side','white_box6_04',
                  'black_box2_04_other','white_box3_04_side','black_cyl3_04','white_cyl2_04']
        pick=dict(panels)
        panels=[(name,pick[name]) for name in selected if name in pick] or panels[:8]
    review_sheet(panels, output/'surface_review.png')
    (output/'surface_checks.json').write_text(json.dumps(dict(
        scope='Visible labelled regions. Same physical samples in zones 2 and 4. IoU at p=0.5, '
              'overlay at p>=0.70. Zero height keeps the same YOLO silhouette.',
        results=results),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('--steps',type=int,default=125)
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    torch.manual_seed(20261205)
    cv2.setNumThreads(1)
    data=batch(args.dataset.resolve(),YOLO(args.weights))
    model=SurfaceNet().cuda()
    output=args.weights.parent.parent
    file=output/'weights'/'surfaces.pt'
    if args.evaluate_only:
        model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        model.eval()
    else:
        fit(model,data,args.steps)
        torch.save(model.state_dict(),file)
    audit(model,data,output)
