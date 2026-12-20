"""Offline RGB-D catalogue training and inference for the two printed sheets."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import BASE, RAW, SHEETS, height, region, rgbd
from recording import MASKS, JOBS, SERIAL, REF, K, T, session
from check_catalog import CAT, KEYS, FAMILIES, DATA, sha

OUT = BASE / 'runs' / 'catalog_13'
LABELS = BASE / 'labels_quick' / 'labels.json'
CODES = {**{f'box{i}': f'B{i}' for i in range(1, 7)},
         **{f'cyl{i}': f'C{i}' for i in range(1, 5)}, 'hex1': 'H1', 'hex': 'H2', 'hex3': 'H3'}
SEEDS = [1729, 2213, 3037]
VIEW, SIDE, BATCH = 136, 96, 52
SCHEDULE = {'z2': (2, 3000), 'z4': (4, 3000), 'both': (0, 4500)}
# The fifth input is derived from the image alone. Neither a polygon nor a
# dimension from the capture guide is supplied to the model at inference.
def support(frame, zone):
    gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
    binary = ((gray < 93) | (gray > 214)).astype('u1') & region(MASKS[zone], zone)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5,5), 'u1'))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return np.zeros_like(gray), np.array(gray.shape[::-1]) * .5, False
    i = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    core = (labels == i).astype('u1') * 255
    return core, centers[i], bool(stats[i, cv2.CC_STAT_AREA] >= 210)


def preprocess(frames, zones):
    masks, centers, present = zip(*(support(f, z) for f, z in zip(frames, zones)))
    pixels = np.concatenate([np.stack(frames), np.stack(masks)[..., None]], axis=-1)
    return pixels, np.asarray(centers, 'f'), np.asarray(present, bool)


def load_data():
    plan = {job['name']: job for job in JOBS}
    meta, guide = [json.loads(p.read_text()) for p in (DATA, LABELS)]
    assert guide['reference_sha256'] == sha(REF) == meta['reference_sha256']
    assert meta['regions'] == guide['sheets'] == {str(k):list(v) for k,v in SHEETS.items()}
    anns = {r['name']:r for r in guide['records']}
    assert len(anns) == len(meta['sources']) == 104 and len(KEYS) == 13
    saved = session()['saved']
    stamps, names, rows, x, xy, seen = set(), set(), [], [], [], []
    for item in meta['sources']:
        name = item['name']
        r, job = anns[name], plan[name]
        zone = job['zone']
        key = job['group'].split('_',1)[1]
        assert name not in names and r['file'] == saved[name] == item['file']
        assert zone == r['zone'] == item['zone'] and job['group'] == item['group']
        assert r['family'] == FAMILIES[key] == job['family']
        assert r['pose'] == (job['pose'] or 'upright')
        file = RAW / r['file']
        with np.load(file, allow_pickle=False) as a:
            assert str(a['serial']) == SERIAL and np.allclose(a['k'], K) and np.allclose(a['T_depth'], T)
            color, depth, ts = a['bgr'], a['depth'], a['ts']
            assert ts.tolist() == r['timestamps_ns'] and np.all(np.diff(ts)>0)
            assert len(ts) == len(color) == len(depth) == 30 and stamps.isdisjoint(ts.tolist())
            if 'job' in a:
                assert json.loads(str(a['job']))['name'] == name
            else:
                # First five recordings predate embedded jobs. Require full timestamp,
                # session, annotation and filename agreement even for those recordings.
                assert name in ('black_hex_02', 'black_hex_04', 'black_hex_02_side',
                                'black_hex_04_side', 'white_hex_02') and file.stem == name
            stamps.update(ts.tolist())
        names.add(name)
        frames = [rgbd(region(b,zone),region(height(d),zone)) for b,d in zip(color,depth)]
        pixels, centers, present = preprocess(frames,[zone]*30)
        x.append(pixels)
        xy.append(centers)
        seen.append(present)
        rows.append(dict(name=name, key=key, code=CODES[key], zone=zone, color=job['color'],
                         pose=r['pose'], file=r['file'], sha256=sha(file), t0=int(ts[0]), t1=int(ts[-1]),
                         detected=int(present.sum())))
    assert len(stamps) == 3120 and {r['key'] for r in rows} == set(KEYS)
    assert {n.replace('_02','_04') for n in names if '_02' in n} == {n for n in names if '_04' in n}
    return rows, np.concatenate(x), np.concatenate(xy), np.concatenate(seen)


class Catalog(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        before = 5
        for width in (16, 32, 64, 96):
            for stride in (2,1):
                layers.extend([nn.Conv2d(before,width,3,stride,1,bias=False),
                               nn.BatchNorm2d(width), nn.SiLU()])
                before = width
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Dropout(.1))
        self.head = nn.Linear(96*9, 13+3+2)

    def forward(self, x):
        return self.head(self.body(x))


def tensor_data(x, xy, device='cuda'):
    return (torch.as_tensor(x, device=device).permute(0,3,1,2),
            torch.as_tensor(xy, device=device))


def view(x, xy, aug=False, angle=0., flip=False):
    n, _, h, w = x.shape
    values = x.float() / 255.
    rng = torch.rand(n, 14, 1, 1, device=x.device)*2-1 if aug else x.new_zeros((n,14,1,1),dtype=torch.float)
    a = rng[:,0] * torch.pi + angle
    c, s = a.cos(), a.sin()
    axis = (torch.arange(SIDE,device=x.device) + .5 - SIDE/2) * (VIEW/SIDE)
    j, i = torch.meshgrid(axis, axis, indexing='ij')
    i = i * torch.where(rng[:,1] < 0, -1., 1.) * (-1 if flip else 1)
    u = xy[:,0,None,None] + i*c - j*s + rng[:,2]*4
    v = xy[:,1,None,None] + i*s + j*c + rng[:,3]*4
    grid = torch.stack(((u+.5)*(2/w)-1, (v+.5)*(2/h)-1), -1)
    rgb = F.grid_sample(values[:,:3],grid,padding_mode='reflection',align_corners=False)
    z, core = F.grid_sample(values[:,3:],grid,mode='nearest',align_corners=False).split(1,1)
    if aug:
        tint = torch.rand_like(rng[:,:3])*.06-.03
        light = (i*rng[:,4]+j*rng[:,5])[:,None]*(.09/VIEW)
        rgb = rgb*(1+.12*rng[:,6:7]+tint) + .055*rng[:,7:8] + light
        rgb = torch.lerp(rgb, F.avg_pool2d(rgb,3,1,1,count_include_pad=False),
                         (rng[:,8:9]-.4).clamp_min(0))
        rgb = (rgb + torch.randn_like(rgb)*.014).clamp_(0,1)
        valid = (z>0) & (torch.rand_like(z) > .07*(1+rng[:,9:10]))
        # Simulate missing stereo patches and occasionally an unavailable channel.
        holes = F.interpolate(torch.rand(n,1,12,12,device=x.device),scale_factor=8,mode='nearest')
        valid &= (holes > .04*(1+rng[:,10:11])) & (rng[:,11:12] > -.90)
        z = (z + (torch.randn_like(z)*2.0 + 3*rng[:,12:13])/120).clamp_(0,1) * valid
        core = core * (rng[:,13:14] > -.8)
    return torch.cat([(rgb-.65)*2,z,core],1).contiguous(memory_format=torch.channels_last)


def probabilities(nets, x, xy, transforms=((0.,False),), batch=104):
    blocks = []
    with torch.inference_mode():
        for frames, centers in zip(x.split(batch),xy.split(batch)):
            scores = []
            for a, flip in transforms:
                v = view(frames,centers,angle=a,flip=flip)
                scores.extend(net(v)[:,:13].softmax(1) for net in nets)
            blocks.append(torch.stack(scores).mean(0).cpu().numpy())
    out = np.concatenate(blocks)
    assert np.isfinite(out).all() and np.allclose(out.sum(1),1,atol=1e-5)
    return out


def write_json(out, obj):
    tmp = out.with_suffix('.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(tmp,out)


def new_net(device):
    return Catalog().to(device=device, memory_format=torch.channels_last)


def train_one(rows, tensors, ids, steps, seed, group, folder):
    torch.manual_seed(seed)
    x, xy = tensors
    model = new_net('cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.002, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00004)
    rng = torch.Generator(device='cuda').manual_seed(seed+165)
    targets = torch.tensor([[KEYS.index(r['key']), 'BCH'.index(FAMILIES[r['key']]),
                             int(r['pose'] != 'upright')] for r in rows], device='cuda')
    # Sample each type equally. Cycle through every source exposure before
    # reshuffling its class, even for rare colours and side views.
    by_class = []
    for key in KEYS:
        pool = torch.tensor([i*30+t for i in ids if rows[i]['key']==key for t in range(30)],
                            device='cuda')
        n = steps*(BATCH//13)
        assert 0 < len(pool) <= n
        order = torch.rand((int(np.ceil(n/len(pool))),len(pool)), device='cuda', generator=rng)
        by_class.append(pool[order.argsort(1).flatten()[:n]].view(steps,-1))
    schedule = torch.cat(by_class,1)
    assert schedule.unique().numel() == len(ids)*30
    start = time.monotonic()
    total = torch.zeros(2, device='cuda')
    for step, indices in enumerate(schedule,1):
        target = targets[indices//30]
        batch = view(x[indices], xy[indices], aug=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = model(batch)
            loss = (F.cross_entropy(pred[:,:13],target[:,0],label_smoothing=.025)
                    + .20*F.cross_entropy(pred[:,13:16],target[:,1])
                    + .10*F.cross_entropy(pred[:,16:],target[:,2]))
        loss.backward()
        opt.step()
        scheduler.step()
        total[0] += loss.detach()
        total[1] += (pred.detach()[:,:13].argmax(1)==target[:,0]).float().mean()
        if step%150 == 0:
            ce,acc = (total/150).tolist()
            if not np.isfinite(ce):
                raise ValueError('Nonfinite training loss')
            record = dict(group=group,seed=seed,step=step,loss=ce,accuracy=acc,
                          lr=opt.param_groups[0]['lr'],seconds=round(time.monotonic()-start,2))
            with (folder/'history.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            total.zero_()
            if step%750 == 0:
                print(group,seed,step,'/',steps,'train_acc',round(acc,4),'loss',round(ce,4),
                      'elapsed',record['seconds'],flush=True)
    model.eval()
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    assert all(t.isfinite().all().item() for t in state.values())
    assert state['body.0.weight'][:,3].abs().sum()>0
    return state


def restore(path, device='cuda'):
    blob = torch.load(path,weights_only=True,map_location='cpu')
    if (blob['keys'] != KEYS or blob['dimensions_mm'] != CAT or blob['codes'] != CODES
            or blob['reference'] != sha(REF) or (blob['view'],blob['side']) != (VIEW,SIDE)):
        raise ValueError('Catalogue, reference or pixel scale changed')
    nets=[]
    for state in blob['states']:
        net = new_net(device)
        net.load_state_dict(state,strict=True)
        nets.append(net.eval())
    assert len(nets) == len(blob['seeds'])
    return nets, {k:v for k,v in blob.items() if k!='states'}


def train(folder):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    rows, images, centers, detected = load_data()
    print('Data checked', images.shape, 'found', int(detected.sum()), flush=True)
    inputs = tensor_data(images, centers)
    manifest = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),cuda=torch.version.cuda,
                    source=sha(DATA), reference=sha(REF), labels=sha(LABELS), code=sha(Path(__file__)),
                    rows=rows, schedule=SCHEDULE, seeds=SEEDS, batch=BATCH, keys=KEYS,
                    dimensions_mm=CAT, codes=CODES, omitted=['black_hex_extra_02.npz'])
    folder.mkdir(parents=True,exist_ok=True)
    file = folder/'manifest.json'
    if file.exists():
        assert json.loads(file.read_text()) == json.loads(json.dumps(manifest))
    else:
        write_json(file,manifest)
    for group,(zone,steps) in SCHEDULE.items():
        ids = [i for i,r in enumerate(rows) if not zone or zone==r['zone']]
        assert len(ids)==(52 if zone else 104)
        file = folder/(f'train_{group}.pt' if zone else 'catalog_13.pt')
        if file.exists():
            _,meta = restore(file)
            assert meta['manifest']==sha(folder/'manifest.json') and meta['train_ids']==ids
            continue
        states=[]
        for seed in SEEDS:
            print(time.strftime('%T'),'start',group,seed,len(ids),'placements',flush=True)
            state=train_one(rows,inputs,ids,steps,seed,group,folder)
            states.append(state)
        package=dict(states=states,keys=KEYS,codes=CODES,dimensions_mm=CAT,view=VIEW,side=SIDE,
                     reference=sha(REF),train_ids=ids,seeds=SEEDS,steps=steps,batch=BATCH,
                     manifest=sha(folder/'manifest.json'),version=1)
        tmp=file.with_suffix('.part')
        torch.save(package,tmp)
        loaded,meta=restore(tmp)
        for state,net in zip(states,loaded):
            assert all(torch.equal(v,net.state_dict()[k].cpu()) for k,v in state.items())
        os.replace(tmp,file)
        print(time.strftime('%T'),'saved',file,sha(file),flush=True)
    print('Training complete. Peak allocated MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    train(parser.parse_args().output)
