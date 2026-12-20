"""Real RGB-D recording plan, independent of the production recognition pipeline."""
from pathlib import Path
import json
import os

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
RAW = BASE / 'captures'
REF = BASE.parent / 'inspection_demo' / 'supply_paper_SET_D435I_SERIAL.npz'
LEDGER = BASE / 'session.json'
CROP = np.s_[110:458, 266:536]
N = 30
ZONES = (2, 4)
with np.load(REF, allow_pickle=False) as ref:
    SERIAL = str(ref['serial'])
    K = ref['k']
    T = ref['color_from_depth']
    QUADS = ref['corners_px']
    EMPTY = ref['depth_mm']
    v, u = np.indices(EMPTY.shape)
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(K).T
    FACTOR = (-(rays @ ref['normal']) / (rays @ T[:3, 2])).astype(np.float32)
    MASKS = {n: cv2.fillConvexPoly(np.zeros(EMPTY.shape, np.uint8), q, 1)
             for n, q in zip(ZONES, QUADS)}
# Dimensions are placement suggestions. Only the initial black prism was measured here.
KINDS = {'H': '육각기둥', 'C': '원기둥', 'B': '직육면체'}
COLORS = {'black': '검은색', 'white': '흰색'}
SAMPLES = [
    ('hex', 'H', '대면 61 × 높이 50'), ('box1', 'B', '40 × 44 × 높이 70'),
    ('cyl2', 'C', '지름 63 × 높이 60'), ('hex1', 'H', '대면 51 × 높이 70'),
    ('hex3', 'H', '대면 69 × 높이 90'), ('box6', 'B', '60 × 60 × 높이 110'),
    ('cyl3', 'C', '지름 72 × 높이 110'), ('box2', 'B', '42 × 45 × 높이 80'),
    ('box3', 'B', '55 × 58 × 높이 72'), ('box4', 'B', '66 × 66 × 높이 70'),
    ('box5', 'B', '45 × 56 × 높이 76'), ('cyl1', 'C', '지름 50 × 높이 80'),
    ('cyl4', 'C', '지름 80 × 높이 45'), ('hex_extra', 'H', '다른 크기'),
    ('box_extra', 'B', '다른 크기'), ('cyl_extra', 'C', '다른 크기')]
POSE = {'': '세워서', '_side': '옆으로 눕혀', '_other': '다른 옆면으로 눕혀'}


def plan():
    jobs = []
    for sample, family, dims in SAMPLES:
        for color in COLORS:
            group = color + '_' + sample
            poses = ['']
            if family != 'C':
                poses.append('_side')
            if family == 'B' and sample not in ('box4', 'box6'):
                poses.append('_other')
            for pose in poses:
                for zone in ZONES:
                    name = f'{group}_{zone:02d}{pose}'
                    desc = dims + (' mm' if '높이' in dims else '')
                    if group == 'white_hex':
                        desc = '첫 흰색 육각기둥 · 지금 물체'
                    jobs.append(dict(name=name, group=group, family=family, color=color,
                                     guide=desc, zone=zone, pose=pose))
    return jobs


JOBS = plan()


def session():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else dict(saved={}, skipped=[])


def store(state):
    tmp = LEDGER.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, LEDGER)


def height(depth):
    valid = (depth > 0) & np.isfinite(EMPTY) & (EMPTY > 0)
    return np.where(valid, (EMPTY - depth) * FACTOR, 0.).astype('f')


def objects(bgr, depth):
    """Propose annotation polygons from solid colour patches. Never modify the RGB image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    z = height(depth)
    out = {2: [], 4: []}
    # Suppress the tiny printed dots only in the temporary label proposals.
    for color, bit in [('black', gray < 93), ('white', gray > 214)]:
        m = cv2.morphologyEx(bit.astype('u1'), cv2.MORPH_OPEN, np.ones((5, 5), 'u1'))
        for n, q in zip(ZONES, QUADS):
            parts = cv2.findContours(m & MASKS[n], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for p in parts:
                if cv2.contourArea(p) < 210:
                    continue
                hull = cv2.convexHull(p)
                a = cv2.contourArea(hull)
                cx, cy = cv2.minAreaRect(hull)[0]
                mask = cv2.fillConvexPoly(np.zeros_like(gray), hull, 1)
                vals = z[(mask > 0) & (depth > 0)]
                rise = np.percentile(vals, 90) if len(vals) else 0.
                out[n].append(dict(color=color, area=a, center=np.array([cx, cy]),
                                   rise=float(rise), hull=hull, solidity=cv2.contourArea(p)/max(a,1)))
    return out


def inspect(bgr, depth, job):
    """Quality checks for labelling only, never for motion or control."""
    n = job['zone']
    groups = objects(bgr, depth)
    if groups[6-n]:
        return None, f'{6-n}번을 비워 주세요'
    if not groups[n]:
        return None, f'{n}번 안쪽에 놓아 주세요'
    if len(groups[n]) != 1:
        return None, '한 개만 놓고 손을 빼 주세요'
    ob = groups[n][0]
    if ob['color'] != job['color']:
        return None, COLORS[job['color']] + ' 물체 순서입니다'
    if not 430 <= ob['area'] <= 9400 or ob['solidity'] < .69:
        return None, '물체 전체가 보이도록 손을 빼 주세요'
    if not 8 < ob['rise'] < 150:
        return None, '깊이 확인 중 · 물체를 조금 옮겨 주세요'
    if any(cv2.pointPolygonTest(QUADS[ZONES.index(n)], tuple(map(float, pt)), True) < 1.5
           for pt in ob['hull'][:, 0]):
        return None, '무늬 안쪽으로 옮겨 주세요'
    # Keep a hand, arm or a second parcel out of both sheets during a burst.
    outside = (MASKS[2] | MASKS[4]).copy()
    cv2.drawContours(outside, [ob['hull']], -1, 0, cv2.FILLED)
    cv2.drawContours(outside, [ob['hull']], -1, 0, 20)
    if ((outside > 0) & (height(depth) > 29)).sum() > 310:
        return None, '손을 두 칸 밖으로 빼 주세요'
    return ob, ''


def save_burst(job, frames):
    if len(frames) != N:
        raise ValueError('Incomplete burst')
    ts, bgr, depth, poly = zip(*frames)
    ts = np.array(ts, dtype=np.int64)
    if not np.all(np.diff(ts) > 0):
        raise ValueError('Non-monotonic timestamp')
    target = RAW / (job['name'] + '.npz')
    if target.exists():
        target = RAW / f"{job['name']}_{ts[0]}.npz"
    tmp = target.with_suffix('.part')
    try:
        with tmp.open('xb') as fd:
            np.savez_compressed(fd, ts=ts, bgr=np.array(bgr), depth=np.array(depth), k=K,
                                T_depth=T, serial=SERIAL, job=json.dumps(job, ensure_ascii=False))
        with np.load(tmp, allow_pickle=False) as a:
            if not (np.array_equal(a['ts'], ts) and np.array_equal(a['bgr'], bgr)
                    and np.array_equal(a['depth'], depth)):
                raise IOError('Capture verification failed')
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target.name
