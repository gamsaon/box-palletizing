"""Existing HOME check, plus the offline two-zone selection and stage ordering."""
import numpy as np
from hover_target import vec

HOME_ERROR_DEG = 1.


def check_home_joints(raw_rad, home_deg):
    """Compare the seven unmodified encoders with the saved HOME, including J7."""
    raw = vec(raw_rad, 7)
    home = vec(home_deg, 7)
    outside = (raw < np.deg2rad(home - HOME_ERROR_DEG)) | (raw > np.deg2rad(home + HOME_ERROR_DEG))
    if outside.any():
        error = np.rad2deg(raw) - home
        detail = ' · '.join(f'J{i+1} {error[i]:+.4f}°' for i in np.flatnonzero(outside))
        raise ValueError(f'저장 HOME 관절 편차 ±{HOME_ERROR_DEG:g}° 초과 · {detail} · 실제 자세를 확인하세요.')


SIGNALS = dict(open='INPUT_READY', lift='GRIP_VERIFIED', **{'return':'PLACEMENT_VERIFIED'}, empty='TRAY_CLEAR')
STAGES = ('open', 'execute', 'started', 'down', 'started', 'grip', 'lift', 'started',
          'transfer', 'camera', 'release', 'return', 'empty')


def select(rows, order, inspect):
    """Choose one candidate. A waiting item must be reobserved after clearance."""
    if set(rows) != {2, 4} or order not in ((4, 2), (2, 4)):
        raise ValueError('②·④ 영상 또는 순서 확인 필요')
    rejected = {}
    chosen = None
    for z in order:
        row = rows[z]
        if row.get('zone') != z:
            raise ValueError('영상과 공급 칸이 다릅니다.')
        if row['status'] == 'empty':
            continue
        if row['status'] != 'candidate':
            rejected[z] = ' · '.join(row.get('notes') or ['규격·중심·방향 미확정'])
            continue
        try:
            item = inspect(z, row)
        except ValueError as exc:
            rejected[z] = str(exc)
        else:
            if chosen is None:
                chosen = z, item
    return chosen, rejected
